#!/usr/bin/env python3
"""Build the deterministic Sol transfer archive for the connected-cell package (Role 3).

    python sol/make_archive.py [--manifest manifest/manifest_v1.json] [--tag TAG] [--root DIR] [--out-dir DIR]

Members (nothing else is ever included):
    ccv/*.py, manifest/*.json, sol/*.sbatch,
    sol/SOL_RUNBOOK.md, STAGE2_HANDOFF.md, README.md   (each only if present)
    SHA256SUMS                                          (sha256sum format, of every other member)
All text is converted to LF. Tar entries are sorted with mtime 0, uid/gid 0, mode 0644 (0755 for *.sbatch);
the gzip layer has mtime 0 and no file name, so rebuilding from the same inputs gives the same bytes.
Output: sol/transfer/ccv_transfer_<tag>.tar.gz and <archive>.sha256 (sha256sum format).
Tag: --tag, else the manifest_version of --manifest (default manifest/manifest_v1.json).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent

PATTERNS_REQUIRED = ("ccv/*.py", "manifest/*.json", "sol/*.sbatch")
OPTIONAL_FILES = ("sol/SOL_RUNBOOK.md", "STAGE2_HANDOFF.md", "README.md")
# Anything outside these regular expressions is refused (defence against future edits).
ALLOWED_RE = (
    re.compile(r"^ccv/[A-Za-z0-9_]+\.py$"),
    re.compile(r"^manifest/[A-Za-z0-9_.\-]+\.json$"),
    re.compile(r"^sol/[A-Za-z0-9_.\-]+\.sbatch$"),
    re.compile(r"^(sol/SOL_RUNBOOK\.md|STAGE2_HANDOFF\.md|README\.md|SHA256SUMS)$"),
)
SBATCH_MODE, FILE_MODE = 0o755, 0o644


def collect_members(root: Path) -> list:
    root = Path(root)
    rels = set()
    for pat in PATTERNS_REQUIRED:
        found = sorted(p.relative_to(root).as_posix() for p in root.glob(pat) if p.is_file())
        if not found:
            raise SystemExit(f"no files match {pat!r} under {root}")
        rels.update(found)
    for rel in OPTIONAL_FILES:
        if (root / rel).is_file():
            rels.add(rel)
    for rel in rels:
        if not any(r.match(rel) for r in ALLOWED_RE):
            raise SystemExit(f"refusing to include {rel!r}: not an allowed member")
    return sorted(rels)


def read_text_lf(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def build_archive(root: Path, out_dir: Path, tag: str):
    """Return (archive_path, sha256_hex, member_names). Deterministic for identical inputs."""
    root = Path(root)
    rels = collect_members(root)
    contents = {rel: read_text_lf(root / rel) for rel in rels}
    sums = "".join(f"{hashlib.sha256(contents[rel]).hexdigest()}  {rel}\n" for rel in rels)
    contents["SHA256SUMS"] = sums.encode("ascii")

    entries = []
    for name in sorted(contents):
        mode = SBATCH_MODE if name.endswith(".sbatch") else FILE_MODE
        entries.append((name, contents[name], mode))

    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
            for name, data, mode in entries:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                ti.mtime = 0
                ti.mode = mode
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                ti.type = tarfile.REGTYPE
                tf.addfile(ti, io.BytesIO(data))
    blob = raw.getvalue()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"ccv_transfer_{tag}.tar.gz"
    tmp = archive.with_name(archive.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(blob)
    os.replace(tmp, archive)
    sha = hashlib.sha256(blob).hexdigest()
    archive.with_name(archive.name + ".sha256").write_bytes(f"{sha}  {archive.name}\n".encode("ascii"))
    return archive, sha, [name for name, _, _ in entries]


def _tag_from_manifest(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    return str(data["manifest_version"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build the Sol transfer archive")
    ap.add_argument("--manifest", default=None, help="manifest whose manifest_version names the archive")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="study root (default: parent of sol/)")
    ap.add_argument("--out-dir", default=None, help="default: <root>/sol/transfer")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    tag = args.tag
    if tag is None:
        manifest = Path(args.manifest) if args.manifest else root / "manifest" / "manifest_v1.json"
        if not manifest.is_absolute():
            manifest = root / manifest
        if not manifest.is_file():
            ap.error(f"no --tag given and manifest not found: {manifest}")
        tag = _tag_from_manifest(manifest)
    tag = re.sub(r"[^A-Za-z0-9._\-]", "_", tag)
    out_dir = Path(args.out_dir) if args.out_dir else root / "sol" / "transfer"

    archive, sha, members = build_archive(root, out_dir, tag)
    print("members:")
    for m in members:
        print(f"  {m}")
    print(f"archive: {archive.resolve()}")
    print(f"sha256:  {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
