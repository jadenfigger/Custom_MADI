#!/usr/bin/env python3
"""Download, organize and verify MGH CDMD sessions from the figshare collection.

Run from the repository root with PYTHONUTF8=1, for example:

    python analysis/cdmd_cohort/data_prep/fetch_organize.py --sessions sub_002 sub_001_rescan
    python analysis/cdmd_cohort/data_prep/fetch_organize.py --all
    python analysis/cdmd_cohort/data_prep/fetch_organize.py --verify-only --sessions sub_001
    python analysis/cdmd_cohort/data_prep/fetch_organize.py --build-manifest

Per session the pipeline
  a. downloads sourcedata/<zip>.part with curl (resumable), checks size and MD5
     against figshare_manifest.json, then renames it to sourcedata/<zip>
     (an existing zip is only re-hashed when the cached MD5 in its status file
     does not match its size and mtime);
  b. extracts the zip into sourcedata/_extract/<zip>/ (must be empty or absent),
     moves/transforms the members into the BIDS layout, never overwriting, and
     removes the extract directory on success;
  c. verifies the outputs (sizes, transforms, JSON copies, gzip -t, DWI volume
     counts from NIfTI headers vs bval/bvec/delta entries, and the (delta, rounded
     bval) cross-tab against sub-001 ses-01: identical cell set and >= 75% of the
     reference direction count per cell (>= 50% for b0) is accepted and the
     deviation recorded as crosstab_deviation);
  d. writes status/sub-NNN_ses-SS.json and appends one line to fetch.log.

bval/bvec are written in row form: bval is one space-separated row, bvec is
transposed to three space-separated rows; number text is preserved exactly.
.delta files and the NIfTI images are copied unchanged. JSON sidecars are copied
verbatim from the sub-001 ses-01 files of the reference root.
"""
import argparse
import collections
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import nibabel as nib

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "data" / "subjects" / "cdmd"
MANIFEST_PATH = HERE / "figshare_manifest.json"


def book_dir(root):
    """Bookkeeping dir (status/, fetch.log, session_table.csv): data_prep/ for the
    real dataset root, the root itself for a scratch --dataset-root."""
    return HERE if Path(root).resolve() == DEFAULT_ROOT.resolve() else Path(root)

API = "https://api.figshare.com/v2"
COLLECTION_ID = 5315474
REF_STEM = "sub_001"
REF_SUB, REF_SES = "001", "01"
N_VOLUMES = 850  # reference (sub-001 ses-01) volume count; informational only
MIN_CELL_FRACTION = 0.75  # accept a cell with >= 75% of the reference direction count
MIN_B0_FRACTION = 0.50    # ... and the b0 cell with >= 50% of the reference b0 count
MIN_FREE_GB = 25
MIN_FREE_EXTRACT_GB = 5
MD5_CHUNK = 16 << 20
COPY_CHUNK = 16 << 20

# (member path below the session folder, output path, mode).  {stem} is the zip
# folder name (e.g. sub_001_rescan); {s} is the 3-digit subject, {e} the 2-digit
# session.  Output paths are relative to the dataset root.
MAG_RULES = [
    ("anat/{stem}_t1w.nii.gz", "sub-{s}/ses-{e}/anat/sub-{s}_ses-{e}_T1w.nii.gz", "copy"),
    ("anat/{stem}_t1w_biascorr.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/anat/sub-{s}_ses-{e}_desc-biascorr_T1w.nii.gz", "copy"),
    ("anat/{stem}_t1w_biasfield.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/anat/sub-{s}_ses-{e}_desc-biasfield_T1w.nii.gz", "copy"),
    ("anat/{stem}_t1w_brainmask.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/anat/sub-{s}_ses-{e}_desc-brain_mask.nii.gz", "copy"),
    ("anat/{stem}_t1w_aparc+aseg.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/anat/sub-{s}_ses-{e}_desc-aparcaseg_dseg.nii.gz", "copy"),
    ("dwi/{stem}_dwi.nii.gz", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_dwi.nii.gz", "copy"),
    ("dwi/{stem}_dwi.bval", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_dwi.bval", "bval"),
    ("dwi/{stem}_dwi.bvec", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_dwi.bvec", "bvec"),
    ("dwi/{stem}_dwi.delta", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_dwi.delta", "copy"),
    ("dwi/{stem}_dwi_brainmask.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_space-dwi_desc-brain_mask.nii.gz", "copy"),
    ("dwi/{stem}_dwi_aparc+aseg.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_space-dwi_desc-aparcaseg_dseg.nii.gz", "copy"),
]
REAL_RULES = [
    ("dwi_real/{stem}_dwi_real.nii.gz", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_dwi.nii.gz", "copy"),
    ("dwi_real/{stem}_dwi_real.bval", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_dwi.bval", "bval"),
    ("dwi_real/{stem}_dwi_real.bvec", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_dwi.bvec", "bvec"),
    ("dwi_real/{stem}_dwi_real.delta", "sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_dwi.delta", "copy"),
    ("dwi_real/{stem}_dwi_real_brainmask.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_space-dwi_desc-brain_mask.nii.gz", "copy"),
    ("dwi_real/{stem}_dwi_real_aparc+aseg.nii.gz", "derivatives/cdmd/sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz", "copy"),
]
# JSON sidecars: (output path, reference path relative to the reference root)
MAG_JSON = ("sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_dwi.json", "sub-001/ses-01/dwi/sub-001_ses-01_dwi.json")
REAL_JSON = ("sub-{s}/ses-{e}/dwi/sub-{s}_ses-{e}_part-real_dwi.json", "sub-001/ses-01/dwi/sub-001_ses-01_part-real_dwi.json")

CURL_BASE = [
    "curl", "-L", "--fail", "-C", "-", "--retry", "8", "--retry-delay", "20",
    "--retry-all-errors", "--connect-timeout", "60", "--speed-time", "180",
    "--speed-limit", "10000",
]


class SessionError(Exception):
    pass


class Stop(Exception):
    """Stop processing all remaining sessions (e.g. low disk space)."""


def log(msg, root=None):
    line = f"{dt.datetime.now().strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(MD5_CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def free_gb(path):
    return shutil.disk_usage(str(path)).free / 1e9


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- transforms

def transform_bval(raw):
    """One space-separated row, newline terminated (number text preserved)."""
    return b" ".join(raw.split()) + b"\n"


def transform_bvec(raw):
    """Transpose N x 3 (one volume per line) into three rows of N values."""
    lines = [ln.split() for ln in raw.splitlines() if ln.strip()]
    if any(len(ln) != 3 for ln in lines):
        raise SessionError("bvec is not N x 3")
    rows = [[ln[i] for ln in lines] for i in range(3)]
    return b"".join(b" ".join(r) + b"\n" for r in rows)


# ------------------------------------------------------------ remote listing

def api_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "cdmd-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


class HttpRangeFile(io.RawIOBase):
    """Read-only file object over HTTP range requests (for zip central directory)."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        return data


def remote_zip_members(url):
    with zipfile.ZipFile(HttpRangeFile(url)) as zf:
        return [i.filename for i in zf.infolist() if not i.is_dir()]


# ------------------------------------------------------------------ manifest

def build_manifest():
    listing = []
    seen = set()
    page = 1
    while True:
        chunk = api_get(f"{API}/collections/{COLLECTION_ID}/articles?page_size=100&page={page}")
        new = [a for a in chunk if a["id"] not in seen]
        if not new:
            break
        seen.update(a["id"] for a in new)
        listing.extend(new)
        page += 1
    ids = [a["id"] for a in listing]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate article ids in collection listing")

    articles, sessions = [], {}
    for a in sorted(listing, key=lambda x: x["title"]):
        det = api_get(f"{API}/articles/{a['id']}")
        files = det.get("files", [])
        entry = {
            "id": a["id"],
            "title": det["title"],
            "url": det.get("url_public_html", a.get("url_public_html")),
            "published_date": det.get("published_date"),
            "files": [],
        }
        kind, sub_num, ses_num, stem = "other", None, None, None
        if len(files) == 1:
            m = re.fullmatch(r"(sub_(\d{3}))(_rescan)?\.zip", files[0]["name"])
            if m:
                stem = m.group(1) + (m.group(3) or "")
                sub_num = m.group(2)
                kind = "rescan" if m.group(3) else "subject"
                ses_num = "02" if m.group(3) else "01"
            elif files[0]["name"] == "derivatives.zip":
                kind = "derivatives"
        for f in files:
            if f["size"] <= 0 or f.get("is_link_only"):
                raise SystemExit(f"unexpected file entry {f['name']}")
            entry["files"].append({
                "figshare_file_id": f["id"],
                "name": f["name"],
                "size": f["size"],
                "md5": f["computed_md5"].lower(),
                "supplied_md5": (f.get("supplied_md5") or "").lower(),
                "download_url": f["download_url"],
            })
        entry["kind"] = kind
        entry["bids_sub"] = f"sub-{sub_num}" if sub_num else None
        entry["bids_ses"] = f"ses-{ses_num}" if ses_num else None
        if kind in ("subject", "rescan"):
            f = entry["files"][0]
            members = remote_zip_members(f["download_url"])
            real = any(n.startswith(f"{stem}/dwi_real/") for n in members)
            entry["zip_members"] = members
            entry["has_part_real"] = real
            sessions[stem] = {
                "article_id": a["id"],
                "zip": f["name"],
                "size": f["size"],
                "md5": f["md5"],
                "download_url": f["download_url"],
                "bids_sub": entry["bids_sub"],
                "bids_ses": entry["bids_ses"],
                "has_part_real": real,
            }
            log(f"listed {f['name']}: {len(members)} members, part-real={real}")
        articles.append(entry)

    manifest = {
        "collection_id": COLLECTION_ID,
        "collection_url": f"https://figshare.com/collections/_/{COLLECTION_ID}",
        "generated_utc": utc_now(),
        "n_articles": len(articles),
        "articles": articles,
        "sessions": dict(sorted(sessions.items(), key=lambda kv: session_sort_key(kv[0]))),
    }
    write_json(MANIFEST_PATH, manifest)
    log(f"wrote {MANIFEST_PATH} ({len(articles)} articles, {len(sessions)} sessions)")


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"missing {MANIFEST_PATH}; run with --build-manifest")
    return read_json(MANIFEST_PATH)


def session_sort_key(stem):
    m = re.fullmatch(r"sub_(\d{3})(_rescan)?", stem)
    return (int(m.group(1)), 1 if m.group(2) else 0)


# -------------------------------------------------------------- zip and plan

def ensure_zip(stem, sess, zip_path, root, prev, st):
    """Make sourcedata/<zip> exist with the manifest size and MD5."""
    size, expected = sess["size"], sess["md5"]
    if zip_path.exists():
        stat = zip_path.stat()
        if stat.st_size != size:
            raise SessionError(f"{zip_path.name} has {stat.st_size} bytes, manifest says {size}; not overwriting")
        cache = prev.get("zip_md5") or {}
        if cache.get("md5") == expected and cache.get("bytes") == size and cache.get("mtime") == int(stat.st_mtime):
            st["md5_ok"], st["md5_source"], st["zip_md5"] = True, "cached", cache
            return
        got = md5_file(zip_path)
        if got != expected:
            raise SessionError(f"{zip_path.name} MD5 {got} != manifest {expected}; not overwriting")
        st["md5_ok"], st["md5_source"] = True, "computed"
        st["zip_md5"] = {"md5": got, "bytes": size, "mtime": int(stat.st_mtime)}
        return

    if free_gb(root) < MIN_FREE_GB:
        raise Stop(f"free space {free_gb(root):.1f} GB < {MIN_FREE_GB} GB before download of {stem}")
    part = zip_path.with_name(zip_path.name + ".part")
    if part.exists() and part.stat().st_size > size:
        part.unlink()
    start = part.stat().st_size if part.exists() else 0
    t0 = time.time()
    attempts = 0
    while (part.stat().st_size if part.exists() else 0) < size and attempts < 4:
        attempts += 1
        log(f"curl {zip_path.name}: attempt {attempts}, resume at {start} of {size} bytes")
        rc = subprocess.run(CURL_BASE + ["-o", str(part), sess["download_url"]]).returncode
        if rc != 0:
            log(f"curl exited with {rc}")
    got_bytes = part.stat().st_size if part.exists() else 0
    if got_bytes != size:
        raise SessionError(f"download incomplete: {got_bytes} of {size} bytes in {part.name}")
    secs = time.time() - t0
    got = md5_file(part)
    if got != expected:
        part.unlink()
        raise SessionError(f"{zip_path.name} MD5 {got} != manifest {expected}; partial file removed")
    os.replace(part, zip_path)
    st["download"] = {
        "bytes_this_run": size - start,
        "seconds": round(secs, 1),
        "MB_per_s": round((size - start) / max(secs, 1e-6) / 1e6, 2),
        "attempts": attempts,
    }
    st["md5_ok"], st["md5_source"] = True, "computed_after_download"
    stat = zip_path.stat()
    st["zip_md5"] = {"md5": got, "bytes": size, "mtime": int(stat.st_mtime)}


def build_plan(stem, sub_num, ses_num, infos):
    """Map every zip member to its output.  Raises if the member set is unexpected."""
    base = stem
    members = {}
    for info in infos:
        if info.is_dir():
            continue
        if info.filename.split("/")[0] != base:
            raise SessionError(f"unexpected top-level member {info.filename}")
        members[info.filename] = info

    def fill(t):
        return t.replace("{stem}", stem).replace("{s}", sub_num).replace("{e}", ses_num)

    has_real = any(n.startswith(f"{base}/dwi_real/") for n in members)
    rules = list(MAG_RULES) + (list(REAL_RULES) if has_real else [])
    expected = {f"{base}/{fill(r[0])}" for r in rules}
    if set(members) != expected:
        extra = sorted(set(members) - expected)
        missing = sorted(expected - set(members))
        raise SessionError(f"zip member set mismatch; extra={extra} missing={missing}")

    plan = []
    for rel, out, mode in rules:
        member = f"{base}/{fill(rel)}"
        plan.append({"member": member, "out": fill(out), "mode": mode, "size": members[member].file_size})
    plan.append({"member": None, "out": fill(MAG_JSON[0]), "mode": "json", "ref": MAG_JSON[1]})
    if has_real:
        plan.append({"member": None, "out": fill(REAL_JSON[0]), "mode": "json", "ref": REAL_JSON[1]})
    return plan, has_real


# ---------------------------------------------------------------- organize

def extract_members(zf, plan, ext_dir):
    for item in plan:
        if item["member"] is None:
            continue
        target = ext_dir / item["member"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(item["member"]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, COPY_CHUNK)


def organize(root, ref_root, zip_path, plan, stem):
    ext_root = root / "sourcedata" / "_extract"
    ext_dir = ext_root / zip_path.name
    if ext_dir.exists() and any(ext_dir.iterdir()):
        raise SessionError(f"extract dir not empty: {ext_dir}; remove it manually")
    if free_gb(root) < MIN_FREE_EXTRACT_GB:
        raise Stop(f"free space too low to extract {stem}")
    for item in plan:
        dst = root / item["out"]
        if dst.exists():
            raise SessionError(f"destination exists, refusing to overwrite: {item['out']}")
    ext_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        extract_members(zf, plan, ext_dir)
        for item in plan:
            dst = root / item["out"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if item["mode"] == "copy":
                os.replace(ext_dir / item["member"], dst)
            elif item["mode"] == "bval":
                dst.write_bytes(transform_bval((ext_dir / item["member"]).read_bytes()))
            elif item["mode"] == "bvec":
                dst.write_bytes(transform_bvec((ext_dir / item["member"]).read_bytes()))
            elif item["mode"] == "json":
                shutil.copyfile(ref_root / item["ref"], dst)
            else:
                raise SessionError(f"unknown mode {item['mode']}")
    shutil.rmtree(ext_dir)
    if ext_root.exists() and not any(ext_root.iterdir()):
        ext_root.rmdir()


# ------------------------------------------------------------------ verify

def read_bval_bvec_delta(dwi_dir, prefix):
    """Return (bvals floats, delta ints, bvec rows) for <dwi_dir>/<prefix>.{bval,delta,bvec}."""
    bvals = [float(x) for x in (dwi_dir / f"{prefix}.bval").read_bytes().split()]
    deltas = [int(round(float(x))) for x in (dwi_dir / f"{prefix}.delta").read_bytes().split()]
    rows = [ln.split() for ln in (dwi_dir / f"{prefix}.bvec").read_text(encoding="ascii").splitlines() if ln.strip()]
    return bvals, deltas, rows


def gzip_ok(path):
    return subprocess.run(["gzip", "-t", str(path)], capture_output=True).returncode == 0


def crosstab_acceptance(xt, xt_ref):
    """Compare a (delta, rounded b) cross-tab with the reference one.

    Acceptable when the set of cells is identical and every cell has at least
    MIN_CELL_FRACTION of the reference count (MIN_B0_FRACTION for b=0 cells).
    Returns (acceptable, deviations); deviations is a list of
    {delta, b, ref, this} for every cell whose count differs (ref/this = 0 for a
    missing/extra cell), sorted by (delta, b).
    """
    deviations = []
    for (delta, b) in sorted(set(xt) | set(xt_ref)):
        ref_n, this_n = int(xt_ref.get((delta, b), 0)), int(xt.get((delta, b), 0))
        if ref_n != this_n:
            deviations.append({"delta": delta, "b": b, "ref": ref_n, "this": this_n})
    acceptable = set(xt) == set(xt_ref)
    if acceptable:
        for (delta, b), ref_n in xt_ref.items():
            frac = MIN_B0_FRACTION if b == 0 else MIN_CELL_FRACTION
            if xt[(delta, b)] < frac * ref_n:
                acceptable = False
    return acceptable, deviations


def max_cell_bval_diff(bvals, deltas, ref_bvals, ref_deltas):
    """Max over volumes of |raw b - nearest reference raw b in the same (delta, rounded b) cell|.

    None if a cell has no reference counterpart."""
    ref_cells = collections.defaultdict(list)
    for d, b in zip(ref_deltas, ref_bvals):
        ref_cells[(d, int(round(b)))].append(b)
    diff = 0.0
    for d, b in zip(deltas, bvals):
        cell = ref_cells.get((d, int(round(b))))
        if not cell:
            return None
        diff = max(diff, min(abs(b - rb) for rb in cell))
    return diff


def verify(root, ref_root, zip_path, plan, has_real, sub_num, ses_num, st):
    checks, errors = {}, []
    outs = [root / it["out"] for it in plan]
    checks["outputs_exist"] = all(p.is_file() for p in outs)
    if not checks["outputs_exist"]:
        errors.extend(f"missing {it['out']}" for it in plan if not (root / it["out"]).is_file())

    with zipfile.ZipFile(zip_path) as zf:
        size_ok, tr_ok, json_ok = True, True, True
        for it in plan:
            p = root / it["out"]
            if not p.is_file():
                size_ok = tr_ok = json_ok = False
                continue
            if it["mode"] == "copy":
                if p.stat().st_size != it["size"]:
                    size_ok = False
                    errors.append(f"size {p.stat().st_size} != zip {it['size']}: {it['out']}")
            elif it["mode"] in ("bval", "bvec"):
                fn = transform_bval if it["mode"] == "bval" else transform_bvec
                if p.read_bytes() != fn(zf.read(it["member"])):
                    tr_ok = False
                    errors.append(f"{it['mode']} differs from transform of zip member: {it['out']}")
            elif it["mode"] == "json":
                if p.read_bytes() != (ref_root / it["ref"]).read_bytes():
                    json_ok = False
                    errors.append(f"json differs from reference: {it['out']}")
        checks["sizes_match_zip"] = size_ok
        checks["bval_bvec_match_transform_of_zip"] = tr_ok
        checks["json_match_reference"] = json_ok

    nii = [p for p in outs if p.name.endswith(".nii.gz") and p.is_file()]
    gz_checked = [str(p.relative_to(root)).replace("\\", "/") for p in nii]
    checks["gzip_ok"] = all(gzip_ok(p) for p in nii) and len(nii) == sum(1 for it in plan if it["out"].endswith(".nii.gz"))
    st["gzip_checked"] = gz_checked

    ses_dir = root / f"sub-{sub_num}" / f"ses-{ses_num}" / "dwi"
    ref_dir = ref_root / f"sub-{REF_SUB}" / f"ses-{REF_SES}" / "dwi"
    pairs = [("", "dwi")] + ([("part-real_", "part-real_dwi")] if has_real else [])
    st["n_volumes"], st["part_real_n_volumes"] = None, None
    for tag, prefix in pairs:
        key = "part_real_" if tag else ""
        base = f"sub-{sub_num}_ses-{ses_num}_{tag}dwi"
        try:
            img = nib.load(str(ses_dir / f"{base}.nii.gz"))
            n_hdr = int(img.shape[3]) if len(img.shape) == 4 else -1
        except Exception as e:  # noqa: BLE001
            n_hdr = -1
            errors.append(f"nibabel header read failed for {base}.nii.gz: {e}")
        st[f"{key}n_volumes"] = n_hdr
        st[f"{key}volumes_vs_reference"] = f"{n_hdr}/{N_VOLUMES}"
        try:
            bvals, deltas, rows = read_bval_bvec_delta(ses_dir, base)
            counts_ok = len(bvals) == len(deltas) and len(rows) == 3                 and all(len(r) == len(bvals) for r in rows)
            checks[f"{key}dwi_volumes_consistent"] = n_hdr == len(bvals) and n_hdr > 0
            ref_bvals, ref_deltas, _ = read_bval_bvec_delta(ref_dir, f"sub-{REF_SUB}_ses-{REF_SES}_{tag}dwi")
            xt = collections.Counter(zip(deltas, [int(round(b)) for b in bvals]))
            xt_ref = collections.Counter(zip(ref_deltas, [int(round(b)) for b in ref_bvals]))
            acceptable, deviations = crosstab_acceptance(xt, xt_ref)
            checks[f"{key}bval_bvec_delta_consistent"] = counts_ok
            checks[f"{key}crosstab_matches_sub001"] = xt == xt_ref  # exact equality, informational
            checks[f"{key}crosstab_acceptable"] = acceptable
            st[f"{key}crosstab_deviation"] = deviations
            if len(bvals) == len(ref_bvals) and xt == xt_ref:
                diff = max(abs(a - b) for a, b in zip(bvals, ref_bvals)) if bvals else 0.0
            else:
                diff = max_cell_bval_diff(bvals, deltas, ref_bvals, ref_deltas)
            st[f"{key}bvals_match_sub001"] = diff == 0.0
            st[f"{key}bvals_max_abs_diff"] = diff
            if not counts_ok:
                errors.append(f"bval/bvec/delta counts inconsistent for {base}")
            if n_hdr != len(bvals):
                errors.append(f"nii volumes {n_hdr} != {len(bvals)} bvals for {base}")
            if not acceptable:
                errors.append(f"crosstab not acceptable for {base}: deviations {deviations}")
        except Exception as e:  # noqa: BLE001
            checks[f"{key}dwi_volumes_consistent"] = False
            checks[f"{key}bval_bvec_delta_consistent"] = False
            checks[f"{key}crosstab_matches_sub001"] = False
            checks[f"{key}crosstab_acceptable"] = False
            st[f"{key}crosstab_deviation"] = None
            st[f"{key}bvals_match_sub001"], st[f"{key}bvals_max_abs_diff"] = False, None
            errors.append(f"reading {base}: {e}")

    # crosstab/bvals of the reference itself are informational for sub-001.
    return checks, errors


def gating_checks(checks, has_real):
    keys = ["outputs_exist", "sizes_match_zip", "bval_bvec_match_transform_of_zip", "json_match_reference",
            "gzip_ok", "dwi_volumes_consistent", "bval_bvec_delta_consistent", "crosstab_acceptable"]
    if has_real:
        keys += ["part_real_dwi_volumes_consistent", "part_real_bval_bvec_delta_consistent",
                 "part_real_crosstab_acceptable"]
    return all(checks.get(k) is True for k in keys)


# --------------------------------------------------------------- orchestration

def append_fetch_log(root, line):
    with open(book_dir(root) / "fetch.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def process_session(stem, manifest, root, ref_root, verify_only):
    sess = manifest["sessions"][stem]
    sub_num, ses_num = sess["bids_sub"][4:], sess["bids_ses"][4:]
    zip_path = root / "sourcedata" / sess["zip"]
    status_path = book_dir(root) / "status" / f"sub-{sub_num}_ses-{ses_num}.json"
    prev = read_json(status_path) if status_path.exists() else {}
    t0 = time.time()
    st = {
        "session": stem,
        "bids_session": f"sub-{sub_num}/ses-{ses_num}",
        "zip": sess["zip"],
        "article_id": sess["article_id"],
        "zip_bytes_manifest": sess["size"],
        "md5_manifest": sess["md5"],
        "reference_root": str(ref_root),
        "errors": [],
    }

    if not verify_only and prev.get("verified") is True and prev.get("files_written") \
            and all((root / f).is_file() for f in prev["files_written"]):
        log(f"SKIP {stem}: already verified ({status_path.name})")
        return prev

    log(f"== {stem} -> {st['bids_session']} (verify_only={verify_only})")
    if verify_only:
        if not zip_path.exists():
            raise SessionError(f"verify-only needs {zip_path}")
        ensure_zip(stem, sess, zip_path, root, prev, st)
        st["mode"] = "verify_only"
    else:
        ensure_zip(stem, sess, zip_path, root, prev, st)

    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
    plan, has_real = build_plan(stem, sub_num, ses_num, infos)
    st["has_part_real"] = has_real
    st["zip_members"] = [it["member"] for it in plan if it["member"]]
    existing = [it for it in plan if (root / it["out"]).exists()]
    if verify_only:
        if len(existing) != len(plan):
            raise SessionError(f"verify-only: {len(plan) - len(existing)} expected outputs missing")
    elif len(existing) == len(plan):
        st["mode"] = "resume_verify"
        log("outputs already organized; verifying only")
    elif existing:
        raise SessionError(f"partial organized outputs present ({len(existing)} of {len(plan)}); "
                           f"remove them manually before re-running")
    else:
        st["mode"] = "organize"
        organize(root, ref_root, zip_path, plan, stem)
        log(f"organized {len(plan)} outputs")

    checks, errors = verify(root, ref_root, zip_path, plan, has_real, sub_num, ses_num, st)
    st["checks"] = checks
    st["errors"] += errors
    st["files_written"] = sorted(it["out"] for it in plan)
    st["verified"] = bool(gating_checks(checks, has_real) and not st["errors"] and st.get("md5_ok") is True)
    st["n_volumes"] = st.get("n_volumes")
    st["crosstab_matches_sub001"] = checks.get("crosstab_matches_sub001", False)
    st["crosstab_acceptable"] = checks.get("crosstab_acceptable", False)
    st["crosstab_deviation"] = st.get("crosstab_deviation")
    st["volumes_vs_reference"] = st.get("volumes_vs_reference")
    st["bvals_match_sub001"] = st.get("bvals_match_sub001")
    st["bvals_max_abs_diff"] = st.get("bvals_max_abs_diff")
    st["gzip_ok"] = checks.get("gzip_ok", False)
    st["part_real_crosstab_matches_sub001"] = checks.get("part_real_crosstab_matches_sub001") if has_real else None
    st["part_real_crosstab_acceptable"] = checks.get("part_real_crosstab_acceptable") if has_real else None
    st["part_real_crosstab_deviation"] = st.get("part_real_crosstab_deviation") if has_real else None
    st["part_real_volumes_vs_reference"] = st.get("part_real_volumes_vs_reference") if has_real else None
    st["part_real_bvals_match_sub001"] = st.get("part_real_bvals_match_sub001") if has_real else None
    st["part_real_bvals_max_abs_diff"] = st.get("part_real_bvals_max_abs_diff") if has_real else None
    st["elapsed_s"] = round(time.time() - t0, 1)
    st["updated_utc"] = utc_now()
    st["bvals_informational"] = True
    st.setdefault("mode", "unknown")
    st["free_gb_after"] = round(free_gb(root), 1)
    write_json(status_path, st)

    tag = "VERIFIED" if st["verified"] else "FAILED"
    line = (f"{utc_now()} {tag} {stem} -> {st['bids_session']} mode={st['mode']} "
            f"zip={sess['zip']} md5_ok={st['md5_ok']} part_real={has_real} "
            f"n_volumes={st['n_volumes']} part_real_n_volumes={st.get('part_real_n_volumes')} "
            f"vols={st['volumes_vs_reference']} crosstab_exact={st['crosstab_matches_sub001']} "
            f"crosstab_acceptable={st['crosstab_acceptable']} bvals_max_diff={st['bvals_max_abs_diff']} "
            f"gzip_ok={st['gzip_ok']} elapsed_s={st['elapsed_s']} "
            f"errors={len(st['errors'])}")
    append_fetch_log(root, line)
    log(line)
    if st["errors"]:
        for e in st["errors"]:
            log(f"  error: {e}")
    return st


def session_stems(manifest, args):
    if args.all:
        return sorted(manifest["sessions"], key=session_sort_key)
    stems = []
    for s in args.sessions:
        s = s.strip()
        if s not in manifest["sessions"]:
            raise SystemExit(f"unknown session {s!r}; valid: {sorted(manifest['sessions'], key=session_sort_key)[:3]} ...")
        stems.append(s)
    return stems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", help="zip stems, e.g. sub_002 sub_001_rescan")
    ap.add_argument("--all", action="store_true", help="all 33 subject and rescan sessions")
    ap.add_argument("--verify-only", action="store_true", help="re-verify already organized sessions")
    ap.add_argument("--build-manifest", action="store_true", help="query figshare and rewrite figshare_manifest.json")
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--reference-root", type=Path, default=DEFAULT_ROOT,
                    help="root holding the organized sub-001 ses-01 reference files")
    args = ap.parse_args(argv)

    if args.build_manifest:
        build_manifest()
        return 0
    if not args.sessions and not args.all:
        ap.error("give --sessions or --all (or --build-manifest)")

    root = args.dataset_root.resolve()
    ref_root = args.reference_root.resolve()
    manifest = load_manifest()
    stems = session_stems(manifest, args)
    if not args.verify_only and free_gb(root) < MIN_FREE_GB:
        log(f"free space {free_gb(root):.1f} GB below {MIN_FREE_GB} GB; not starting")
        return 2
    (root / "sourcedata").mkdir(parents=True, exist_ok=True)
    (book_dir(root) / "status").mkdir(parents=True, exist_ok=True)

    failed = []
    for stem in stems:
        try:
            process_session(stem, manifest, root, ref_root, args.verify_only)
        except Stop as e:
            log(f"STOP: {e}")
            append_fetch_log(root, f"{utc_now()} STOP {e}")
            break
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            log(f"FAILED {stem}: {msg}")
            append_fetch_log(root, f"{utc_now()} ERROR {stem} {msg}")
            failed.append(stem)
            sess = manifest["sessions"][stem]
            status_path = book_dir(root) / "status" / f"sub-{sess['bids_sub'][4:]}_ses-{sess['bids_ses'][4:]}.json"
            if not status_path.exists():
                write_json(status_path, {"session": stem, "zip": sess["zip"], "verified": False,
                                         "errors": [msg], "updated_utc": utc_now()})
            else:
                prev = read_json(status_path)
                if prev.get("verified") is True:
                    continue
                prev["verified"] = False
                prev.setdefault("errors", []).append(msg)
                write_json(status_path, prev)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
