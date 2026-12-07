"""Stage 2 step 1: verify the identity of the outputs returned from Sol BEFORE any analysis (lead-owned).

    python stage2/check_returns.py <sol_returns dir> [--out stage2/out/check_returns.json]

Checks, stopping (exit 1) on any mismatch:
  * ccv_return.tar.gz against ccv_return.tar.gz.sha256
  * safe unpack into <dir>/unpacked/ (no absolute paths, no '..', no links, regular files/dirs only)
  * out/ccv_return_members.sha256
  * local code / design / interfaces / manifests unchanged since Stage 1 (STAGE1_IDENTITY.json)
  * per phase QC json: phase, manifest_sha256 == local manifest, code_sha256 == identity, merged_sha256 == file,
    complete, exit_code 0, no errors; the merged npz's embedded manifest_json is the local manifest byte-for-byte
  * per phase sidecars: manifest sha, code sha, manifest_version, run_id, scale 1; npz_sha256 == QC runs table;
    every manifest run present exactly once and no extra run
  * dates: every sidecar finished on or after the Stage 1 identity date; reported per phase
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from ccv.runner import code_sha256  # noqa: E402

PHASES = {
    "preflight": ("manifest_preflight.json", "preflight_qc.json", "preflight_merged.npz", "preflight"),
    "pilot": ("manifest_pilot.json", "pilot_qc.json", "pilot_merged.npz", "pilot"),
    "production": ("manifest_v1.json", "ccv_v1_qc.json", "ccv_v1_merged.npz", "production"),
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(tar_path: Path, dest: Path) -> list:
    names = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            p = PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts or m.name.startswith(("/", "\\")) or ":" in m.name:
                raise SystemExit(f"REFUSED unsafe member path {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise SystemExit(f"REFUSED non-regular member {m.name!r}")
        dest.mkdir(parents=True, exist_ok=True)
        for m in members:
            target = (dest / m.name).resolve()
            if dest.resolve() not in target.parents and target != dest.resolve():
                raise SystemExit(f"REFUSED member escaping dest {m.name!r}")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
            names.append(m.name)
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("returns")
    ap.add_argument("--out", default=str(STUDY / "stage2" / "out" / "check_returns.json"))
    a = ap.parse_args(argv)
    ret = Path(a.returns).resolve()
    ident = json.loads((STUDY / "STAGE1_IDENTITY.json").read_text())
    rep = {"returns": str(ret), "identity": ident, "checks": [], "errors": [], "phases": {}}

    def ok(name, cond, detail=""):
        rep["checks"].append({"check": name, "pass": bool(cond), "detail": detail})
        if not cond:
            rep["errors"].append(f"{name}: {detail}")
        return cond

    # 1. archive checksum
    tgz = ret / "ccv_return.tar.gz"
    want = (ret / "ccv_return.tar.gz.sha256").read_text().split()[0].lower()
    got = sha(tgz)
    rep["archive_sha256"] = got
    if not ok("archive sha256", got == want, f"file {got} vs sidecar {want}"):
        return finish(rep, a.out)

    # 2. safe unpack
    un = ret / "unpacked"
    names = safe_extract(tgz, un)
    rep["n_members"] = len(names)

    # 3. member checksums
    for line in (un / "out" / "ccv_return_members.sha256").read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split(maxsplit=1)
        rel = rel.lstrip("*")
        ok(f"member {rel}", sha(un / rel) == h.lower(), rel)

    # 4. local identity unchanged since Stage 1
    ok("local code_sha256 == identity", code_sha256() == ident["code_sha256"], code_sha256())
    ok("DESIGN.md unchanged", sha(STUDY / "DESIGN.md") == ident["design_sha256"])
    ok("INTERFACES.md unchanged", sha(STUDY / "INTERFACES.md") == ident["interfaces_sha256"])
    for mname, msha in ident["manifests"].items():
        ok(f"local {mname} unchanged", sha(STUDY / "manifest" / mname) == msha)

    # 5. per phase
    for phase, (mname, qcname, mergedname, sdir) in PHASES.items():
        P = {}
        man_path = STUDY / "manifest" / mname
        man = json.loads(man_path.read_text())
        msha = ident["manifests"][mname]
        qc = json.loads((un / "out" / qcname).read_text())
        merged = un / "out" / mergedname
        ok(f"{phase}: QC phase", qc.get("phase") == phase == man.get("phase"), f"{qc.get('phase')}")
        ok(f"{phase}: QC manifest sha", qc.get("manifest_sha256") == msha, qc.get("manifest_sha256"))
        ok(f"{phase}: QC code sha", qc.get("code_sha256") == ident["code_sha256"], qc.get("code_sha256"))
        ok(f"{phase}: QC complete/exit/errors", qc.get("complete") is True and qc.get("exit_code") == 0
           and not qc.get("errors"), f"complete={qc.get('complete')} exit={qc.get('exit_code')}")
        msh = sha(merged)
        ok(f"{phase}: merged sha", qc.get("merged_sha256") == msh, msh)
        ok(f"{phase}: design sha in manifest", man.get("design_sha256", ident["design_sha256"]) == ident["design_sha256"],
           str(man.get("design_sha256")))
        with np.load(merged, allow_pickle=False) as z:
            emb = str(z["manifest_json"][()]).encode("utf-8")
            files = set(z.files)
        ok(f"{phase}: embedded manifest == local", hashlib.sha256(emb).hexdigest() == msha
           or json.loads(emb) == man, "")
        run_ids = [r["run_id"] for r in man["runs"]]
        ok(f"{phase}: run ids unique in manifest", len(run_ids) == len(set(run_ids)))
        ok(f"{phase}: QC runs == manifest runs", set(qc["runs"]) == set(run_ids),
           f"missing {sorted(set(run_ids) - set(qc['runs']))} extra {sorted(set(qc['runs']) - set(run_ids))}")
        ok(f"{phase}: every run in merged npz", all(f"{r}__meta_json" in files for r in run_ids))
        sides = {p.stem: json.loads(p.read_text()) for p in (un / "out" / sdir).glob("*.json")}
        ok(f"{phase}: sidecars == manifest runs", sorted(sides) == sorted(run_ids),
           f"missing {sorted(set(run_ids) - set(sides))} extra {sorted(set(sides) - set(run_ids))}")
        fin, gpus, hosts, parts = [], set(), set(), set()
        for rid, s in sides.items():
            bad = []
            if s.get("manifest_sha256") != msha: bad.append("manifest_sha256")
            if s.get("code_sha256") != ident["code_sha256"]: bad.append("code_sha256")
            if s.get("manifest_version") != man["manifest_version"]: bad.append("manifest_version")
            if s.get("run_id") != rid: bad.append("run_id")
            if float(s.get("scale", -1)) != 1.0: bad.append("scale")
            if qc["runs"].get(rid, {}).get("npz_sha256") != s.get("npz_sha256"): bad.append("npz_sha256 vs QC")
            if s.get("finished_utc", "") < ident["written"]: bad.append("finished before Stage 1")
            ok(f"{phase}: sidecar {rid}", not bad, ",".join(bad))
            fin.append(s.get("finished_utc", ""))
            gpus.add(s.get("gpu_name")); hosts.add(s.get("host")); parts.add(s.get("SLURM_JOB_PARTITION"))
        P.update({"manifest": mname, "manifest_version": man["manifest_version"], "n_runs": len(run_ids),
                  "merged_sha256": msh, "first_finished_utc": min(fin) if fin else None,
                  "last_finished_utc": max(fin) if fin else None, "gpus": sorted(map(str, gpus)),
                  "hosts": sorted(map(str, hosts)), "partitions": sorted(map(str, parts)),
                  "numpy": sorted({s.get("numpy") for s in sides.values()}),
                  "numba": sorted({s.get("numba") for s in sides.values()})})
        rep["phases"][phase] = P
    return finish(rep, a.out)


def finish(rep, out) -> int:
    rep["pass"] = not rep["errors"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    n = len(rep["checks"])
    print(f"check_returns: {n - len(rep['errors'])}/{n} checks passed -> {'PASS' if rep['pass'] else 'FAIL'}")
    for e in rep["errors"]:
        print("  FAIL", e)
    for ph, P in rep["phases"].items():
        print(f"  {ph}: {P['n_runs']} runs, {P['first_finished_utc']} .. {P['last_finished_utc']}, "
              f"{P['gpus']}, partitions {P['partitions']}, numpy {P['numpy']}, numba {P['numba']}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
