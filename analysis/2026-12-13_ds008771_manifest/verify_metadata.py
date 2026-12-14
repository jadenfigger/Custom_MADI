"""Metadata-only verification of OpenNeuro ds008771 v1.0.5 (Uhl et al. 2026, Connectome 2.0 NEXI).

Reads ONLY bval / bvec / JSON sidecars / derivative .delta files and NIfTI *headers* (shape, voxel size).
It never loads image data, fits anything or computes any microstructure / exchange quantity:
research_decision_record.md §5 reserves this cohort as an untouched independent transfer target.

Usage (repo root):
    PYTHONDONTWRITEBYTECODE=1 python analysis/2026-12-13_ds008771_manifest/verify_metadata.py
Writes CSV tables next to this script.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "data/subjects/connectome2_ds008771"
ACQS = ["D12", "D15", "D20", "D27", "D45"]
DELTA_SMALL_MS = 5.0  # paper §2.2 / Table 1 note; not present in any sidecar

# Paper Table 1 (arXiv 2509.09513v3 §2.2): (Delta ms, nominal b s/mm2) -> directions, 2 mm protocol
TABLE1 = {(12, 1000): 20, (12, 2500): 30, (15, 5000): 32, (20, 7350): 34,
          (27, 1000): 20, (27, 2500): 30, (27, 5000): 32, (27, 7500): 34, (27, 10000): 44,
          (45, 1000): 20, (45, 2500): 30, (45, 5000): 32, (45, 7500): 34, (45, 10000): 44, (45, 12500): 64}
# Published 8-feature subsets (Delta, b), read from arXiv 2509.09513v3 Figure 5 (filled markers) and, for XAI,
# also §2.2 text. Stated DWI totals from Fig. 5 panel labels: XAI 250, CRLB 260, Corner 274, Mid-Range 274.
SUBSETS = {
    "XAI_reduced": [(12, 1000), (12, 2500), (15, 5000), (20, 7350), (27, 1000), (45, 1000), (45, 2500), (45, 12500)],
    "wCRLB": [(12, 1000), (12, 2500), (15, 5000), (20, 7350), (27, 2500), (45, 1000), (45, 2500), (45, 12500)],
    "Corner": [(12, 1000), (12, 2500), (45, 1000), (45, 2500), (45, 5000), (45, 7500), (45, 10000), (45, 12500)],
    "MidRange": [(27, 1000), (27, 2500), (27, 5000), (27, 7500), (27, 10000), (45, 1000), (45, 2500), (45, 12500)],
}
SUBSET_STATED_DWI = {"XAI_reduced": 250, "wCRLB": 260, "Corner": 274, "MidRange": 274}


def shell_of(b: float) -> int:
    """Nominal shell: nearest table b (scanner reports +-50 s/mm2 jitter on some volumes)."""
    if b < 100:
        return 0
    noms = [1000, 2500, 5000, 7350, 7500, 10000, 12500]
    return min(noms, key=lambda n: abs(n - b))


def nifti_header(path: Path):
    import nibabel as nib  # header only: nib.load is lazy and get_fdata() is never called
    img = nib.load(str(path))
    return tuple(int(x) for x in img.shape), tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])


def unique_dirs(vecs: np.ndarray, tol_deg: float = 1.0) -> int:
    """Count antipodally-distinct unit directions."""
    kept: list[np.ndarray] = []
    for v in vecs:
        if not any(abs(float(v @ k)) > np.cos(np.deg2rad(tol_deg)) for k in kept):
            kept.append(v)
    return len(kept)


def main() -> None:
    subs = sorted(p.name for p in ROOT.glob("sub-*") if p.is_dir())
    participants = {r["participant_id"]: r for r in csv.DictReader(open(ROOT / "participants.tsv"), delimiter="\t")}
    visits, shells, issues = [], [], []
    for sub in subs:
        for ses_dir in sorted((ROOT / sub).glob("ses-*")):
            ses = ses_dir.name
            row = {"subject": sub, "session": ses, "in_participants_tsv": sub in participants}
            row["T1w"] = (ses_dir / "anat" / f"{sub}_{ses}_T1w.nii.gz").exists()
            dwi = ses_dir / "dwi"
            for acq in ACQS + ["revpeb0"]:
                for part in (["mag", "phase"] if acq != "revpeb0" else ["", "phase"]):
                    stem = f"{sub}_{ses}_acq-{acq}" + (f"_part-{part}" if part else "") + "_dwi"
                    files = {ext: dwi / f"{stem}.{ext}" for ext in ("nii.gz", "json", "bval", "bvec")}
                    key = f"{acq}_{part or 'mag'}"
                    row[key] = all(f.exists() for f in files.values())
                    if not row[key]:
                        issues.append(f"{sub} {ses} {stem}: missing {[e for e, f in files.items() if not f.exists()]}")
                        continue
                    js = json.loads(files["json"].read_text())
                    bval = np.loadtxt(files["bval"]).ravel()
                    bvec = np.loadtxt(files["bvec"]).reshape(3, -1)
                    shape, zooms = nifti_header(files["nii.gz"])
                    nvol = shape[3] if len(shape) == 4 else 1
                    if not (len(bval) == bvec.shape[1] == nvol):
                        issues.append(f"{stem}: n_bval={len(bval)} n_bvec={bvec.shape[1]} n_vol={nvol}")
                    if part == "phase":  # must mirror magnitude exactly
                        mstem = stem.replace("_part-phase", "_part-mag") if acq != "revpeb0" else stem.replace("_part-phase", "")
                        if not np.array_equal(bval, np.loadtxt(dwi / f"{mstem}.bval").ravel()):
                            issues.append(f"{stem}: bval differs from magnitude")
                        continue
                    common = dict(subject=sub, session=ses, acq=acq, TE_ms=round(js.get("EchoTime", np.nan) * 1e3, 2),
                                  TR_s=js.get("RepetitionTime"), shape="x".join(map(str, shape)),
                                  voxel_mm="x".join(map(str, zooms)), PE=js.get("PhaseEncodingDirection"),
                                  TotalReadoutTime=js.get("TotalReadoutTime"), scheme=js.get("DiffusionScheme"),
                                  GNC_on_scanner=js.get("NonlinearGradientCorrection"),
                                  delta_small_in_sidecar=any(re.search(r"(?i)small.?delta|gradient.?dur", k) for k in js))
                    if acq == "revpeb0":
                        shells.append({**common, "Delta_ms": "", "b_nominal": 0, "n_vol": nvol,
                                       "b_min": bval.min(), "b_max": bval.max(), "n_unique_dirs": "", "bvec_norm_dev": ""})
                        continue
                    Delta = int(acq[1:])
                    by = defaultdict(list)
                    for i, b in enumerate(bval):
                        by[shell_of(b)].append(i)
                    for b_nom, idx in sorted(by.items()):
                        v = bvec[:, idx].T
                        nrm = np.linalg.norm(v, axis=1)
                        shells.append({**common, "Delta_ms": Delta, "b_nominal": b_nom, "n_vol": len(idx),
                                       "b_min": bval[idx].min(), "b_max": bval[idx].max(),
                                       "n_unique_dirs": unique_dirs(v / nrm[:, None]) if b_nom else "",
                                       "bvec_norm_dev": round(float(np.abs(nrm - 1).max()), 4) if b_nom else ""})
            # derivatives
            pre = ROOT / "derivatives/preproc" / sub / ses / "dwi" / f"{sub}_{ses}_desc-preproc_dwi"
            row["deriv_preproc_dwi"] = Path(str(pre) + ".nii.gz").exists()
            row["deriv_noisemap"] = (pre.parent / f"{sub}_{ses}_desc-noisemap_dwi.nii.gz").exists()
            row["deriv_dseg_dwi"] = (pre.parent / f"{sub}_{ses}_space-dwi_desc-dktaparcaseg_dseg.nii.gz").exists()
            if Path(str(pre) + ".delta").exists() and Path(str(pre) + ".bval").exists():
                dd = np.loadtxt(str(pre) + ".delta").ravel()
                bb = np.loadtxt(str(pre) + ".bval").ravel()
                row["deriv_n_vol"] = len(bb)
                row["deriv_n_b0"] = int((bb < 100).sum())
                row["deriv_features"] = ";".join(f"D{int(d)}b{s}:{n}" for (d, s), n in
                                                 sorted(Counter((dd[i], shell_of(bb[i])) for i in range(len(bb)) if bb[i] >= 100).items()))
            visits.append(row)

    for name, rows in (("visit_completeness.csv", visits), ("shell_table.csv", shells)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(HERE / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(rows)

    # Table-1 and subset availability check per 2 mm visit (raw magnitude)
    avail = []
    for v in visits:
        got = {(r["Delta_ms"], r["b_nominal"]): r["n_vol"] for r in shells
               if r["subject"] == v["subject"] and r["session"] == v["session"] and r["Delta_ms"] != "" and r["b_nominal"]}
        rec = {"subject": v["subject"], "session": v["session"]}
        rec["table1_exact"] = all(got.get(k) == n for k, n in TABLE1.items()) and set(got) == set(TABLE1)
        rec["table1_mismatches"] = ";".join(f"D{d}b{b}:{got.get((d, b), 0)}vs{n}" for (d, b), n in TABLE1.items()
                                            if got.get((d, b)) != n)
        rec["extra_features"] = ";".join(f"D{d}b{b}:{n}" for (d, b), n in got.items() if (d, b) not in TABLE1)
        for s, feats in SUBSETS.items():
            rec[f"{s}_all_present"] = all((d, b) in got for d, b in feats)
            rec[f"{s}_n_dwi"] = sum(got.get(f, 0) for f in feats)
            rec[f"{s}_matches_stated"] = rec[f"{s}_n_dwi"] == SUBSET_STATED_DWI[s]
        avail.append(rec)
    with open(HERE / "subset_availability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(avail[0]))
        w.writeheader()
        w.writerows(avail)
    (HERE / "issues.txt").write_text("\n".join(issues) + ("\n" if issues else "none\n"))
    print(f"{len(visits)} visits, {len(shells)} shell rows, {len(issues)} issues")
    for r in avail:
        print(r)


if __name__ == "__main__":
    main()
