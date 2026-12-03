"""Regional summary of the Bayes MADI fits for the slide (sub-001 ses-01, 5 arms).

Writes (analysis/cdmd_delta_comparison/outputs/):
  slide_table.csv   long format, one row per arm x region x parameter (all regions, kept flag)
  slide_table.md    Table 1 (estimates) and Table 2 (relative posterior SD), rows = region, cols = arm

Voxels: brain mask, b0 (volume 0 of the delta19 shell average) > 0, FreeSurfer label in region.
Medians are over voxels. Relative SD = posterior SD / posterior mean (voxels with mean > 0).
Regions with fewer than MIN_VOX voxels are dropped from the markdown tables.

Run from the repo root:  python analysis/cdmd_delta_comparison/make_slide_table.py
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DERIV = REPO / "data/subjects/cdmd/derivatives"
SUB, SES = "sub-001", "ses-01"
FITS = DERIV / "madi-fits" / SUB / SES
CDMD_DWI = DERIV / "cdmd" / SUB / SES / "dwi"
PREP_DWI = DERIV / "madi-prep" / SUB / SES / "dwi"
MASK = CDMD_DWI / f"{SUB}_{SES}_part-real_space-dwi_desc-brain_mask.nii.gz"
SEG = CDMD_DWI / f"{SUB}_{SES}_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz"
B0 = PREP_DWI / f"{SUB}_{SES}_part-real_acq-delta19_desc-shellavg_dwi.nii.gz"
OUT = Path(__file__).resolve().parent / "outputs"

ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
REGIONS = {
    "Cortical GM": list(range(1000, 1036)) + list(range(2000, 2036)),
    "Cerebral WM": [2, 41],
    "Ventricles/CSF": [4, 43, 14, 15, 24],
    "Thalamus": [10, 49],
    "Caudate": [11, 50],
    "Putamen": [12, 51],
    "Hippocampus": [17, 53],
    "Cerebellar cortex": [8, 47],
    "Cerebellar WM": [7, 46],
    "Brainstem": [16],
}
MIN_VOX = 300
RHO_SCALE = 1e6  # rho reported in 10^6 cells/uL


def load3d(path):
    return np.asarray(nib.load(str(path)).dataobj)


def med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def rel_sd(mean, sd, sel):
    m, s = mean[sel], sd[sel]
    ok = np.isfinite(m) & np.isfinite(s) & (m > 0)
    r = s[ok] / m[ok]
    return (float(np.median(r)) if r.size else np.nan), int(r.size)


def main():
    mask = load3d(MASK) > 0
    seg = np.rint(load3d(SEG)).astype(np.int32)
    b0 = np.asarray(nib.load(str(B0)).dataobj[..., 0])
    for name, arr in (("seg", seg), ("b0", b0)):
        assert arr.shape == mask.shape, f"{name} shape {arr.shape} != mask {mask.shape}"

    valid = mask & (b0 > 0)
    print(f"mask voxels: {int(mask.sum())}, mask & b0>0: {int(valid.sum())}, "
          f"excluded by b0<=0: {int((mask & ~(b0 > 0)).sum())}")

    region_sel = {r: np.isin(seg, labs) & valid for r, labs in REGIONS.items()}
    n_vox = {r: int(s.sum()) for r, s in region_sel.items()}
    kept = {r: n >= MIN_VOX for r, n in n_vox.items()}

    rows = []
    for arm in ARMS:
        d = FITS / f"{arm}_bayes"
        kio, kio_sd = load3d(d / "kio_mean.nii.gz"), load3d(d / "kio_std.nii.gz")
        rho, rho_sd = load3d(d / "rho_mean.nii.gz"), load3d(d / "rho_std.nii.gz")
        V, V_sd = load3d(d / "V_mean.nii.gz"), load3d(d / "V_std.nii.gz")
        vi = load3d(d / "vi_map.nii.gz")
        for shp in (kio, rho, V, vi):
            assert shp.shape == mask.shape, f"{arm} map shape {shp.shape} != mask"
        for r, sel in region_sel.items():
            base = {"arm": arm, "region": r, "n_voxels": n_vox[r], "kept": kept[r]}
            k_rel, k_n = rel_sd(kio, kio_sd, sel)
            r_rel, r_n = rel_sd(rho, rho_sd, sel)
            v_rel, v_n = rel_sd(V, V_sd, sel)
            rows += [
                {**base, "parameter": "k_io", "unit": "1/s", "median": med(kio[sel]),
                 "median_rel_sd": k_rel, "n_rel_sd_voxels": k_n},
                {**base, "parameter": "rho", "unit": "cells/uL", "median": med(rho[sel]),
                 "median_rel_sd": r_rel, "n_rel_sd_voxels": r_n},
                {**base, "parameter": "V", "unit": "pL", "median": med(V[sel]),
                 "median_rel_sd": v_rel, "n_rel_sd_voxels": v_n},
                {**base, "parameter": "v_i", "unit": "-", "median": med(vi[sel]),
                 "median_rel_sd": np.nan, "n_rel_sd_voxels": 0},
            ]

    long = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    long.to_csv(OUT / "slide_table.csv", index=False, float_format="%.6g")

    def get(arm, region, param, col="median"):
        s = long[(long.arm == arm) & (long.region == region) & (long.parameter == param)]
        return float(s[col].iloc[0])

    kept_regions = [r for r in REGIONS if kept[r]]
    dropped = [r for r in REGIONS if not kept[r]]
    hdr = ["Region", "N"] + ARMS

    t1 = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    t2 = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in kept_regions:
        c1 = [f"{get(a, r, 'k_io'):.0f} / {get(a, r, 'rho') / RHO_SCALE:.2f} / "
              f"{get(a, r, 'V'):.2f} / {get(a, r, 'v_i'):.2f}" for a in ARMS]
        c2 = [f"{100 * get(a, r, 'k_io', 'median_rel_sd'):.0f}% / "
              f"{100 * get(a, r, 'rho', 'median_rel_sd'):.0f}% / "
              f"{100 * get(a, r, 'V', 'median_rel_sd'):.0f}%" for a in ARMS]
        t1.append(f"| {r} | {n_vox[r]} | " + " | ".join(c1) + " |")
        t2.append(f"| {r} | {n_vox[r]} | " + " | ".join(c2) + " |")

    md = [
        "# sub-001 ses-01: CDMD Bayes fits, regional summary",
        "",
        "Voxels: brain mask, b0 > 0 (delta19 shell-average volume 0), FreeSurfer aparcaseg label in region. "
        "Medians over voxels.",
        "",
        "Units: k_io in 1/s, rho in 10^6 cells/uL, V in pL, v_i dimensionless (posterior mean of rho*V*1e-6).",
        "",
        "## Table 1: estimates, cells are k_io / rho / V / v_i",
        "",
        *t1,
        "",
        "## Table 2: relative posterior SD (median of SD / mean), cells are k_io / rho / V",
        "",
        *t2,
        "",
        f"Regions omitted for fewer than {MIN_VOX} voxels: "
        + (", ".join(f"{r} (N={n_vox[r]})" for r in dropped) if dropped else "none") + ".",
        "",
    ]
    (OUT / "slide_table.md").write_text("\n".join(md), encoding="utf-8")

    print("\n".join(md))
    print("N voxels per region (all):")
    for r in REGIONS:
        print(f"  {r:20s} N={n_vox[r]:6d} {'kept' if kept[r] else 'DROPPED (<%d)' % MIN_VOX}")


if __name__ == "__main__":
    main()
