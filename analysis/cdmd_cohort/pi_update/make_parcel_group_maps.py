"""Cohort-averaged cortical surface maps, as close to Mezzano et al. (MRM 2026, Fig. 6) as this repo allows.

Mezzano: FastSurfer DKT parcellation, per-subject maps moved to fsaverage and averaged over 25 subjects (magnitude
data, MP-PCA + Rician-mean correction, all 16 shells, NEXI/SMEX by NLS). We have no FreeSurfer surfaces or
template registration, so the group average is done per Desikan-Killiany parcel instead of per vertex:
  per subject (14 part-real, ses-01): median of the parameter over the parcel's voxels inside the inclusion mask;
  group value per parcel: mean over subjects of those medians (their ROI summary rule, Section 3.4);
  display: the parcel values painted on sub-002's left-hemisphere surface (pi_update/cortex_surface.py), lightly
  smoothed across parcel borders, colour range = 5th-95th percentile of the displayed values.

Writes pi_update/figure_parcel_group_smex.png (our SMEX fits: t_ex, f, Di, De; the analogue of their Fig. 6) and
pi_update/figure_parcel_group_madi.png (MADI all 9 shells: k_io, t_ex = (1 - v_i)/k_io, rho, V), plus
pi_update/parcel_group_values.csv.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_parcel_group_maps.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
import cortex_surface as S  # noqa: E402

SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]
REP, HEMI = "sub-002", "lh"
LABELS = list(range(1001, 1036))   # Desikan-Killiany left cortex (1000 = unknown excluded)
NEXI_DIR = C.COHORT_DIR / "nexi_comparison/outputs/fits"
CSV = HERE / "parcel_group_values.csv"
SMEX = [("tex", r"$t_{ex}$", "ms"), ("f", r"$f$", ""), ("Di", r"$D_i$", "µm²/ms"), ("De", r"$D_e$", "µm²/ms")]
MADI = [("kio", r"$k_{io}$", "s$^{-1}$"), ("tex_madi", r"$t_{ex}=(1-v_i)/k_{io}$", "ms"),
        ("rho", r"$\rho$", "10$^6$ cells/µL"), ("V", r"$V$", "pL")]


def subject_maps(sub):
    g = C.get_geom(sub, "ses-01", "real")
    nexi = NEXI_DIR / f"{sub}_ses-01_real_smex"
    maps = {k: C.load_ras(nexi / f"{k}.nii.gz")[0].astype(float) for k, *_ in SMEX}   # already RAS, NaN outside mask
    f = C.fit_folder(sub, "ses-01", "real", "A8_all", "bayes")
    kio = C.load_ras(f / "kio_mean.nii.gz")[0].astype(float)
    vi = C.load_ras(f / "vi_map.nii.gz")[0].astype(float)
    maps["kio"] = kio
    with np.errstate(divide="ignore", invalid="ignore"):
        maps["tex_madi"] = np.where(kio > 0.01, 1000.0 * (1.0 - vi) / kio, np.nan)
    maps["rho"] = C.load_ras(f / "rho_mean.nii.gz")[0].astype(float) / 1e6
    maps["V"] = C.load_ras(f / "V_mean.nii.gz")[0].astype(float)
    return g, maps


def parcel_table() -> pd.DataFrame:
    if CSV.is_file():
        return pd.read_csv(CSV)
    rows = []
    for sub in SUBS:
        g, maps = subject_maps(sub)
        for lab in LABELS:
            sel = (g.seg == lab) & g.keep
            if sel.sum() < 5:
                continue
            row = dict(sub=sub, label=lab, n_vox=int(sel.sum()))
            for k, v in maps.items():
                x = v[sel]
                x = x[np.isfinite(x)]
                row[k] = float(np.median(x)) if x.size else np.nan
            rows.append(row)
        print("  parcels", sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False, float_format="%.6g")
    return df


def vertex_labels():
    """DK label of the nearest cortical voxel (inside the inclusion mask) for each vertex of REP's surface."""
    g = C.get_geom(REP, "ses-01", "real")
    _v, _f, gm_xyz, gm_flat, raw, _s = S.hemi_mesh(REP, HEMI)
    lab = g.seg.ravel()[gm_flat]
    d, idx = cKDTree(gm_xyz).query(raw)
    out = lab[idx].astype(float)
    out[d > 6.0] = np.nan
    return out


def figure(group, params, title, out):
    vlab = vertex_labels()
    _v, faces, *_ = S.hemi_mesh(REP, HEMI)
    A, deg = S.neighbours(faces, len(vlab))
    fig = plt.figure(figsize=(6.6, 1.75 * len(params) + 0.5), facecolor="black")
    for r, (k, lab, unit) in enumerate(params):
        vals = np.array([group[k].get(int(x), np.nan) if np.isfinite(x) else np.nan for x in vlab])
        for _ in range(4):   # soften parcel borders a little
            fin = np.isfinite(vals)
            s = A @ np.where(fin, vals, 0.0)
            c = A @ fin.astype(float)
            vals = np.where(fin, (vals + s) / (1 + c), np.nan)
        lo, hi = np.nanpercentile(vals, [5, 95])
        norm = Normalize(lo, hi)
        y0 = 1 - (r + 1) * (0.94 / len(params)) - 0.02
        h = 0.94 / len(params)
        for c_, view in enumerate(("lateral", "medial")):
            ax = fig.add_axes([0.26 + c_ * 0.37, y0, 0.37, h], projection="3d")
            S.render(ax, REP, HEMI, vals, S.CORTEX_CMAP, norm, view)
        fig.text(0.015, y0 + h * 0.62, lab, color="white", fontsize=13, va="center")
        cax = fig.add_axes([0.03, y0 + h * 0.25, 0.17, 0.035])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.CORTEX_CMAP), cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        fmt = "{:.0f}" if hi > 10 else "{:.2f}"
        cb.set_ticks([lo, hi])
        cb.ax.set_xticklabels([fmt.format(lo), fmt.format(hi)], color="white", fontsize=8)
        cb.ax.tick_params(length=0)
        if unit:
            cb.set_label(unit, color="white", fontsize=8, labelpad=1)
    fig.text(0.5, 0.995, title, color="white", fontsize=10.5, ha="center", va="top", fontweight="bold")
    fig.savefig(out, dpi=200, facecolor="black")
    plt.close(fig)
    print("wrote", out)


def main():
    df = parcel_table()
    group = df.groupby("label").mean(numeric_only=True)
    figure(group, SMEX, "Our SMEX fits: cohort mean of parcel medians (14 real-valued subjects)",
           HERE / "figure_parcel_group_smex.png")
    figure(group, MADI, "MADI, all 9 shells: cohort mean of parcel medians (14 real-valued subjects)",
           HERE / "figure_parcel_group_madi.png")
    cols = [k for k, *_ in SMEX + MADI]
    print("cortex-wide mean of parcel means:", group[cols].mean().round(3).to_dict())
    print("Spearman across 34 parcels:")
    print(group[cols].corr(method="spearman").round(2).loc[["kio", "tex_madi", "rho", "V"], ["tex", "f", "Di", "De"]])


if __name__ == "__main__":
    main()
