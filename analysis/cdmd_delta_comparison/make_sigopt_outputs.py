"""CSF/ADC exclusion, regional tables (slide_table_v2.*) and the A8 optimal-fit figure.

Inputs : *_bayes_sigopt fits (A1_D19, A2_D49, A3_mixA, A4_mixB, A8_all).
Exclusion (applied to figure and tables): outside brain mask, b0 <= 0, or
  ADC = ln(S0/S1500)/1500 > 1.5e-3 mm^2/s (or undefined: S1500 <= 0), from the
  delta=19 ms shell-averaged real-valued file (volume 0 = b0, volume 1 = b1500).
Outputs: outputs/slide_table_v2.md/.csv, outputs/exclusion_fractions.json,
         outputs/fig_A8_optimal_limits.json, figures/fig_A8_optimal_maps.png
With --oldlib: reads <arm>_bayes_sigopt_oldlib and writes ONLY outputs/slide_table_v2_oldlib.md/.csv
(same exclusion; no exclusion json, limits json or figure is written, so existing outputs are untouched).
Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_delta_comparison/make_sigopt_outputs.py [--pct 1 99] [--pct-override kio=2,98]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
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
DWI19 = PREP_DWI / f"{SUB}_{SES}_part-real_acq-delta19_desc-shellavg_dwi.nii.gz"
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = HERE / "figures"

ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
SUFFIX = "_bayes_sigopt"
ADC_MAX = 1.5e-3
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
TABLE_REGIONS = [r for r in REGIONS if r != "Ventricles/CSF"]
CSF_LABELS = REGIONS["Ventricles/CSF"]
MIN_VOX = 300
RHO_SCALE = 1e6
Z_AX = 69


def load_ras(path, vol=None):
    img = nib.as_closest_canonical(nib.load(str(path)))
    assert nib.aff2axcodes(img.affine) == ("R", "A", "S"), path
    d = np.asanyarray(img.dataobj).astype(np.float64)
    if vol is not None:
        d = d[..., vol]
    return d, np.array(img.header.get_zooms()[:3], float)


def med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def rel_sd(mean, sd, sel):
    m, s = mean[sel], sd[sel]
    ok = np.isfinite(m) & np.isfinite(s) & (m > 0)
    r = s[ok] / m[ok]
    return float(np.median(r)) if r.size else np.nan


def nice_limits(lo, hi):
    rng = hi - lo
    mag = 10 ** np.floor(np.log10(rng))
    step = mag / 5.0
    return round(float(np.floor(lo / step + 1e-9) * step), 6), round(float(np.ceil(hi / step - 1e-9) * step), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", nargs=2, type=float, default=[1, 99])
    ap.add_argument("--oldlib", action="store_true",
                    help="tables for the *_bayes_sigopt_oldlib fits -> slide_table_v2_oldlib.*; nothing else is written")
    ap.add_argument("--pct-override", nargs="*", default=[],
                    help="per-parameter overrides, e.g. kio=2,98")
    args = ap.parse_args()
    global SUFFIX
    OLD = args.oldlib
    if OLD:
        SUFFIX = "_bayes_sigopt_oldlib"
    tag = "_oldlib" if OLD else ""
    pct = {k: tuple(args.pct) for k in ("kio", "rho", "V", "vi")}
    for o in args.pct_override:
        k, v = o.split("=")
        pct[k] = tuple(float(t) for t in v.split(","))

    mask, vox = load_ras(MASK)
    mask = mask > 0
    seg = np.rint(load_ras(SEG)[0]).astype(np.int32)
    b0, _ = load_ras(DWI19, 0)
    s1500, _ = load_ras(DWI19, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        adc = np.log(b0 / s1500) / 1500.0
    adc_defined = (b0 > 0) & (s1500 > 0) & np.isfinite(adc)
    b0pos = b0 > 0
    adc_bad = ~adc_defined | (adc > ADC_MAX)  # includes undefined ADC (S1500 <= 0)
    keep = mask & b0pos & ~adc_bad
    keep_noadc = mask & b0pos

    # exclusion fractions per region (denominator: region within brain mask)
    excl = {}
    for r, labs in REGIONS.items():
        reg = mask & np.isin(seg, labs)
        n = int(reg.sum())
        excl[r] = {
            "n_in_mask": n,
            "n_b0_le_0": int((reg & ~b0pos).sum()),
            "n_adc_gt_1p5e-3_or_undefined": int((reg & b0pos & adc_bad).sum()),
            "n_excluded_total": int((reg & ~keep).sum()),
            "n_kept": int((reg & keep).sum()),
            "fraction_excluded": float((reg & ~keep).sum() / n) if n else float("nan"),
        }
    unl = mask & (seg == 0)
    excl["Unlabelled (in mask)"] = {"n_in_mask": int(unl.sum()), "n_excluded_total": int((unl & ~keep).sum()),
                                    "fraction_excluded": float((unl & ~keep).sum() / max(unl.sum(), 1))}
    excl["Whole mask"] = {"n_in_mask": int(mask.sum()), "n_excluded_total": int((mask & ~keep).sum()),
                          "fraction_excluded": float((mask & ~keep).sum() / mask.sum())}
    excl["_undefined_adc_with_b0pos"] = int((mask & b0pos & ~adc_defined).sum())
    OUT.mkdir(exist_ok=True)
    if not OLD:
        (OUT / "exclusion_fractions.json").write_text(json.dumps(excl, indent=2), encoding="utf-8")

    # ---------------- load fits
    maps = {}
    for arm in ARMS:
        d = FITS / f"{arm}{SUFFIX}"
        m = {}
        for key, stem in (("kio", "kio_mean"), ("kio_sd", "kio_std"), ("rho", "rho_mean"), ("rho_sd", "rho_std"),
                          ("V", "V_mean"), ("V_sd", "V_std"), ("vi", "vi_map")):
            a, _ = load_ras(d / f"{stem}.nii.gz")
            assert a.shape == mask.shape
            m[key] = a
        maps[arm] = m

    # ---------------- tables
    rows = []
    pname = {"kio": "k_io", "rho": "rho", "V": "V", "vi": "v_i"}
    for arm in ARMS:
        m = maps[arm]
        for r in REGIONS:
            sel = np.isin(seg, REGIONS[r]) & keep
            base = {"arm": arm + SUFFIX, "region": r, "n_voxels": int(sel.sum()),
                    "n_in_mask": excl[r]["n_in_mask"], "fraction_excluded": excl[r]["fraction_excluded"],
                    "kept": int(sel.sum()) >= MIN_VOX}
            for p, unit in (("kio", "1/s"), ("rho", "cells/uL"), ("V", "pL"), ("vi", "-")):
                rows.append({**base, "parameter": pname[p], "unit": unit,
                             "median": med(m[p][sel]),
                             "median_rel_sd": rel_sd(m[p], m[p + "_sd"], sel) if p != "vi" else np.nan})
    long = pd.DataFrame(rows)
    long.to_csv(OUT / f"slide_table_v2{tag}.csv", index=False, float_format="%.6g")

    def get(arm, region, param, col="median"):
        s = long[(long.arm == arm + SUFFIX) & (long.region == region) & (long.parameter == param)]
        return float(s[col].iloc[0])

    nvox = {r: int((np.isin(seg, REGIONS[r]) & keep).sum()) for r in REGIONS}
    cols = [a + SUFFIX for a in ARMS]
    hdr = ["Region", "N"] + cols
    t1 = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    t2 = list(t1)
    kept_regions = [r for r in TABLE_REGIONS if nvox[r] >= MIN_VOX]
    dropped = [r for r in TABLE_REGIONS if nvox[r] < MIN_VOX]
    for r in kept_regions:
        c1 = [f"{get(a, r, 'k_io'):.0f} / {get(a, r, 'rho') / RHO_SCALE:.2f} / {get(a, r, 'V'):.2f} / {get(a, r, 'v_i'):.2f}"
              for a in ARMS]
        c2 = [f"{100 * get(a, r, 'k_io', 'median_rel_sd'):.0f}% / {100 * get(a, r, 'rho', 'median_rel_sd'):.0f}% / "
              f"{100 * get(a, r, 'V', 'median_rel_sd'):.0f}%" for a in ARMS]
        t1.append(f"| {r} | {nvox[r]} | " + " | ".join(c1) + " |")
        t2.append(f"| {r} | {nvox[r]} | " + " | ".join(c2) + " |")

    # sensitivity: A8 without ADC exclusion
    sens = ["| Region | N (no ADC excl.) | k_io / rho / V / v_i, no ADC exclusion | same, with ADC exclusion |",
            "|---|---|---|---|"]
    m8 = maps["A8_all"]
    for r in ("Cortical GM", "Cerebral WM"):
        sel0 = np.isin(seg, REGIONS[r]) & keep_noadc
        v0 = [med(m8[p][sel0]) for p in ("kio", "rho", "V", "vi")]
        c0 = f"{v0[0]:.0f} / {v0[1] / RHO_SCALE:.2f} / {v0[2]:.2f} / {v0[3]:.2f}"
        c1 = (f"{get('A8_all', r, 'k_io'):.0f} / {get('A8_all', r, 'rho') / RHO_SCALE:.2f} / "
              f"{get('A8_all', r, 'V'):.2f} / {get('A8_all', r, 'v_i'):.2f}")
        sens.append(f"| {r} | {int(sel0.sum())} | {c0} | {c1} |")

    csf_f = excl["Ventricles/CSF"]
    excl_lines = ["| Region | voxels in mask | excluded total (b0<=0 / ADC>1.5e-3) | fraction excluded |",
                  "|---|---|---|---|"]
    for r in REGIONS:
        e = excl[r]
        excl_lines.append(f"| {r} | {e['n_in_mask']} | {e['n_excluded_total']} ({e['n_b0_le_0']} / "
                          f"{e['n_adc_gt_1p5e-3_or_undefined']}) | {100 * e['fraction_excluded']:.1f}% |")

    sig = json.loads((OUT / "sigma_m_decision.json").read_text())
    md = [
        "# sub-001 ses-01: CDMD Bayes fits at optimal sigma_m, regional summary (v2)"
        + (", OLD library (madi_dense_universal.npz; sub-library madi_cdmd_d8_D19-49_oldlib.npz)" if OLD else ""),
        "",
        f"Fits: `<arm>{SUFFIX}`, `--sigma-m {sig['sigma_m']:.5g}` for every arm (see `sigma_m_decision.json`); "
        "all other settings as in the earlier Bayes runs.",
        "",
        "Voxels: brain mask, b0 > 0, FreeSurfer aparcaseg label in region, and ADC <= 1.5e-3 mm^2/s "
        "(ADC = ln(S0/S1500)/1500 from the delta=19 ms shell average; voxels with S1500 <= 0 are also excluded). "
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
        f"Regions omitted for fewer than {MIN_VOX} voxels after exclusion: "
        + (", ".join(f"{r} (N={nvox[r]})" for r in dropped) if dropped else "none") + ".",
        "",
        f"Ventricles/CSF row dropped: {csf_f['n_excluded_total']} of {csf_f['n_in_mask']} in-mask ventricle/CSF voxels "
        f"({100 * csf_f['fraction_excluded']:.1f}%) are excluded by the b0/ADC criterion; the remaining "
        f"{csf_f['n_kept']} are not tabulated.",
        "",
        "## Exclusion fractions",
        "",
        *excl_lines,
        "",
        "## Sensitivity: A8_all_bayes_sigopt GM and WM medians without the ADC exclusion (mask and b0 > 0 only)",
        "",
        *sens,
        "",
    ]
    (OUT / f"slide_table_v2{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    if OLD:
        return

    print("\nA8_sigopt medians (k_io, rho[1e6], V, v_i), 3 s.f.:")
    for r in ("Cortical GM", "Cerebral WM", "Thalamus", "Caudate", "Putamen", "Hippocampus"):
        print(f"  {r:12s} N={nvox[r]:6d}  " + ", ".join(
            f"{v:.3g}" for v in (get('A8_all', r, 'k_io'), get('A8_all', r, 'rho') / RHO_SCALE,
                                 get('A8_all', r, 'V'), get('A8_all', r, 'v_i'))))

    # ---------------- figure
    tissue_lbl = (seg > 0) & ~np.isin(seg, CSF_LABELS)
    show = keep & tissue_lbl
    gmwm = keep & np.isin(seg, REGIONS["Cortical GM"] + REGIONS["Cerebral WM"])
    PARAMS = [("kio", 1.0, r"$k_{io}$ (s$^{-1}$)", r"$k_{io}$"),
              ("rho", RHO_SCALE, r"$\rho$ ($\times10^{6}$ cells/µL)", r"$\rho$"),
              ("V", 1.0, r"$V$ (pL)", r"$V$"),
              ("vi", 1.0, r"$v_i$ (unitless)", r"$v_i$")]
    lims = {}
    for p, div, *_ in PARAMS:
        v = m8[p][gmwm] / div
        lo, hi = np.percentile(v[np.isfinite(v)], pct[p])
        lims[p] = {"percentiles": list(pct[p]), "raw": [float(lo), float(hi)], "display": list(nice_limits(lo, hi))}
    print("\ndisplay limits:", json.dumps(lims))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": "white",
                         "figure.facecolor": "black", "savefig.facecolor": "black", "axes.facecolor": "black", "axes.labelcolor": "white",
                         "mathtext.default": "regular"})
    zs = Z_AX
    slice_show = show[:, :, zs]
    crop_mask = mask[:, :, zs]
    xs = np.where(crop_mask.any(axis=1))[0]
    ys = np.where(crop_mask.any(axis=0))[0]
    mg = int(round(4.0 / vox[0]))
    x0, x1 = max(xs.min() - mg, 0), min(xs.max() + 1 + mg, mask.shape[0])
    y0, y1 = max(ys.min() - mg, 0), min(ys.max() + 1 + mg, mask.shape[1])
    w_mm, h_mm = (x1 - x0) * vox[0], (y1 - y0) * vox[1]
    aspect = vox[1] / vox[0]
    PW = 2.0
    PH = PW * h_mm / w_mm
    CB_GAP, CB_W, CB_TXT, GAP = 0.08, 0.11, 0.95, 0.10
    LM, TM, BM = 0.15, 0.42, 0.32
    n = len(PARAMS)
    FW = LM + n * (PW + CB_GAP + CB_W + CB_TXT) + (n - 1) * GAP
    FH = BM + PH + TM
    fig = plt.figure(figsize=(FW, FH))

    def add_ax(x, y, w, h):
        return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

    for i, (p, div, cb_label, short) in enumerate(PARAMS):
        vmin, vmax = lims[p]["display"]
        x = LM + i * (PW + CB_GAP + CB_W + CB_TXT + GAP)
        ax = add_ax(x, BM, PW, PH)
        im = (m8[p][:, :, zs] / div)[x0:x1, y0:y1].T
        sh = slice_show[x0:x1, y0:y1].T
        im = np.where(sh & np.isfinite(im), im, vmin)
        ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect=aspect, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(short, fontsize=12, pad=4)
        cax = add_ax(x + PW + CB_GAP, BM, CB_W, PH)
        cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, vmin, vmax])
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.yaxis.set_major_locator(MaxNLocator(5))
        cax.set_ylabel(cb_label, fontsize=8, labelpad=4)
        cax.tick_params(length=2.5, width=0.6, labelsize=7, colors="white")
        for s in cax.spines.values():
            s.set_edgecolor("white")
            s.set_linewidth(0.6)
    fig.text(LM / FW, 0.08 / FH,
             f"A8 (all 9 shells) Bayes posterior mean, sigma_m = {sig['sigma_m']:.4g}. Axial slice z = {zs}, "
             "RAS-reoriented (L on image left, A up). Tissue only: CSF/ventricle labels, unlabelled voxels, "
             "b0 <= 0 and ADC > 1.5e-3 mm²/s are black. Display limits from GM+WM percentiles (rho: 2nd-98th; k_io, V, v_i: 1st-99th); values outside are clipped.",
             fontsize=5.5, color="#bbbbbb", ha="left", va="bottom")
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_A8_optimal_maps.png", dpi=300)
    plt.close(fig)
    (OUT / "fig_A8_optimal_limits.json").write_text(json.dumps(lims, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
