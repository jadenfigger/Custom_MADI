"""Publication-style figures from EXISTING cdmd MADI Bayes fits (no fitting is run here).

Writes everything to analysis/cdmd_delta_comparison/figures/ :
  fig_maps_bayes_grid_sigma0p007_v4pL.png, map_<arm>_<param>.png (20), fig_segmentation_dwi.png,
  fig_segmentation_t1.png, fig_t1.png, fig_t1_biascorr.png, README.md

Run:  PYTHONUTF8=1 python analysis/cdmd_delta_comparison/make_figures.py   (add --sigopt-grid for the sigma_m-optimal grid only)
Display convention (all figures): volumes reoriented to RAS with nib.as_closest_canonical;
  axial    : subject LEFT on image left, ANTERIOR up
  coronal  : subject LEFT on image left, SUPERIOR up
  sagittal : ANTERIOR on image left, SUPERIOR up
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "subjects" / "cdmd"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FITS = DATA / "derivatives/madi-fits/sub-001/ses-01"
DWI_DIR = DATA / "derivatives/cdmd/sub-001/ses-01/dwi"
ANAT_DIR = DATA / "derivatives/cdmd/sub-001/ses-01/anat"
F_MASK = DWI_DIR / "sub-001_ses-01_part-real_space-dwi_desc-brain_mask.nii.gz"
F_SEG = DWI_DIR / "sub-001_ses-01_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz"
F_B0 = DATA / "derivatives/madi-prep/sub-001/ses-01/dwi/sub-001_ses-01_part-real_acq-delta19_desc-shellavg_dwi.nii.gz"
F_T1 = DATA / "sub-001/ses-01/anat/sub-001_ses-01_T1w.nii.gz"
F_T1BC = ANAT_DIR / "sub-001_ses-01_desc-biascorr_T1w.nii.gz"
F_T1SEG = ANAT_DIR / "sub-001_ses-01_desc-aparcaseg_dseg.nii.gz"
F_T1MASK = ANAT_DIR / "sub-001_ses-01_desc-brain_mask.nii.gz"

ARMS = [("A1", "A1_D19", "Δ = 19 ms (3 shells)"),
        ("A2", "A2_D49", "Δ = 49 ms (3 shells)"),
        ("A3", "A3_mixA", "Mixed Δ, A (3 shells)"),
        ("A4", "A4_mixB", "Mixed Δ, B (3 shells)"),
        ("A8", "A8_all", "Both Δ, all shells (9)")]

# key, file stem, scale divisor, vmin, vmax, plain label (for README), mathtext colorbar/title label
V_MAX = 4.0  # display maximum for V (pL); single place to change
PARAMS = [
    ("kio", "kio_mean", 1.0, 0.0, 100.0, "k_io", r"$k_{io}$ (s$^{-1}$)", r"$k_{io}$"),
    ("rho", "rho_mean", 1e6, 0.0, 5.0, "rho", r"$\rho$ ($\times10^{6}$ cells/µL)", r"$\rho$"),
    ("V", "V_mean", 1.0, 0.0, V_MAX, "V", r"$V$ (pL)", r"$V$"),
    ("vi", "vi_map", 1.0, 0.4, 1.0, "v_i", r"$v_i$ (unitless)", r"$v_i$"),
]
CBAR_TICKS = {"kio": [0, 25, 50, 75, 100], "rho": [0, 1, 2, 3, 4, 5], "V": [0, 1, 2, 3, 4],
              "vi": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}

# Okabe-Ito qualitative palette
GROUPS = [  # name, color  (hues chosen so semi-transparent overlays stay distinct on bright CSF)
    ("cortical GM", "#56B4E9"),
    ("cerebral WM", "#F0E442"),
    ("thalamus", "#0072B2"),
    ("caudate", "#009E73"),
    ("putamen", "#E69F00"),
    ("hippocampus", "#CC79A7"),
    ("ventricles/CSF", "#D55E00"),
    ("other labels", "#FFFFFF"),
]
GROUP_LABELS = {
    "cortical GM": list(range(1000, 1036)) + list(range(2000, 2036)),
    "cerebral WM": [2, 41], "thalamus": [10, 49], "caudate": [11, 50], "putamen": [12, 51],
    "hippocampus": [17, 53], "ventricles/CSF": [4, 43, 14, 15, 24],
}

FG, BG = "white", "black"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                     "figure.facecolor": BG, "savefig.facecolor": BG, "axes.facecolor": BG,
                     "mathtext.default": "regular"})

# --------------------------------------------------------------------------- IO helpers


def load(path, vol0=False):
    img = nib.as_closest_canonical(nib.load(str(path)))
    assert nib.aff2axcodes(img.affine) == ("R", "A", "S"), path
    d = np.asanyarray(img.dataobj).astype(np.float64)
    if vol0 and d.ndim == 4:
        d = d[..., 0]
    return d, np.array(img.header.get_zooms()[:3], float)


def crop_from_mask(mask, margin_mm, vox, only_axes=(0, 1, 2)):
    """Index ranges (lo, hi) per axis covering the mask bbox plus a margin."""
    out = []
    for ax in range(3):
        if ax not in only_axes:
            out.append((0, mask.shape[ax]))
            continue
        other = tuple(a for a in range(3) if a != ax)
        prof = np.where(mask.any(axis=other))[0]
        m = int(round(margin_mm / vox[ax]))
        out.append((max(prof.min() - m, 0), min(prof.max() + 1 + m, mask.shape[ax])))
    return out


def get_slice(vol, plane, idx, crop, vox):
    """2-D image (rows x cols, origin='lower') in the display orientation + (w_mm, h_mm)."""
    (x0, x1), (y0, y1), (z0, z1) = crop
    if plane == "axial":
        im = vol[x0:x1, y0:y1, idx].T            # rows=y (A up), cols=x (L left)
        w, h = (x1 - x0) * vox[0], (y1 - y0) * vox[1]
    elif plane == "coronal":
        im = vol[x0:x1, idx, z0:z1].T            # rows=z (S up), cols=x (L left)
        w, h = (x1 - x0) * vox[0], (z1 - z0) * vox[2]
    else:
        im = vol[idx, y0:y1, z0:z1].T[:, ::-1]   # rows=z, cols=y reversed (A left)
        w, h = (y1 - y0) * vox[1], (z1 - z0) * vox[2]
    return im, w, h


ORIENT_LETTERS = {"axial": dict(left="L", right="R", top="A"),
                  "coronal": dict(left="L", right="R", top="S"),
                  "sagittal": dict(left="A", right="P", top="S")}


def orient_letters(ax, plane, color="#bbbbbb", fs=6.5):
    d = ORIENT_LETTERS[plane]
    ax.text(0.03, 0.5, d["left"], transform=ax.transAxes, color=color, fontsize=fs, va="center", ha="left")
    ax.text(0.97, 0.5, d["right"], transform=ax.transAxes, color=color, fontsize=fs, va="center", ha="right")
    ax.text(0.5, 0.985, d["top"], transform=ax.transAxes, color=color, fontsize=fs, va="top", ha="center")


def add_ax(fig, x_in, y_in, w_in, h_in):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x_in / W, y_in / H, w_in / W, h_in / H])
    return ax


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def window(vol, sel, lo=1.0, hi=99.5):
    v = vol[sel]
    v = v[v > 0] if (v > 0).any() else v
    return np.percentile(v, [lo, hi])


# --------------------------------------------------------------------------- load all data
mask, vox = load(F_MASK)
mask = mask > 0
seg_d, _ = load(F_SEG)
seg_d = np.rint(seg_d).astype(int)
b0, _ = load(F_B0, vol0=True)
ok = mask & (b0 > 0)
VOX_ML = float(np.prod(vox)) / 1000.0

seg_t, vox_t = load(F_T1SEG)
seg_t = np.rint(seg_t).astype(int)
t1, _ = load(F_T1)
t1bc, _ = load(F_T1BC)
t1mask, _ = load(F_T1MASK)
t1mask = t1mask > 0

maps = {}
for ak, folder, _ in ARMS:
    for pk, stem, div, *_r in PARAMS:
        d, v2 = load(FITS / f"{folder}_bayes" / f"{stem}.nii.gz")
        assert d.shape == mask.shape and np.allclose(v2, vox)
        maps[(ak, pk)] = d / div

# --------------------------------------------------------------------------- slice selection
thal_d = np.isin(seg_d, [10, 49])
thal_t = np.isin(seg_t, [10, 49])


def best_slice(m, axis):
    other = tuple(a for a in range(3) if a != axis)
    return int(np.argmax(m.sum(axis=other)))


SL_D = {"sagittal": best_slice(thal_d, 0), "coronal": best_slice(thal_d, 1), "axial": best_slice(thal_d, 2)}
SL_T = {"sagittal": best_slice(thal_t, 0), "coronal": best_slice(thal_t, 1), "axial": best_slice(thal_t, 2)}
z_ax = SL_D["axial"]

# =========================================================================== FIGURE 1
crop_ax = crop_from_mask(mask[:, :, z_ax:z_ax + 1], 4.0, vox, only_axes=(0, 1))
crop_ax[2] = (0, mask.shape[2])
slice_mask = get_slice(ok.astype(float), "axial", z_ax, crop_ax, vox)[0] > 0.5
_, pw_mm, ph_mm = get_slice(b0, "axial", z_ax, crop_ax, vox)
ASPECT = vox[1] / vox[0]  # data-unit aspect for imshow (rows are y)

# ---------------------------------------------------------------------------
# Optional mode:  python make_figures.py --sigopt-grid
# Writes ONLY figures/fig_maps_bayes_grid.png from the <arm>_bayes_sigopt fits (sigma_m from
# outputs/sigma_m_decision.json), tissue-only display mask (labels not CSF/ventricle, not unlabelled,
# b0 > 0, ADC <= 1.5e-3 mm^2/s), limits fixed across arms from GM u WM voxels pooled over the 5 arms
# (1st-99th percentile, rho 2nd-98th, rounded like make_sigopt_outputs.nice_limits), then exits.
# Adding --oldlib (with --sigopt-grid) reads <arm>_bayes_sigopt_oldlib, REUSES the display limits stored in
# outputs/fig_maps_bayes_grid_sigopt_limits.json (so the figure is directly comparable with
# fig_maps_bayes_grid.png), labels the figure "OLD library (madi_dense_universal.npz)" and writes
# figures/fig_maps_bayes_grid_oldlib.png + outputs/fig_maps_bayes_grid_oldlib_limits.json (clip fractions).
# Without the flag the script behaves as before (original sigma_m = 0.007 grid, 20 panels, other figures;
# NB the unflagged (original sigma_m = 0.007) grid is written to fig_maps_bayes_grid_sigma0p007_v4pL.png, never to fig_maps_bayes_grid.png.
# ---------------------------------------------------------------------------
if "--sigopt-grid" in sys.argv:
    sig_m = json.loads((REPO / "analysis/cdmd_delta_comparison/outputs/sigma_m_decision.json").read_text())["sigma_m"]
    s1500 = np.asanyarray(nib.as_closest_canonical(nib.load(str(F_B0))).dataobj)[..., 1].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        adc = np.log(b0 / s1500) / 1500.0
    keep = ok & (s1500 > 0) & np.isfinite(adc) & (adc <= 1.5e-3)
    csf = [4, 43, 14, 15, 24]
    show3d = keep & (seg_d > 0) & ~np.isin(seg_d, csf)
    gmwm3d = keep & np.isin(seg_d, GROUP_LABELS["cortical GM"] + GROUP_LABELS["cerebral WM"])
    OLDLIB = "--oldlib" in sys.argv
    fit_suffix = "_bayes_sigopt_oldlib" if OLDLIB else "_bayes_sigopt"
    sm = {}
    for ak, folder, _ in ARMS:
        for pk, stem, div, *_r in PARAMS:
            d, _v = load(FITS / f"{folder}{fit_suffix}" / f"{stem}.nii.gz")
            assert d.shape == mask.shape
            sm[(ak, pk)] = d / div
    PCT = {"kio": (1, 99), "rho": (2, 98), "V": (1, 99), "vi": (1, 99)}

    def nice(lo, hi):
        rng = hi - lo
        step = 10 ** np.floor(np.log10(rng)) / 5.0
        return (round(float(np.floor(lo / step + 1e-9) * step), 6),
                round(float(np.ceil(hi / step - 1e-9) * step), 6))

    lim, clipfrac = {}, {}
    if OLDLIB:
        ref = json.loads((REPO / "analysis/cdmd_delta_comparison/outputs/fig_maps_bayes_grid_sigopt_limits.json").read_text())
        lim = {pk: tuple(v) for pk, v in ref["limits"].items()}
        print("limits (fixed, from fig_maps_bayes_grid_sigopt_limits.json):", lim)
    else:
      for pk, *_r in PARAMS:
        pooled = np.concatenate([sm[(ak, pk)][gmwm3d] for ak, _, _ in ARMS])
        pooled = pooled[np.isfinite(pooled)]
        lo, hi = np.percentile(pooled, PCT[pk])
        lim[pk] = nice(lo, hi)
        print(f"limits {pk}: raw ({lo:.4g}, {hi:.4g}) pooled n={pooled.size} -> {lim[pk]}")
    for ak, _, _ in ARMS:
        for pk, *_r in PARAMS:
            v = sm[(ak, pk)][show3d]
            clipfrac[(ak, pk)] = (float(np.mean(v > lim[pk][1])), float(np.mean(v < lim[pk][0])))
            print(f"clip {ak} {pk}: above {100 * clipfrac[(ak, pk)][0]:.2f}%  below {100 * clipfrac[(ak, pk)][1]:.2f}%")
    show_sl = get_slice(show3d.astype(float), "axial", z_ax, crop_ax, vox)[0] > 0.5

    PWg = 1.45
    PHg = PWg * ph_mm / pw_mm
    GAP, GAPV = 0.05, 0.24
    LM, TM, BM = 0.42, 0.45, 0.50
    CB_GAP, CB_W, CB_TXT = 0.10, 0.11, 1.05
    nrow, ncol = len(PARAMS), len(ARMS)
    FW = LM + ncol * PWg + (ncol - 1) * GAP + CB_GAP + CB_W + CB_TXT
    FH = TM + nrow * PHg + (nrow - 1) * GAPV + BM
    fig = plt.figure(figsize=(FW, FH))
    for r, (pk, _, _, _vmin, _vmax, _pl, cb_label, short) in enumerate(PARAMS):
        vmin, vmax = lim[pk]
        y = BM + (nrow - 1 - r) * (PHg + GAPV)
        for c, (ak, _, lab) in enumerate(ARMS):
            x = LM + c * (PWg + GAP)
            ax = add_ax(fig, x, y, PWg, PHg)
            im = get_slice(sm[(ak, pk)], "axial", z_ax, crop_ax, vox)[0]
            im = np.where(show_sl & np.isfinite(im), im, vmin)
            ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect=ASPECT,
                      interpolation="nearest")
            bare(ax)
            if r == 0:
                ax.set_title(lab, fontsize=7.5, pad=3, color=FG)
            if c == 0:
                ax.set_ylabel(short, fontsize=11, rotation=0, labelpad=10, va="center")
        cax = add_ax(fig, LM + ncol * PWg + (ncol - 1) * GAP + CB_GAP, y, CB_W, PHg)
        cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, vmin, vmax])
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.yaxis.set_major_locator(plt.MaxNLocator(5))
        cax.set_ylabel(cb_label, fontsize=8, labelpad=4, color=FG)
        cax.tick_params(length=2.5, width=0.6, labelsize=7, colors=FG)
        for sp in cax.spines.values():
            sp.set_edgecolor(FG)
            sp.set_linewidth(0.6)
    if OLDLIB:
        fig.text(LM / FW, (FH - 0.12) / FH, "OLD library (madi_dense_universal.npz): v_i > ~0.8 clamped; rho <= 3e6, V <= 9 pL, k_io <= 100",
                 fontsize=8, color="#ffcc66", ha="left", va="top")
    lib_txt = " Fits: OLD library (madi_dense_universal.npz)." if OLDLIB else ""
    lim_txt = ("Display limits IDENTICAL to fig_maps_bayes_grid.png (new-library fits, from fig_maps_bayes_grid_sigopt_limits.json); values outside are clipped."
               if OLDLIB else
               "Display limits fixed across arms: GM+WM voxels pooled over the 5 arms, 1st-99th percentile (rho: 2nd-98th), rounded; values outside are clipped.")
    fig.text(LM / FW, 0.08 / FH,
             f"Bayes posterior means, sigma_m = {sig_m:.4g} (all arms).{lib_txt} Axial slice z = {z_ax}, RAS-reoriented (L on image left, A up).\n"
             "Tissue-only mask: CSF/ventricle labels, unlabelled voxels, b0 <= 0 and ADC > 1.5e-3 mm²/s are black.\n"
             + lim_txt,
             fontsize=5.8, color="#bbbbbb", ha="left", va="bottom")
    fig.savefig(OUT / ("fig_maps_bayes_grid_oldlib.png" if OLDLIB else "fig_maps_bayes_grid.png"), dpi=300)
    plt.close(fig)
    (OUT.parent / "outputs" / ("fig_maps_bayes_grid_oldlib_limits.json" if OLDLIB else "fig_maps_bayes_grid_sigopt_limits.json")).write_text(json.dumps(
        {"sigma_m": sig_m, "limits": lim,
         "clip_fraction_above_below_in_display_mask": {f"{a}_{p}": v for (a, p), v in clipfrac.items()}}, indent=2),
        encoding="utf-8")
    sys.exit(0)


def map_image(ak, pk):
    _, _, _, vmin, vmax, *_ = next(p for p in PARAMS if p[0] == pk)
    im = get_slice(maps[(ak, pk)], "axial", z_ax, crop_ax, vox)[0]
    im = np.where(slice_mask & np.isfinite(im), im, vmin)  # outside -> black (vmin)
    return im


def show_map(ax, ak, pk):
    _, _, _, vmin, vmax, *_ = next(p for p in PARAMS if p[0] == pk)
    ax.imshow(map_image(ak, pk), cmap="gray", vmin=vmin, vmax=vmax, origin="lower",
              aspect=ASPECT, interpolation="nearest")
    bare(ax)


# clipping fractions over all analysed (mask & b0>0) voxels
CLIP = {}
for ak, _, _ in ARMS:
    for pk, _, _, vmin, vmax, *_ in PARAMS:
        v = maps[(ak, pk)][ok]
        CLIP[(ak, pk)] = dict(top=float(np.mean(v > vmax)), bottom=float(np.mean(v < vmin)),
                              nan=int(np.sum(~np.isfinite(v))))

# ---- (a) combined grid
PW = 1.45                       # panel width in inches (identical for all panels)
PH = PW * ph_mm / pw_mm
GAP = 0.05
GAPV = 0.24  # vertical gap between rows (room for colorbar end labels)
LM, TM, BM = 0.42, 0.45, 0.42
CB_GAP, CB_W, CB_TXT = 0.10, 0.11, 0.85
nrow, ncol = len(PARAMS), len(ARMS)
FW = LM + ncol * PW + (ncol - 1) * GAP + CB_GAP + CB_W + CB_TXT
FH = TM + nrow * PH + (nrow - 1) * GAPV + BM
fig = plt.figure(figsize=(FW, FH))
for r, (pk, _, _, vmin, vmax, _pl, cb_label, short) in enumerate(PARAMS):
    y = BM + (nrow - 1 - r) * (PH + GAPV)
    for c, (ak, _, lab) in enumerate(ARMS):
        x = LM + c * (PW + GAP)
        ax = add_ax(fig, x, y, PW, PH)
        show_map(ax, ak, pk)
        if r == 0:
            ax.set_title(lab, fontsize=7.5, pad=3, color=FG)
        if c == 0:
            ax.set_ylabel(short, fontsize=11, rotation=0, labelpad=10, va="center")
    cax = add_ax(fig, LM + ncol * PW + (ncol - 1) * GAP + CB_GAP, y, CB_W, PH)
    cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, vmin, vmax])
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_yticks(CBAR_TICKS[pk])
    cax.set_ylabel(cb_label, fontsize=8, labelpad=4)
    cax.tick_params(length=2.5, width=0.6, labelsize=7, colors=FG)
    for s in cax.spines.values():
        s.set_edgecolor(FG)
        s.set_linewidth(0.6)
fig.text(LM / FW, 0.12 / FH,
         f"Axial slice z = {z_ax} (thalamus), RAS-reoriented; subject left on image left, anterior up. "
         "Fixed display limits; values outside are clipped (black/white). Voxels outside the brain mask or with b0 ≤ 0 are black.",
         fontsize=5.8, color="#bbbbbb", ha="left", va="bottom")
fig.savefig(OUT / "fig_maps_bayes_grid_sigma0p007_v4pL.png", dpi=300)
plt.close(fig)

# ---- (b) one PNG per arm x parameter
PPW = 2.3
PPH = PPW * ph_mm / pw_mm
L2, R2, T2, B2 = 0.12, 0.85, 0.50, 0.30
FW2 = L2 + PPW + CB_GAP + CB_W + R2
FH2 = B2 + PPH + T2
for ak, _, lab in ARMS:
    for pk, _, _, vmin, vmax, _pl, cb_label, short in PARAMS:
        fig = plt.figure(figsize=(FW2, FH2))
        ax = add_ax(fig, L2, B2, PPW, PPH)
        show_map(ax, ak, pk)
        ax.set_title(f"{lab}\n{short}", fontsize=8.5, pad=4, color=FG)
        cax = add_ax(fig, L2 + PPW + CB_GAP, B2, CB_W, PPH)
        cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, vmin, vmax])
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_yticks(CBAR_TICKS[pk])
        cax.set_ylabel(cb_label, fontsize=8, labelpad=4)
        cax.tick_params(length=2.5, width=0.6, labelsize=7, colors=FG)
        for s in cax.spines.values():
            s.set_edgecolor(FG)
            s.set_linewidth(0.6)
        fig.text(L2 / FW2, 0.08 / FH2, f"axial z = {z_ax}; L on left, A up", fontsize=5.8, color="#bbbbbb")
        fig.savefig(OUT / f"map_{ak}_{pk}.png", dpi=300)
        plt.close(fig)

# =========================================================================== FIGURE 2 / 3 helpers
PLANES = ["axial", "coronal", "sagittal"]


def views_figure(path, bg_vol, bg_win, seg, sl, vox_, crop, title_note, legend=False, alpha=0.5):
    S = 0.0155  # inches per mm (same scale for every view)
    dims = [get_slice(bg_vol, p, sl[p], crop, vox_) for p in PLANES]
    gap, margin, top, bot = 0.12, 0.1, 0.3, 0.1
    leg_h = 0.42 if legend else 0.0
    widths = [d[1] * S for d in dims]
    heights = [d[2] * S for d in dims]
    FWx = 2 * margin + sum(widths) + gap * 2
    FHx = bot + leg_h + max(heights) + top + 0.22
    fig = plt.figure(figsize=(FWx, FHx))
    x = margin
    for p, (im, w, h), wi, hi in zip(PLANES, dims, widths, heights):
        ax = add_ax(fig, x, bot + leg_h + 0.22, wi, hi)
        ax.imshow(im, cmap="gray", vmin=bg_win[0], vmax=bg_win[1], origin="lower",
                  extent=[0, w, 0, h], aspect=1, interpolation="nearest")
        if seg is not None:
            gi = get_slice(seg, p, sl[p], crop, vox_)[0]
            rgba = np.zeros(gi.shape + (4,))
            for gidx, (_, col) in enumerate(GROUPS, start=1):
                rgba[gi == gidx] = (*to_rgb(col), alpha)
            ax.imshow(rgba, origin="lower", extent=[0, w, 0, h], aspect=1, interpolation="nearest")
        orient_letters(ax, p)
        ax.set_title(f"{p} ({ {'sagittal': 'x', 'coronal': 'y', 'axial': 'z'}[p] } = {sl[p]})", fontsize=7.5, pad=2)
        bare(ax)
        x += wi + gap
    fig.text(margin / FWx, (bot + leg_h + 0.04) / FHx, title_note, fontsize=5.8, color="#bbbbbb", va="bottom")
    if legend:
        handles = [Patch(facecolor=c, edgecolor="none", alpha=alpha + 0.2, label=n) for n, c in GROUPS]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.6, labelcolor=FG)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def to_group(seg):
    g = np.zeros(seg.shape, np.uint8)
    for gi, (name, _) in enumerate(GROUPS, start=1):
        if name == "other labels":
            continue
        g[np.isin(seg, GROUP_LABELS[name])] = gi
    g[(seg != 0) & (g == 0)] = len(GROUPS)
    return g


grp_d = to_group(seg_d)
grp_t = to_group(seg_t)
GN = [n for n, _ in GROUPS]

# ---- Figure 2: DWI-space segmentation
crop_dwi = crop_from_mask(mask, 6.0, vox)
b0_win = window(b0, ok, 1.0, 99.5)
views_figure(OUT / "fig_segmentation_dwi.png", b0, b0_win, grp_d, SL_D, vox, crop_dwi,
             "Segmentation (aparc+aseg, DWI space, 50% opacity) over mean b0 (Δ=19 ms shell-avg, vol 0). "
             "RAS-reoriented; L on image left (axial/coronal), anterior left (sagittal).", legend=True)

# ---- Figure 2b: T1-space segmentation over bias-corrected T1
crop_t1 = crop_from_mask(t1mask, 6.0, vox_t)
t1bc_win = window(t1bc, t1bc != 0, 1.0, 99.5)
views_figure(OUT / "fig_segmentation_t1.png", t1bc, t1bc_win, grp_t, SL_T, vox_t, crop_t1,
             "Segmentation (aparc+aseg, T1 space, 50% opacity) over bias-corrected T1w. "
             "RAS-reoriented; L on image left (axial/coronal), anterior left (sagittal).", legend=True)

# ---- Figure 3: raw and bias-corrected T1
cen = np.array([np.mean(np.where(t1mask)[a]) for a in range(3)])
SL_C = {"sagittal": int(round(cen[0])), "coronal": int(round(cen[1])), "axial": int(round(cen[2]))}
full = [(0, s) for s in t1.shape]
for name, v, fn in [("raw T1w", t1, "fig_t1.png"), ("bias-corrected T1w", t1bc, "fig_t1_biascorr.png")]:
    win = window(v, v != 0, 1.0, 99.5)
    views_figure(OUT / fn, v, win, None, SL_C, vox_t, full,
                 f"{name}; window = [{win[0]:.4g}, {win[1]:.4g}] (1st–99.5th pct of nonzero voxels); slices through brain-mask centroid. "
                 "RAS-reoriented; L on image left (axial/coronal), anterior left (sagittal).")
    if fn == "fig_t1.png":
        WIN_RAW = win
    else:
        WIN_BC = win

# =========================================================================== segmentation verification
ver = {}
rows = []
for gi, (name, _) in enumerate(GROUPS, start=1):
    m = grp_d == gi
    n = int(m.sum())
    sel = m & ok
    rows.append((name, n, n * VOX_ML, float(np.median(b0[sel])) if sel.any() else float("nan"),
                 int(sel.sum())))
seg_nz = seg_d != 0
frac_seg_out = float(np.mean(~mask[seg_nz]))
frac_mask_unl = float(np.mean(~seg_nz[mask]))
frac_ok_unl = float(np.mean(~seg_nz[ok]))
med = {r[0]: r[3] for r in rows}
order_ok = med["ventricles/CSF"] > med["cortical GM"] > med["cerebral WM"]

# left/right sanity: RAS x of left (10) vs right (49) thalamus centroids (left should be x<right)
def cen_x(seg, lab, vx, shape_aff_dummy=None):
    ii = np.where(seg == lab)[0]
    return float(ii.mean())

flip = {}
for nm, s_, v_ in [("DWI", seg_d, vox), ("T1", seg_t, vox_t)]:
    # after as_closest_canonical, array index along axis 0 increases toward subject RIGHT
    flip[nm] = dict(left10_x=cen_x(s_, 10, v_), right49_x=cen_x(s_, 49, v_))
    flip[nm]["ok"] = flip[nm]["left10_x"] < flip[nm]["right49_x"]
# mean b0 clipping check: fraction of mask excluded
excl = float(1 - ok.sum() / mask.sum())

# =========================================================================== README
VERDICT = (
    "- DWI-space labels follow the anatomy: ventricles/CSF labels sit on the bright (T2-weighted) CSF of the lateral ventricles, "
    "cortical GM labels cover the cortical ribbon and WM fills the core. Boundaries are blocky at 2 mm and some sulcal CSF and "
    "partial-volume voxels inside the mask are unlabelled (the mask is generous, hence the large unlabelled fraction).\n"
    "- T1-space labels follow the anatomy closely: ventricles over dark CSF, cortex over the gray ribbon, thalamus/caudate/putamen/hippocampus in the "
    "expected locations. No visible misregistration.\n"
    "- No left/right or anterior/posterior flip: left thalamus (label 10) lies on the subject's left in both spaces, frontal horns anterior, "
    "cerebellum posterior-inferior.\n"
    "- Caveats: the 66-slice DWI field of view clips the lateral edges of the brain in the axial plane (mask touches x = 0 and x = 64; visible as straight "
    "left/right edges). The raw/bias-corrected T1 show smeared (blurred/padded) halos around the head, which is an image-processing feature "
    "of the inputs, not of this script.\n"
)

L = []
L.append("# cdmd Δ-comparison figures (sub-001 / ses-01)\n")
L.append("Generated by `analysis/cdmd_delta_comparison/make_figures.py` from existing fits; no fits were run.\n")
L.append("## Orientation / geometry\n")
L.append("- All volumes reoriented to RAS with `nib.as_closest_canonical` (the DWI grid is stored LAS; the acquisition was sagittal) before slicing.\n"
         "- Axial: subject LEFT on image left, ANTERIOR up. Coronal: subject LEFT on image left, SUPERIOR up. "
         "Sagittal: ANTERIOR on image left, SUPERIOR up. Small L/R/A/P/S letters mark this inside each view.\n"
         f"- Pixel aspect set from voxel sizes: DWI {vox[0]:.3f} x {vox[1]:.3f} x {vox[2]:.3f} mm (RAS order), T1 {vox_t[0]:.1f} mm isotropic. "
         "Interpolation: nearest neighbour.\n")
L.append("## Analysed voxels\n")
L.append(f"- Brain mask: {int(mask.sum())} voxels. Mean b0 (volume 0 of `acq-delta19_desc-shellavg_dwi`) <= 0 inside the mask: "
         f"{int(mask.sum() - ok.sum())} voxels ({100 * excl:.2f}%) -> excluded and shown as background. Analysed (mask & b0>0): {int(ok.sum())} voxels.\n")
L.append("## Slice indices (0-based, RAS-reoriented array indices)\n")
L.append(f"- Figure 1 (maps): axial z = {z_ax} (the DWI axial slice with the most thalamus voxels, labels 10+49, "
         f"{int(thal_d[:, :, z_ax].sum())} voxels). In-plane crop x {crop_ax[0][0]}-{crop_ax[0][1] - 1}, y {crop_ax[1][0]}-{crop_ax[1][1] - 1}.\n"
         f"- Fig 2 DWI segmentation (max-thalamus slice per plane): sagittal x = {SL_D['sagittal']}, coronal y = {SL_D['coronal']}, axial z = {SL_D['axial']}.\n"
         f"- Fig 2 T1 segmentation (max-thalamus slice per plane): sagittal x = {SL_T['sagittal']}, coronal y = {SL_T['coronal']}, axial z = {SL_T['axial']}.\n"
         f"- Fig 3 T1 (brain-mask centroid): sagittal x = {SL_C['sagittal']}, coronal y = {SL_C['coronal']}, axial z = {SL_C['axial']}.\n")
L.append("## Figures\n")
L.append("- `fig_maps_bayes_grid_sigma0p007_v4pL.png`: Bayes posterior-mean maps; rows = k_io, rho, V, v_i; columns = A1, A2, A3, A4, A8; identical panel sizes (explicit axes); one colorbar per row.\n"
         "- `map_<arm>_<param>.png` (20 files; arm in A1,A2,A3,A4,A8; param in kio,rho,V,vi): single panel + colorbar, same size, slice and limits as the grid.\n"
         "- `fig_segmentation_dwi.png`: DWI-space aparc+aseg groups (Okabe-Ito colours, 50% opacity) over mean b0, three planes.\n"
         "- `fig_segmentation_t1.png`: the same for the T1-space segmentation over the bias-corrected T1.\n"
         "- `fig_t1.png`, `fig_t1_biascorr.png`: raw / bias-corrected T1w, three planes through the brain-mask centroid.\n")
L.append("Colormap `gray` for all maps. Fixed display limits (identical across arms); above max = white, below min = black. "
         "Source files: `kio_mean`, `rho_mean`, `V_mean`, `vi_map` of `<arm>_bayes`.\n")
L.append("| Parameter | Display min | Display max | Units / scaling |\n|---|---|---|---|")
units = {"kio": "s^-1", "rho": "x10^6 cells/uL (value / 1e6)", "V": "pL", "vi": "unitless"}
for pk, _, _, vmin, vmax, pl, *_ in PARAMS:
    L.append(f"| {pl} | {vmin:g} | {vmax:g} | {units[pk]} |")
L.append("\n## Clipping fractions\n")
L.append("Fraction of analysed voxels (mask & b0>0, whole volume, not just the displayed slice) with value ABOVE the display maximum (clipped to white). "
         "In brackets: fraction BELOW the display minimum (clipped to black; only non-zero where min>0, i.e. v_i, and indistinguishable from background).\n")
L.append("| Arm | " + " | ".join(p[5] for p in PARAMS) + " |\n|---|" + "---|" * len(PARAMS))
for ak, _, lab in ARMS:
    cells = []
    for pk, *_ in PARAMS:
        c = CLIP[(ak, pk)]
        cells.append(f"{100 * c['top']:.2f}% ({100 * c['bottom']:.2f}%)")
    L.append(f"| {ak} | " + " | ".join(cells) + " |")
L.append(f"\nNon-finite values among analysed voxels: {sum(c['nan'] for c in CLIP.values())}.\n")
L.append("## Segmentation verification (DWI space)\n")
L.append(f"Voxel volume = {vox[0]:.3f} x {vox[1]:.4f} x {vox[2]:.4f} mm = {VOX_ML * 1000:.4f} mm^3 = {VOX_ML:.6f} mL.\n")
L.append("1. Group sizes (whole volume) and median mean-b0 (voxels in mask & b0>0):\n")
L.append("| Group | Voxels | Volume (mL) | Median b0 | N for median |\n|---|---|---|---|---|")
for nm, n, vml, mb, nn in rows:
    L.append(f"| {nm} | {n} | {vml:.2f} | {mb:.4g} | {nn} |")
L.append(f"\n2. Segmentation voxels (nonzero) outside the brain mask: {100 * frac_seg_out:.2f}% "
         f"({int((seg_nz & ~mask).sum())} of {int(seg_nz.sum())}). Mask voxels that are unlabelled: {100 * frac_mask_unl:.2f}% "
         f"({int((mask & ~seg_nz).sum())} of {int(mask.sum())}); among analysed (mask & b0>0) voxels: {100 * frac_ok_unl:.2f}%.\n")
L.append(f"3. Intensity sanity (T2-weighted b0, expect ventricles/CSF > cortical GM > cerebral WM): "
         f"{med['ventricles/CSF']:.4g} > {med['cortical GM']:.4g} > {med['cerebral WM']:.4g} -> "
         f"{'PASS' if order_ok else 'FAIL'}.\n")
L.append("4. Left/right flip check (label 10 = left thalamus, 49 = right; after RAS reorientation index increases toward the subject's right, so left centroid index must be smaller): "
         + "; ".join(f"{k}: left10={v['left10_x']:.1f}, right49={v['right49_x']:.1f} -> {'OK' if v['ok'] else 'FLIPPED'}" for k, v in flip.items()) + ".\n")
L.append("5. Visual verdict (from viewing the PNGs):\n\n" + VERDICT + "\n")
(OUT / "README.md").write_text("\n".join(L), encoding="utf-8")

# console summary
print("slices DWI", SL_D, "T1seg", SL_T, "T1 center", SL_C, "z_ax", z_ax)
print("excluded b0<=0 frac", excl)
for k, v in CLIP.items():
    print(k, {a: round(b, 4) for a, b in v.items()})
for r in rows:
    print(r)
print("seg outside mask", frac_seg_out, "mask unlabelled", frac_mask_unl, frac_ok_unl, "order", order_ok)
print("flip", flip)
print("win raw", WIN_RAW, "bc", WIN_BC, "b0 win", b0_win)
