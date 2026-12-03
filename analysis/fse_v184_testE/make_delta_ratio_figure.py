"""Single-slice rodent FSE-DWI: model-free S(D40)/S(D15) figure, mimicking Fig. 1 of the ISMRM abstract.

(A) protocol grid; (B) ratio maps at b = 1000, 2500, 4000, 6000 (in-mask, black tiles); (C) per-tissue-class
strip plot of the voxelwise ratio. Style constants/helpers copied from
analysis/cdmd_cohort/abstract/make_abstract_v3_figures.py (fig1) so this file stands alone.

Run from the repo root:
    PYTHONUTF8=1 python analysis/fse_v184_testE/make_delta_ratio_figure.py [--data corrected|nocorr] [--out-root <dir>]
Outputs in data/outputs/FSE-DWI_11-03-2026_v184_testE/figures/ :
    fig_delta_ratio.png/.pdf (corrected)  or  fig_delta_ratio_nocorr.png/.pdf (nocorr)
    delta_ratio_by_class.csv  (rows for the chosen data set are replaced, rows for the other are kept)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data/outputs/FSE-DWI_11-03-2026_v184_testE"      # default (as-acquired) output root
PREP, OUT = BASE / "prep", BASE / "figures"                       # re-pointed by --out-root in main()

# ---- style constants copied from the reference script -------------------------------------------------------
INK, INK2, GRID = "#111111", "#555555", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
CMAP = mcolors.LinearSegmentedColormap.from_list(   # = cortex_surface.CORTEX_CMAP
    "cortex", ["#2a0f24", "#5b4a78", "#9a98c4", "#22b14c", "#c8e021", "#ffd400", "#ff8c00", "#ff2a12"])

BS = [1000, 2500, 4000, 6000]
ROWS = [("Δ15 (4)", "#0072B2", (True, False)), ("Δ40 (4)", "#56B4E9", (False, True)),
        ("All (8)", "#333333", (True, True))]
CLASSES = [(1, "GM-like"), (3, "Intermediate"), (2, "WM-like")]
BSHADES = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]   # light (b=1000) -> dark (b=6000)
VMIN, VMAX = 0.6, 1.2
XC, YC = slice(25, 96), slice(35, 86)                      # brain crop (x, y)


def dark_colorbar(fig, rect, norm, label, ticks, fmt="{:g}", color=INK):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([fmt.format(t) for t in ticks], fontsize=7.5, color=color)
    cb.ax.tick_params(length=0, pad=1.5)
    cb.set_label(label, fontsize=8, color=color, labelpad=1.5)
    return cb


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p, dpi=220, facecolor="white")
        print("wrote", p)
    plt.close(fig)


def load(suffix):
    d15 = nib.load(PREP / f"fse_v184_testE_delta15_shellavg{suffix}.nii.gz").get_fdata()[:, :, 0, :]
    d40 = nib.load(PREP / f"fse_v184_testE_delta40_shellavg{suffix}.nii.gz").get_fdata()[:, :, 0, :]
    mask = nib.load(PREP / "brain_mask.nii.gz").get_fdata()[:, :, 0] > 0
    tc = np.rint(nib.load(PREP / "tissue_class.nii.gz").get_fdata()[:, :, 0]).astype(int)
    return d15, d40, mask, tc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["corrected", "nocorr"], default="corrected")
    ap.add_argument("--out-root", type=Path, default=BASE,
                    help="output root holding prep/ and figures/ (default: the as-acquired root)")
    args = ap.parse_args()
    global PREP, OUT
    PREP, OUT = args.out_root / "prep", args.out_root / "figures"
    suffix, stem = ("", "fig_delta_ratio") if args.data == "corrected" else ("_nocorr", "fig_delta_ratio_nocorr")
    d15, d40, mask, tc = load(suffix)
    n0 = int(mask.sum())
    mask &= (d15[..., 1:] > 0).all(-1) & (d40[..., 1:] > 0).all(-1)
    print(f"data={args.data}  mask voxels={n0}  (with all shell signals > 0: {int(mask.sum())})")
    R = {b: np.where(mask, d40[..., i + 1] / np.where(d15[..., i + 1] > 0, d15[..., i + 1], np.nan), np.nan)
         for i, b in enumerate(BS)}
    for b in BS:
        v = R[b][mask]
        p2, p98 = np.percentile(v, [2, 98])
        print(f"  b={b}: in-mask ratio 2nd/98th pct = {p2:.3f} / {p98:.3f}  (median {np.median(v):.3f}; "
              f"display range {VMIN}-{VMAX})")
    n_csf = int(((tc == 4) & mask).sum())
    print(f"  excluded CSF-like class (code 4) from panel C and class rows: n = {n_csf}")

    # ---- table ---------------------------------------------------------------------------------------------
    rows = []
    for name, sel in [(nm, mask & (tc == code)) for code, nm in CLASSES] + [("whole mask", mask)]:
        for b in BS:
            v = R[b][sel]
            q25, med, q75 = np.percentile(v, [25, 50, 75])
            rows.append(dict(data=args.data, **{"class": name}, b=b, n=int(v.size), median=med, q25=q25, q75=q75))
    tab = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / "delta_ratio_by_class.csv"
    if csv.exists():
        old = pd.read_csv(csv)
        tab = pd.concat([old[old.data != args.data], tab], ignore_index=True)
        tab["data"] = pd.Categorical(tab["data"], ["corrected", "nocorr"])
        tab = tab.sort_values("data", kind="stable")
    tab.to_csv(csv, index=False, float_format="%.5f")
    print("wrote", csv)
    print(tab[tab.data == args.data].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- figure --------------------------------------------------------------------------------------------
    fig = plt.figure(figsize=(12.4, 4.25))
    # (A) protocol grid
    a = fig.add_axes([0.075, 0.12, 0.25, 0.74])
    nr = len(ROWS)
    for r, (lab, col, used) in enumerate(ROWS):
        y = nr - 1 - r
        for gi in range(2):
            for k in range(4):
                xo = gi * 4 + k + (0.6 if gi == 1 else 0)
                a.add_patch(Rectangle((xo + 0.08, y + 0.12), 0.84, 0.76, facecolor=col if used[gi] else "#f0efeb",
                                      edgecolor="white", lw=1.4))
        a.text(-0.25, y + 0.5, lab, ha="right", va="center", fontsize=8.5, color=INK)
    for gi in range(2):
        for k, bb in enumerate(BS):
            a.text(gi * 4 + k + (0.6 if gi == 1 else 0) + 0.5, -0.12, f"{bb}", ha="center", va="top", fontsize=7,
                   color=INK2, rotation=90)
    a.text(2.0, nr + 0.12, "Δ = 15 ms", ha="center", va="bottom", fontsize=8.5)
    a.text(6.6, nr + 0.12, "Δ = 40 ms", ha="center", va="bottom", fontsize=8.5)
    a.text(4.3, -1.25, "b (s/mm²)", ha="center", va="top", fontsize=8, color=INK2)
    a.axhline(1.0, color=INK2, lw=0.6, ls=(0, (2, 2)))       # dotted separator before "All"
    a.set_xlim(-0.1, 8.7)
    a.set_ylim(-1.3, nr + 0.6)
    a.axis("off")
    fig.text(0.005, 0.95, "A", fontsize=13, fontweight="bold")

    # (B) ratio maps, 2x2 black tiles
    norm = Normalize(VMIN, VMAX)
    x0, y0, W, H = 0.345, 0.08, 0.34, 0.84
    fig.patches.append(Rectangle((x0 - 0.008, y0), W + 0.016, H, transform=fig.transFigure, facecolor="black",
                                 edgecolor="none", zorder=-1))
    nx, ny = XC.stop - XC.start, YC.stop - YC.start
    fw, fh = fig.get_size_inches()
    th = 0.285                                          # tile height (fig frac)
    tw = th * fh / fw * nx / ny                         # tile width for square pixels
    gapx = (W - 2 * tw) / 3
    b0 = d15[..., 0]                                    # shared mean b0 (identical in both files)
    for i, b in enumerate(BS):
        r, c = divmod(i, 2)
        ax = fig.add_axes([x0 + gapx + c * (tw + gapx), 0.585 - r * (th + 0.01), tw, th])
        ax.set_facecolor("black")
        ax.imshow(b0[XC, YC].T, origin="lower", cmap="gray", vmin=0, vmax=3.0 * np.nanmax(b0[mask]),
                  interpolation="nearest")
        ax.imshow(np.ma.masked_invalid(R[b][XC, YC].T), origin="lower", cmap=CMAP, norm=norm,
                  interpolation="nearest")
        ax.axis("off")
        ax.text(0.02, 0.97, f"b = {b}", transform=ax.transAxes, color="white", fontsize=9, fontweight="bold",
                va="top")
    dark_colorbar(fig, [x0 + 0.07, 0.19, W - 0.14, 0.022], norm, "S(Δ40) / S(Δ15)",
                  [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], fmt="{:.1f}", color="white")
    fig.text(x0 + W / 2, 0.885, "single slice, in vivo", color="#cfcfcf", fontsize=8, ha="center")
    fig.text(0.335, 0.95, "B", fontsize=13, fontweight="bold")

    # (C) strip plot per tissue class
    c = fig.add_axes([0.735, 0.2, 0.255, 0.68])
    rng = np.random.default_rng(3)
    allv, ncls = [], {}
    c.axvspan(len(CLASSES) - 1.5, len(CLASSES) - 0.5, color="#f3f3f1", zorder=0, lw=0)
    for i, (code, nm) in enumerate(CLASSES):
        sel = mask & (tc == code)
        ncls[nm] = int(sel.sum())
        for k, (b, col) in enumerate(zip(BS, BSHADES)):
            y = R[b][sel]
            allv.append(y)
            xx = i + (k - 1.5) * 0.2
            c.scatter(xx + rng.uniform(-0.07, 0.07, y.size), y, s=4, color=col, alpha=0.35, linewidths=0, zorder=3)
            c.hlines(np.median(y), xx - 0.09, xx + 0.09, color="black", lw=1.6, zorder=4)
    allv = np.concatenate(allv)
    p2, p98 = np.percentile(allv, [2, 98])
    lo = np.floor((p2 - 0.01) / 0.05) * 0.05
    hi = np.ceil((p98 + 0.01) / 0.05) * 0.05
    print(f"  strip plot: plotted-point 2nd/98th pct = {p2:.3f} / {p98:.3f}; y-limits set to {lo:.2f} - {hi:.2f}"
          f"  (n per class: {ncls})")
    c.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    c.set_ylim(lo, hi)
    c.set_xticks(range(len(CLASSES)), [nm for _, nm in CLASSES], fontsize=7.8, rotation=30, ha="right",
                 rotation_mode="anchor")
    c.set_xlim(-0.6, len(CLASSES) - 0.4)
    c.tick_params(axis="x", length=0)
    c.set_ylabel("S(Δ40) / S(Δ15), voxel")
    c.grid(axis="y", color=GRID, lw=0.6)
    c.set_axisbelow(True)
    c.legend(handles=[Line2D([], [], marker="o", ls="", color=col, label=f"b = {b}") for b, col in zip(BS, BSHADES)],
             frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=7.8,
             loc="lower left")
    c.set_title("voxels within class (n = " + ", ".join(str(ncls[nm]) for _, nm in CLASSES) + ")", fontsize=8.5,
                color=INK2, pad=4)
    fig.text(0.70, 0.95, "C", fontsize=13, fontweight="bold")
    save(fig, stem)


if __name__ == "__main__":
    main()
