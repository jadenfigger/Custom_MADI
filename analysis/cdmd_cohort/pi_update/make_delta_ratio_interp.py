"""Model-free S(Delta49) / S(Delta19) at matched b, three b-values, from nexi_comparison/outputs/delta_ratio.csv.

b = 2300 and 4250: Delta49 measured, Delta19 interpolated (between its 1500/2400 and 3450/4750 shells).
b = 6000:          Delta19 measured, Delta49 interpolated (between its 4250 and 6750 shells; the widest gap).
Interpolation (delta_ratio.py): per subject and region, the region-mean S/S0 of the interpolated Delta is
interpolated in log S along b with a shape-preserving PCHIP through that Delta's shells (b >= 1500), then
exponentiated; no extrapolation. Grey marks: the same median with linear interpolation of log S, as a sensitivity
check. 14 part-real subjects, ses-01.

Writes pi_update/figure_delta_ratio_interp.png.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_delta_ratio_interp.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_delta_ratio_nointerp import DOT, GRID, INK, MUTED, SHORT  # noqa: E402

B = [(2300, "Δ19 interpolated (1500–2400), Δ49 measured"),
     (4250, "Δ19 interpolated (3450–4750), Δ49 measured"),
     (6000, "Δ49 interpolated (4250–6750), Δ19 measured")]
SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]


def main():
    D = pd.read_csv(C.COHORT_DIR / "nexi_comparison/outputs/delta_ratio.csv")
    D = D[(D.ses == "ses-01") & D["sub"].isin(SUBS) & D.b.isin([b for b, _ in B])]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    order = D[D.b == 4250].groupby("region").regmean.median().sort_values().index.tolist()  # same order everywhere
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.3), sharey=True)
    rng = np.random.default_rng(3)
    for ax, (b, how) in zip(axs, B):
        P = D[D.b == b]
        for i, r in enumerate(order):
            q = P[P.region == r]
            y = q.regmean.to_numpy(float)
            ax.scatter(i + rng.uniform(-0.15, 0.15, y.size), y, s=14, color=DOT, edgecolor="white", lw=0.5, zorder=3)
            ax.hlines(np.median(y), i - 0.3, i + 0.3, color=INK, lw=1.8, zorder=4)
            ax.scatter(i + 0.36, np.median(q.regmean_linear), s=22, marker="x", color="#9a9a9a", lw=1.1, zorder=4)
        ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.set_xticks(range(len(order)), [SHORT[r] for r in order], rotation=35, ha="right", rotation_mode="anchor",
                      fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"b = {b} s/mm²", fontsize=10, color=INK, pad=14)
        ax.text(0.5, 1.01, how, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8, color=MUTED)
    axs[0].set_ylabel("S(Δ49) / S(Δ19) at matched b  (region-mean S/S$_0$)")
    lo = min(0.8, D.regmean.min() - 0.01)
    hi = max(1.06, D.regmean.max() + 0.01)
    axs[0].set_ylim(lo, hi)
    keys = [Line2D([], [], marker="o", ls="", color=DOT, mec="white", ms=5, label="subjects (PCHIP in log S)"),
            Line2D([], [], color=INK, lw=1.8, label="median"),
            Line2D([], [], marker="x", ls="", color="#9a9a9a", mew=1.1, ms=6, label="median, linear interpolation")]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.03),
               labelcolor=MUTED)
    fig.text(0.5, 0.005, "14 part-real subjects (ses-01).  Below 1: less signal at the longer diffusion time "
             "(exchange-like); above 1: restriction-like.", ha="center", va="bottom", fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    out = HERE / "figure_delta_ratio_interp.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
