"""All MADI parameters x three key regions in one figure: protocol comparison (part-real, sub-001..014, ses-01, Bayes).

Rows: k_io, t_ex = (1 - v_i) / k_io, rho, V, v_i.  Columns: cortical GM, cerebral WM, putamen.  Each panel: one
box/strip per protocol arm (points = subjects' regional medians). Each row shares its y-axis across the three regions.
t_ex and the other regional medians come from make_tex_figures.madi_tex (voxelwise medians, same inclusion mask as
outputs/region_medians.csv); rho is in 10^6 cells/uL.

Writes pi_update/figure_region_param_grid.png.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_region_param_grid.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_model_boxstrips import ARMS, ARM_TICK, draw_group  # noqa: E402
from make_tex_figures import INK, MUTED, madi_tex  # noqa: E402

REGIONS = ["cortical_GM", "cerebral_WM", "putamen"]
# key: (column, axis label, log axis, y ticks)
ROWS = {
    "kio": ("med_kio", r"$k_{io}$ (s$^{-1}$)", False, [0, 20, 40, 60, 80]),
    "tex": ("med_tex", r"$t_{ex}$ (ms)", True, [1, 2, 5, 10, 20, 50]),
    "rho": ("med_rho", r"$\rho$ (10$^6$ cells/µL)", True, [1, 2, 3, 5]),
    "V": ("med_V", r"$V$ (pL)", True, [0.2, 0.3, 0.5, 1]),
    "vi": ("med_vi", r"$v_i$", False, [0.4, 0.6, 0.8, 1.0]),
}
YLIM = {"kio": (0, 85), "tex": (0.9, 40), "rho": (0.85, 5.0), "V": (0.18, 1.4), "vi": (0.4, 1.0)}


def data() -> pd.DataFrame:
    T = madi_tex("real")[["sub", "arm", "region", "med_tex", "med_kio", "med_vi"]]
    L = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    L = L[(L.part == "real") & (L.ses == "ses-01") & (L.method == "bayes") & L.arm.isin(ARMS)]
    return T.merge(L[["sub", "arm", "region", "med_rho", "med_V"]], on=["sub", "arm", "region"], how="left")


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    D = data()
    n_sub = D["sub"].nunique()
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(len(ROWS), len(REGIONS), figsize=(8.6, 11.0), sharex=True, sharey="row")
    for r, (key, (col, ylab, logy, yticks)) in enumerate(ROWS.items()):
        for c, region in enumerate(REGIONS):
            ax = axs[r, c]
            dr = D[D.region == region]
            for i, arm in enumerate(ARMS):
                y = dr.loc[dr.arm == arm, col]
                draw_group(ax, i, y, np.zeros(len(y)), C.ARM_COLOR[arm], rng)
            for xv in (1.5, 3.5):  # single-delta | mixed | all 9
                ax.axvline(xv, color="#e3e3e3", lw=0.8, zorder=0)
            ax.grid(axis="y", color="#ececec", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(length=2)
            if r == 0:
                ax.set_title(C.REGION_PRETTY[region], fontsize=10.5, pad=6)
            if c == 0:
                ax.set_ylabel(ylab)
        ax = axs[r, 0]
        if logy:
            ax.set_yscale("log")
        ax.set_ylim(*YLIM[key])
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{t:g}" for t in yticks])
    for ax in axs[-1]:
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([ARM_TICK[a] for a in ARMS], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    fig.text(0.5, 0.005, f"Part-real data, {n_sub} subjects (ses-01); points are subjects' regional medians.  "
             r"$t_{ex} = (1 - v_i)/k_{io}$ per voxel.  Each row shares its y-axis.",
             ha="center", va="bottom", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    out = HERE / "figure_region_param_grid.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)
    # range check: any subject value outside the fixed y-limits would be clipped
    for key, (col, *_rest) in ROWS.items():
        v = D.loc[D.region.isin(REGIONS), col]
        lo, hi = YLIM[key]
        print(f"  {key}: data {v.min():.3g}-{v.max():.3g}, axis {lo}-{hi}", "CLIPPED" if (v.min() < lo or v.max() > hi) else "")


if __name__ == "__main__":
    main()
