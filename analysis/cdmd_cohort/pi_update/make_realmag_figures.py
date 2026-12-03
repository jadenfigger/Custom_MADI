"""Part-real vs magnitude data: k_io and t_ex = (1 - v_i) / k_io per protocol arm (paired, sub-001..014, ses-01).

The same 14 subjects have both a part-real (phase-corrected, Gaussian noise) and a magnitude (Rician noise floor)
reconstruction; each was fitted separately with the same library, sigma_m and arms, and summarised over its own
inclusion mask. Regional medians come from make_tex_figures.madi_tex (cached CSVs).

Writes
  pi_update/figure_1_realmag.png      k_io, real vs magnitude side by side per arm (+ MADI II, NEXI on part-real)
  pi_update/figure_1_tex_realmag.png  t_ex, same layout
  pi_update/figure_realmag_ratio.png  per-subject magnitude / real ratio of k_io and t_ex, by region and arm
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_realmag_figures.py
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
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_model_boxstrips import ARMS, ARM_TICK, SPRINGER  # noqa: E402
from make_tex_figures import INK, MUTED, madi_tex, nexi_tex, panel, springer_tex  # noqa: E402

DX = 0.21  # half-spacing of the real / magnitude pair within an arm

# key: (column, axis label, log axis, y-limits, y ticks)
PARAMS = {
    "kio": ("med_kio", r"$k_{io}$ (s$^{-1}$)", False, (0, 85), [0, 20, 40, 60, 80]),
    "tex": ("med_tex", r"exchange time $t_{ex}$ (ms)", True, (0.3, 600), [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]),
}


def nexi_rie() -> dict:
    d = pd.read_csv(C.COHORT_DIR / "nexi_comparison/outputs/regional_fits.csv")
    d = d[(d.variant == "smex") & (d.ses == "ses-01")]
    return {r: (float(np.median(g.rie)), bool(g.tex_at_upper.mean() > 0.5)) for r, g in d.groupby("region")}


def pair(ax, x, y, color, filled, rng):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    ax.boxplot(y, positions=[x], widths=0.34, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=color if filled else "white", alpha=0.25 if filled else 1.0, edgecolor=color,
                             lw=1, linestyle="-" if filled else "--"),
               medianprops=dict(color=color, lw=2), whiskerprops=dict(color=color, lw=1),
               capprops=dict(color=color, lw=1))
    ax.scatter(x + rng.uniform(-0.07, 0.07, y.size), y, s=10, zorder=3, lw=0.8 if not filled else 0.4,
               color=color if filled else "white", edgecolor="white" if filled else color)


def fig_side_by_side(R, M, key):
    col, ylab, logy, ylim, yticks = PARAMS[key]
    rng = np.random.default_rng(1)
    x_sp = len(ARMS) + 0.4
    ticks = list(range(len(ARMS))) + [x_sp, x_sp + 1]
    labels = [ARM_TICK[a] for a in ARMS] + ["MADI II", "NEXI"]
    nexi = nexi_tex() if key == "tex" else nexi_rie()
    fig, axs = plt.subplots(3, 3, figsize=(9.8, 7.9), sharex=True, sharey=True)
    for ax, region in zip(axs.ravel(), C.REGION_NAMES):
        for i, arm in enumerate(ARMS):
            c = C.ARM_COLOR[arm]
            pair(ax, i - DX, R.loc[(R.region == region) & (R.arm == arm), col], c, True, rng)
            pair(ax, i + DX, M.loc[(M.region == region) & (M.arm == arm), col], c, False, rng)
        sp = springer_tex(region) if key == "tex" else SPRINGER.get(region, {}).get("kio")
        if sp is not None:
            ax.scatter(x_sp, sp, s=55, marker="D", color=INK, edgecolor="white", lw=0.8, zorder=4)
        if region in nexi:
            val, at_bound = nexi[region]
            marker = ("^" if key == "tex" else "v") if at_bound else "o"
            ax.scatter(x_sp + 1, val, s=60, marker=marker, facecolor="white", edgecolor=INK, lw=1.4, zorder=4)
        ax.axvline(len(ARMS) - 0.3, color="#d9d9d9", lw=0.8, zorder=0)
        panel(ax, region)
    for ax in axs[-1]:
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, ticks[-1] + 0.6)
    if logy:
        ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in yticks])
    for ax in axs[:, 0]:
        ax.set_ylabel(ylab)
    nexi_lab = "NEXI $t_{ex}$" if key == "tex" else "NEXI efflux rate"
    lim_lab = "NEXI lower limit (150 ms bound)" if key == "tex" else "NEXI upper limit"
    keys = [Patch(facecolor="#999999", alpha=0.35, edgecolor="#555555", label="part-real (left)"),
            Patch(facecolor="white", edgecolor="#555555", ls="--", label="magnitude (right)"),
            Line2D([], [], marker="D", ls="", color=INK, mec="white", ms=7, label="MADI II (Springer 2023)"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label=nexi_lab + " (part-real)"),
            Line2D([], [], marker="^" if key == "tex" else "v", ls="", mfc="white", mec=INK, mew=1.4, ms=7,
                   label=lim_lab)]
    fig.legend(handles=keys, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
               labelcolor=MUTED, handletextpad=0.4, columnspacing=1.2)
    what = r"$t_{ex} = (1 - v_i)/k_{io}$ per voxel" if key == "tex" else r"$k_{io}$ posterior mean per voxel"
    fig.text(0.5, 0.035, f"Same 14 subjects (sub-001..014, ses-01), fitted separately on part-real and magnitude data; "
             f"{what}, regional median.", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = HERE / ("figure_1_tex_realmag.png" if key == "tex" else "figure_1_realmag.png")
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_ratio(R, M):
    P = R.merge(M, on=["sub", "arm", "region"], suffixes=("_real", "_mag"))
    fig, axs = plt.subplots(2, 1, figsize=(10.2, 6.4), sharex=True)
    regions = C.REGION_NAMES
    offs = np.linspace(-0.32, 0.32, len(ARMS))
    for ax, key in zip(axs, ["kio", "tex"]):
        col = PARAMS[key][0]
        for j, region in enumerate(regions):
            for o, arm in zip(offs, ARMS):
                q = P[(P.region == region) & (P.arm == arm)]
                r = (q[f"{col}_mag"] / q[f"{col}_real"]).to_numpy(float)
                r = r[np.isfinite(r) & (r > 0)]
                lo, med, hi = np.percentile(r, [25, 50, 75])
                ax.vlines(j + o, lo, hi, color=C.ARM_COLOR[arm], lw=1.6, zorder=2)
                ax.scatter(j + o, med, s=26, color=C.ARM_COLOR[arm], edgecolor="white", lw=0.5, zorder=3)
            if j:
                ax.axvline(j - 0.5, color="#ececec", lw=0.8, zorder=0)
        ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.set_yscale("log")
        yt = [0.5, 0.7, 1, 1.4, 2] if key == "kio" else [0.5, 0.7, 1, 1.4, 2, 3]
        ax.set_ylim(0.45, 2.2 if key == "kio" else 3.4)
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{t:g}" for t in yt])
        ax.set_ylabel(("$k_{io}$" if key == "kio" else "$t_{ex}$") + "  magnitude / part-real")
        ax.grid(axis="y", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2)
    axs[-1].set_xticks(range(len(regions)))
    axs[-1].set_xticklabels([C.REGION_PRETTY[r] for r in regions], rotation=30, ha="right", rotation_mode="anchor")
    axs[-1].set_xlim(-0.6, len(regions) - 0.4)
    keys = [Line2D([], [], marker="o", ls="-", color=C.ARM_COLOR[a], mec="white", ms=6, label=ARM_TICK[a])
            for a in ARMS]
    fig.legend(handles=keys, loc="lower center", ncol=len(ARMS), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), labelcolor=MUTED)
    fig.text(0.5, 0.045, "Per-subject ratio of regional medians (sub-001..014, ses-01): dot = median, bar = IQR "
             "over subjects.  Below 1: magnitude data give a lower value.", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    out = HERE / "figure_realmag_ratio.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    R, M = madi_tex("real"), madi_tex("mag")
    fig_side_by_side(R, M, "kio")
    fig_side_by_side(R, M, "tex")
    fig_ratio(R, M)
    P = R.merge(M, on=["sub", "arm", "region"], suffixes=("_real", "_mag"))
    P = P[P.arm == "A8_all"]
    s = P.assign(kio=P.med_kio_mag / P.med_kio_real, tex=P.med_tex_mag / P.med_tex_real,
                 vi_real=P.med_vi_real, vi_mag=P.med_vi_mag).groupby("region")[["kio", "tex", "vi_real", "vi_mag"]].median()
    print("All 9 shells, median over subjects (mag/real ratios; v_i medians):")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
