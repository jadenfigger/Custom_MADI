"""Figures for the sphere+exchange comparison -> figures/kio_models_paired.png, figures/profiles.png.

kio_models_paired.png  per region, cohort medians of MADI k_io, sphere+exchange k_io, NEXI and SANDIX (1-f)/t_ex
profiles.png           median (IQR) rms x1e3 across sessions vs exchange rate, 9 / 11 shells x 4 profiled regions

Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/sphere_exchange_comparison/make_figures.py [--force]
Style follows analysis/cdmd_cohort/pi_update/make_kio_nexi_figures.py.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = HERE / "figures"
REGIONS = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex", "thalamus",
           "cerebral_WM", "cerebellar_WM", "brainstem"]
PROF_REGIONS = ["cortical_GM", "caudate", "cerebellar_cortex", "cerebral_WM"]

BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7b4fb3"
INK, INK2 = "#0b0b0b", "#52514e"
SHORT = {"cortical_GM": "Cortex", "caudate": "Caudate", "putamen": "Putamen", "hippocampus": "Hippocampus",
         "cerebellar_cortex": "Cereb. cortex", "thalamus": "Thalamus", "cerebral_WM": "White matter",
         "cerebellar_WM": "Cereb. WM", "brainstem": "Brainstem"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})
TICKS = [1, 3, 10, 30, 100, 300, 1000]


def fig_paired(df, path):
    rows = []
    for r in REGIONS:
        g = lambda v: df[(df.variant == v) & (df.region == r)]
        sx, sm, sa = g("sx"), g("smex"), g("sandix")
        rows.append(dict(region=r, madi=sx.madi_kio.median(), sx=sx.kio.median(),
                         nexi=sm.rie.median(), nexi_b=(sm.tex >= 149.8).mean() > 0.5,
                         sand=sa.rie.median(), sand_b=(sa.tex <= 1.001).mean() > 0.5))
    med = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    y = np.arange(len(med))[::-1]
    for yi, r in zip(y, med.itertuples()):
        vals = [r.madi, r.sx, r.nexi, r.sand]
        ax.plot([min(vals), max(vals)], [yi, yi], color="#c9c8c3", lw=1.2, zorder=1)
        ax.scatter(r.madi, yi, s=46, color=BLUE, zorder=2.5, edgecolors="white", linewidths=0.5)
        ax.scatter(r.sx, yi, s=32, color=AQUA, zorder=3, edgecolors="white", linewidths=0.5)
        ax.scatter(r.nexi, yi, s=32, color="white" if r.nexi_b else ORANGE, edgecolors=ORANGE,
                   linewidths=1.3, zorder=3)
        ax.scatter(r.sand, yi, s=32, color="white" if r.sand_b else PURPLE, edgecolors=PURPLE,
                   linewidths=1.3, zorder=3)
        if r.nexi_b:      # upper limit: arrow points left
            ax.annotate("", xy=(r.nexi * 0.62, yi), xytext=(r.nexi * 0.93, yi),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9, mutation_scale=7))
        if r.sand_b:      # lower limit: arrow points right
            ax.annotate("", xy=(r.sand * 1.6, yi), xytext=(r.sand * 1.08, yi),
                        arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=0.9, mutation_scale=7))
    ax.set_xscale("log")
    ax.set_xlim(0.7, 1000)
    ax.set_xticks(TICKS, [str(t) for t in TICKS])
    ax.set_yticks(y, [SHORT[r] for r in med.region], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("rate (s$^{-1}$)")
    ax.scatter([], [], s=32, color=BLUE, label="MADI $k_{io}$")
    ax.scatter([], [], s=32, color=AQUA, label="sphere + exchange $k_{io}$")
    ax.scatter([], [], s=32, color=ORANGE, label="NEXI (1−f)/t$_{ex}$")
    ax.scatter([], [], s=32, color=PURPLE, label="SANDIX (1−f)/t$_{ex}$")
    # legend sits above the axes (lower right would cover the brainstem SANDIX point)
    ax.legend(loc="lower center", frameon=False, fontsize=7.5, handletextpad=0.3, ncol=2, columnspacing=1.2,
              labelspacing=0.3, bbox_to_anchor=(0.45, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return med


def fig_profiles(prof, path):
    fig, axes = plt.subplots(2, 4, figsize=(9.0, 4.6), sharey="row")
    for i, sh in enumerate([9, 11]):
        for j, r in enumerate(PROF_REGIONS):
            ax = axes[i, j]
            P = prof[(prof.region == r) & (prof.shells == sh)]
            for mod, col, lab in [("sx", AQUA, "sphere + exchange ($k_{io}$)"),
                                  ("smex", ORANGE, "NEXI (1−f)/t$_{ex}$"),
                                  ("sandix", PURPLE, "SANDIX (1−f)/t$_{ex}$")]:
                G = P[P.model == mod].groupby("x").rms
                x = np.array(sorted(G.groups.keys()), float)
                med = G.median().loc[x].to_numpy() * 1e3
                lo = G.quantile(0.25).loc[x].to_numpy() * 1e3
                hi = G.quantile(0.75).loc[x].to_numpy() * 1e3
                # NEXI/SANDIX: profiled over t_ex; plotted at the session-median efflux rate (1-f)/t_ex implied by
                # the re-fitted f at that t_ex, the same rate definition as the paired figure
                xr = x.copy() if mod == "sx" else P[P.model == mod].groupby("x").rie.median().loc[x].to_numpy()
                if mod == "sx":
                    xr[xr == 0] = 1.0                      # k_io = 0 shown at x = 1
                else:
                    xr = xr[::-1]; med, lo, hi = med[::-1], lo[::-1], hi[::-1]
                k0 = (mod == "sx")
                sl = slice(1, None) if k0 else slice(None)  # sx line starts at k_io = 5
                ax.fill_between(xr[sl], lo[sl], hi[sl], color=col, alpha=0.15, lw=0)
                ax.plot(xr[sl], med[sl], color=col, lw=1.5, label=lab)
                if k0:
                    ax.errorbar([1.0], [med[0]], yerr=[[med[0] - lo[0]], [hi[0] - med[0]]], color=col, lw=0.8,
                                capsize=0, zorder=3)
                    ax.scatter([1.0], [med[0]], s=22, facecolor="white", edgecolor=col, linewidths=1.2, zorder=4)
                k = int(np.argmin(med))
                ax.scatter(xr[k], med[k], s=26, color=col, edgecolors="white", linewidths=0.6, zorder=5)
            ax.set_xscale("log")
            ax.set_xlim(0.7, 1300)
            ax.set_xticks(TICKS, [str(t) for t in TICKS], fontsize=7)
            ax.set_ylim(0, 25)
            if i == 0:
                ax.set_title(SHORT[r], fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{sh} shells\nrms $\\times10^3$")
            if i == 1:
                ax.set_xlabel("exchange rate (s$^{-1}$)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.07, "Bands: IQR across 14 sessions; dots: median-profile minimum. Sphere+exchange $k_{io}=0$ "
             "(open marker) is placed at x = 1. NEXI/SANDIX are profiled over t$_{ex}$ (1–150 ms) and placed at the "
             "median (1−f)/t$_{ex}$ of the re-fitted f.", ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    outs = [FIG / "kio_models_paired.png", FIG / "profiles.png"]
    for p in outs:
        if p.exists() and not args.force:
            sys.exit(f"{p} exists; pass --force to overwrite")
    FIG.mkdir(exist_ok=True)
    df = pd.read_csv(OUT / "regional_fits.csv")
    prof = pd.read_csv(OUT / "profiles.csv")
    med = fig_paired(df, outs[0])
    print(med.round(2).to_string())
    fig_profiles(prof, outs[1])
    print("wrote", *outs, sep="\n  ")


if __name__ == "__main__":
    main()
