"""Three candidate figures comparing MADI k_io with NEXI exchange (part-real ses-01, 14 subjects).

kio_nexi_A_scatter.png     per-subject region points + region medians: NEXI efflux rate r_ie vs MADI k_io
kio_nexi_B_paired.png      per region, MADI k_io and NEXI rates on one shared log axis
kio_nexi_C_profile.png     regional profiles normalised to cortex: MADI k_io, NEXI r_ie, model-free deficit

Inputs: analysis/cdmd_cohort/nexi_comparison/outputs/{regional_fits.csv, delta_ratio.csv} (SMEX region-mean fits).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_kio_nexi_figures.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NX = HERE.parent / "nexi_comparison/outputs"
SUBS = [f"sub-{n:03d}" for n in range(1, 15)]
TEX_MAX = 150.0  # ms, NEXI fit bound

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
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


def load():
    f = pd.read_csv(NX / "regional_fits.csv")
    f = f[(f.variant == "smex") & (f.ses == "ses-01") & (f["sub"].isin(SUBS))].copy()
    f["inv_tex"] = 1000.0 / f["tex"]
    d = pd.read_csv(NX / "delta_ratio.csv")
    d = d[(d.ses == "ses-01") & (d["sub"].isin(SUBS)) & (d.b == 4250)][["sub", "region", "regmean"]]
    f = f.merge(d, on=["sub", "region"], how="left")
    f["deficit"] = 1.0 - f["regmean"]
    med = f.groupby("region").agg(kio=("kio_madi_median", "median"), rie=("rie", "median"),
                                  inv_tex=("inv_tex", "median"), deficit=("deficit", "median"),
                                  bound=("tex_at_upper", "mean")).reset_index()
    med["bound"] = med["bound"] > 0.5          # most sessions at the 150 ms bound -> NEXI rate is an upper limit
    med = med.sort_values("kio", ascending=False).reset_index(drop=True)
    return f, med


def fig_scatter(f, med):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.scatter(f["rie"], f["kio_madi_median"], s=7, color=BLUE, alpha=0.18, linewidths=0, zorder=2)
    for _, r in med.iterrows():
        ax.scatter(r.rie, r.kio, s=34, zorder=4, color="white" if r.bound else BLUE,
                   edgecolors=BLUE, linewidths=1.3)
        off = {"cerebellar_WM": (-6, 7, "right"), "brainstem": (5, -8, "left")}.get(r.region, (6, 0, "left"))
        ax.annotate(SHORT[r.region], (r.rie, r.kio), xytext=off[:2], textcoords="offset points",
                    fontsize=7, color=INK2, va="center", ha=off[2])
    x = np.linspace(0, 12, 50)
    ax.plot(x, x, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(11.8, 13.5, "y = x", fontsize=7, color=INK2, ha="right")
    ax.set_xlim(0, 13); ax.set_ylim(0, 80)
    ax.set_xlabel("NEXI efflux rate  (1−f)/t$_{ex}$  (s$^{-1}$)")
    ax.set_ylabel("MADI $k_{io}$  (s$^{-1}$)")
    fig.savefig(HERE / "kio_nexi_A_scatter.png")
    plt.close(fig)


def fig_paired(f, med):
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    y = np.arange(len(med))[::-1]
    for yi, (_, r) in zip(y, med.iterrows()):
        ax.plot([r.rie, r.kio], [yi, yi], color="#c9c8c3", lw=1.2, zorder=1)
        ax.scatter(r.kio, yi, s=36, color=BLUE, zorder=3, edgecolors="white", linewidths=0.5)
        ax.scatter(r.rie, yi, s=36, color="white" if r.bound else ORANGE, edgecolors=ORANGE,
                   linewidths=1.3, zorder=3)
        if r.bound:
            ax.annotate("", xy=(r.rie * 0.62, yi), xytext=(r.rie * 0.93, yi),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9, mutation_scale=7))
    ax.set_xscale("log")
    ax.set_xlim(0.7, 110)
    ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.set_yticks(y, [SHORT[r] for r in med.region], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("rate (s$^{-1}$)")
    ax.scatter([], [], s=36, color=BLUE, label="MADI $k_{io}$")
    ax.scatter([], [], s=36, color=ORANGE, label="NEXI (1−f)/t$_{ex}$")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, handletextpad=0.3)
    fig.savefig(HERE / "kio_nexi_B_paired.png")
    plt.close(fig)


def fig_profile(f, med):
    ref = med.set_index("region").loc["cortical_GM"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(med))
    series = [("kio", BLUE, "MADI $k_{io}$"), ("rie", ORANGE, "NEXI (1−f)/t$_{ex}$"),
              ("deficit", AQUA, "1 − S(Δ49)/S(Δ19)")]
    for k, (col, c, lab) in enumerate(series):
        v = med[col].to_numpy() / ref[col]
        off = (k - 1) * 0.08
        ax.plot(x + off, v, color=c, lw=1.6, zorder=2, label=lab)
        for xi, vi, b in zip(x + off, v, med["bound"]):
            hollow = (col == "rie" and b)
            ax.scatter(xi, vi, s=26, zorder=3, color="white" if hollow else c, edgecolors=c,
                       linewidths=1.2 if hollow else 0.5)
    lab = {**{r: SHORT[r].replace(" ", "\n") for r in med.region}, "hippocampus": "Hippo-\ncampus"}
    ax.set_xticks(x, [lab[r] for r in med.region], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("relative to cortex")
    ax.set_ylim(-0.05, 1.35)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=7.5, ncol=3,
              handlelength=1.4, columnspacing=1.2, borderaxespad=0.2)
    fig.savefig(HERE / "kio_nexi_C_profile.png")
    plt.close(fig)


if __name__ == "__main__":
    f, med = load()
    print(med.round(3).to_string())
    print("ratio kio/rie (non-bound):", (med.loc[~med.bound, "kio"] / med.loc[~med.bound, "rie"]).round(2).tolist())
    fig_scatter(f, med); fig_paired(f, med); fig_profile(f, med)
