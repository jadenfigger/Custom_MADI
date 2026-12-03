"""Figure 4: echo-time / T2 arm (amplitude profiled).  Reads only tables; recomputes all plotted summaries.

    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/make_fig4.py
Writes figures/fig4_te_t2_arm.{png,pdf}.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
T, FIGS = HERE / "tables", HERE / "figures"
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6,
                     "legend.frameon": False, "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})

SET = list(CFG["te_arm"]["settings"])
LAB = {"control_equal_T2": "control\nT2ᵢ = T2ₑ\n= 70 ms", "T2_neurite_longer": "T2ᵢ 90\n> T2ₑ 60",
       "T2_neurite_shorter": "T2ᵢ 60\n< T2ₑ 90", "CSF_5pct": "CSF\n5%", "CSF_15pct": "CSF\n15%"}
COL = {"control_equal_T2": "#9a9a9a", "T2_neurite_longer": "#2a78d6", "T2_neurite_shorter": "#eb6834",
       "CSF_5pct": "#1baf7a", "CSF_15pct": "#eda100"}

R = pd.read_csv(T / "te_arm_pairs.csv")
R = R[R.amp_mode == "a_profiled"]
E = pd.read_csv(T / "te_arm_exploratory_post_hoc.csv")
H = pd.read_csv(T / "human_reference.csv")
H = H[H.amp_mode == "a_profiled"]
HT = pd.read_csv(T / "human_transfer_residuals.csv")
HT = HT[(HT.amp_mode == "a_profiled") & (HT.direction == "CDMD->C2")]
h_adiff = (H.a_C2 - H.a_CDMD).to_numpy()
h_long = HT[HT.shell.str.startswith("long")].groupby("c2_subject").resid_sigma_m.mean().to_numpy()
h_short = HT[HT.shell.str.startswith("short")].groupby("c2_subject").resid_sigma_m.mean().to_numpy()


def jit(i):
    return (((int(i) * 37) % 17) / 16.0 - 0.5) * 0.36


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def strip(ax, col, hband, ylab, title, letter, extra=None):
    style(ax)
    ax.axhspan(hband.min(), hband.max(), color="#d9d9d6", alpha=0.7, lw=0, zorder=0)
    for k, s in enumerate(SET):
        g = R[R.setting == s]
        x = k + g.tissue_id.map(jit).to_numpy()
        z = (g.tex >= 1e6).to_numpy()
        ax.scatter(x[~z], g[col].to_numpy()[~z], s=14, color=COL[s], alpha=0.55, lw=0, zorder=2)
        ax.scatter(x[z], g[col].to_numpy()[z], s=22, facecolors=COL[s], edgecolors="#222222", lw=0.6, zorder=3)
        med = float(g[col].median())
        ax.plot([k - 0.3, k + 0.3], [med, med], color="#222222", lw=1.6, zorder=4)
        print(f"fig4 {letter} {s}: median {col} = {med:.3f}")
    ticks = [LAB[s] for s in SET]
    if extra is not None:
        for j, ((ti, te), g) in enumerate(extra.groupby(["T2_i", "T2_e"], sort=False)):
            k = len(SET) + j
            ax.scatter(k + g.tissue_id.map(jit), g.a_diff_C2_minus_CDMD, s=22, facecolors="white",
                       edgecolors="#555555", lw=0.8, zorder=3)
            ax.plot([k - 0.3, k + 0.3], [g.a_diff_C2_minus_CDMD.median()] * 2, color="#222222", lw=1.6)
            ticks.append(f"post hoc\nT2ᵢ {ti:g}\nT2ₑ {te:g}")
        ax.axvline(len(SET) - 0.5, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xticks(range(len(ticks)))
    ax.set_xticklabels(ticks, fontsize=7.5)
    ax.set_ylabel(ylab)
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                fontweight="bold", fontsize=10)
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points", fontsize=9)


fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.45, 1, 1]))
fig.subplots_adjust(left=0.05, right=0.99, bottom=0.3, top=0.9, wspace=0.25)
strip(axs[0], "a_diff_C2_minus_CDMD", h_adiff, "profiled amplitude, C2 − CDMD",
      "Amplitude asymmetry (human ≈ −0.15)", "A", extra=E)
axs[0].axhline(0, color="#555555", lw=0.7)
strip(axs[1], "mean_res_long_CDMDtoC2", h_long, "mean long-Δ residual, CDMD→C2 (σ_m)",
      "Transfer residual, long-Δ block", "B")
axs[1].axhline(0, color="#555555", lw=0.7)
strip(axs[2], "V_ratio", (H.V_C2 / H.V_CDMD).to_numpy(), "V(C2)/V(CDMD)", "Volume ratio", "C")
axs[2].set_ylim(0.4, 0.8)
handles = [Patch(color="#d9d9d6", alpha=0.7, label="human range (CDMD + C2 sub-02 / sub-03, a profiled)"),
           Line2D([], [], color="#222222", lw=1.6, label="median over 72 tissues"),
           Line2D([], [], marker="o", ls="", mfc="#9a9a9a", mec="#222222", label="no-exchange tissues (T2 weighting exact)"),
           Line2D([], [], marker="o", ls="", mfc="#9a9a9a", mec="none", alpha=0.55, label="exchanging tissues (approximate)"),
           Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", label="post hoc extremes (no-exchange only)")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.text(0.05, 0.955, "Echo time CDMD 77 ms, C2 53 ms; signals normalised by b = 0 at the same TE; amplitude profiled in 0.80–1.25",
         fontsize=8.5, style="italic")
FIGS.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIGS / f"fig4_te_t2_arm.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("human a_diff", np.round(h_adiff, 3), "human long", np.round(h_long, 3), "human short", np.round(h_short, 3))
