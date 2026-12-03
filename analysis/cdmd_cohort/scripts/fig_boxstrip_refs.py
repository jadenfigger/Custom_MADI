"""Minimal cohort box/strip figures with literature reference points.

Part-real subjects only (sub-001..014, ses-01, Bayes), one box per arm, plus two reference columns:
  MADI II = Springer et al. 2023, NMR Biomed 36:e4782, Table 2 (one subject; cortex, WM, thalamus,
            putamen, right caudate). v_i = product of the printed rho and V medians (derived).
            The caudate row's rho (printed 0.11e6) is internally inconsistent, so caudate rho and v_i are omitted.
  NEXI    = efflux rate r_ie = (1 - f) / t_ex from region-mean SMEX fits on the same 14 sessions
            (nexi_comparison/outputs/regional_fits.csv, variant "smex"); k_io figure only.
            Regions where t_ex sits at its 150 ms bound in most sessions are upper limits (down triangle).

Writes figures/boxstrip_refs_{kio,rho,V,vi}.png.  Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/scripts/fig_boxstrip_refs.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np
import pandas as pd

import common as C

ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
ARM_TICK = {"A1_D19": "Δ19", "A2_D49": "Δ49", "A3_mixA": "Mix A", "A4_mixB": "Mix B", "A8_all": "All 9"}

# key: (title, axis label, column, scale, log axis, shared y-limits, y ticks)
PARAMS = {
    "kio": ("Water exchange rate", r"$k_{io}$ (s$^{-1}$)", "med_kio", 1.0, False, (0, 82), [0, 20, 40, 60, 80]),
    "rho": ("Cell density", r"$\rho$ (10$^6$ cells/µL)", "med_rho", 1.0, True, (0.08, 6.5), [0.1, 0.2, 0.5, 1, 2, 5]),
    "V": ("Cell volume", r"$V$ (pL)", "med_V", 1.0, True, (0.15, 8.5), [0.2, 0.5, 1, 2, 5]),
    "vi": ("Intracellular volume fraction", r"$v_i$", "med_vi", 1.0, False, (0.4, 1.0), [0.4, 0.6, 0.8, 1.0]),
}

# Springer MADI II Table 2 (rho converted to 10^6 cells/uL); vi derived as rho * V
SPRINGER = {
    "cortical_GM": dict(kio=6.6, rho=0.11, V=6.0),
    "cerebral_WM": dict(kio=22.0, rho=0.69, V=0.91),
    "thalamus": dict(kio=22.0, rho=0.62, V=1.2),
    "putamen": dict(kio=17.0, rho=0.29, V=2.6),
    "caudate": dict(kio=40.0, V=0.72),  # rho / vi omitted: inconsistent row
}
for v in SPRINGER.values():
    if "rho" in v:
        v["vi"] = v["rho"] * v["V"]

INK, MUTED = "#222222", "#6b6b6b"


def nexi_refs() -> dict:
    d = pd.read_csv(C.COHORT_DIR / "nexi_comparison/outputs/regional_fits.csv")
    d = d[(d.variant == "smex") & (d.ses == "ses-01")]
    out = {}
    for region, g in d.groupby("region"):
        out[region] = (float(np.median(g.rie)), bool(g.tex_at_upper.mean() > 0.5))
    return out


def main():
    L = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    L = L[(L.part == "real") & (L.ses == "ses-01") & (L.method == "bayes") & L.arm.isin(ARMS)]
    n_sub = L["sub"].nunique()
    nexi = nexi_refs()
    rng = np.random.default_rng(1)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

    for key, (title, ylab, col, scale, logy, ylim, yticks) in PARAMS.items():
        refs = ["MADI II"] + (["NEXI"] if key == "kio" else [])
        xt = [ARM_TICK[a] for a in ARMS] + refs
        x_ref0 = len(ARMS) + 0.4  # small gap between the arms and the references
        fig, axs = plt.subplots(3, 3, figsize=(9.6, 7.8), sharex=True, sharey=True)
        for ax, region in zip(axs.ravel(), C.REGION_NAMES):
            dr = L[L.region == region]
            for i, arm in enumerate(ARMS):
                y = dr.loc[dr.arm == arm, col].to_numpy(float) * scale
                c = C.ARM_COLOR[arm]
                ax.boxplot(y, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=c, alpha=0.18, edgecolor=c, lw=1),
                           medianprops=dict(color=c, lw=2), whiskerprops=dict(color=c, lw=1),
                           capprops=dict(color=c, lw=1))
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=12, color=c, edgecolor="white",
                           lw=0.4, zorder=3)
            xr = x_ref0
            sp = SPRINGER.get(region, {}).get(key)
            if sp is not None:
                ax.scatter(xr, sp, s=55, marker="D", color=INK, edgecolor="white", lw=0.8, zorder=4)
            if key == "kio":
                xr += 1
                if region in nexi:
                    val, upper = nexi[region]
                    ax.scatter(xr, val, s=60, marker="v" if upper else "o", facecolor="white",
                               edgecolor=INK, lw=1.4, zorder=4)
            ax.axvline(len(ARMS) - 0.3, color="#d9d9d9", lw=0.8, zorder=0)
            ax.set_title(C.REGION_PRETTY[region], fontsize=9.5, pad=4)
            ax.grid(axis="y", color="#ececec", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(length=2)
        ticks = list(range(len(ARMS))) + [x_ref0 + j for j in range(len(refs))]
        for ax in axs[-1]:
            ax.set_xticks(ticks)
            ax.set_xticklabels(xt, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, ticks[-1] + 0.6)
        if logy:
            ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{t:g}" for t in yticks])
        keys = [Line2D([], [], marker="D", ls="", color=INK, mec="white", ms=7, label="MADI II (Springer 2023)")]
        if key == "kio":
            keys += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="NEXI efflux rate"),
                     Line2D([], [], marker="v", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="NEXI upper limit")]
        fig.legend(handles=keys, loc="lower center", ncol=len(keys), frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, 0.0), labelcolor=MUTED)
        for ax in axs[:, 0]:
            ax.set_ylabel(ylab)
        fig.suptitle(f"{title} by region (part-real, n = {n_sub})", fontsize=12, color=INK, x=0.02, ha="left")
        fig.tight_layout(rect=[0, 0.035, 1, 0.97])
        out = C.FIGURES / f"boxstrip_refs_{key}.png"
        fig.savefig(out, dpi=220, facecolor="white")
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
