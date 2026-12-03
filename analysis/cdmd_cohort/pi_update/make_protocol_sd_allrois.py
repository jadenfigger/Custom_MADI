"""Protocol comparison with posterior SD, all nine regions, including the single-Delta arms that use all of that
Delta's shells (A6: Delta19 b 1500-6000, 5 shells; A7: Delta49 b 2300-9850, 4 shells). Part-real, 14 subjects.

Per subject x arm x region: median over voxels of the posterior mean, the posterior SD and SD / mean (voxels with
mean > 0), inclusion mask and regions as outputs/region_medians.csv. Cached in pi_update/sd_region_medians_allrois.csv.
The fits save posterior SD maps for k_io, rho and V only.

Writes
  pi_update/figure_protocol_sd_allrois_{kio,rho,V}.png  3x3 regions; per protocol a box/strip of the subjects'
        posterior means and a grey bar = median posterior mean +- median posterior SD
  pi_update/figure_relsd_allrois.png                    median relative posterior SD per protocol, all regions
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_protocol_sd_allrois.py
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_model_boxstrips import draw_group  # noqa: E402
from make_posterior_narrowing import COLOR, LABEL  # noqa: E402

ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
TICK = {"A1_D19": "Δ19 (3)", "A6_D19_all": "Δ19 (5)", "A2_D49": "Δ49 (3)", "A7_D49_all": "Δ49 (4)",
        "A3_mixA": "Mix A (3)", "A4_mixB": "Mix B (3)", "A8_all": "All 9"}
SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]
CACHE = HERE / "sd_region_medians_allrois.csv"
# key: (map stem, scale, axis label, y-limits, y ticks)
PARAMS = {
    "kio": ("kio", 1.0, r"$k_{io}$ (s$^{-1}$)", (0, 125), [0, 25, 50, 75, 100, 125]),
    "rho": ("rho", 1e-6, r"$\rho$ (10$^6$ cells/µL)", (0, 8), [0, 2, 4, 6, 8]),
    "V": ("V", 1.0, r"$V$ (pL)", (0, 3), [0, 1, 2, 3]),
}
INK, MUTED = "#222222", "#6b6b6b"
SEPARATORS = (3.5, 5.5)   # single Delta | mixed | all 9


def sd_table() -> pd.DataFrame:
    if CACHE.is_file():
        return pd.read_csv(CACHE)
    rows = []
    for sub in SUBS:
        idx = C.get_geom(sub, "ses-01", "real").region_idx()
        for arm in ARMS:
            f = C.fit_folder(sub, "ses-01", "real", arm, "bayes")
            assert C.fit_ok(f), f"fit not finished: {f}"
            maps = {}
            for key, (stem, scale, *_r) in PARAMS.items():
                m = C.load_ras(f / f"{stem}_mean.nii.gz")[0].ravel().astype(np.float64) * scale
                s = C.load_ras(f / f"{stem}_std.nii.gz")[0].ravel().astype(np.float64) * scale
                maps[key] = (m, s)
            for region in C.REGION_NAMES:
                ii = idx[region]
                row = dict(sub=sub, arm=arm, region=region)
                for key, (m, s) in maps.items():
                    mm, ss = m[ii], s[ii]
                    ok = np.isfinite(mm) & np.isfinite(ss)
                    pos = ok & (mm > 0)
                    row[f"mean_{key}"] = float(np.median(mm[ok]))
                    row[f"sd_{key}"] = float(np.median(ss[ok]))
                    row[f"relsd_{key}"] = float(np.median(ss[pos] / mm[pos]))
                rows.append(row)
        print("  sd", sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CACHE, index=False, float_format="%.6g")
    return df


def style(ax):
    ax.grid(axis="y", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2)
    for xv in SEPARATORS:
        ax.axvline(xv, color="#e3e3e3", lw=0.8, zorder=0)


def fig_param(D, key):
    _s, _k, ylab, ylim, yticks = PARAMS[key]
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(3, 3, figsize=(11.6, 8.6), sharex=True, sharey=True)
    for ax, region in zip(axs.ravel(), C.REGION_NAMES):
        dr = D[D.region == region]
        for i, arm in enumerate(ARMS):
            g = dr[dr.arm == arm]
            mu, sd = float(np.median(g[f"mean_{key}"])), float(np.median(g[f"sd_{key}"]))
            lo, hi = max(mu - sd, ylim[0]), min(mu + sd, ylim[1])
            ax.bar(i, hi - lo, bottom=lo, width=0.66, color="#d4d4d4", alpha=0.75, zorder=1, lw=0)
            draw_group(ax, i, g[f"mean_{key}"], np.zeros(len(g)), COLOR[arm], rng)
        style(ax)
        ax.set_title(C.REGION_PRETTY[region], fontsize=9.5, pad=4)
    for ax in axs[-1]:
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([TICK[a] for a in ARMS], rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    ax = axs[0, 0]
    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_minor_locator(NullLocator())
    for a in axs[:, 0]:
        a.set_ylabel(ylab)
    keys = [Patch(facecolor="#d4d4d4", alpha=0.75, label="median posterior mean ± median posterior SD"),
            Line2D([], [], marker="o", ls="", color=MUTED, mec="white", ms=6, label="subjects' regional posterior means")]
    fig.legend(handles=keys, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.02),
               labelcolor=MUTED)
    fig.text(0.5, 0.004, "Part-real data, 14 subjects (ses-01). Number of shells in brackets; Δ19 (5) = b 1500-6000, "
             "Δ49 (4) = b 2300-9850. Bars clipped at the axis limits.", ha="center", va="bottom", fontsize=7.5,
             color=MUTED)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = HERE / f"figure_protocol_sd_allrois_{key}.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_relsd(D):
    M = D.groupby(["region", "arm"])[[f"relsd_{k}" for k in PARAMS]].median()
    fig, axs = plt.subplots(len(PARAMS), 1, figsize=(11.6, 8.0), sharex=True)
    offs = np.linspace(-0.36, 0.36, len(ARMS))
    regions = C.REGION_NAMES
    yt = [5, 10, 20, 50, 100, 200]
    for ax, key in zip(axs, PARAMS):
        for j, region in enumerate(regions):
            for o, arm in zip(offs, ARMS):
                v = 100.0 * M.loc[(region, arm), f"relsd_{key}"]
                q = D[(D.region == region) & (D.arm == arm)][f"relsd_{key}"] * 100.0
                ax.vlines(j + o, q.quantile(0.25), q.quantile(0.75), color=COLOR[arm], lw=1.4, zorder=2)
                ax.scatter(j + o, v, s=24, color=COLOR[arm], edgecolor="white", lw=0.5, zorder=3)
            if j:
                ax.axvline(j - 0.5, color="#ececec", lw=0.8, zorder=0)
        ax.axhline(100, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(4, 250)
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{t:g}" for t in yt])
        ax.set_ylabel(PARAMS[key][2].split(" (")[0] + "\nposterior SD / mean (%)")
        ax.grid(axis="y", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2)
    axs[-1].set_xticks(range(len(regions)))
    axs[-1].set_xticklabels([C.REGION_PRETTY[r] for r in regions], rotation=25, ha="right", rotation_mode="anchor")
    axs[-1].set_xlim(-0.6, len(regions) - 0.4)
    keys = [Line2D([], [], marker="o", ls="-", color=COLOR[a], mec="white", ms=6, label=TICK[a]) for a in ARMS]
    fig.legend(handles=keys, loc="lower center", ncol=len(ARMS), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), labelcolor=MUTED)
    fig.text(0.5, 0.045, "Dot = median over 14 subjects of the regional median voxelwise SD / mean; bar = IQR over "
             "subjects.  Dashed line: SD = mean.", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    out = HERE / "figure_relsd_allrois.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)
    print((100 * M).round(0).unstack("arm").to_string())


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    D = sd_table()
    for key in PARAMS:
        fig_param(D, key)
    fig_relsd(D)


if __name__ == "__main__":
    main()
