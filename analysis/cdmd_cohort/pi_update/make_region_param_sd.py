"""Posterior uncertainty per protocol for k_io, rho, V in cortical GM, cerebral WM and putamen (part-real, n = 14).

The Bayes fits save posterior mean and SD maps for k_io, rho and V only (no SD for v_i, so none for t_ex either).
Per subject x arm x region: median over voxels of the posterior mean, of the posterior SD, and of SD / mean
(voxels with mean > 0), using the inclusion mask and regions of outputs/region_medians.csv. Cached in
pi_update/sd_region_medians.csv.

Writes
  pi_update/figure_region_param_grid_sd.png  posterior means (box/strip, as figure_region_param_grid) with a grey bar
                                             behind each protocol: median posterior mean +- median posterior SD
  pi_update/figure_region_param_relsd.png    relative posterior SD (SD / mean, %) per protocol
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_region_param_sd.py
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
from make_model_boxstrips import ARMS, ARM_TICK, draw_group  # noqa: E402
from make_region_param_grid import REGIONS  # noqa: E402
from make_tex_figures import INK, MUTED, SUBS  # noqa: E402

CACHE = HERE / "sd_region_medians.csv"
# key: (map stem, scale, axis label, linear y-limits, y ticks)
PARAMS = {
    "kio": ("kio", 1.0, r"$k_{io}$ (s$^{-1}$)", (0, 100), [0, 20, 40, 60, 80, 100]),
    "rho": ("rho", 1e-6, r"$\rho$ (10$^6$ cells/µL)", (0, 8), [0, 2, 4, 6, 8]),
    "V": ("V", 1.0, r"$V$ (pL)", (0, 2.7), [0, 0.5, 1, 1.5, 2, 2.5]),
}


def sd_table() -> pd.DataFrame:
    if CACHE.is_file():
        return pd.read_csv(CACHE)
    rows = []
    for sub in SUBS:
        idx = C.get_geom(sub, "ses-01", "real").region_idx()
        for arm in ARMS:
            f = C.fit_folder(sub, "ses-01", "real", arm, "bayes")
            maps = {}
            for key, (stem, scale, *_r) in PARAMS.items():
                m = C.load_ras(f / f"{stem}_mean.nii.gz")[0].ravel().astype(np.float64) * scale
                s = C.load_ras(f / f"{stem}_std.nii.gz")[0].ravel().astype(np.float64) * scale
                maps[key] = (m, s)
            for region in REGIONS:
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
    for xv in (1.5, 3.5):
        ax.axvline(xv, color="#e3e3e3", lw=0.8, zorder=0)


def finish(fig, axs, out, note, keys=None):
    for ax in axs[-1]:
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([ARM_TICK[a] for a in ARMS], rotation=45, ha="right", rotation_mode="anchor")
    axs[-1, -1].set_xlim(-0.6, len(ARMS) - 0.4)
    if keys:
        fig.legend(handles=keys, loc="lower center", ncol=len(keys), frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 0.018), labelcolor=MUTED)
    fig.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.05 if keys else 0.025, 1, 1])
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_mean_sd(D):
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(len(PARAMS), len(REGIONS), figsize=(8.6, 7.4), sharex=True, sharey="row")
    for r, (key, (_s, _k, ylab, ylim, yticks)) in enumerate(PARAMS.items()):
        for c, region in enumerate(REGIONS):
            ax = axs[r, c]
            dr = D[D.region == region]
            for i, arm in enumerate(ARMS):
                g = dr[dr.arm == arm]
                mu, sd = float(np.median(g[f"mean_{key}"])), float(np.median(g[f"sd_{key}"]))
                lo, hi = max(mu - sd, ylim[0]), mu + sd
                ax.bar(i, hi - lo, bottom=lo, width=0.62, color="#d4d4d4", alpha=0.7, zorder=1, lw=0)
                draw_group(ax, i, g[f"mean_{key}"], np.zeros(len(g)), C.ARM_COLOR[arm], rng)
            style(ax)
            if r == 0:
                ax.set_title(C.REGION_PRETTY[region], fontsize=10.5, pad=6)
            if c == 0:
                ax.set_ylabel(ylab)
        ax = axs[r, 0]
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(NullLocator())
    keys = [Patch(facecolor="#d4d4d4", alpha=0.7, label="median posterior mean ± median posterior SD"),
            Line2D([], [], marker="o", ls="", color=MUTED, mec="white", ms=6, label="subjects' regional posterior means")]
    finish(fig, axs, HERE / "figure_region_param_grid_sd.png",
           "Part-real data, 14 subjects (ses-01). Bars clipped at the axis bottom. "
           "The fits save no posterior SD for v_i, so none is shown for v_i or t_ex.", keys)


def fig_relsd(D):
    rng = np.random.default_rng(1)
    yt = [5, 10, 20, 50, 100, 200]
    fig, axs = plt.subplots(len(PARAMS), len(REGIONS), figsize=(8.6, 7.4), sharex=True, sharey=True)
    for r, (key, (_s, _k, ylab, _yl, _yt)) in enumerate(PARAMS.items()):
        for c, region in enumerate(REGIONS):
            ax = axs[r, c]
            dr = D[D.region == region]
            for i, arm in enumerate(ARMS):
                y = 100.0 * dr.loc[dr.arm == arm, f"relsd_{key}"]
                draw_group(ax, i, y, np.zeros(len(y)), C.ARM_COLOR[arm], rng)
            ax.axhline(100, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
            style(ax)
            if r == 0:
                ax.set_title(C.REGION_PRETTY[region], fontsize=10.5, pad=6)
            if c == 0:
                ax.set_ylabel(ylab.split(" (")[0] + "  posterior SD / mean (%)")
    ax = axs[0, 0]
    ax.set_yscale("log")
    ax.set_ylim(4, 250)
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in yt])
    finish(fig, axs, HERE / "figure_region_param_relsd.png",
           "Part-real data, 14 subjects (ses-01); points are subjects' regional medians of voxelwise SD / mean.  "
           "Dashed line: SD = mean.")


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    D = sd_table()
    fig_mean_sd(D)
    fig_relsd(D)
    s = D.groupby(["region", "arm"])[[f"{p}_{k}" for k in PARAMS for p in ("mean", "sd", "relsd")]].median()
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
