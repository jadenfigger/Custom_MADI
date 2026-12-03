"""figure_1 alternatives on the exchange-time scale: MADI k_io converted to a NEXI-style t_ex (part-real, n = 14).

Two-site exchange with detailed balance  v_i k_io = (1 - v_i) k_oi  gives the exchange time
    t_ex = 1 / (k_io + k_oi) = (1 - v_i) / k_io,
the same definition as NEXI/SMEX (t_ex = 1 / (r_ie + r_ei), r_ie = (1 - f) / t_ex). It is not a residence time:
1/t_ex = 1/tau_i + 1/tau_o, so t_ex is shorter than both tau_i = 1/k_io and tau_o = 1/k_oi.

MADI t_ex is computed per voxel from the Bayes posterior-mean maps (kio_mean, vi_map; a plug-in value, not the
posterior mean of t_ex) and summarised as the regional median, using the same inclusion mask and regions as
outputs/region_medians.csv. The voxel medians are cached in pi_update/tex_region_medians.csv (magnitude fits,
used by make_realmag_figures.py: tex_region_medians_mag.csv).

References:
  MADI II  (1 - rho V) / k_io from the Table 2 medians (caudate omitted: its rho is inconsistent).
  NEXI     t_ex from region-mean SMEX fits (nexi_comparison/outputs/regional_fits.csv); at the 150 ms bound in most
           sessions -> lower limit (up triangle).
  models   (figure_1_tex_models.png) sphere + exchange (1 - v_in) / k_io; NEXI and SANDIX t_ex
           (sphere_exchange_comparison/outputs/regional_fits.csv).

Writes pi_update/figure_1_tex.png (layout of figure_1) and pi_update/figure_1_tex_models.png (layout of
figure_1_models).  Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_tex_figures.py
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
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_model_boxstrips import ARMS, ARM_TICK, MODELS, MODEL_TICK, MODEL_COLOR, SPRINGER, draw_group  # noqa: E402

SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]
CACHE = HERE / "tex_region_medians.csv"
YLAB = r"exchange time $t_{ex}$ (ms)"
YLIM, YTICKS = (0.3, 600), [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
INK, MUTED = "#222222", "#6b6b6b"


def madi_tex(part: str = "real") -> pd.DataFrame:
    """Regional medians of voxelwise t_ex = (1 - v_i) / k_io (ms), one row per sub x arm x region (sub-001..014)."""
    cache = CACHE if part == "real" else CACHE.with_name(f"{CACHE.stem}_{part}.csv")
    if cache.is_file():
        return pd.read_csv(cache)
    rows = []
    for sub in SUBS:
        geom = C.get_geom(sub, "ses-01", part)
        idx = geom.region_idx()
        for arm in ARMS:
            folder = C.fit_folder(sub, "ses-01", part, arm, "bayes")
            kio = C.load_ras(folder / "kio_mean.nii.gz")[0].ravel().astype(np.float64)
            vi = C.load_ras(folder / "vi_map.nii.gz")[0].ravel().astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                tex = 1000.0 * (1.0 - vi) / kio  # k_io = 0 gives +inf, which the median handles
            for region in C.REGION_NAMES:
                t = tex[idx[region]]
                t = t[~np.isnan(t)]
                rows.append(dict(sub=sub, arm=arm, region=region, n_vox=t.size, med_tex=float(np.median(t)),
                                 med_kio=float(np.median(kio[idx[region]])), med_vi=float(np.median(vi[idx[region]]))))
        print("  t_ex", part, sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False, float_format="%.6g")
    return df


def springer_tex(region):
    sp = SPRINGER.get(region, {})
    return 1000.0 * (1.0 - sp["vi"]) / sp["kio"] if "vi" in sp else None


def nexi_tex() -> dict:
    d = pd.read_csv(C.COHORT_DIR / "nexi_comparison/outputs/regional_fits.csv")
    d = d[(d.variant == "smex") & (d.ses == "ses-01")]
    return {r: (float(np.median(g.tex)), bool(g.tex_at_upper.mean() > 0.5)) for r, g in d.groupby("region")}


def model_tex() -> pd.DataFrame:
    """Per-session t_ex (ms) for the comparison models, with a limit flag (0 value, -1 upper, +1 lower)."""
    d = pd.read_csv(C.COHORT_DIR / "sphere_exchange_comparison/outputs/regional_fits.csv")
    d = d[(d.ses == "ses-01") & d.variant.isin(MODELS)].copy()
    ab = d.at_bound.fillna("")
    rows = []
    for i, r in d.iterrows():
        if r.variant == "sx":
            tex, lim = 1000.0 * (1.0 - r.vin) / r.kio, 0
        elif r.variant == "smex":
            tex, lim = r.tex, (+1 if bool(r.tex_at_upper) else 0)
        else:  # sandix
            tex, lim = r.tex, (-1 if "tex:lo" in ab.loc[i] else (+1 if "tex:hi" in ab.loc[i] else 0))
        rows.append(dict(sub=r["sub"], region=r.region, model=r.variant, tex=tex, lim=lim))
    return pd.DataFrame(rows)


def style_axes(axs, ticks, labels):
    for ax in axs[-1]:
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax = axs[-1, -1]
    ax.set_xlim(-0.6, ticks[-1] + 0.6)
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.yaxis.set_major_locator(FixedLocator(YTICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in YTICKS])
    for ax in axs[:, 0]:
        ax.set_ylabel(YLAB)


def panel(ax, region):
    ax.set_title(C.REGION_PRETTY[region], fontsize=9.5, pad=4)
    ax.grid(axis="y", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2)


def fig_refs(T):
    """figure_1 layout: arms, MADI II, NEXI."""
    nexi = nexi_tex()
    rng = np.random.default_rng(1)
    x_sp = len(ARMS) + 0.4
    ticks = list(range(len(ARMS))) + [x_sp, x_sp + 1]
    labels = [ARM_TICK[a] for a in ARMS] + ["MADI II", "NEXI"]
    fig, axs = plt.subplots(3, 3, figsize=(9.6, 7.8), sharex=True, sharey=True)
    for ax, region in zip(axs.ravel(), C.REGION_NAMES):
        dr = T[T.region == region]
        for i, arm in enumerate(ARMS):
            y = dr.loc[dr.arm == arm, "med_tex"]
            draw_group(ax, i, y, np.zeros(len(y)), C.ARM_COLOR[arm], rng)
        sp = springer_tex(region)
        if sp is not None:
            ax.scatter(x_sp, sp, s=55, marker="D", color=INK, edgecolor="white", lw=0.8, zorder=4)
        if region in nexi:
            val, at_bound = nexi[region]
            ax.scatter(x_sp + 1, val, s=60, marker="^" if at_bound else "o", facecolor="white",
                       edgecolor=INK, lw=1.4, zorder=4)
        ax.axvline(len(ARMS) - 0.3, color="#d9d9d9", lw=0.8, zorder=0)
        panel(ax, region)
    style_axes(axs, ticks, labels)
    keys = [Line2D([], [], marker="D", ls="", color=INK, mec="white", ms=7, label="MADI II (Springer 2023)"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="NEXI $t_{ex}$"),
            Line2D([], [], marker="^", ls="", mfc="white", mec=INK, mew=1.4, ms=7, label="NEXI lower limit (150 ms bound)")]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0),
               labelcolor=MUTED)
    fig.text(0.5, 0.035, r"MADI: $t_{ex} = (1 - v_i)/k_{io}$ per voxel, regional median.  "
             r"MADI II: $(1 - \rho V)/k_{io}$ from Table 2 medians.  NEXI: region-mean SMEX fit.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = HERE / "figure_1_tex.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_models(T):
    """figure_1_models layout: arms, MADI II, sphere + exchange, NEXI, SANDIX."""
    M = model_tex()
    rng = np.random.default_rng(1)
    x_sp = len(ARMS) + 0.4
    x_mod = [x_sp + 1.4 + j for j in range(len(MODELS))]
    ticks = list(range(len(ARMS))) + [x_sp] + x_mod
    labels = [ARM_TICK[a] for a in ARMS] + ["MADI II"] + [MODEL_TICK[m] for m in MODELS]
    fig, axs = plt.subplots(3, 3, figsize=(10.8, 7.9), sharex=True, sharey=True)
    for ax, region in zip(axs.ravel(), C.REGION_NAMES):
        dr = T[T.region == region]
        for i, arm in enumerate(ARMS):
            y = dr.loc[dr.arm == arm, "med_tex"]
            draw_group(ax, i, y, np.zeros(len(y)), C.ARM_COLOR[arm], rng)
        sp = springer_tex(region)
        if sp is not None:
            ax.scatter(x_sp, sp, s=55, marker="D", color=INK, edgecolor="white", lw=0.8, zorder=4)
        mr = M[M.region == region]
        for x, m in zip(x_mod, MODELS):
            g = mr[mr.model == m]
            draw_group(ax, x, g.tex, g.lim, MODEL_COLOR[m], rng)
        for xv in (len(ARMS) - 0.3, x_sp + 0.7):
            ax.axvline(xv, color="#d9d9d9", lw=0.8, zorder=0)
        panel(ax, region)
    style_axes(axs, ticks, labels)
    keys = [Line2D([], [], marker="D", ls="", color=INK, mec="white", ms=7, label="MADI II (Springer 2023)")]
    for m in MODELS:
        keys.append(Line2D([], [], marker="o", ls="", color=MODEL_COLOR[m], mec="white", ms=6,
                           label={"sx": "Sphere + exchange", "smex": "NEXI", "sandix": "SANDIX"}[m]))
    keys += [Line2D([], [], marker="v", ls="", mfc="white", mec=MUTED, mew=1.1, ms=6, label="upper limit (at fit bound)"),
             Line2D([], [], marker="^", ls="", mfc="white", mec=MUTED, mew=1.1, ms=6, label="lower limit (at fit bound)")]
    fig.legend(handles=keys, loc="lower center", ncol=len(keys), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
               labelcolor=MUTED, handletextpad=0.3, columnspacing=1.2)
    fig.text(0.5, 0.032, r"MADI, MADI II and sphere + exchange: $t_{ex} = (1 - v_i)/k_{io}$ (intra $\leftrightarrow$ "
             r"extracellular).  NEXI and SANDIX: $t_{ex}$ (neurite $\leftrightarrow$ extra-neurite).  "
             "Region-mean model fits, 14 part-real subjects (ses-01).", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = HERE / "figure_1_tex_models.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    T = madi_tex()
    fig_refs(T)
    fig_models(T)


if __name__ == "__main__":
    main()
