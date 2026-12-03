"""Minimal figures for a PI update (part-real data only).

fig1_maps.png         representative subject, Bayes posterior means, 4 parameters x 5 arms
fig2_delta_effect.png model-free S(D49)/S(D19) at matched b = 4250, by region (14 subjects)
fig3_identifiability.png  posterior/prior SD and ratio to the 9-shell fit, rho and k_io, by arm
fig4_test_retest.png  A8 regional medians, session 1 vs session 2 (7 pairs)

Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_pi_figures.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

OUT = HERE
REAL_SUBS = [f"sub-{n:03d}" for n in range(1, 15)]

# palette (dataviz reference instance, slots 1-3; validated all-pairs)
COL = {"single": "#2a78d6", "mixed": "#eb6834", "all": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
ARM_TICK = {"A1_D19": "Δ19", "A2_D49": "Δ49", "A3_mixA": "Mixed A", "A4_mixB": "Mixed B", "A8_all": "All"}
ARM_GRP = {"A1_D19": "single", "A2_D49": "single", "A3_mixA": "mixed", "A4_mixB": "mixed", "A8_all": "all"}
REG_SHORT = {"cortical_GM": "Cortex", "caudate": "Caudate", "hippocampus": "Hippo-\ncampus", "putamen": "Putamen",
             "cerebellar_cortex": "Cereb.\ncortex", "thalamus": "Thalamus", "cerebellar_WM": "Cereb.\nWM",
             "brainstem": "Brain-\nstem", "cerebral_WM": "White\nmatter"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def refline(ax, y=1.0):
    ax.axhline(y, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0)


# ------------------------------------------------------------------ fig 1: maps
def fig_maps():
    rep = json.loads((C.OUTPUTS / "representative_subject.json").read_text())["subject"]
    lim = json.loads(C.LIMITS_JSON.read_text())["limits"]
    g = C.get_geom(rep, "ses-01", "real")
    th = g.seg
    z = int(np.argmax([np.isin(th[:, :, k], C.REGIONS["thalamus"]).sum() for k in range(th.shape[2])]))
    show = g.tissue_show[:, :, z]
    ys, xs = np.nonzero(show.T)
    pad = 2
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1
    files = {"kio": ("kio_mean", 1.0), "rho": ("rho_mean", 1e-6), "V": ("V_mean", 1.0), "vi": ("vi_map", 1.0)}
    rowlab = {"kio": "$k_{io}$", "rho": "$\\rho$", "V": "$V$", "vi": "$v_i$"}
    cblab = {"kio": "s$^{-1}$", "rho": "10$^6$/µL", "V": "pL", "vi": ""}
    nr, nc = 4, 5
    h, w = (y1 - y0), (x1 - x0)
    cell = 1.15
    fig = plt.figure(figsize=(nc * cell * w / h + 0.9, nr * cell + 0.25), facecolor="black")
    gs = fig.add_gridspec(nr, nc + 1, width_ratios=[1] * nc + [0.06], wspace=0.03, hspace=0.04,
                          left=0.06, right=0.93, top=0.94, bottom=0.01)
    for r, p in enumerate(["kio", "rho", "V", "vi"]):
        stem, scale = files[p]
        vmin, vmax = lim[p]
        for c, arm in enumerate(ARMS):
            f = C.fit_folder(rep, "ses-01", "real", arm, "bayes") / f"{stem}.nii.gz"
            vol = C.load_ras(f)[0] * scale
            im = np.where(show, vol[:, :, z], np.nan).T[y0:y1, x0:x1]
            ax = fig.add_subplot(gs[r, c]); ax.set_facecolor("black")
            ax.imshow(np.where(np.isfinite(im), im, vmin), cmap="gray", vmin=vmin, vmax=vmax,
                      origin="lower", interpolation="nearest")
            ax.imshow(np.where(np.isfinite(im), np.nan, 0), cmap="gray", vmin=0, vmax=1, origin="lower")
            ax.set_axis_off()
            if r == 0:
                ax.set_title(ARM_TICK[arm] + (" (9)" if arm == "A8_all" else ""), color="white", fontsize=9, pad=3)
            if c == 0:
                ax.text(-0.06, 0.5, rowlab[p], color="white", fontsize=11, transform=ax.transAxes,
                        ha="right", va="center")
        holder = fig.add_subplot(gs[r, nc]); holder.set_axis_off()
        cax = holder.inset_axes([0, 0.12, 1, 0.76])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap="gray"), cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors="white", labelsize=7, length=2)
        cb.set_ticks([vmin, vmax])
        cb.ax.set_yticklabels([f"{vmin:g}", f"{vmax:g}"])
        if cblab[p]:
            cb.set_label(cblab[p], color="white", fontsize=7, labelpad=1)
    fig.savefig(OUT / "fig1_maps.png", facecolor="black")
    plt.close(fig)
    return rep, z


# ------------------------------------------------------------------ fig 2: model-free delta effect
def fig_delta():
    d = pd.read_csv(HERE.parent / "nexi_comparison/outputs/delta_ratio.csv")
    d = d[(d.ses == "ses-01") & (d["sub"].isin(REAL_SUBS)) & (d.b == 4250)]
    order = d.groupby("region")["regmean"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    rng = np.random.default_rng(0)
    for i, reg in enumerate(order):
        v = d.loc[d.region == reg, "regmean"].to_numpy()
        ax.scatter(i + rng.uniform(-0.16, 0.16, v.size), v, s=14, color=COL["single"], alpha=0.85,
                   edgecolors="white", linewidths=0.4, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=1.6, zorder=4,
                solid_capstyle="round")
    refline(ax)
    ax.set_xticks(range(len(order)), [REG_SHORT[r] for r in order], fontsize=8)
    ax.set_ylabel("S(Δ49) / S(Δ19)")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(order) - 0.4)
    fig.savefig(OUT / "fig2_delta_effect.png")
    plt.close(fig)
    return {r: float(d.loc[d.region == r, "regmean"].median()) for r in order}


# ------------------------------------------------------------------ fig 3: identifiability
def fig_ident():
    # posterior/prior spread in the coordinate where the prior is flat: log for rho (log-uniform prior), linear for k_io
    ps = pd.read_csv(C.OUTPUTS / "prior_shrinkage_log.csv")
    ps = ps[(ps.part == "real") & (ps.ses == "ses-01") & (ps["sub"].isin(REAL_SUBS))]
    ps = ps.rename(columns={"sdratio_log_rho": "spread_rho", "sdratio_kio": "spread_kio"})
    ag = pd.read_csv(C.OUTPUTS / "agreement_with_A8.csv")
    ag = ag[ag.level == "subject"]
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 4.4), sharex=False)
    summ = {}
    for c, (p, sym) in enumerate([("rho", "$\\rho$"), ("kio", "$k_{io}$")]):
        # top: posterior SD / prior SD, median over subjects per region
        ax = axes[0, c]
        med = ps.groupby(["arm", "region"])[f"spread_{p}"].median().reset_index()
        for i, arm in enumerate(ARMS):
            v = med.loc[med.arm == arm, f"spread_{p}"].to_numpy()
            ax.scatter(np.full(v.size, i) + np.linspace(-0.15, 0.15, v.size), v, s=13,
                       color=COL[ARM_GRP[arm]], edgecolors="white", linewidths=0.4, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=1.5, zorder=4)
            summ[(p, "sd", arm)] = float(np.median(v))
        refline(ax)
        ax.set_yscale("log")
        ax.set_xticks(range(5), [ARM_TICK[a].replace(" ", chr(10)) for a in ARMS], fontsize=8)
        ax.set_title(sym, fontsize=11, color=INK, pad=4)
        # bottom: arm / A8 ratio of regional medians
        ax = axes[1, c]
        for i, arm in enumerate(ARMS[:4]):
            v = ag.loc[(ag.arm == arm) & (ag.param == p), "ratio_mean"].to_numpy()
            ax.scatter(np.full(v.size, i) + np.linspace(-0.15, 0.15, v.size), v, s=13,
                       color=COL[ARM_GRP[arm]], edgecolors="white", linewidths=0.4, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=1.5, zorder=4)
            summ[(p, "ratio", arm)] = (float(v.min()), float(np.median(v)), float(v.max()))
        refline(ax)
        ax.set_yscale("log")
        ax.set_xlim(-0.6, 4.6)
        ax.set_xticks(range(4), [ARM_TICK[a].replace(" ", chr(10)) for a in ARMS[:4]], fontsize=8)
        for a in (axes[0, c], axes[1, c]):
            a.tick_params(axis="x", length=0)
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
            a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0, 0].set_ylabel("posterior / prior spread")
    axes[0, 0].text(0.02, 0.03, "SD of log ρ", transform=axes[0, 0].transAxes, fontsize=7, color=INK2)
    axes[0, 1].text(0.02, 0.03, "SD of k_io", transform=axes[0, 1].transAxes, fontsize=7, color=INK2)
    axes[1, 0].set_ylabel("ratio to 9-shell fit")
    for r in (0, 1):
        lo = min(axes[r, 0].get_ylim()[0], axes[r, 1].get_ylim()[0])
        hi = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
        for c in (0, 1):
            axes[r, c].set_ylim(lo, hi)
    axes[0, 0].set_ylim(0.02, 1.5); axes[0, 1].set_ylim(0.02, 1.5)
    for c in (0, 1):
        axes[1, c].set_ylim(0.8, 3.6)
        axes[1, c].set_yticks([1, 2, 3])
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    fig.savefig(OUT / "fig3_identifiability.png")
    plt.close(fig)
    return summ


# ------------------------------------------------------------------ fig 4: test-retest
def fig_retest():
    m = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    m = m[(m.part == "real") & (m.arm == "A8_all") & (m.method == "bayes")]
    pairs = [f"sub-{n:03d}" for n in range(1, 8)]
    a = m[(m["sub"].isin(pairs)) & (m.ses == "ses-01")].set_index(["sub", "region"])
    b = m[(m["sub"].isin(pairs)) & (m.ses == "ses-02")].set_index(["sub", "region"])
    j = a.join(b, lsuffix="_1", rsuffix="_2", how="inner")
    params = [("med_kio", "$k_{io}$  (s$^{-1}$)", 1), ("med_rho", "$\\rho$  (10$^6$/µL)", 1),
              ("med_V", "$V$  (pL)", 1), ("med_vi", "$v_i$", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(8.0, 2.2))
    for ax, (col, lab, s) in zip(axes, params):
        x, y = j[col + "_1"] * s, j[col + "_2"] * s
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        padv = 0.06 * (hi - lo); lo, hi = lo - padv, hi + padv
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0)
        ax.scatter(x, y, s=12, color=COL["all"], edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(lab, fontsize=9, color=INK, pad=4)
        ax.locator_params(nbins=4)
        ax.tick_params(labelsize=7)
    axes[0].set_xlabel("scan 1"); axes[0].set_ylabel("scan 2")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig4_test_retest.png")
    plt.close(fig)
    return len(j), j["sub"].nunique() if "sub" in j.columns else len(pairs)


if __name__ == "__main__":
    rep, z = fig_maps()
    dr = fig_delta()
    summ = fig_ident()
    n = fig_retest()
    print("maps:", rep, "z =", z)
    print("delta ratio medians (b=4250):", {k: round(v, 3) for k, v in dr.items()})
    for k, v in summ.items():
        print(k, v)
    print("test-retest points:", n)
