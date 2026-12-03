"""Figures for the ISMRM 2027 abstract (draft_v1.md). Part-real data, 14 subjects (ses-01), 7 test-retest pairs.

fig1_protocols_delta_ratio.png : (A) the four 3-shell protocols and the 9-shell reference; (B) model-free S(D49)/S(D19) at b = 4250
fig2_tradeoff.png              : k_io and V per protocol in white matter and thalamus (subjects as points)
fig3_agreement_contrast.png    : (A) k_io ratio to the 9-shell fit (mean +- SD over subjects); (B) GM-WM k_io contrast relative to 9-shell
fig4_maps_wcv.png              : k_io maps per protocol (sub-002, thalamic slice) and test-retest wCV per protocol

Colour = protocol group (single Delta blue, mixed Delta orange, all 9 shells aqua; validated categorical slots 1-3 of the dataviz
reference palette); marker shape distinguishes the two protocols within a group.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_abstract_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
REAL_SUBS = [f"sub-{n:03d}" for n in range(1, 15)]

ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
LABEL = {"A1_D19": "Δ19 only", "A2_D49": "Δ49 only", "A3_mixA": "Mixed A", "A4_mixB": "Mixed B", "A8_all": "All 9 shells"}
GROUP = {"A1_D19": "single", "A2_D49": "single", "A3_mixA": "mixed", "A4_mixB": "mixed", "A8_all": "all"}
COL = {"single": "#2a78d6", "mixed": "#eb6834", "all": "#1baf7a"}
MARK = {"A1_D19": "o", "A2_D49": "s", "A3_mixA": "o", "A4_mixB": "s", "A8_all": "D"}
SHELLS = {19: [1500, 2400, 3450, 4750, 6000], 49: [2300, 4250, 6750, 9850]}
USED = {"A1_D19": {19: [2400, 4750, 6000]}, "A2_D49": {49: [2300, 4250, 6750]},
        "A3_mixA": {19: [2400, 6000], 49: [4250]}, "A4_mixB": {49: [2300, 6750], 19: [4750]},
        "A8_all": SHELLS}
REG = {"cerebral_WM": "White matter", "thalamus": "Thalamus", "cortical_GM": "Cortex"}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def save(fig, name):
    """Write to a temp file and swap it in, retrying: the app's file viewer can briefly lock a freshly written PNG."""
    import os
    import time
    tmp = OUT / f"_tmp_{name}"
    fig.savefig(tmp, facecolor="white")
    for _ in range(40):
        try:
            os.replace(tmp, OUT / name)
            return
        except OSError:
            time.sleep(0.25)
    raise OSError(f"could not replace {OUT / name}; new version left at {tmp}")


def col(arm):
    return COL[GROUP[arm]]


def panel_label(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK, va="bottom")


def strip(ax, x, y, arm, rng, size=16):
    y = np.asarray(y, float)
    ax.scatter(x + rng.uniform(-0.14, 0.14, y.size), y, s=size, marker=MARK[arm], color=col(arm),
               edgecolor="white", linewidth=0.5, zorder=3)
    ax.hlines(np.median(y), x - 0.28, x + 0.28, color=INK, lw=1.6, zorder=4)


def region_medians():
    L = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    return L[(L.part == "real") & (L.ses == "ses-01") & (L.method == "bayes") & L["sub"].isin(REAL_SUBS)]


# ------------------------------------------------------------------------------------------------ figure 1
def fig1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.6), gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.28))
    # (A) protocol grid
    cols = [(19, bb) for bb in SHELLS[19]] + [(49, bb) for bb in SHELLS[49]]
    for r, arm in enumerate(ARMS):
        y = len(ARMS) - 1 - r
        for c, (D, bb) in enumerate(cols):
            on = bb in USED[arm].get(D, [])
            xo = c + (0.6 if D == 49 else 0)
            a.add_patch(Rectangle((xo + 0.08, y + 0.12), 0.84, 0.76, facecolor=col(arm) if on else "#f1f0ec",
                                  edgecolor="white", lw=1.5))
        a.text(-0.25, y + 0.5, LABEL[arm], ha="right", va="center", fontsize=9, color=INK)
    for c, (D, bb) in enumerate(cols):
        xo = c + (0.6 if D == 49 else 0)
        a.text(xo + 0.5, -0.15, f"{bb}", ha="center", va="top", fontsize=7.5, color=INK2, rotation=90)
    a.text(2.5, len(ARMS) + 0.15, "Δ = 19 ms", ha="center", va="bottom", fontsize=9, color=INK)
    a.text(5 + 0.6 + 2.0, len(ARMS) + 0.15, "Δ = 49 ms", ha="center", va="bottom", fontsize=9, color=INK)
    a.text(4.8, -1.35, "b (s/mm²)", ha="center", va="top", fontsize=8.5, color=INK2)
    a.axhline(1.0, xmin=0.0, xmax=1.0, color=INK2, lw=0.6, ls=(0, (2, 2)))
    a.set_xlim(-0.1, 9.7)
    a.set_ylim(-1.4, len(ARMS) + 0.7)
    a.axis("off")

    # (B) model-free Delta ratio
    D = pd.read_csv(C.COHORT_DIR / "nexi_comparison/outputs/delta_ratio.csv")
    D = D[(D.ses == "ses-01") & (D.b == 4250) & D["sub"].isin(REAL_SUBS)]
    order = D.groupby("region").regmean.median().sort_values().index.tolist()
    short = {"cortical_GM": "Cortex", "caudate": "Caudate", "hippocampus": "Hippocampus", "putamen": "Putamen",
             "cerebellar_cortex": "Cerebellar cortex", "thalamus": "Thalamus", "cerebellar_WM": "Cerebellar WM",
             "brainstem": "Brainstem", "cerebral_WM": "White matter"}
    rng = np.random.default_rng(3)
    for i, r in enumerate(order):
        y = D.loc[D.region == r, "regmean"].to_numpy(float)
        b.scatter(i + rng.uniform(-0.15, 0.15, y.size), y, s=15, color="#2a78d6", edgecolor="white", lw=0.5, zorder=3)
        b.hlines(np.median(y), i - 0.3, i + 0.3, color=INK, lw=1.8, zorder=4)
    b.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    b.set_xticks(range(len(order)), [short[r] for r in order], fontsize=8, rotation=35, ha="right",
                 rotation_mode="anchor")
    b.tick_params(axis="x", length=0)
    b.set_ylabel("S(Δ49) / S(Δ19)  at b = 4250 s/mm²")
    b.set_ylim(0.8, 1.05)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.text(-0.4, 1.003, "no Δ effect", ha="left", va="bottom", fontsize=7.5, color=INK2)
    b.set_title("B   Model-free diffusion-time effect (14 subjects)", loc="left", fontsize=10, color=INK)
    # centre panel A's content vertically on panel B (B is taller because of its rotated tick labels), then put
    # A's title centred over A's content, level with B's title
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    bb_b = b.get_tightbbox(rnd).transformed(inv)
    bt = b.title.get_window_extent(rnd).transformed(inv)
    bb_b_body = (bb_b.y0, bt.y0)                      # B without its title
    bb_a = a.get_tightbbox(rnd).transformed(inv)
    pos = a.get_position()
    dy = (bb_b_body[0] + bb_b_body[1]) / 2 - (bb_a.y0 + bb_a.y1) / 2
    a.set_position([pos.x0, pos.y0 + dy, pos.width, pos.height])
    fig.canvas.draw()
    bb_a = a.get_tightbbox(rnd).transformed(inv)
    # both titles drawn the same way (figure text, same baseline) so they line up exactly
    b_title = b.get_title(loc="left")
    b.set_title("", loc="left")
    y_t = bt.y0
    fig.text((bb_a.x0 + bb_a.x1) / 2, y_t, "A   Three-shell protocols and the nine-shell reference",
             ha="center", va="baseline", fontsize=10, color=INK)
    fig.text(b.get_position().x0, y_t, b_title, ha="left", va="baseline", fontsize=10, color=INK)
    save(fig, "fig1_protocols_delta_ratio.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 2
def fig2():
    L = region_medians()
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.6), sharex=True, gridspec_kw=dict(hspace=0.12, wspace=0.28))
    for c, region in enumerate(["cerebral_WM", "thalamus"]):
        for r, (key, lab) in enumerate([("med_kio", r"$k_{io}$ (s$^{-1}$)"), ("med_V", "model cell volume V (pL)")]):
            ax = axs[r, c]
            rng = np.random.default_rng(10 + c)
            for i, arm in enumerate(ARMS):
                y = L.loc[(L.region == region) & (L.arm == arm), key].to_numpy(float)
                strip(ax, i, y, arm, rng)
            ax.axvline(1.5, color=GRID, lw=0.8, zorder=0)
            ax.axvline(3.5, color=GRID, lw=0.8, zorder=0)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_ylim(0, None)
            if c == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(REG[region], fontsize=10.5, color=INK, pad=6)
            ax.tick_params(axis="x", length=0)
    for ax in axs[1]:
        ax.set_xticks(range(len(ARMS)), [LABEL[a].replace(" only", "\nonly").replace(" shells", "\nshells") for a in ARMS],
                      fontsize=8.5)
    save(fig, "fig2_tradeoff.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 3
def fig3():
    ag = pd.read_csv(C.OUTPUTS / "agreement_with_A8.csv")
    ag = ag[(ag.level == "subject") & (ag.param == "kio")]
    dc = pd.read_csv(C.OUTPUTS / "discriminability.csv")
    dc = dc[(dc.param == "kio") & (dc.region1 == "cortical_GM") & (dc.region2 == "cerebral_WM")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.3))
    arms4 = ARMS[:4]
    regions = ["cerebral_WM", "thalamus", "cortical_GM"]
    off = {"cerebral_WM": -0.22, "thalamus": 0.0, "cortical_GM": 0.22}
    rmark = {"cerebral_WM": "o", "thalamus": "^", "cortical_GM": "s"}
    for region in regions:
        for i, arm in enumerate(arms4):
            q = ag[(ag.arm == arm) & (ag.region == region)]
            m, s = float(q.ratio_mean.iloc[0]), float(q.ratio_sd.iloc[0])
            a.errorbar(i + off[region], m, yerr=s, fmt=rmark[region], ms=6.5, color=col(arm), mec="white", mew=0.6,
                       elinewidth=1.2, capsize=0, zorder=3)
    for region in regions:
        a.plot([], [], rmark[region], color=INK2, ms=6, label=REG[region])
    a.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    a.set_xticks(range(4), [LABEL[x] for x in arms4])
    a.tick_params(axis="x", length=0)
    a.set_ylabel(r"$k_{io}$ / nine-shell $k_{io}$")
    a.set_ylim(0.6, 2.9)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    a.set_title("A   Agreement with the nine-shell fit (mean ± SD, 14 subjects)", loc="center", fontsize=10, color=INK)

    vals = [float(dc.loc[dc.arm == arm, "d_rel_to_A8"].iloc[0]) for arm in arms4]
    for i, (arm, v) in enumerate(zip(arms4, vals)):
        b.bar(i, v, width=0.6, color=col(arm), zorder=3)
        b.text(i, v + 0.03, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
    b.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    b.set_xticks(range(4), [LABEL[x] for x in arms4])
    b.tick_params(axis="x", length=0)
    b.set_ylim(0, 1.18)
    b.set_ylabel("GM–WM $k_{io}$ contrast\n(fraction of nine-shell contrast)")
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.set_title("B   Grey–white matter contrast", loc="left", fontsize=10, color=INK)
    save(fig, "fig3_agreement_contrast.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 4
def fig4():
    sub, ses = "sub-002", "ses-01"
    geom = C.get_geom(sub, ses, "real")
    show = geom.tissue_show
    thal = np.isin(geom.seg, C.REGIONS["thalamus"]) & geom.mask
    z = int(np.argmax(thal.sum(axis=(0, 1))))
    sl = show[:, :, z]
    xs, ys = np.where(sl)
    x0, x1, y0, y1 = xs.min() - 2, xs.max() + 3, ys.min() - 2, ys.max() + 3
    vmin, vmax = 15, 100
    FW, FH = 11.0, 3.3
    fig = plt.figure(figsize=(FW, FH))
    nx, ny = x1 - x0, y1 - y0
    w = 0.118                                   # map width (figure fraction)
    h_ = w * FW * ny / nx / FH                  # height that keeps the voxel aspect
    bottom = 0.30
    for i, arm in enumerate(ARMS):
        ax = fig.add_axes([0.01 + i * (w + 0.006), bottom, w, h_])
        k = C.load_ras(C.fit_folder(sub, ses, "real", arm, "bayes") / "kio_mean.nii.gz")[0][:, :, z]
        im = np.where(sl, k, np.nan)[x0:x1, y0:y1]
        ax.set_facecolor("black")
        h = ax.imshow(im.T, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(LABEL[arm], fontsize=9, color=col(arm), fontweight="bold", pad=4)
    maps_right = 0.01 + 5 * (w + 0.006) - 0.006
    cax = fig.add_axes([0.01 + 1.5 * (w + 0.006), bottom - 0.10, 2 * (w + 0.006), 0.035])
    cb = fig.colorbar(h, cax=cax, orientation="horizontal")
    cb.set_label(r"$k_{io}$ (s$^{-1}$)", fontsize=8.5, labelpad=2)
    cb.ax.tick_params(labelsize=7.5, length=2)
    # wCV
    ax = fig.add_axes([maps_right + 0.06, 0.20, 0.99 - maps_right - 0.10, 0.70])
    m = pd.read_csv(C.OUTPUTS / "multidelta_cells.csv")
    m = m[m.metric == "wcv_real"]
    rng = np.random.default_rng(5)
    for i, arm in enumerate(ARMS):
        y = 100 * m[arm].to_numpy(float)
        ax.scatter(i + rng.uniform(-0.15, 0.15, y.size), y, s=9, color=col(arm), edgecolor="white", lw=0.4, zorder=3,
                   alpha=0.9)
        ax.hlines(np.nanmedian(y), i - 0.3, i + 0.3, color=INK, lw=1.8, zorder=4)
        ax.text(i, np.nanmax(y) + 0.3, f"{np.nanmedian(y):.1f}%", ha="center", va="bottom", fontsize=7.5, color=INK,
                zorder=5)
    ax.set_xticks(range(len(ARMS)), [LABEL[a].replace(" only", "\nonly").replace(" shells", "\nshells") for a in ARMS],
                  fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("test-retest wCV (%)", fontsize=8.5)
    ax.set_ylim(0, 10)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("test-retest, 7 pairs (median shown)", fontsize=8.5, color=INK2, pad=4)
    fig.text(0.005, 0.97, "A", fontsize=12, fontweight="bold", va="top")
    fig.text(maps_right + 0.015, 0.97, "B", fontsize=12, fontweight="bold", va="top")
    save(fig, "fig4_maps_wcv.png")
    plt.close(fig)
    return z


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    z = fig4()
    print("wrote figures to", OUT, "; fig4 slice z =", z)
