"""Figures for the grey-matter abstract (draft_v3_gm.md). Part-real data, 14 subjects (ses-01), 7 test-retest pairs.

fig1_protocols_modelfree.png : (A) the seven protocols; (B) S(D49)/S(D19) at b = 2300 and 4250 on the left cortical
                               surface of the representative subject (sub-002); (C) the same ratio, region means,
                               five GM regions, 14 subjects
fig2_posteriors.png          : marginal posteriors of k_io, rho, V for the region-averaged cortex and putamen signal
                               of sub-002, seven protocols (computed as in pi_update/make_posterior_narrowing.py)
fig3_surface_means.png       : left cortical surface of sub-002 (lateral + medial): posterior means of k_io, rho, V
                               for five protocols; cohort cortical median written under each protocol
fig4_repeatability_info.png  : test-retest wCV against posterior SD / mean, GM regions x (k_io, rho, V), by protocol

Cortical surfaces are built from the DWI-space aparc+aseg (pi_update/cortex_surface.py); values are sampled from the
cortical-GM voxels of the inclusion mask. Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_abstract_v3_figures.py [fig1 fig2 fig3 fig4]
fig3_fine_cohort: Fig. 3 from the 2x rho/V cohort refit (sub-002 cortical means from finegrid/fits, cohort medians from
pi_update/sd_region_medians_allrois_rhoV2x.csv), default colour scales, smoothed; writes fig3_surface_means_rhoV2x.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PI = HERE.parent / "pi_update"
sys.path.insert(0, str(PI))
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE.parent / "nexi_comparison"))
import common as C  # noqa: E402
import cortex_surface as S  # noqa: E402

OUT = HERE / "figures_v3"
OUT.mkdir(exist_ok=True)
REP = "sub-002"
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
GM_SHORT = {"cortical_GM": "Cortex", "caudate": "Caudate", "putamen": "Putamen", "hippocampus": "Hippocampus",
            "cerebellar_cortex": "Cerebellar\ncortex"}
ARMS7 = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
TICK = {"A1_D19": "Δ19 (3)", "A6_D19_all": "Δ19 (5)", "A2_D49": "Δ49 (3)", "A7_D49_all": "Δ49 (4)",
        "A3_mixA": "Mixed A (3)", "A4_mixB": "Mixed B (3)", "A8_all": "All 9"}
COLOR = {"A1_D19": "#0072B2", "A6_D19_all": "#5b2a86", "A2_D49": "#56B4E9", "A7_D49_all": "#b48fd0",
         "A3_mixA": "#D55E00", "A4_mixB": "#E69F00", "A8_all": "#333333"}
SHELLS = {19: [1500, 2400, 3450, 4750, 6000], 49: [2300, 4250, 6750, 9850]}
USED = {"A1_D19": {19: [2400, 4750, 6000]}, "A6_D19_all": {19: SHELLS[19]},
        "A2_D49": {49: [2300, 4250, 6750]}, "A7_D49_all": {49: SHELLS[49]},
        "A3_mixA": {19: [2400, 6000], 49: [4250]}, "A4_mixB": {49: [2300, 6750], 19: [4750]}, "A8_all": SHELLS}
INK, INK2, GRID = "#111111", "#555555", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, name, face="white"):
    """Write to a temp file and swap it in, retrying: the app's file viewer can briefly lock an open PNG."""
    import os
    import time
    p = OUT / name
    tmp = OUT / f"_tmp_{name}"
    fig.savefig(tmp, dpi=220, facecolor=face)
    plt.close(fig)
    for _ in range(60):
        try:
            os.replace(tmp, p)
            print("wrote", p)
            return
        except OSError:
            time.sleep(0.5)
    raise OSError(f"could not replace {p}; new version left at {tmp}")


def surface_tile(fig, rect, vals, norm, view, hemi="lh", sub=REP):
    ax = fig.add_axes(rect, projection="3d")
    S.render(ax, sub, hemi, vals, S.CORTEX_CMAP, norm, view)
    return ax


def dark_colorbar(fig, rect, norm, label, ticks, fmt="{:g}", color=INK):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.CORTEX_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([fmt.format(t) for t in ticks], fontsize=7.5, color=color)
    cb.ax.tick_params(length=0, pad=1.5)
    cb.set_label(label, fontsize=8, color=color, labelpad=1.5)
    return cb


# ------------------------------------------------------------------------------------------------ figure 1
def voxel_ratio(sub, b):
    """Voxelwise S(D49)/S(D19) at a measured D49 shell b, D19 interpolated by PCHIP in log S (canonical RAS)."""
    from scipy.interpolate import PchipInterpolator
    g = C.get_geom(sub, "ses-01", "real")
    out = {}
    for D in (19, 49):
        f = C.prep_file(sub, "ses-01", "real", D)
        bv = np.loadtxt(str(f).replace(".nii.gz", ".bval")).ravel()
        d = C.load_ras(f, None, np.float64)[0]
        out[D] = (bv, d)
    b19, d19 = out[19]
    b49, d49 = out[49]
    s0 = d19[..., 0]
    keep = g.keep & (s0 > 0)
    sel19 = np.flatnonzero(b19 > 0)
    S19 = d19[keep][:, sel19] / s0[keep, None]
    j = int(np.flatnonzero(np.isclose(b49, b))[0])
    S49 = d49[keep][:, j] / s0[keep]
    ok = (S19 > 0).all(1) & (S49 > 0)
    r = np.full(keep.sum(), np.nan)
    r[ok] = S49[ok] / np.exp(PchipInterpolator(b19[sel19], np.log(S19[ok]), axis=1)(b))
    vol = np.full(keep.shape, np.nan)
    vol[keep] = r
    return vol


def fig1():
    fig = plt.figure(figsize=(12.4, 4.25))
    # (A) protocol grid
    a = fig.add_axes([0.075, 0.12, 0.25, 0.74])
    cols = [(19, bb) for bb in SHELLS[19]] + [(49, bb) for bb in SHELLS[49]]
    for r, arm in enumerate(ARMS7):
        y = len(ARMS7) - 1 - r
        for c, (D, bb) in enumerate(cols):
            on = bb in USED[arm].get(D, [])
            xo = c + (0.6 if D == 49 else 0)
            a.add_patch(Rectangle((xo + 0.08, y + 0.12), 0.84, 0.76, facecolor=COLOR[arm] if on else "#f0efeb",
                                  edgecolor="white", lw=1.4))
        a.text(-0.25, y + 0.5, TICK[arm], ha="right", va="center", fontsize=8.5, color=INK)
    for c, (D, bb) in enumerate(cols):
        a.text(c + (0.6 if D == 49 else 0) + 0.5, -0.12, f"{bb}", ha="center", va="top", fontsize=7, color=INK2,
               rotation=90)
    a.text(2.5, len(ARMS7) + 0.12, "Δ = 19 ms", ha="center", va="bottom", fontsize=8.5)
    a.text(7.6, len(ARMS7) + 0.12, "Δ = 49 ms", ha="center", va="bottom", fontsize=8.5)
    a.text(4.8, -1.25, "b (s/mm²)", ha="center", va="top", fontsize=8, color=INK2)
    for yv in (3.0, 1.0):   # separate single-D | mixed | all 9
        a.axhline(yv, color=INK2, lw=0.6, ls=(0, (2, 2)))
    a.set_xlim(-0.1, 9.7)
    a.set_ylim(-1.3, len(ARMS7) + 0.6)
    a.axis("off")
    fig.text(0.005, 0.95, "A", fontsize=13, fontweight="bold")

    # (B) surfaces: ratio at 2300 / 4250 on the left hemisphere (black tiles)
    norm = Normalize(0.80, 1.02)
    x0, w, h = 0.345, 0.155, 0.36
    fig.patches.append(Rectangle((x0 - 0.008, 0.12), 2 * w + 0.022, 0.80, transform=fig.transFigure,
                                 facecolor="black", edgecolor="none", zorder=-1))
    for r, b in enumerate((2300, 4250)):
        vals = S.sample(REP, "lh", voxel_ratio(REP, b), sigma=3.0, radius=7.0, smooth_iter=6)
        yb = 0.55 - r * 0.30
        for c, view in enumerate(("lateral", "medial")):
            surface_tile(fig, [x0 + c * (w + 0.006), yb, w, h * 0.92], vals, norm, view)
        fig.text(x0 + 0.004, yb + h * 0.84, f"b = {b}", color="white", fontsize=9, fontweight="bold")
        print(f"  fig1 surface b={b}: median {np.nanmedian(vals):.3f}", flush=True)
    dark_colorbar(fig, [x0 + 0.07, 0.215, 2 * w - 0.13, 0.022], norm, "S(Δ49) / S(Δ19)", [0.80, 0.85, 0.90, 0.95, 1.0],
                  color="white")
    fig.text(x0 + w + 0.003, 0.885, f"{REP}, left hemisphere", color="#cfcfcf", fontsize=8, ha="center")
    fig.text(0.335, 0.95, "B", fontsize=13, fontweight="bold")

    # (C) cohort, region means
    c = fig.add_axes([0.725, 0.2, 0.265, 0.68])
    D = pd.read_csv(C.COHORT_DIR / "nexi_comparison/outputs/delta_ratio.csv")
    D = D[(D.ses == "ses-01") & D.b.isin([2300, 4250]) & D.region.isin(GM + ["cerebral_WM"])]
    # GM regions in increasing order of the b = 4250 median, white matter last as the no-exchange reference
    regs = D[(D.b == 4250) & D.region.isin(GM)].groupby("region").regmean.median().sort_values().index.tolist()
    regs.append("cerebral_WM")
    rng = np.random.default_rng(3)
    c.axvspan(len(regs) - 1.5, len(regs) - 0.5, color="#f3f3f1", zorder=0, lw=0)
    for i, r in enumerate(regs):
        for k, (b, col) in enumerate(((2300, "#9db9d8"), (4250, "#2a78d6"))):
            y = D[(D.region == r) & (D.b == b)].regmean.to_numpy(float)
            xx = i + (k - 0.5) * 0.36
            c.scatter(xx + rng.uniform(-0.08, 0.08, y.size), y, s=11, color=col, edgecolor="white", lw=0.4, zorder=3)
            c.hlines(np.median(y), xx - 0.15, xx + 0.15, color=INK, lw=1.6, zorder=4)
    c.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    c.set_xticks(range(len(regs)), [{**GM_SHORT, "cerebral_WM": "White\nmatter"}[r] for r in regs], fontsize=7.8,
                 rotation=30, ha="right", rotation_mode="anchor")
    c.set_xlim(-0.6, len(regs) - 0.4)
    c.tick_params(axis="x", length=0)
    c.set_ylabel("S(Δ49) / S(Δ19), region mean")
    c.set_ylim(0.8, 1.045)
    c.grid(axis="y", color=GRID, lw=0.6)
    c.set_axisbelow(True)
    c.legend(handles=[Line2D([], [], marker="o", ls="", color="#9db9d8", label="b = 2300"),
                      Line2D([], [], marker="o", ls="", color="#2a78d6", label="b = 4250")],
             frameon=False, fontsize=7.8, loc="lower right")
    fig.text(0.70, 0.95, "C", fontsize=13, fontweight="bold")
    c.set_title("14 subjects", fontsize=8.5, color=INK2, pad=4)
    save(fig, "fig1_protocols_modelfree.png")


# ------------------------------------------------------------------------------------------------ figure 2
def voxel_posteriors(MPN, arms, region="cortical_GM"):
    """Posteriors of ONE voxel of `region` (sub-002): the voxel whose nine-shell signal is closest (Euclidean) to the
    voxelwise median of the region's nine-shell signals, i.e. a typical voxel, not an average signal. The same voxel is
    used for every protocol. Returns (par, prior, post) shaped like make_posterior_narrowing.compute."""
    from madi.fitters import prepare_bayes_candidates
    from madi.library import load_library, load_library_meta
    PE = MPN.PE
    lib, meta = load_library(str(PE.LIB)), load_library_meta(str(PE.LIB))
    ras = C.get_geom(REP, "ses-01", "real").region_idx()[region]
    measured, _ft, mask_idx, shape, mask_path = PE.load_arm("A8_all", meta["b_values"])
    rows = PE.native_rows(mask_path, mask_idx, shape, ras)
    m = np.asarray(measured, float)[rows]
    iv = int(np.argmin(np.linalg.norm(m - np.median(m, axis=0), axis=1)))
    vox = ras[iv:iv + 1]
    print(f"  fig2 voxel: {region} RAS flat index {int(vox[0])} ({len(ras)} voxels in region)", flush=True)
    post, par, prior = {}, None, None
    for arm in arms:
        measured, fit_triples, mask_idx, shape, mask_path = PE.load_arm(arm, meta["b_values"])
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        p = dict(kio=np.asarray(kios, float), rho=np.asarray(rhos, float) / 1e6, V=np.asarray(Vs, float))
        if par is None:
            par, prior = p, np.asarray(q, float)
        r = PE.native_rows(mask_path, mask_idx, shape, vox)
        w = PE.posterior(np.asarray(measured, float)[r], np.asarray(L, float), prior)[0]
        post[(arm, region)] = w
        print(f"  fig2 voxel {arm}: n_eff {1 / np.sum(w ** 2):.0f}", flush=True)
    return par, prior, post


LOG_SPAN = {"rho": (-2.0, 1.0), "V": (np.log10(0.01), np.log10(200.0))}   # log10 nominal grid ends (10^6/uL, pL)


def grid_density(key, x, w, n_log):
    """Unsmoothed density of a posterior on the library grid: the mass of each grid value divided by its cell width
    (k_io: midpoint cells closed at the grid ends; rho and V: log10 cells of the n_log-point log grid, density per
    decade). Realised rho and V differ from their nominal grid values by < 0.005 decades, well inside a cell.
    Returns step-plot (x, y) in plotted units."""
    if key in LOG_SPAN:
        lo, hi = LOG_SPAN[key]
        step = (hi - lo) / (n_log - 1)
        idx = np.rint((np.log10(x) - lo) / step).astype(int)
        edges = lo + step * (np.arange(n_log + 1) - 0.5)
        mass = np.bincount(idx, weights=w, minlength=n_log)
        return 10 ** np.repeat(edges, 2)[1:-1], np.repeat(mass / step, 2)
    nodes = np.unique(x)
    edges = np.r_[nodes[0], 0.5 * (nodes[1:] + nodes[:-1]), nodes[-1]]
    mass = np.bincount(np.searchsorted(nodes, x), weights=w, minlength=len(nodes))
    return np.repeat(edges, 2)[1:-1], np.repeat(mass / np.diff(edges), 2)


def fig2(linear=False, voxel=False, fine=False, raw=False, fine_k=False):
    """linear=True: linear rho and V axes (fig2_posteriors_linear.png). The densities are still smoothed in log10
    coordinates (the library grid is log-spaced) and converted to densities per unit rho or V by the Jacobian
    1/(x ln 10); medians and 90% intervals do not depend on the axis.
    voxel=True: one typical cortical voxel instead of the region-averaged signals (fig2_posteriors_voxel.png).
    raw=True: no kernel smoothing; each curve is the posterior mass per library grid cell (grid_density), suffix
    _unsmoothed. fine_k=True: the library refined in rho/V and k_io (finegrid/build_kio_refine.py), suffix _rhoV2x_k2x."""
    import make_posterior_narrowing as MPN
    assert not (raw and linear), "raw densities are drawn per log10 cell on log axes"
    if fine_k:   # 2x rho/V and 2x k_io above 30 s^-1 (analysis/cdmd_cohort/finegrid/build_kio_refine.py)
        MPN.PE.LIB = C.REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x_k2x.npz"
    elif fine:   # 2x rho/V interpolated library (analysis/cdmd_cohort/finegrid/build_interp_library.py)
        MPN.PE.LIB = C.REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
    n_log = 127 if fine or fine_k else 64
    MPN.REGIONS = ["cortical_GM"] if voxel else ["cortical_GM", "putamen"]
    # same subject as the surfaces of Figs. 1B and 3 (prior_explainer defaults to sub-001)
    MPN.PE.SUB = REP
    MPN.PE.ARMS_DIR = C.PREP / REP / "ses-01" / "dwi" / "arms"
    par, prior, post = voxel_posteriors(MPN, ARMS7) if voxel else MPN.compute(ARMS7)
    params = {"kio": (r"$k_{io}$ (s$^{-1}$)", False, 4.5, (0, 130)),
              "rho": (r"$\rho$ (10$^6$ cells/µL)", True, 0.13, (0.05, 10)),
              "V": (r"$V$ (pL)", True, 0.17, (0.04, 30))}
    if linear:
        params["rho"] = (params["rho"][0], True, 0.13, (0, 10))
        params["V"] = (params["V"][0], True, 0.17, (0, 4))
    nr = len(MPN.REGIONS)
    H = 6.3 if nr == 2 else 3.75
    fig = plt.figure(figsize=(10.6, H))
    outer = fig.add_gridspec(nr, 3, hspace=0.32, wspace=0.12, left=0.085, right=0.99, top=1 - 0.315 / H,
                             bottom=0.725 / H)
    for r, region in enumerate(MPN.REGIONS):
        for cc, (key, (lab, logx, bw, xlim)) in enumerate(params.items()):
            sub = outer[r, cc].subgridspec(2, 1, height_ratios=[2.0, 1.45], hspace=0.04)
            ax, axi = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            x = par[key]
            tr = (lambda v: np.log10(np.clip(v, 1e-9, None))) if logx else (lambda v: v)
            lin_axis = linear and logx
            if lin_axis:   # smooth in log10 from the smallest library value up to the axis end
                lo, hi = np.log10(x.min()), np.log10(xlim[1])
                grid = np.linspace(lo, hi, 1200)
            else:
                lo, hi = tr(np.array(xlim, float))
                grid = np.linspace(lo, hi, 600)
            gx = 10 ** grid if logx else grid
            jac = 1.0 / (gx * np.log(10)) if lin_axis else 1.0
            if raw:
                px, pd_ = grid_density(key, x, prior / prior.sum(), n_log)
            else:
                px, pd_ = gx, MPN.kde(tr(x), prior / prior.sum(), grid, bw) * jac
            ax.fill_between(px, pd_, color="#9a9a9a", alpha=0.2, lw=0)
            ax.plot(px, pd_, color="#9a9a9a", lw=1.0, ls=(0, (3, 2)))
            top = 0.0 if lin_axis else pd_.max()   # linear axes: the 1/x prior is clipped near 0
            for i, arm in enumerate(ARMS7):
                w = post[(arm, region)]
                cx, d = grid_density(key, x, w, n_log) if raw else (gx, MPN.kde(tr(x), w, grid, bw) * jac)
                top = max(top, d.max())
                ax.plot(cx, d, color=COLOR[arm], lw=(1.6 if arm == "A8_all" else 1.1) if raw else
                        (2.0 if arm == "A8_all" else 1.5), zorder=3 + (arm == "A8_all"))
                q05, q50, q95 = MPN.wquant(x, w, [0.05, 0.5, 0.95])
                print(f"  fig2 {region} {key} {arm}: median {q50:.3g}, 90% [{q05:.3g}, {q95:.3g}]", flush=True)
                yy = len(ARMS7) - 1 - i
                axi.hlines(yy, q05, q95, color=COLOR[arm], lw=3.0, alpha=0.9)
                axi.plot(q50, yy, "o", ms=3.8, color="white", mec=COLOR[arm], mew=1.3, zorder=3)
            ax.set_ylim(0, top * 1.06)
            for a in (ax, axi):
                a.set_xlim(*xlim)
                if logx and not linear:
                    a.set_xscale("log")
                for s in ("top", "right", "left"):
                    a.spines[s].set_visible(False)
                a.set_yticks([])
            ax.tick_params(labelbottom=False, length=0)
            axi.set_ylim(-0.7, len(ARMS7) - 0.3)
            axi.grid(axis="x", color=GRID, lw=0.6)
            axi.set_axisbelow(True)
            if logx and not linear:
                axi.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axi.set_xlabel(lab, fontsize=9)
            if cc == 0:
                ax.text(-0.13, 0.5, C.REGION_PRETTY[region] + ("\n(one voxel)" if voxel else ""),
                        transform=ax.transAxes, rotation=90, ha="right",
                        va="center", fontsize=10.5, fontweight="bold")
                axi.set_yticks(range(len(ARMS7)))
                axi.set_yticklabels([TICK[a] for a in ARMS7[::-1]], fontsize=6.8)
                axi.tick_params(axis="y", length=0, pad=2)
    handles = [Line2D([], [], color=COLOR[a], lw=2, label=TICK[a]) for a in ARMS7]
    handles.append(matplotlib.patches.Patch(facecolor="#9a9a9a", alpha=0.35, label="prior"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.53, 0.0), handlelength=1.6, columnspacing=1.1)
    save(fig, "fig2_posteriors" + ("_linear" if linear else "") + ("_voxel" if voxel else "")
         + ("_unsmoothed" if raw else "") + ("_rhoV2x_k2x" if fine_k else "_rhoV2x" if fine else "") + ".png")


def fig2_linear():
    fig2(linear=True)


def fig2_voxel():
    fig2(voxel=True)


def fig2_fine():
    fig2(fine=True)


def fig2_voxel_fine():
    fig2(voxel=True, fine=True)


def fig2_fine_k():
    """Fig. 2 (kernel-smoothed) from the library refined in rho/V and k_io."""
    fig2(fine_k=True)


def fig2_unsmoothed_fine_k():
    """Fig. 2 without kernel smoothing, from the library refined in rho/V and k_io."""
    fig2(raw=True, fine_k=True)


# ------------------------------------------------------------------------------------------------ figure 3
def fig3(zero=False, raw=False, log=False, fine=False, fine_cohort=False):
    """Posterior means of k_io, rho, V on the left cortical surface (lateral + medial), five protocols.
    zero=True: colour scales start at 0 (all three have physical units); written to fig3_surface_means_zero.png.
    log=True: logarithmic colour scales (a log scale cannot start at 0); raw=True: unsmoothed (nearest voxel).
    fine=True: posterior means from the 2x rho/V library (cache from finegrid/fit_cortex_sub002.py, cortical voxels
    only); labels are then sub-002's cortical medians, since only this subject was refitted.
    fine_cohort=True: 2x rho/V cohort refit (finegrid/fits): sub-002's cortical means from the fits, labels from the
    cohort medians of pi_update/sd_region_medians_allrois_rhoV2x.csv; same name as fine=True without raw."""
    from matplotlib.colors import LogNorm
    arms = ["A6_D19_all", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
    if log:
        rows = [("kio", r"$k_{io}$", LogNorm(10, 130), [10, 30, 100], "s$^{-1}$", "{:.0f}", 1.0),
                ("rho", r"$\rho$", LogNorm(0.3, 6), [0.3, 1, 3], "10$^6$ cells/µL", "{:.2f}", 1e-6),
                ("V", r"$V$", LogNorm(0.2, 3), [0.2, 0.5, 1, 2], "pL", "{:.2f}", 1.0)]
    elif zero:
        rows = [("kio", r"$k_{io}$", Normalize(0, 100), [0, 50, 100], "s$^{-1}$", "{:.0f}", 1.0),
                ("rho", r"$\rho$", Normalize(0, 3.5), [0, 1, 2, 3], "10$^6$ cells/µL", "{:.2f}", 1e-6),
                ("V", r"$V$", Normalize(0, 1.6), [0, 0.8, 1.6], "pL", "{:.2f}", 1.0)]
    else:
        rows = [("kio", r"$k_{io}$", Normalize(30, 100), [30, 65, 100], "s$^{-1}$", "{:.0f}", 1.0),
                ("rho", r"$\rho$", Normalize(0.5, 3.5), [0.5, 2, 3.5], "10$^6$ cells/µL", "{:.2f}", 1e-6),
                ("V", r"$V$", Normalize(0.4, 1.6), [0.4, 1.0, 1.6], "pL", "{:.2f}", 1.0)]
    cohort = (pd.read_csv(PI / ("sd_region_medians_allrois_rhoV2x.csv" if fine_cohort else "sd_region_medians_allrois.csv"))
              .query("region == 'cortical_GM'").groupby("arm").median(numeric_only=True))
    fine_cache = np.load(HERE / "cache" / f"means_rhoV2x_{REP}.npz") if fine else None
    W, H = 15.0, 5.7
    fig = plt.figure(figsize=(W, H), facecolor="black")
    left, right, top, bottom = 0.055, 0.915, 0.885, 0.045
    gw = (right - left) / len(arms)          # one protocol group = lateral + medial
    rh = (top - bottom) / len(rows)
    for gi, arm in enumerate(arms):
        xg = left + gi * gw
        fig.text(xg + gw / 2, top + 0.045, TICK[arm], ha="center", va="bottom", fontsize=11,
                 color={"A6_D19_all": "#b08ae0", "A8_all": "white"}.get(arm, COLOR[arm]), fontweight="bold")
        fig.text(xg + gw * 0.27, top + 0.012, "lateral", ha="center", fontsize=7.5, color="#9a9a9a")
        fig.text(xg + gw * 0.73, top + 0.012, "medial", ha="center", fontsize=7.5, color="#9a9a9a")
        if gi:
            fig.add_artist(Line2D([xg, xg], [bottom + 0.02, top + 0.07], transform=fig.transFigure, color="#3a3a3a",
                                  lw=0.8))
    for ri, (p, lab, norm, ticks, unit, fmt, scale) in enumerate(rows):
        yb = top - (ri + 1) * rh
        fig.text(0.012, yb + rh * 0.55, lab, color="white", fontsize=15, va="center")
        for gi, arm in enumerate(arms):
            if fine_cohort:
                z = np.load(HERE.parent / "finegrid" / "fits" / f"{REP}_ses-01_{arm}.npz")
                sel = z["region"] == 0                                    # cortical_GM
                shape = C.get_geom(REP, "ses-01", "real").shape
                vol = np.full(int(np.prod(shape)), np.nan)
                vol[z["ras_idx"][sel]] = z[f"mean_{p}"][sel] * scale
                vol = vol.reshape(shape)
                label = "cohort cortex " + fmt.format(cohort.loc[arm, f"mean_{p}"])
            elif fine:
                shape = C.get_geom(REP, "ses-01", "real").shape
                vol = np.full(int(np.prod(shape)), np.nan)
                vol[fine_cache["ras_idx"]] = fine_cache[f"{arm}_{p}"] * scale
                vol = vol.reshape(shape)
                label = f"{REP} cortex " + fmt.format(np.median(fine_cache[f"{arm}_{p}"]) * scale)
            else:
                f = C.fit_folder(REP, "ses-01", "real", arm, "bayes")
                vol = C.load_ras(f / f"{p}_mean.nii.gz")[0].astype(float) * scale
                label = "cohort cortex " + fmt.format(cohort.loc[arm, f"mean_{p}"])
            vals = S.sample_nearest(REP, "lh", vol) if raw else S.sample(REP, "lh", vol)
            xg = left + gi * gw
            for k, view in enumerate(("lateral", "medial")):
                surface_tile(fig, [xg + k * gw / 2, yb + 0.035, gw / 2, rh * 0.95], vals, norm, view)
            fig.text(xg + gw / 2, yb + 0.012, label, ha="center", va="bottom", fontsize=7.5, color="#bdbdbd")
        dark_colorbar(fig, [right + 0.015, yb + rh * 0.42, 0.06, 0.02], norm, unit, ticks, color="white")
        print("  fig3 row", ri, flush=True)
    foot = (f"Posterior means with the 2x rho/V library, {REP} (representative subject), left hemisphere, nearest-voxel "
            f"sampling.  Under each protocol: median over {REP}'s cortical voxels." if fine else
            f"Posterior means, {REP} (representative subject), left hemisphere"
            + (", nearest-voxel sampling (no smoothing)" if raw else "") + ".  Under each protocol: cohort median of "
            "the cortical posterior mean (14 subjects).")
    fig.text(0.5, 0.006, foot, ha="center", va="bottom", fontsize=7.8, color="#bdbdbd")
    save(fig, "fig3_surface_means" + ("_log" if log else "_zero" if zero else "") + ("_unsmoothed" if raw else "")
         + ("_rhoV2x" if fine or fine_cohort else "") + ".png", face="black")


def fig3_fine_cohort():
    fig3(fine_cohort=True)


def fig3_fine_cohort_unsmoothed_zero():
    """2x rho/V cohort refit, nearest-voxel sampling, zero-based linear scales, cohort labels; this name replaces the
    sub-002-labelled fig3_fine_zero output."""
    fig3(zero=True, raw=True, fine_cohort=True)


def fig3_zero():
    fig3(zero=True)


def fig3_unsmoothed():
    """Fig. 3 with each vertex taking its nearest cortical voxel (no Gaussian weighting, no mesh smoothing)."""
    fig3(raw=True)


def fig3_unsmoothed_zero():
    fig3(zero=True, raw=True)


def fig3_fine_zero():
    fig3(zero=True, raw=True, fine=True)


def fig3_fine_log():
    fig3(log=True, raw=True, fine=True)


def fig3_unsmoothed_log():
    fig3(log=True, raw=True)


# ------------------------------------------------------------------------------------------------ figure 4
def fig4():
    m = pd.read_csv(C.OUTPUTS / "multidelta_cells.csv")
    arms = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
    wcv = m[(m.metric == "wcv_real") & m.region.isin(GM)].set_index(["region", "param"])[arms]
    rel = m[(m.metric == "relsd_real") & m.region.isin(GM)].set_index(["region", "param"])[arms]
    marker = {"kio": "o", "rho": "s", "V": "^"}
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    for arm in arms:
        for p, mk in marker.items():
            x = 100 * rel.xs(p, level="param")[arm]
            y = 100 * wcv.xs(p, level="param")[arm]
            ax.scatter(x, y, s=34, marker=mk, color=COLOR[arm], edgecolor="white", lw=0.5, zorder=3)
        allx = 100 * rel[arm].loc[(slice(None), list(marker)), ].to_numpy(float) if False else None
    ax.set_xscale("log")
    ax.set_xlim(7, 160)
    ax.set_ylim(0, 10)
    ax.set_xticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    ax.set_xlabel("posterior SD / mean (%)  — information →  less", fontsize=9)
    ax.set_xlabel("posterior SD / mean (%)")
    ax.set_ylabel("test-retest wCV (%)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.annotate("repeatable but\nprior-dominated", xy=(97, 1.6), xytext=(88, 6.2), fontsize=8, color=INK2,
                ha="center", arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    h1 = [Line2D([], [], marker="o", ls="", color=COLOR[a], mec="white", ms=7, label=TICK[a]) for a in arms]
    h2 = [Line2D([], [], marker=marker[p], ls="", color=INK2, mec="white", ms=7,
                 label={"kio": "$k_{io}$", "rho": r"$\rho$", "V": "$V$"}[p]) for p in marker]
    l1 = ax.legend(handles=h1, frameon=False, fontsize=7.8, loc="upper left", title="protocol", title_fontsize=8)
    ax.add_artist(l1)
    ax.legend(handles=h2, frameon=False, fontsize=7.8, loc="upper right", title="parameter", title_fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_repeatability_info.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4"]
    for name in which:
        globals()[name]()
