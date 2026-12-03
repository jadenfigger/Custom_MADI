"""FIG3: degeneracy figures for the permeable-cell model (16 Nov 2026).

Reads only:
  analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz   CDMD library (delta 8 ms, Delta 19/49 ms)
  analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz   Connectome 2.0 library (delta 6, Delta 13/30 ms)
  analysis/post_abstract_strategy/work/window_test_matched_signals.csv  CDMD measured nine-shell class medians
  analysis/post_abstract_strategy/work/preproc_test_signals.csv        C2 sub-01pre measured nine-shell class medians
  analysis/post_abstract_strategy/probes/pas.py                        Lib class, SIGMA_M

Writes into this folder only. Run: PYTHONUTF8=1 python make_fig3_degeneracy.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.transforms
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.tri import Triangulation
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter, gaussian_filter1d

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "analysis" / "post_abstract_strategy" / "probes"))
from pas import Lib, SIGMA_M, WORK  # noqa: E402

LIB_CDMD = WORK / "lib_d8_D19-49_allb_rhoV2x.npz"
LIB_C2 = WORK / "lib_d6_D13-30_allb_rhoV2x.npz"
MEAS_CDMD = WORK / "window_test_matched_signals.csv"
MEAS_C2 = WORK / "preproc_test_signals.csv"
COL_CDMD = "CDMD mag mag 2nd-moment [cortex-like tail]"
COL_C2 = "C2 sub-01pre mag 2nd-moment [cortex-like tail]"
ROWS = ["b1500 short", "b2400 short", "b3450 short", "b4750 short", "b6000 short",
        "b2300 long", "b4250 long", "b6750 long", "b9850 long"]
NINE_CDMD = [(19, 1500), (19, 2400), (19, 3450), (19, 4750), (19, 6000),
             (49, 2300), (49, 4250), (49, 6750), (49, 9850)]
NINE_C2 = [(13, 1500), (13, 2400), (13, 3450), (13, 4750), (13, 6000),
           (30, 2300), (30, 4250), (30, 6750), (30, 9850)]
PROT = [
    ("Delta19 only (b 2400, 4750, 6000)", [1, 3, 4], "#08519c"),
    ("Delta49 only (b 2300, 4250, 6750)", [5, 6, 7], "#6baed6"),
    ("Mixed (D19 b 2400, 6000 + D49 b 4250)", [1, 4, 6], "#e6550d"),
    ("All nine shells", list(range(9)), "#333333"),
]
SHORT = ["Delta19 only", "Delta49 only", "Mixed", "All nine"]
VI_LO, VI_HI = 0.40, 0.99
DIR_ALONG = np.array([1.0, -1.0]) / np.sqrt(2)
H_GRID = 0.054  # refined-grid step in ln (median spacing of nominal rho levels)


def load_meas(path, col):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    c = rows[0].index(col)
    d = {r[0].strip(): float(r[c]) for r in rows[1:] if r and r[0].strip() in ROWS}
    assert len(d) == 9, sorted(d)
    return np.array([d[r] for r in ROWS])


def weights(chi2, q, prior):
    w = np.exp(-0.5 * (chi2 - chi2.min()))
    if prior:
        w = w * q
    return w / w.sum()


def wmean_sd(x, w):
    mu = (w * x).sum()
    return mu, np.sqrt((w * (x - mu) ** 2).sum())


def tri_mask(tri, x, y, thr):
    t = tri.triangles
    e = np.stack([np.hypot(x[t[:, a]] - x[t[:, b]], y[t[:, a]] - y[t[:, b]])
                  for a, b in [(0, 1), (1, 2), (2, 0)]], 1)
    return e.max(1) > thr


def hpd_levels(H):
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat)
    return flat[np.searchsorted(cum, 0.95)], flat[np.searchsorted(cum, 0.68)]


def local_fisher(uq, vq, u_e, v_e, lnS, idx, k=25):
    """Local quadratic regression of ln S on (ln rho, ln V). Indicative only: library nodes are irregular."""
    d = np.hypot(u_e - uq, v_e - vq)
    nn = np.argsort(d)[:k]
    h = d[nn[-1]]
    g = np.sqrt(np.exp(-0.5 * (d[nn] / h) ** 2))
    du = u_e[nn] - uq
    dv = v_e[nn] - vq
    X = np.stack([np.ones(k), du, dv, du * du, dv * dv, du * dv], 1)
    coef = np.linalg.lstsq(X * g[:, None], lnS[nn][:, idx] * g[:, None], rcond=None)[0]
    S0 = np.exp(coef[0])
    J = np.stack([S0 * coef[1], S0 * coef[2]], 1)
    return J.T @ J / SIGMA_M ** 2, d[nn[0]]


def node_info(lib):
    lnrho, lnV = np.log(lib.rho), np.log(lib.V)
    nodeV, node = np.unique(lib.V, return_inverse=True)
    nn = len(nodeV)
    cnt = np.bincount(node, minlength=nn)
    n_rho = np.bincount(node, lnrho, minlength=nn) / cnt
    n_V = np.bincount(node, lnV, minlength=nn) / cnt
    return node, nn, n_rho, n_V


def analyse(lib, meas, shells, idx, q_ref):
    L = lib.signals([shells[i] for i in idx])
    chi2 = (((L - meas[idx][None, :]) / SIGMA_M) ** 2).sum(1)
    wp = weights(chi2, lib.q, True)
    wf = weights(chi2, lib.q, False)
    lnrho, lnV = np.log(lib.rho), np.log(lib.V)
    xr, yr = lnrho - lnV, lnrho + lnV
    mx, sx = wmean_sd(xr, wp)
    my, sy = wmean_sd(yr, wp)
    mr, _ = wmean_sd(lnrho, wp)
    mv, _ = wmean_sd(lnV, wp)
    mxf, sxf = wmean_sd(xr, wf)
    myf, syf = wmean_sd(yr, wf)
    im = int(np.argmin(chi2))
    return dict(chi2=chi2, wp=wp, wf=wf, im=im, mx=mx, sx=sx, my=my, sy=sy, mr=mr, mv=mv,
                mxf=mxf, sxf=sxf, myf=myf, syf=syf, neff=1 / np.sum(wp ** 2))


def rot_heat(ax, tri, vals, norm, xl, yl, title, mean_xy, map_xy):
    mappable = ax.tripcolor(tri, np.clip(vals, 1e-6, None), shading="gouraud", cmap="magma", norm=norm)
    ax.axhline(np.log(VI_LO), color="white", lw=1.2)
    ax.axhline(np.log(VI_HI), color="white", lw=1.2)
    for vi0 in [0.5, 0.7, 0.9]:
        ax.axhline(np.log(vi0), color="0.75", ls="--", lw=0.8)
    ax.plot(*mean_xy, marker="*", ms=13, mfc="cyan", mec="k", mew=0.6, ls="none", zorder=5)
    ax.plot(*map_xy, marker="x", ms=8, color="lime", mew=2, ls="none", zorder=5)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("x = ln(rho/V)  size versus count")
    return mappable


def savefig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def hpd_thresholds(H, masses):
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat)
    return [flat[np.searchsorted(cum, m)] for m in masses]


def plot_connected(ax, x, y, col, label):
    """Solid line through finite bins; dotted stretches interpolate across empty bins."""
    ok = np.isfinite(y)
    yc = np.clip(y, 1e-3, None)
    ax.plot(x[ok], yc[ok], color=col, lw=1.8, marker="o", ms=2.5, label=label)
    idx = np.flatnonzero(ok)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1:
            ax.plot(x[[a, b]], yc[[a, b]], ls=":", color=col, lw=1.5)


def main():
    lib = Lib(LIB_CDMD)
    meas = load_meas(MEAS_CDMD, COL_CDMD)
    node, nn, n_rho, n_V = node_info(lib)
    lnrho, lnV = np.log(lib.rho), np.log(lib.V)
    xr, yr = lnrho - lnV, lnrho + lnV
    print(f"CDMD entries {lib.N}, nodes {nn}, k_io {len(np.unique(lib.kio))}")
    prior_sd_x = wmean_sd(xr, lib.q)[1]
    prior_sd_y = wmean_sd(yr, lib.q)[1]
    print(f"prior SD x {prior_sd_x:.4f}, y {prior_sd_y:.4f}")

    res = {}
    for k_idx, (name, idx, col) in enumerate(PROT):
        r = analyse(lib, meas, NINE_CDMD, idx, None)
        r.update(idx=idx, col=col, k_idx=k_idx,
                 node_wp=np.bincount(node, r["wp"], minlength=nn),
                 node_wf=np.bincount(node, r["wf"], minlength=nn))
        res[name] = r
        im = r["im"]
        print(f"{SHORT[k_idx]}: MAP kio {lib.kio[im]:g} rho {lib.rho[im]:.5g} V {lib.V[im]:.3f} "
              f"vi {lib.vi[im]:.4f} chi2 {r['chi2'][im]:.3f} | SD x {r['sx']:.4f} "
              f"({r['sx'] / prior_sd_x:.3f}) SD y {r['sy']:.4f} ({r['sy'] / prior_sd_y:.3f}) neff {r['neff']:.1f}")

    # ---------- CSV: summary ----------
    with open(HERE / "FIG3A_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "prior_sd_x_ln_rho_over_V", "prior_sd_y_ln_rhoV", "post_mean_ln_rho", "post_mean_ln_V",
                    "post_sd_x", "post_sd_x_ratio", "post_sd_y", "post_sd_y_ratio", "neff_prior_weighted",
                    "flat_mean_x", "flat_sd_x", "flat_sd_x_ratio", "flat_mean_y", "flat_sd_y", "flat_sd_y_ratio",
                    "map_kio", "map_rho_1e6_per_uL", "map_V_pL", "map_vi", "map_chi2"])
        for name, _, _ in PROT:
            r = res[name]
            im = r["im"]
            w.writerow([name, f"{prior_sd_x:.5f}", f"{prior_sd_y:.5f}", f"{r['mr']:.5f}", f"{r['mv']:.5f}",
                        f"{r['sx']:.5f}", f"{r['sx'] / prior_sd_x:.5f}", f"{r['sy']:.5f}", f"{r['sy'] / prior_sd_y:.5f}",
                        f"{r['neff']:.2f}", f"{r['mxf']:.5f}", f"{r['sxf']:.5f}", f"{r['sxf'] / prior_sd_x:.5f}",
                        f"{r['myf']:.5f}", f"{r['syf']:.5f}", f"{r['syf'] / prior_sd_y:.5f}",
                        f"{lib.kio[im]:g}", f"{lib.rho[im]:.6g}", f"{lib.V[im]:.4f}", f"{lib.vi[im]:.5f}",
                        f"{r['chi2'][im]:.4f}"])
    with open(HERE / "FIG3A_node_weights.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["node", "ln_rho", "ln_V", "x_ln_rho_over_V", "y_ln_rhoV"] +
                   [f"post_w_prior[{s}]" for s in SHORT] + [f"flat_w[{s}]" for s in SHORT])
        for j in range(nn):
            row = [j, f"{n_rho[j]:.5f}", f"{n_V[j]:.5f}", f"{n_rho[j] - n_V[j]:.5f}", f"{n_rho[j] + n_V[j]:.5f}"]
            row += [f"{res[n]['node_wp'][j]:.6g}" for n, _, _ in PROT]
            row += [f"{res[n]['node_wf'][j]:.6g}" for n, _, _ in PROT]
            w.writerow(row)

    # ---------- FIGURE A (log-log) and A rotated ----------
    tri = Triangulation(n_rho, n_V)
    tri.set_mask(tri_mask(tri, n_rho, n_V, 0.22))
    xl = (n_rho.min() - 0.15, n_rho.max() + 0.15)
    yl = (n_V.min() - 0.15, n_V.max() + 0.15)
    xs = np.linspace(*xl, 200)

    def draw_A(key, title_tag, stem, label):
        vmax = max(res[n][key].max() for n, _, _ in PROT)
        norm = LogNorm(vmin=1e-6, vmax=vmax)
        fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.6), sharex=True, sharey=True)
        for ax, (name, _, _) in zip(axes, PROT):
            r = res[name]
            vals = np.clip(r["node_wp" if key == "wp" else "node_wf"], 1e-6, None)
            mappable = ax.tripcolor(tri, vals, shading="gouraud", cmap="magma", norm=norm)
            for vi0 in [VI_LO, VI_HI]:
                ax.plot(xs, np.log(vi0) - xs, color="white", lw=1.2)
            for vi0 in [0.5, 0.7, 0.9]:
                ax.plot(xs, np.log(vi0) - xs, ls="--", color="0.75", lw=0.8)
            if key == "wp":
                mu_r, mu_v, sdx, sdy = r["mr"], r["mv"], r["sx"], r["sy"]
            else:
                mu_r, mu_v = wmean_sd(lnrho, r["wf"])[0], wmean_sd(lnV, r["wf"])[0]
                sdx, sdy = r["sxf"], r["syf"]
            ax.plot(mu_r, mu_v, marker="*", ms=14, mfc="cyan", mec="k", mew=0.6, ls="none", zorder=5)
            ax.plot(lnrho[r["im"]], lnV[r["im"]], marker="x", ms=8, color="lime", mew=2, ls="none", zorder=5)
            ax.set_title(f"{name}\nSD along ln(rho/V): {sdx:.2f}\nSD along ln(rho V): {sdy:.3f}", fontsize=8.5)
            ax.set_xlim(*xl)
            ax.set_ylim(*yl)
            ax.set_xlabel("ln rho  (rho in 1e6 cells/uL)")
        axes[0].set_ylabel("ln V  (V in pL)")
        cb = fig.colorbar(mappable, ax=axes, shrink=0.9, pad=0.01)
        cb.set_label(label)
        fig.suptitle(title_tag, fontsize=10.5, y=1.0)
        fig.text(0.01, -0.02, "White: support edges v_i = 0.40 and 0.99. Grey dashed: v_i = 0.5, 0.7, 0.9 "
                 "(constant v_i = slope -1). Cyan star: posterior mean. Green x: nine-shell MAP.", fontsize=7.5)
        savefig(fig, stem)

    draw_A("wp", "A. Posterior is a ridge along a constant-v_i line for single-Delta data and a blob for mixed and nine-shell data "
           "(CDMD cortex-like signal, prior weight q, sum over k_io)",
           "FIG3A_posterior_heatmap_prior", "posterior weight per library node (sums to 1 per panel)")
    draw_A("wf", "A (prior-free). Same, with equal weight per library entry instead of the library prior q",
           "FIG3A_posterior_heatmap_prior_free", "weight per library node, no prior (sums to 1 per panel)")

    # rotated heatmap: x = ln(rho/V), y = ln(v_i); linear colour per panel; HPD contours; scale bars
    Xn, Yn = n_rho - n_V, n_rho + n_V
    tri_r = Triangulation(Xn, Yn)
    tri_r.set_mask(tri_mask(tri_r, Xn, Yn, 0.5))
    XL = (-6.0, 5.0)
    YL = (np.log(VI_LO) - 0.02, np.log(VI_HI) + 0.02)
    ex = np.arange(XL[0], XL[1] + 0.1, 0.1)
    ey = np.arange(YL[0], YL[1] + 0.01, 0.01)
    cxg, cyg = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.6), sharex=True, sharey=True)
    for ax, (name, _, _) in zip(axes, PROT):
        r = res[name]
        w = r["node_wp"]
        mappable = ax.tripcolor(tri_r, w / w.max(), shading="gouraud", cmap="magma", vmin=0, vmax=1)
        H = np.histogram2d(Xn, Yn, bins=[ex, ey], weights=w)[0]
        H = gaussian_filter(H, 1.0)
        H = H / H.sum()
        t90, t50 = hpd_thresholds(H, [0.90, 0.50])  # density thresholds enclosing 90% and 50% of mass
        ax.contour(cxg, cyg, H.T, levels=sorted([t90, t50]), colors="white",
                   linestyles=["--", "-"] if t90 < t50 else ["-", "--"], linewidths=1.4)
        ax.axhline(np.log(VI_LO), color="white", lw=0.8, alpha=0.6)
        ax.axhline(np.log(VI_HI), color="white", lw=0.8, alpha=0.6)
        ax.plot(r["mx"], r["my"], marker="*", ms=13, mfc="cyan", mec="k", mew=0.6, ls="none", zorder=5)
        im = r["im"]
        ax.plot(lnrho[im] - lnV[im], lnrho[im] + lnV[im], marker="x", ms=8, color="lime", mew=2, ls="none", zorder=5)
        # 0.5 ln unit scale bars (x horizontal inside panel; y vertical in right margin, see README)
        yb = YL[0] + 0.03
        ax.plot([XL[0] + 0.3, XL[0] + 0.8], [yb, yb], color="white", lw=3, solid_capstyle="butt")
        ax.text(XL[0] + 0.3, yb + 0.012, "0.5 (x)", color="white", fontsize=7)
        tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.plot([1.03, 1.03], [YL[1] - 0.5 - 0.05, YL[1] - 0.05], transform=tr, color="k", lw=3,
                clip_on=False, solid_capstyle="butt")
        ax.text(1.05, YL[1] - 0.3, "0.5 (y)", transform=tr, fontsize=7, va="center")
        ax.set_title(f"{name}\nSD x: {r['sx']:.2f}   SD y: {r['sy']:.3f}", fontsize=8.5)
        ax.set_xlim(*XL)
        ax.set_ylim(*YL)
        ax.set_xlabel("x = ln(rho/V)  size versus count")
    axes[0].set_ylabel("y = ln(v_i) = ln(rho V)  packing")
    cb = fig.colorbar(mappable, ax=axes, shrink=0.9, pad=0.01)
    cb.set_label("posterior weight, linear, each panel scaled to its maximum")
    fig.suptitle("A (rotated). Single-Delta data give a horizontal streak (size unconstrained at fixed packing); "
                 "mixed and nine-shell data give a spot", fontsize=10.5, y=1.0)
    fig.text(0.01, -0.03, "Contours: white dashed 90% and solid 50% highest-density regions of the posterior mass "
             "(smoothed, 1 bin). Scale bars: 0.5 ln units in x (inside) and y (right margin, longer than the support "
             "range of 0.31). Cyan star: posterior mean. Green x: nine-shell MAP.", fontsize=7.2)
    savefig(fig, "FIG3A_rotated_heatmap")

    # ---------- FIGURE B ----------
    BIN = 0.10
    edges_x = np.arange(xr.min() - 0.3, xr.max() + 0.3, BIN)
    edges_y = np.arange(yr.min() - 0.1, yr.max() + 0.1, BIN)
    cx = 0.5 * (edges_x[1:] + edges_x[:-1])
    cy = 0.5 * (edges_y[1:] + edges_y[:-1])
    node_x, node_y = n_rho - n_V, n_rho + n_V
    fig = plt.figure(figsize=(9.5, 9.0))
    gs = GridSpec(4, 4, figure=fig, hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[1:, :3])
    axt = fig.add_subplot(gs[0, :3], sharex=ax)
    axr = fig.add_subplot(gs[1:, 3], sharey=ax)
    ax.scatter(node_x, node_y, s=4, color="0.6", alpha=0.5, lw=0)
    ax.axhline(np.log(VI_LO), color="k", lw=0.9)
    ax.axhline(np.log(VI_HI), color="k", lw=0.9)
    for vi0 in [0.5, 0.7, 0.9]:
        ax.axhline(np.log(vi0), color="0.6", ls="--", lw=0.8)
    px0 = np.histogram(xr, bins=edges_x, weights=lib.q)[0]
    py0 = np.histogram(yr, bins=edges_y, weights=lib.q)[0]
    dens_px = gaussian_filter1d(px0 / (px0.sum() * BIN), 2)
    dens_py = gaussian_filter1d(py0 / (py0.sum() * BIN), 2)
    axt.fill_between(cx, 0, dens_px, color="0.85", label="prior")
    axr.fill_betweenx(cy, 0, dens_py, color="0.85")
    for k_idx, (name, _, col) in enumerate(PROT):
        r = res[name]
        H = np.histogram2d(xr, yr, bins=[edges_x, edges_y], weights=r["wp"])[0]
        H = gaussian_filter(H, 1.5)
        H = H / H.sum()
        t95, t68 = hpd_levels(H)
        ax.contour(cx, cy, H.T, levels=[t95, t68], colors=[col, col], linestyles=["--", "-"], linewidths=[1.1, 1.8])
        ax.plot(r["mx"], r["my"], marker="o", ms=5, color=col, mec="k", mew=0.5, ls="none")
        px = np.histogram(xr, bins=edges_x, weights=r["wp"])[0]
        py = np.histogram(yr, bins=edges_y, weights=r["wp"])[0]
        dx_ = gaussian_filter1d(px / (px.sum() * BIN), 2)
        dy_ = gaussian_filter1d(py / (py.sum() * BIN), 2)
        lab = (f"{SHORT[k_idx]}: SD x {r['sx']:.3f} ({r['sx'] / prior_sd_x:.2f}), "
               f"SD y {r['sy']:.3f} ({r['sy'] / prior_sd_y:.2f})")
        axt.plot(cx, dx_, color=col, lw=1.8, label=lab)
        axr.plot(dy_, cy, color=col, lw=1.8)
    ax.set_xlabel("x = ln(rho/V)  size versus count  (rho in 1e6 cells/uL, V in pL)")
    ax.set_ylabel("y = ln(rho V) = ln v_i  packing")
    ax.set_xlim(edges_x[0], edges_x[-1])
    ax.set_ylim(edges_y[0], edges_y[-1])
    ax.text(0.02, 0.97, "solid: 68% HPD, dashed: 95% HPD\nhorizontal lines: constant v_i\n(black: support 0.40, 0.99)",
            transform=ax.transAxes, fontsize=7.5, va="top")
    axt.set_ylabel("density", fontsize=8)
    axt.tick_params(labelbottom=False)
    axt.legend(fontsize=6.8, loc="upper left", frameon=False)
    axr.set_xlabel("density", fontsize=8)
    axr.tick_params(labelleft=False)
    fig.suptitle("B. In rotated coordinates the posterior concentrates along x = ln(rho/V) and is narrow in y = ln(rho V): "
                 "the packing is pinned, size versus count is not", fontsize=10, y=0.99)
    fig.text(0.01, 0.005, "Marginal curves: posterior weight (kio marginalised), bin 0.10, Gaussian smoothing "
             "(2 bins 1D, 1.5 bins 2D). Prior = grey. SD ratios: post / prior (prior from library quadrature weights q).",
             fontsize=7.2)
    savefig(fig, "FIG3B_rotated_posterior")

    # ---------- FIGURE C ----------
    ns = res["All nine shells"]
    k0 = ns["im"]
    kio0 = lib.kio[k0]
    x0, y0 = xr[k0], yr[k0]
    print(f"nine-shell MAP: kio {kio0:g}, x0 {x0:.4f}, y0 {y0:.4f} (vi {np.exp(y0):.4f})")
    ent = np.flatnonzero(lib.kio == kio0)
    S9 = lib.signals(NINE_CDMD)
    lnS9 = np.log(np.clip(S9, 1e-12, None))
    u_e, v_e = lnrho[ent], lnV[ent]
    xw = x0 + np.round(np.linspace(-1.2, 1.2, 13), 3)
    walk_rows = []
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 9.0))
    axA, axB, axC, axD = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    for k_idx, (name, idx, col) in enumerate(PROT):
        sdw, sds, angs, dists = [], [], [], []
        for xq in xw:
            uq, vq = 0.5 * (y0 + xq), 0.5 * (y0 - xq)
            F, dmin = local_fisher(uq, vq, u_e, v_e, lnS9[ent], idx, k=25)
            lam, V = np.linalg.eigh(F)
            ang = np.degrees(np.arccos(np.clip(abs(V[:, 0] @ DIR_ALONG), 0, 1)))
            sdw.append(1 / np.sqrt(lam[0]))
            sds.append(1 / np.sqrt(lam[1]))
            angs.append(ang)
            dists.append(dmin)
            walk_rows.append([name, "fisher_walk", f"{xq:.4f}", f"{y0:.4f}", f"{uq:.4f}", f"{vq:.4f}", f"{kio0:g}",
                              f"{1 / np.sqrt(lam[0]):.5g}", f"{1 / np.sqrt(lam[1]):.5g}", f"{ang:.2f}",
                              f"{dmin:.4f}", f"{lam[0]:.5g}", f"{lam[1]:.5g}", ""])
        sdw, sds, angs, dists = map(np.array, (sdw, sds, angs, dists))
        ok = dists < 0.15
        axA.plot(xw[ok], sdw[ok], color=col, lw=2, marker="o", ms=3.5, label=f"{SHORT[k_idx]}: weak")
        axA.plot(xw[ok], sds[ok], color=col, lw=1, ls="--")
        axB.plot(xw[ok], angs[ok], color=col, lw=2, marker="o", ms=3.5, label=SHORT[k_idx])

    # profile curves: min delta chi2 per bin (profile over all k_io)
    def profile(v, d, edges):
        idx_b = np.digitize(v, edges) - 1
        good = (idx_b >= 0) & (idx_b < len(edges) - 1) & np.isfinite(d)
        out = np.full(len(edges) - 1, np.inf)
        np.minimum.at(out, idx_b[good], d[good])
        out[np.isinf(out)] = np.nan
        return out

    XMIN, XMAX = -9.8, 5.6
    edges_c = np.arange(XMIN, XMAX + H_GRID, H_GRID)
    cen_c = 0.5 * (edges_c[1:] + edges_c[:-1])
    yb_lo, yb_hi = np.log(VI_LO) - 0.02, np.log(VI_HI) + 0.02
    edges_d = np.arange(yb_lo, yb_hi + H_GRID, H_GRID)
    cen_d = 0.5 * (edges_d[1:] + edges_d[:-1])
    tol_list = [H_GRID / 2, H_GRID, 2 * H_GRID, 4 * H_GRID, 8 * H_GRID]
    tol_used = None
    for k_idx, (name, idx, col) in enumerate(PROT):
        dchi = res[name]["chi2"] - res[name]["chi2"].min()
        dchi_all = dchi  # all k_io entries
        band_y = np.abs(yr - y0) <= H_GRID / 2
        pc = profile(xr[band_y], dchi_all[band_y], edges_c)
        plot_connected(axC, cen_c, pc, col, SHORT[k_idx])
        # widen the x tolerance until >= 90% of the y-bins are populated
        for tol in tol_list:
            band_x = np.abs(xr - x0) <= tol
            pd_ = profile(yr[band_x], dchi_all[band_x], edges_d)
            frac = np.isfinite(pd_).mean()
            if frac >= 0.9:
                break
        tol_used = tol
        axD.plot(cen_d, np.clip(pd_, 1e-3, None), color=col, lw=1.8, marker="o", ms=2.5, label=SHORT[k_idx])
        walk_rows.append([name, "profile_chi2_along", "", "", "", "", "", "", "", "", "", "", "", ""])
        for xv, dv in zip(cen_c, pc):
            if np.isfinite(dv):
                walk_rows.append([name, "chi2_along_profile", f"{xv:.4f}", f"{y0:.4f}", "", "", "", "", "", "", "",
                                  "", "", f"{dv:.4f}"])
        for yv, dv in zip(cen_d, pd_):
            if np.isfinite(dv):
                walk_rows.append([name, "chi2_across_profile", f"{x0:.4f}", f"{yv:.4f}", "", "", "", "", "", "", "",
                                  "", "", f"{dv:.4f}"])

    axA.set_yscale("log")
    axA.set_xlabel("x = ln(rho/V) along the constant-v_i line (y fixed at nine-shell fit)")
    axA.set_ylabel("CRLB SD (ln units), fixed amplitude")
    axA.set_title("(a) Fisher bound: solid = weak, dashed = strong (indicative)", fontsize=9.5)
    axA.legend(fontsize=7.5, frameon=False)
    axB.set_xlabel("x = ln(rho/V) along the constant-v_i line")
    axB.set_ylabel("angle (deg), weak eigvec vs constant-v_i")
    axB.set_ylim(0, 90)
    axB.set_title("(b) Weak direction vs constant v_i (indicative)", fontsize=9.5)
    axB.legend(fontsize=7.5, frameon=False)
    XLIM = (XMIN, XMAX)
    for a, lbl, xlab in [
        (axC, "(c) Min delta chi2 vs ln(rho/V) (profile over k_io)\nband: |ln v_i - nine-shell| <= half grid step",
         "x = ln(rho/V)  (bin width one grid step)"),
    ]:
        a.set_yscale("log")
        a.set_xlim(*XLIM)
        a.set_ylim(1e-2, 1e3)
        a.axhline(3.84, color="0.5", ls=":", lw=1)
        a.set_xlabel(xlab)
        a.set_ylabel("delta chi2 (log)")
        a.set_title(lbl, fontsize=8.5)
        a.legend(fontsize=7.5, frameon=False, loc="lower right")
    axD.set_yscale("log")
    axD.set_ylim(1e-2, 1e3)
    axD.axhline(3.84, color="0.5", ls=":", lw=1)
    axD.set_xlabel("y = ln v_i  (bin width one grid step)")
    axD.set_ylabel("delta chi2 (log)")
    axD.set_title(f"(d) Min delta chi2 vs ln v_i (profile over k_io)\nband: |ln(rho/V) - nine-shell| <= {tol_used:.3f}",
                  fontsize=8.5)
    axD.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("C. Single-Delta valleys are shallow along ln(rho/V) and walls are steep along ln v_i; "
                 "the dotted line is chi2 = 3.84", fontsize=10, y=0.995)
    fig.text(0.01, 0.005, f"(a),(b): local quadratic regression of ln S over 25 nearest nodes on an irregular grid; "
             f"indicative only. (c),(d): profile over all k_io (min over k_io per bin); (d) tolerance {tol_used:.3f} "
             f"in ln(rho/V).", fontsize=7.2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    savefig(fig, "FIG3C_fisher_walk_and_chi2_profiles")

    with open(HERE / "FIG3C_fisher_walk_and_chi2_profiles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "kind", "x_ln_rho_over_V", "ln_vi_or_fixed", "ln_rho", "ln_V", "kio",
                    "CRLB_SD_weak_ln", "CRLB_SD_strong_ln", "angle_weak_vs_constant_vi_deg", "dist_to_25th_neighbour",
                    "fisher_eig_weak", "fisher_eig_strong", "delta_chi2_profile"])
        w.writerows(walk_rows)
    print(f"tolerance for panel d {tol_used:.4f}")

    yr_lim = (np.log(VI_LO) - 0.02, np.log(VI_HI) + 0.02)
    # ---------- FIGURE D: CDMD vs Connectome 2.0, nine shells, rotated ----------
    libc = Lib(LIB_C2)
    measc = load_meas(MEAS_C2, COL_C2)
    nodec, nnc, nrc, nVc = node_info(libc)
    rc = analyse(libc, measc, NINE_C2, list(range(9)), None)
    rd = analyse(lib, meas, NINE_CDMD, list(range(9)), None)
    Xc, Yc = nrc - nVc, nrc + nVc
    node_wc = np.bincount(nodec, rc["wp"], minlength=nnc)
    node_wd = np.bincount(node, rd["wp"], minlength=nn)
    tri_c = Triangulation(Xc, Yc)
    tri_c.set_mask(tri_mask(tri_c, Xc, Yc, 0.5))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    vmax = max(node_wc.max(), node_wd.max())
    norm = LogNorm(vmin=1e-6, vmax=vmax)
    datasets = [
        ("CDMD (delta 8 ms; Delta 19/49 ms), nine shells", tri_r, node_wd, rd, lib),
        ("Connectome 2.0 (delta 6 ms; Delta 13/30 ms), nine shells", tri_c, node_wc, rc, libc),
    ]
    rows_out = []
    for ax, (title, tri_x, vals, r, L_) in zip(axes, datasets):
        mappable = ax.tripcolor(tri_x, np.clip(vals, 1e-6, None), shading="gouraud", cmap="magma", norm=norm)
        ax.axhline(np.log(VI_LO), color="white", lw=1.2)
        ax.axhline(np.log(VI_HI), color="white", lw=1.2)
        for vi0 in [0.5, 0.7, 0.9]:
            ax.axhline(np.log(vi0), color="0.75", ls="--", lw=0.8)
        ax.plot(r["mx"], r["my"], marker="*", ms=14, mfc="cyan", mec="k", mew=0.6, ls="none", zorder=5)
        im = r["im"]
        ax.plot(L_.rho[im] * 0 + np.log(L_.rho[im]) - np.log(L_.V[im]),
                np.log(L_.rho[im]) + np.log(L_.V[im]), marker="x", ms=8, color="lime", mew=2, ls="none", zorder=5)
        ax.set_title(f"{title}\nposterior mean x = {r['mx']:.2f}, y = {r['my']:.3f}; SD x {r['sx']:.2f}, SD y {r['sy']:.3f}",
                     fontsize=8.5)
        ax.set_xlabel("x = ln(rho/V)  size versus count")
        ax.set_xlim(min(Xn.min(), Xc.min()) - 0.3, max(Xn.max(), Xc.max()) + 0.3)
        ax.set_ylim(*yr_lim)
        rows_out.append([title, f"{r['mx']:.4f}", f"{r['my']:.4f}", f"{r['sx']:.4f}", f"{r['sy']:.4f}",
                         f"{L_.kio[im]:g}", f"{L_.rho[im]:.5g}", f"{L_.V[im]:.4f}", f"{L_.vi[im]:.5f}",
                         f"{r['chi2'][im]:.4f}"])
    axes[0].set_ylabel("y = ln(v_i) = ln(rho V)  packing")
    cb = fig.colorbar(mappable, ax=axes, shrink=0.9, pad=0.01)
    cb.set_label("posterior weight per library node (sums to 1 per panel)")
    fig.suptitle("D. Same nine-shell rotated posterior for two datasets: spots at similar ln(v_i) "
                 "but at different ln(rho/V)", fontsize=10.5, y=1.0)
    fig.text(0.01, -0.03, "C2 signal: sub-01 preprocessed, 2nd-moment, cortex-like tail (column "
             f"'{COL_C2}' in preproc_test_signals.csv). CDMD signal: '{COL_CDMD}'. Cyan star: posterior mean; "
             "green x: MAP.", fontsize=7.5)
    savefig(fig, "FIG3D_rotated_CDMD_vs_C2_nine_shell")
    with open(HERE / "FIG3D_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "post_mean_x", "post_mean_y", "post_sd_x", "post_sd_y",
                    "map_kio", "map_rho", "map_V", "map_vi", "map_chi2"])
        w.writerows(rows_out)
    print("C2 nine-shell:", rows_out[1])
    print("CDMD nine-shell:", rows_out[0])
    print("done")


if __name__ == "__main__":
    main()
