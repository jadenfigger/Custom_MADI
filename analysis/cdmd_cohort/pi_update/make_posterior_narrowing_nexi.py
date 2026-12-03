"""NEXI counterpart of figure_posterior_narrowing.png: marginal posteriors per protocol for cortical GM, cerebral WM
and putamen, same data and same layout.

Signal: region-averaged S/S0 of sub-001 ses-01 (part-real), from the same shell averages and inclusion mask as the
voxelwise NEXI fits (nexi_comparison/fit_nexi.py, variant "smex": exact PGSE waveform, delta 8 ms, S0 fixed to b0).
Model and prior: the fit_nexi.py grid (272k entries; t_ex 1-150 ms log-spaced, i.e. log-uniform prior; Di, De, f
uniform; Di >= De) with the Gaussian likelihood at the same sigma_m = 0.010934 as MADI. Each protocol uses only its
own shells (columns of the 9-shell dictionary), exactly as for the MADI figure. NEXI with a single Delta is fitted as
it stands: the model is then poorly identified, which is the point of the comparison.

Columns: r_ie = (1 - f) / t_ex (neurite efflux rate, the k_io analogue), t_ex, f (neurite fraction, the v_i analogue),
Di, De.  Writes pi_update/figure_posterior_narrowing_nexi.png.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_posterior_narrowing_nexi.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "nexi_comparison"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
import fit_nexi as FN  # noqa: E402
import nexi_model as nm  # noqa: E402
from make_posterior_narrowing import ARMS, INK, LABEL, LW, MUTED, PRIOR, REGIONS, kde, wquant  # noqa: E402

SUB, SES, PART = "sub-001", "ses-01", "real"
# shells (b in ms/um^2, Delta in ms) used by each protocol arm; must match the MADI arms (README / run_arms.py)
ARM_SHELLS = {
    "A1_D19": [(2.4, 19), (4.75, 19), (6.0, 19)],
    "A2_D49": [(2.3, 49), (4.25, 49), (6.75, 49)],
    "A3_mixA": [(2.4, 19), (6.0, 19), (4.25, 49)],
    "A4_mixB": [(2.3, 49), (6.75, 49), (4.75, 19)],
    "A8_all": None,  # all nine
}
# key: (axis label, log axis, kernel bandwidth in plotted coordinates, x-limits)
PARAMS = {
    "rie": (r"$r_{ie} = (1-f)/t_{ex}$ (s$^{-1}$)", True, 0.07, (0.5, 1000)),
    "tex": (r"$t_{ex}$ (ms)", True, 0.07, (0.8, 200)),
    "f": (r"neurite fraction $f$", False, 0.03, (0.05, 0.95)),
    "Di": (r"$D_i$ (µm²/ms)", False, 0.15, (0, 3.6)),
    "De": (r"$D_e$ (µm²/ms)", False, 0.08, (0, 3.6)),
}


def compute():
    g = C.get_geom(SUB, SES, PART)
    Y, b, Dl, _s0, _src = FN.load_signals(SUB, SES, PART, "smex", g.keep)
    keep_flat = np.flatnonzero(g.keep.ravel())
    reg = g.region_idx()
    sig = {r: Y[np.searchsorted(keep_flat, reg[r])].mean(axis=0) for r in REGIONS}
    P = FN.make_grid()
    M = nm.smex_dictionary(P, b, Dl, FN.DELTA_SMALL, nm.XI, nm.WXI, FN.N_RAMP)
    tex, Di, De, f = P.T
    par = dict(rie=1000.0 * (1.0 - f) / tex, tex=tex, f=f, Di=Di, De=De)
    post = {}
    for arm, shells in ARM_SHELLS.items():
        cols = np.arange(len(b)) if shells is None else np.array(
            [int(np.flatnonzero(np.isclose(b, bb) & (Dl == D))[0]) for bb, D in shells])
        for region in REGIONS:
            r = ((M[:, cols] - sig[region][cols]) ** 2).sum(axis=1)
            lw = -(r - r.min()) / (2.0 * C.SIGMA_M ** 2)   # flat prior on the grid = log-uniform in t_ex
            w = np.exp(lw)
            post[(arm, region)] = w / w.sum()
        print("  posterior", arm, flush=True)
    return par, np.full(len(P), 1.0 / len(P)), post


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    par, prior, post = compute()
    nr, nc = len(REGIONS), len(PARAMS)
    fig = plt.figure(figsize=(14.2, 9.6))
    outer = fig.add_gridspec(nr, nc, hspace=0.42, wspace=0.16, left=0.07, right=0.99, top=0.905, bottom=0.085)
    for r, region in enumerate(REGIONS):
        for c, (key, (lab, logx, bw, xlim)) in enumerate(PARAMS.items()):
            sub = outer[r, c].subgridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.05)
            ax, axi = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            x = par[key]
            tr = (lambda v: np.log10(v)) if logx else (lambda v: v)
            lo, hi = tr(np.array(xlim, float))
            grid = np.linspace(lo, hi, 600)
            gx = 10 ** grid if logx else grid
            pd_ = kde(tr(x), prior, grid, bw)
            ax.fill_between(gx, pd_, color=PRIOR, alpha=0.18, lw=0)
            ax.plot(gx, pd_, color=PRIOR, lw=1.0, ls=(0, (3, 2)))
            top = pd_.max()
            for i, arm in enumerate(ARMS):
                w = post[(arm, region)]
                d = kde(tr(x), w, grid, bw)
                top = max(top, d.max())
                ax.plot(gx, d, color=C.ARM_COLOR[arm], lw=LW[arm], zorder=3 + (arm == "A8_all"))
                q05, q50, q95 = wquant(x, w, [0.05, 0.5, 0.95])
                yy = len(ARMS) - 1 - i
                axi.hlines(yy, q05, q95, color=C.ARM_COLOR[arm], lw=3.2, alpha=0.85)
                axi.plot(q50, yy, "o", ms=4.2, color="white", mec=C.ARM_COLOR[arm], mew=1.4, zorder=3)
            ax.set_ylim(0, top * 1.06)
            for a in (ax, axi):
                a.set_xlim(*xlim)
                if logx:
                    a.set_xscale("log")
                for s in ("top", "right", "left"):
                    a.spines[s].set_visible(False)
                a.set_yticks([])
            ax.tick_params(labelbottom=False, length=0)
            axi.set_ylim(-0.7, len(ARMS) - 0.3)
            axi.tick_params(length=2)
            axi.grid(axis="x", color="#ececec", lw=0.6)
            axi.set_axisbelow(True)
            if logx:
                axi.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            if r == nr - 1:
                axi.set_xlabel(lab)
            if r == 0:
                ax.set_title(lab, fontsize=10, pad=4)
            if c == 0:
                ax.text(-0.08, 0.5, C.REGION_PRETTY[region], transform=ax.transAxes, rotation=90, ha="right",
                        va="center", fontsize=10.5, color=INK)
                axi.set_yticks(range(len(ARMS)))
                axi.set_yticklabels([LABEL[a] for a in ARMS[::-1]], fontsize=7)
                axi.tick_params(axis="y", length=0, pad=2)
    handles = [plt.Line2D([], [], color=C.ARM_COLOR[a], lw=LW[a], label=LABEL[a]) for a in ARMS]
    handles.append(matplotlib.patches.Patch(facecolor=PRIOR, alpha=0.3, edgecolor=PRIOR, ls="--", label="prior"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.012))
    fig.suptitle("NEXI marginal posteriors by protocol: one Δ vs two Δ (three shells each) vs all nine shells",
                 fontsize=11.5, x=0.07, ha="left", y=0.985)
    fig.text(0.07, 0.968, "Region-averaged signal of sub-001 (part-real); NEXI/SMEX grid posterior as in fit_nexi.py "
             "(log-uniform t_ex 1-150 ms, uniform D_i ≥ D_e, f; σ_m = 0.0109, same as MADI); kernel-smoothed densities "
             "(area 1).\nBars under each panel: posterior median (dot) and 90% interval.  Dashed grey = prior.  "
             "t_ex is bounded at 150 ms, so mass piling up there means 'no exchange detected'.",
             fontsize=7.8, color=MUTED, va="top", linespacing=1.4)
    out = HERE / "figure_posterior_narrowing_nexi.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)
    for region in REGIONS:
        for key in PARAMS:
            iv = []
            for arm in ARMS:
                q05, q95 = wquant(par[key], post[(arm, region)], [0.05, 0.95])
                iv.append(f"{LABEL[arm]} {q05:.3g}-{q95:.3g}")
            print(f"  {region:12s} {key:4s} 90%: " + "; ".join(iv))


if __name__ == "__main__":
    main()
