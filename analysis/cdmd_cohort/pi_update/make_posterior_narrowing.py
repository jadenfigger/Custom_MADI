"""Clean marginal posteriors: single-Delta vs mixed-Delta vs all 9 shells, for cortical GM, cerebral WM and putamen.

For each region the posterior is computed for one representative signal: the region-averaged, direction-averaged
signal of sub-001 ses-01 (part-real), fitted exactly as scripts/fit_data.py --method bayes does (same library,
candidates from madi.fitters.prepare_bayes_candidates with v_i 0.40-0.99 and no free water, quadrature prior,
Gaussian likelihood with the per-voxel sigma_m = 0.010934). Averaging over the region removes voxel noise from the
signal, so each curve is the posterior a typical voxel with this region's typical decay would have at the
fit's noise level. Prior and posteriors are drawn as weighted kernel densities (log axes for rho, V and t_ex)
so the discrete library grid does not alias into spikes.

Columns: k_io, t_ex = (1 - v_i) / k_io, rho, V, v_i.  Under each density: posterior median and 90% interval per
protocol.  Writes pi_update/figure_posterior_narrowing.png; with --all-shells it adds the single-Delta arms that use
all of that Delta's shells (A6: Delta19 b 1500-6000, 5 shells; A7: Delta49 b 2300-9850, 4 shells) and writes
pi_update/figure_posterior_narrowing_allshells.png.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_posterior_narrowing.py [--all-shells]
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
import prior_explainer as PE  # noqa: E402  (sets up the repo / scripts paths)
import common as C  # noqa: E402
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
LABEL = {"A1_D19": "Δ19 only", "A2_D49": "Δ49 only", "A3_mixA": "Mixed A", "A4_mixB": "Mixed B", "A8_all": "All 9",
         "A6_D19_all": "Δ19 all 5", "A7_D49_all": "Δ49 all 4"}
ARMS_ALLSHELLS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
COLOR = {**C.ARM_COLOR, "A6_D19_all": "#5b2a86", "A7_D49_all": "#b48fd0"}
PE.ARMS.update({"A6_D19_all": [19], "A7_D49_all": [49]})
REGIONS = ["cortical_GM", "cerebral_WM", "putamen"]
# key: (axis label, log axis, kernel bandwidth in plotted coordinates, x-limits)
PARAMS = {
    "kio": (r"$k_{io}$ (s$^{-1}$)", False, 4.5, (0, 130)),
    "tex": (r"$t_{ex}$ (ms)", True, 0.18, (0.3, 300)),
    "rho": (r"$\rho$ (10$^6$ cells/µL)", True, 0.13, (0.05, 10)),
    "V": (r"$V$ (pL)", True, 0.17, (0.04, 30)),
    "vi": (r"$v_i$", False, 0.025, (0.4, 1.0)),
}
LW = {"A1_D19": 1.6, "A2_D49": 1.6, "A3_mixA": 1.6, "A4_mixB": 1.6, "A8_all": 2.0, "A6_D19_all": 1.8,
      "A7_D49_all": 1.8}
INK, MUTED, PRIOR = "#222222", "#6b6b6b", "#9a9a9a"


def wquant(x, w, qs):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c /= c[-1]
    return np.interp(qs, c, x[o])


def kde(t, w, grid, bw):
    """Weighted Gaussian kernel density on `grid` (all in plotted coordinates), area 1."""
    keep = w > w.max() * 1e-9
    d = np.exp(-0.5 * ((grid[:, None] - t[keep][None, :]) / bw) ** 2) @ w[keep]
    return d / np.trapezoid(d, grid)


def compute(arms=ARMS):
    lib = load_library(str(PE.LIB))
    meta = load_library_meta(str(PE.LIB))
    reg = C.get_geom(PE.SUB, PE.SES, PE.PART).region_idx()
    post, par, prior = {}, None, None
    for arm in arms:
        measured, fit_triples, mask_idx, shape, mask_path = PE.load_arm(arm, meta["b_values"])
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        p = dict(kio=np.asarray(kios, float), rho=np.asarray(rhos, float) / 1e6, V=np.asarray(Vs, float))
        p["vi"] = p["rho"] * p["V"]
        with np.errstate(divide="ignore"):
            p["tex"] = np.where(p["kio"] > 0, 1000.0 * (1.0 - p["vi"]) / p["kio"], np.inf)
        if par is None:
            par, prior = p, np.asarray(q, float)
        else:  # the candidate set (and its order) must not depend on the arm
            assert all(np.array_equal(par[k], p[k]) for k in ("kio", "rho", "V"))
        for region in REGIONS:
            rows = PE.native_rows(mask_path, mask_idx, shape, reg[region])
            m = np.asarray(measured, float)[rows[rows >= 0]].mean(axis=0, keepdims=True)
            post[(arm, region)] = PE.posterior(m, np.asarray(L, float), prior)[0]
        print("  posterior", arm, flush=True)
    return par, prior, post


def main(arms=ARMS, out_name="figure_posterior_narrowing.png"):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    par, prior, post = compute(arms)
    nr, nc = len(REGIONS), len(PARAMS)
    fig = plt.figure(figsize=(14.2, 9.6))
    outer = fig.add_gridspec(nr, nc, hspace=0.42, wspace=0.16, left=0.07, right=0.99, top=0.905, bottom=0.085)
    for r, region in enumerate(REGIONS):
        for c, (key, (lab, logx, bw, xlim)) in enumerate(PARAMS.items()):
            sub = outer[r, c].subgridspec(2, 1, height_ratios=[2.3, 0.2 * len(arms)], hspace=0.05)
            ax, axi = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            x = par[key]
            # t_ex is +inf for k_io = 0 entries: park them at the right edge of the axis
            x = np.where(np.isfinite(x), x, xlim[1])
            tr = (lambda v: np.log10(np.clip(v, 1e-9, None))) if logx else (lambda v: v)
            lo, hi = tr(np.array(xlim, float))
            grid = np.linspace(lo, hi, 600)
            gx = 10 ** grid if logx else grid
            pd_ = kde(tr(x), prior / prior.sum(), grid, bw)
            ax.fill_between(gx, pd_, color=PRIOR, alpha=0.18, lw=0)
            ax.plot(gx, pd_, color=PRIOR, lw=1.0, ls=(0, (3, 2)))
            top = pd_.max()
            for i, arm in enumerate(arms):
                w = post[(arm, region)]
                d = kde(tr(x), w, grid, bw)
                top = max(top, d.max())
                ax.plot(gx, d, color=COLOR[arm], lw=LW[arm], zorder=3 + (arm == "A8_all"))
                q05, q50, q95 = wquant(x, w, [0.05, 0.5, 0.95])
                yy = len(arms) - 1 - i
                axi.hlines(yy, q05, q95, color=COLOR[arm], lw=3.2, alpha=0.85)
                axi.plot(q50, yy, "o", ms=4.2, color="white", mec=COLOR[arm], mew=1.4, zorder=3)
            ax.set_ylim(0, top * 1.06)
            for a in (ax, axi):
                a.set_xlim(*xlim)
                if logx:
                    a.set_xscale("log")
                for s in ("top", "right", "left"):
                    a.spines[s].set_visible(False)
                a.set_yticks([])
            ax.tick_params(labelbottom=False, length=0)
            axi.set_ylim(-0.7, len(arms) - 0.3)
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
                axi.set_yticks(range(len(arms)))
                axi.set_yticklabels([LABEL[a] for a in arms[::-1]], fontsize=7)
                axi.tick_params(axis="y", length=0, pad=2)
    handles = [plt.Line2D([], [], color=COLOR[a], lw=LW[a], label=LABEL[a]) for a in arms]
    handles.append(matplotlib.patches.Patch(facecolor=PRIOR, alpha=0.3, edgecolor=PRIOR, ls="--", label="prior"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.012))
    title = ("Marginal posteriors by protocol: one Δ vs two Δ (three shells each) vs all nine shells" if len(arms) == 5
             else "Marginal posteriors by protocol: one Δ (3 shells or all of its shells) vs two Δ (3 shells) vs all 9")
    fig.suptitle(title,
                 fontsize=11.5, x=0.07, ha="left", y=0.985)
    fig.text(0.07, 0.968, "Region-averaged signal of sub-001 (part-real), Bayes fit as in fit_data.py (σ_m = 0.0109); "
             "curves are kernel-smoothed densities (area 1).\n"
             "Bars under each panel: posterior median (dot) and 90% "
             "interval.  t_ex = (1 − v_i)/k_io; k_io = 0 entries sit at the right edge.  Dashed grey = prior.",
             fontsize=7.8, color=MUTED, va="top", linespacing=1.4)
    out = HERE / out_name
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)
    for region in REGIONS:
        for key in PARAMS:
            x = np.where(np.isfinite(par[key]), par[key], np.nan)
            ok = np.isfinite(x)
            widths = []
            for arm in arms:
                w = post[(arm, region)][ok]
                q05, q95 = wquant(x[ok], w, [0.05, 0.95])
                widths.append(f"{LABEL[arm]} {q05:.3g}-{q95:.3g}")
            print(f"  {region:12s} {key:4s} 90%: " + "; ".join(widths))


if __name__ == "__main__":
    if "--all-shells" in sys.argv[1:]:
        main(ARMS_ALLSHELLS, "figure_posterior_narrowing_allshells.png")
    else:
        main()
