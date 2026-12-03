"""Prior-free posterior figures for the post-abstract window test (FIG1 assignment).

fig1 : cortex (CDMD sub-002 anatomical cortex, Connectome 2.0 sub-01 cortex-like subset)
fig2 : deep-grey / striatum-like class (CDMD sub-002, Connectome 2.0 sub-01 preprocessed)
Four protocols each: short-Delta only, long-Delta only, mixed, all nine (shells as in the abstract script).

Per curve (see README.md):
  eq   : equal-weight marginal. Entry weight = 1 x (k_io node width). Each log10(rho) / log10(V) grid cell and each
         k_io unit gets equal prior weight, so the posterior is that for a prior uniform in (k_io, log rho, log V)
         on the library support (0.40 <= v_i <= 0.99). The abstract's physical-uniform weights q are not used.
  prof : profile likelihood exp(-(min chi2 at grid value - global min chi2)/2). No prior.
  q    : abstract-style posterior (library weights q times likelihood). Reported for the check only.
  prior: library prior q alone (grey reference, the abstract's prior).

Run from the repository root:
    PYTHONUTF8=1 python analysis/post_abstract_strategy/prior_free_figures/make_prior_free_figures.py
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

HERE = Path(__file__).resolve().parent
POST = HERE.parent
sys.path.insert(0, str(POST / "probes"))
import pas  # noqa: E402

WORK = POST / "work"
SIG = pas.SIGMA_M
CHI2_95 = 3.84
LOGSPEC = {"rho": (-2.0, 1.0, 127), "V": (np.log10(0.01), np.log10(200.0), 127)}   # nominal log10 grids
XLIM = {"kio": (0.0, 130.0), "rho": (0.05, 10.0), "V": (0.04, 30.0)}
PARAMS = ["kio", "rho", "V"]
PLABEL = {"kio": r"$k_{io}$ (s$^{-1}$)", "rho": r"$\rho$ (10$^6$ cells/µL)", "V": r"$V$ (pL)"}
PROTOS = ["short", "long", "mixed", "all9"]
PLAB = {"short": "Short-Δ only (3)", "long": "Long-Δ only (3)", "mixed": "Mixed (3)", "all9": "All nine"}
# protocol colours copied from make_abstract_v3_figures.py (A1_D19, A2_D49, A3_mixA, A8_all)
PCOL = {"short": "#0072B2", "long": "#56B4E9", "mixed": "#D55E00", "all9": "#333333"}
DSCOL = {"CDMD": "#111111", "C2": "#111111"}   # datasets are separated by line style, not colour
GREY = "#9a9a9a"

DATASETS = {
    "CDMD": dict(lib=WORK / "lib_d8_D19-49_allb_rhoV2x.npz", Ds=19.0, Dl=49.0,
                 name="CDMD (δ 8 ms, Δ 19/49 ms)"),
    "C2": dict(lib=WORK / "lib_d6_D13-30_allb_rhoV2x.npz", Ds=13.0, Dl=30.0,
               name="Connectome 2.0 (δ 6 ms, Δ 13/30 ms)"),
}
SIGNAL_SOURCES = {
    "cortex": {
        "CDMD": ("cortical_decay_figures/shell_signals_and_residuals.csv", "CDMD", "observed"),
        "C2": ("cortical_decay_figures/shell_signals_and_residuals.csv", "Connectome", "observed"),
    },
    "deepgrey": {
        "CDMD": ("work/window_test_matched_signals.csv", None, "CDMD mag mag 2nd-moment [striatum-like tail]"),
        "C2": ("work/preproc_test_signals.csv", None, "C2 sub-01pre mag 2nd-moment [striatum-like tail]"),
    },
}
SIGNAL_LABEL = {
    ("cortex", "CDMD"): "CDMD sub-002 anatomical cortex ROI, real-valued (60,786 voxels), class median",
    ("cortex", "C2"): "Connectome 2.0 sub-01 cortex-like subset, preprocessed magnitude (15,901 voxels), class median",
    ("deepgrey", "CDMD"): "CDMD sub-002 magnitude 2nd-moment striatum-like tail, class median",
    ("deepgrey", "C2"): "Connectome 2.0 sub-01 preprocessed magnitude 2nd-moment striatum-like tail, class median",
}


def read_signal(kind, ds):
    """Return dict {(Delta_ms, b): S} for the nine shells of one dataset and class."""
    rel, sel, col = SIGNAL_SOURCES[kind][ds]
    path = POST / rel
    out = {}
    if rel.endswith("shell_signals_and_residuals.csv"):
        df = pd.read_csv(path)
        df = df[df.dataset.str.startswith(sel)]
        for _, r in df.iterrows():
            out[(float(r.Delta_ms), float(r.b_s_per_mm2))] = float(r[col])
    else:
        df = pd.read_csv(path, index_col=0)
        D = DATASETS[ds]
        for lab, val in df[col].items():
            b_str, kind_str = lab.split()
            b = float(b_str[1:])
            D_ms = D["Ds"] if kind_str == "short" else D["Dl"]
            out[(D_ms, b)] = float(val)
    assert len(out) == 9, (kind, ds, len(out))
    return out


def protocol_shells(ds, proto):
    D = DATASETS[ds]
    Ds, Dl = D["Ds"], D["Dl"]
    return {
        "short": [(Ds, 2400.0), (Ds, 4750.0), (Ds, 6000.0)],
        "long": [(Dl, 2300.0), (Dl, 4250.0), (Dl, 6750.0)],
        "mixed": [(Ds, 2400.0), (Ds, 6000.0), (Dl, 4250.0)],
        "all9": [(Ds, 1500.0), (Ds, 2400.0), (Ds, 3450.0), (Ds, 4750.0), (Ds, 6000.0),
                 (Dl, 2300.0), (Dl, 4250.0), (Dl, 6750.0), (Dl, 9850.0)],
    }[proto]


def kio_bins(kio):
    nodes = np.unique(kio)
    edges = np.r_[nodes[0], 0.5 * (nodes[1:] + nodes[:-1]), nodes[-1]]
    idx = np.searchsorted(nodes, kio)
    return dict(idx=idx, n=len(nodes), centers=nodes, edges=edges, width=np.diff(edges), log=False)


def log_bins(x, key):
    lo, hi, n = LOGSPEC[key]
    step = (hi - lo) / (n - 1)
    idx = np.clip(np.rint((np.log10(x) - lo) / step).astype(int), 0, n - 1)
    centers = lo + step * np.arange(n)
    edges = lo + step * (np.arange(n + 1) - 0.5)
    return dict(idx=idx, n=n, centers=10 ** centers, edges=10 ** edges, width=np.full(n, step), log=True)


def values_of(key, lib):
    return {"kio": lib.kio, "rho": lib.rho, "V": lib.V}[key]


def step_xy(bn, mass):
    """Step-plot density (x, y) per plotted unit: mass per cell divided by cell width."""
    dens = mass / bn["width"]
    x = np.repeat(bn["edges"], 2)[1:-1]
    y = np.repeat(dens, 2)
    return x, y


def wquant(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw = cw / cw[-1]
    return np.interp(qs, cw, x[o])


def compute_dataset(ds, kind, lib):
    sig = read_signal(kind, ds)
    out = {}
    for proto in PROTOS:
        shells = protocol_shells(ds, proto)
        m = np.array([sig[s] for s in shells])
        S = lib.signals(shells)
        chi2 = (((m[None, :] - S) / SIG) ** 2).sum(1)
        gmin = chi2.min()
        L = np.exp(-0.5 * (chi2 - gmin))
        w_eq = L * (lib.kio_w)                      # equal weight per cell, dkio from the node widths
        w_eq = w_eq / w_eq.sum()
        w_q = lib.q * L
        w_q = w_q / w_q.sum()
        best = int(np.argmin(chi2))
        res = dict(m=m, chi2_min=gmin, dof=len(shells), best=dict(kio=lib.kio[best], rho=lib.rho[best],
                                                                    V=lib.V[best], vi=lib.vi[best]))
        for key in PARAMS:
            x = values_of(key, lib)
            bn = kio_bins(lib.kio) if key == "kio" else log_bins(x, key)
            mass_eq = np.bincount(bn["idx"], weights=w_eq, minlength=bn["n"])
            mass_q = np.bincount(bn["idx"], weights=w_q, minlength=bn["n"])
            mass_pr = np.bincount(bn["idx"], weights=lib.q, minlength=bn["n"])
            minchi = np.full(bn["n"], np.inf)
            np.minimum.at(minchi, bn["idx"], chi2)
            rel = np.exp(-0.5 * (minchi - gmin))
            inside = (minchi - gmin) <= CHI2_95
            cen = bn["centers"]
            if inside.any():
                plo, phi = cen[inside].min(), cen[inside].max()
            else:
                plo = phi = np.nan
            qs = wquant(x, w_eq, [0.025, 0.5, 0.975])
            qsq = wquant(x, w_q, [0.025, 0.5, 0.975])
            res[key] = dict(
                bn=bn,
                eq=step_xy(bn, mass_eq),
                q=step_xy(bn, mass_q),
                prior=step_xy(bn, mass_pr),
                prof_x=cen, prof_rel=rel,
                eq_q=qs, q_q=qsq, prof_ci=(plo, phi),
                eq_mode=cen[int(np.argmax(mass_eq))],
            )
        out[proto] = res
    return out


def fmt(v):
    return f"{v:.3g}"


def build(kind, label):
    rows, summ = [], []
    results = {}
    for ds, D in DATASETS.items():
        lib = pas.Lib(str(D["lib"]))
        lib.kio_w = kio_bins(lib.kio)["width"][kio_bins(lib.kio)["idx"]]
        results[ds] = compute_dataset(ds, kind, lib)
        for proto in PROTOS:
            R = results[ds][proto]
            b = R["best"]
            summ.append(dict(figure=label, dataset=ds, protocol=proto, parameter="best_entry",
                             median=np.nan, q025=np.nan, q975=np.nan, prof_lo=np.nan, prof_hi=np.nan,
                             eq_mode=np.nan, q_median=np.nan, q_q025=np.nan, q_q975=np.nan,
                             chi2_min=R["chi2_min"], dof=R["dof"],
                             note=f"kio={b['kio']:g} rho={b['rho']:.4g} V={b['V']:.4g} pL vi={b['vi']:.4f}"))
            for key in PARAMS:
                r = R[key]
                s = dict(figure=label, dataset=ds, protocol=proto, parameter=key,
                         median=r["eq_q"][1], q025=r["eq_q"][0], q975=r["eq_q"][2],
                         prof_lo=r["prof_ci"][0], prof_hi=r["prof_ci"][1], eq_mode=r["eq_mode"],
                         q_median=r["q_q"][1], q_q025=r["q_q"][0], q_q975=r["q_q"][2],
                         chi2_min=R["chi2_min"], dof=R["dof"], note="")
                summ.append(s)
                for curve in ["eq", "q", "prior"]:
                    x, y = r[curve]
                    for xi, yi in zip(x, y):
                        rows.append(dict(figure=label, dataset=ds, protocol=proto, parameter=key,
                                         curve={"eq": "equal_weight_density", "q": "abstract_q_posterior_check",
                                                "prior": "prior_q_grey"}[curve],
                                         x=xi, y=yi))
                for xi, yi in zip(r["prof_x"], r["prof_rel"]):
                    rows.append(dict(figure=label, dataset=ds, protocol=proto, parameter=key,
                                     curve="profile_relative_likelihood", x=xi, y=yi))
    return results, pd.DataFrame(rows), pd.DataFrame(summ)


def draw(kind, results, title, sub_title, out_stem):
    fig = plt.figure(figsize=(11.6, 13.4))
    outer = fig.add_gridspec(len(PROTOS), 3, hspace=0.5, wspace=0.16, left=0.135, right=0.985,
                             top=0.885, bottom=0.17)
    ls_ds = {"CDMD": "-", "C2": (0, (4, 2))}
    prof_ls = {"CDMD": (0, (1, 1.2)), "C2": (0, (5, 1.5, 1, 1.5))}
    for r, proto in enumerate(PROTOS):
        for c, key in enumerate(PARAMS):
            sub = outer[r, c].subgridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.06)
            ax, axi = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            prior_x, prior_y = results["CDMD"][proto][key]["prior"]
            ax.fill_between(prior_x, prior_y, color=GREY, alpha=0.2, lw=0)
            ax.plot(prior_x, prior_y, color=GREY, lw=1.0, ls=(0, (3, 2)))
            top = prior_y.max()
            for ds in ["CDMD", "C2"]:
                R = results[ds][proto][key]
                x, y = R["eq"]
                top = max(top, y.max())
                if ds == "CDMD":
                    ax.fill_between(x, y, color=PCOL[proto], alpha=0.22, lw=0)
                ax.plot(x, y, color=PCOL[proto], lw=1.8, ls=ls_ds[ds], zorder=4)
                # profile line, scaled to this dataset's equal-weight peak (shape only)
                px = R["prof_x"]; prel = R["prof_rel"]
                finite = np.isfinite(px) & (prel > 1e-6)
                ps = prel * y.max()
                ax.plot(px[finite] if not R["bn"]["log"] else px[finite], ps[finite], color=PCOL[proto],
                        lw=0.9, ls=prof_ls[ds], alpha=0.85, zorder=3)
                lo, hi = R["eq_q"][0], R["eq_q"][2]
                med = R["eq_q"][1]
                plo, phi = R["prof_ci"]
                yy = 1.0 if ds == "CDMD" else 0.0
                axi.hlines(yy, plo, phi, color=PCOL[proto], lw=4.2, alpha=0.28, zorder=2)
                axi.hlines(yy, lo, hi, color=PCOL[proto], lw=1.3, linestyles=ls_ds[ds], zorder=3)
                axi.plot(med, yy, "o" if ds == "CDMD" else "D", ms=3.6, mfc="white", mec=PCOL[proto],
                         mew=1.2, zorder=4)
                if proto == "all9":
                    pass
            ax.set_ylim(0, top * (1.75 if proto == "all9" else 1.1))
            ax.set_xlim(*XLIM[key])
            if LOGSPEC.get(key):
                ax.set_xscale("log"); axi.set_xscale("log")
            for a in (ax, axi):
                for s in ("top", "right", "left"):
                    a.spines[s].set_visible(False)
                a.set_yticks([])
                a.set_xlim(*XLIM[key])
            ax.tick_params(labelbottom=False, length=0)
            axi.set_ylim(-0.6, 1.6)
            axi.grid(axis="x", color="#e6e6e6", lw=0.6)
            axi.set_axisbelow(True)
            if LOGSPEC.get(key):
                axi.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axi.set_xlabel(PLABEL[key], fontsize=9)
            axi.set_yticks([0, 1])
            axi.set_yticklabels(["C2", "CDMD"], fontsize=6.8)
            axi.tick_params(axis="y", length=0, pad=2)
            if c == 0:
                ax.text(-0.16, 0.5, PLAB[proto], transform=ax.transAxes, rotation=90, ha="right",
                        va="center", fontsize=9.5, fontweight="bold", color=PCOL[proto] if proto != "all9" else "#111")
            if proto == "all9":
                lines = []
                for ds, nm in [("CDMD", "CDMD"), ("C2", "C2")]:
                    q = results[ds][proto][key]["eq_q"]
                    plo, phi = results[ds][proto][key]["prof_ci"]
                    lines.append(f"{nm}: med {fmt(q[1])} [{fmt(q[0])}, {fmt(q[2])}]")
                    lines.append(f"  profile95 [{fmt(plo)}, {fmt(phi)}]")
                ax.text(0.97, 0.96, "\n".join(lines), transform=ax.transAxes, ha="right", va="top",
                        fontsize=6.6, color="#222", linespacing=1.25,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.5, alpha=0.92))
    handles = [Patch(facecolor=GREY, alpha=0.3, label="prior q (abstract, reference)"),
               Line2D([], [], color="#333", lw=1.8, ls="-", label="equal-weight density, CDMD (solid, filled)"),
               Line2D([], [], color="#333", lw=1.8, ls=(0, (4, 2)), label="equal-weight density, C2 (dashed)"),
               Line2D([], [], color="#333", lw=0.9, ls=(0, (1, 1.2)), label="profile likelihood, CDMD"),
               Line2D([], [], color="#333", lw=0.9, ls=(0, (5, 1.5, 1, 1.5)), label="profile likelihood, C2")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.6,
               bbox_to_anchor=(0.55, 0.085), handlelength=2.2, columnspacing=1.2)
    fig.text(0.5, 0.955, title, ha="center", fontsize=12.5, fontweight="bold")
    fig.text(0.5, 0.925, sub_title, ha="center", fontsize=8.2, color="#444")
    foot = ("Prior-free: equal weight per (k_io node width, log10 rho cell, log10 V cell) on the library support.  "
            "Profile lines are scaled to each equal-weight peak (shape only).\n"
            "Strip: thick line = 95% equal-weight interval (2.5-97.5%), pale bar = 95% profile interval "
            "(delta chi2 <= 3.84, grid-limited), marker = equal-weight median.")
    fig.text(0.5, 0.012, foot, ha="center", va="bottom", fontsize=6.6, color="#444", linespacing=1.4)
    for ext in ("png", "pdf"):
        dpi = {"png": 300}.get(ext)
        fig.savefig(HERE / f"{out_stem}.{ext}", dpi=dpi, facecolor="white")
    plt.close(fig)


def main():
    fig_specs = [
        ("cortex", "fig1_cortex",
         "Prior-free posteriors, cortex: CDMD vs Connectome 2.0",
         "CDMD: anatomical cortex, real-valued, sub-002 (Δ 19/49, δ 8 ms).  C2: cortex-like subset, sub-01 "
         "preprocessed (Δ 13/30, δ 6 ms).  Same b-values; amplitude fixed at 1; σ_m = 0.010934."),
        ("deepgrey", "fig2_deepgrey",
         "Prior-free posteriors, deep-grey (striatum-like) class: CDMD vs Connectome 2.0",
         "CDMD: magnitude 2nd-moment striatum-like tail, sub-002.  C2: sub-01 preprocessed, same class rule.  "
         "Same b-values; amplitude fixed at 1; σ_m = 0.010934."),
    ]
    summaries, curves = [], []
    for kind, stem, title, sub in fig_specs:
        results = {}
        for ds in DATASETS:
            pass
        res, df_c, df_s = build(kind, stem)
        draw(kind, res, title, sub, stem)
        curves.append(df_c)
        summaries.append(df_s)
        print(f"wrote {stem}.png / .pdf", flush=True)
    pd.concat(curves).to_csv(HERE / "prior_free_curves.csv", index=False, float_format="%.6g")
    pd.concat(summaries).to_csv(HERE / "prior_free_summary.csv", index=False, float_format="%.6g")
    print("wrote prior_free_curves.csv and prior_free_summary.csv")


if __name__ == "__main__":
    main()
