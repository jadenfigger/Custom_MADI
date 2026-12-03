"""Summarise outputs/tier1_voxels.npz into the A1 / A2 / A5 tables and figures.

Aggregation mirrors the abstract: per subject x region the median over voxels, then the median over the 14 subjects;
"range" = min-max over the five GM regions.  Writes outputs/a1_*.csv, a2_*.csv, a5_*.csv, figures/a1_*.png.
Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s1b_summarize.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import core as K

z = np.load(K.OUT / "tier1_voxels.npz")
D, S, ARMS, REG = z["data"], list(z["stats"]), list(z["arms"]), list(z["regions"])
sub, reg = z["meta"][:, 0].astype(int), z["meta"][:, 1].astype(int)
PS = dict(zip(("logrho", "logV", "kio", "sum", "diff"), z["prior_scales"]))
PRIOR_CV = dict(kio=57.80, rho=156.96, V=163.57, vi=24.48)


def col(arm, name):
    return D[:, ARMS.index(arm), S.index(name)]


def agg(x):
    """median over voxels per subject x region, then median over subjects -> per-region values"""
    df = pd.DataFrame(dict(sub=sub, reg=reg, x=x)).replace([np.inf, -np.inf], np.nan)
    per = df.groupby(["reg", "sub"]).x.median().groupby("reg").median()
    return per.reindex(range(len(REG))).values


def table(metrics):
    rows = []
    for arm in ARMS:
        for name, f in metrics.items():
            v = agg(f(arm))
            rows.append(dict(arm=arm, metric=name, **{REG[i]: v[i] for i in range(len(REG))},
                             lo=np.nanmin(v), hi=np.nanmax(v)))
    return pd.DataFrame(rows)


def rel(c):
    return lambda arm: col(arm, f"{c}_sd") / np.abs(col(arm, f"{c}_mean"))


def log10w(c):
    return lambda arm: np.log10(col(arm, f"{c}_q95") / col(arm, f"{c}_q05"))


a1 = table({
    **{f"relsd_{c}": rel(c) for c in ("kio", "rho", "V", "vi", "SV", "kV", "efflux")},
    "sdlog_rho/prior": lambda a: col(a, "sdlog_rho") / PS["logrho"],
    "sdlog_V/prior": lambda a: col(a, "sdlog_V") / PS["logV"],
    "sdlog_sum(=log vi)/prior": lambda a: col(a, "sdlog_sum") / PS["sum"],
    "sdlog_diff(rho/V)/prior": lambda a: col(a, "sdlog_diff") / PS["diff"],
    "sdlog_diff (abs, ln)": lambda a: col(a, "sdlog_diff"),
    "sdlog_sum (abs, ln)": lambda a: col(a, "sdlog_sum"),
    "corr(logrho,logV)": lambda a: col(a, "corr_logrho_logV"),
    **{f"ci90_log10_{c}": log10w(c) for c in ("rho", "V", "SV", "V23_k")},
    **{f"ci90_{c}": (lambda c: lambda a: col(a, f"{c}_q95") - col(a, f"{c}_q05"))(c) for c in ("kio", "vi", "efflux")},
    **{f"mass2_{c}": (lambda c: lambda a: col(a, f"{c}_mass2"))(c) for c in ("rho", "V", "SV", "kio", "vi")},
    "eig_small": lambda a: col(a, "eig_small"), "eig_mid": lambda a: col(a, "eig_mid"),
    "eig_large": lambda a: col(a, "eig_large"),
    "cos_tight_vs_hyperbola_normal": lambda a: col(a, "cos_tight_vs_hyperbola_normal"),
    "cos_loose_vs_hyperbola": lambda a: col(a, "cos_loose_vs_hyperbola"),
    "cos_loose_vs_kio": lambda a: col(a, "cos_loose_vs_kio"),
    **{n: (lambda n: lambda a: col(a, n))(n) for n in S if n.startswith("bm_")},
    "n_eff": lambda a: col(a, "n_eff"),
})
a1.to_csv(K.OUT / "a1_coordinates.csv", index=False)

a2 = table({
    **{f"pl{t}_{c}": (lambda t, c: lambda a: col(a, f"pl_{t}_{c}_span"))(t, c)
       for t in ("95pt", "95sim") for c in ("kio", "rho", "V", "vi", "SV", "V23_k", "efflux", "kV")},
    **{f"pl{t}_has_kio0": (lambda t: lambda a: col(a, f"pl_{t}_has_kio0"))(t) for t in ("95pt", "95sim")},
    **{f"pl{t}_n": (lambda t: lambda a: col(a, f"pl_{t}_n"))(t) for t in ("95pt", "95sim")},
    "min_sse/(n sigma^2)": lambda a: col(a, "min_sse") / (len(K.candidates(a)[3]) * K.SIGMA_M ** 2),
})
a2.to_csv(K.OUT / "a2_profile_sets.csv", index=False)

a5 = table({
    "marg_relsd_rho": rel("rho"), "cond_relsd_rho|k9": lambda a: col(a, "cond_rho_relsd"),
    "marg_relsd_V": rel("V"), "cond_relsd_V|k9": lambda a: col(a, "cond_V_relsd"),
    "marg_sdlog_rho": lambda a: col(a, "sdlog_rho"), "cond_sdlog_rho|k9": lambda a: col(a, "cond_rho_sdlog"),
    "marg_sdlog_V": lambda a: col(a, "sdlog_V"), "cond_sdlog_V|k9": lambda a: col(a, "cond_V_sdlog"),
    "marg_relsd_kio": rel("kio"), "cond_relsd_kio|vi9": lambda a: col(a, "cond_kio_relsd_given_vi"),
    "cond_slice_mass": lambda a: col(a, "cond_mass"),
})
a5.to_csv(K.OUT / "a5_conditional.csv", index=False)


def show(df, metrics, fmt="{:.3g}"):
    print(f"{'metric':32s} " + " ".join(f"{K.ARM_PRETTY[a]:>14s}" for a in ARMS))
    for m in metrics:
        vals = []
        for a in ARMS:
            r = df[(df.arm == a) & (df.metric == m)].iloc[0]
            vals.append(f"{fmt.format(r.lo)}-{fmt.format(r.hi)}")
        print(f"{m:32s} " + " ".join(f"{v:>14s}" for v in vals))


if __name__ == "__main__":
    print(f"n voxels {len(D)}, subjects {len(np.unique(sub))}; prior scales {PS}")
    print("\n== A1 (range over 5 GM regions of the subject-median of voxel medians) ==")
    show(a1, [m for m in a1.metric.unique()])
    print("\n== A2 profile-likelihood identified sets ==")
    show(a2, [m for m in a2.metric.unique()])
    print("\n== A5 conditional widths ==")
    show(a5, [m for m in a5.metric.unique()])

    # figure: decomposition of the (log rho, log V) width into packing (sum) and split (diff) directions
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    x = np.arange(len(ARMS))
    for ax, (m, ttl) in zip(axs, [("sdlog_sum(=log vi)/prior", "packing fraction ln(ρV)"),
                                  ("sdlog_diff(rho/V)/prior", "size-vs-count split ln(ρ/V)"),
                                  ("marg_relsd_rho", "ρ SD/mean (marginal) vs | k_io fixed")]):
        src = a5 if m.startswith("marg") else a1
        for i in range(len(REG)):
            v = [src[(src.arm == a) & (src.metric == m)][REG[i]].iloc[0] for a in ARMS]
            ax.plot(x, v, "o-", ms=4, lw=0.8, label=REG[i] if ax is axs[0] else None)
            if m == "marg_relsd_rho":
                vc = [a5[(a5.arm == a) & (a5.metric == "cond_relsd_rho|k9")][REG[i]].iloc[0] for a in ARMS]
                ax.plot(x, vc, "x--", ms=4, lw=0.6, color=ax.lines[-1].get_color())
        ax.set_xticks(x, [K.ARM_PRETTY[a] for a in ARMS], rotation=45, ha="right", fontsize=8)
        ax.set_title(ttl, fontsize=9)
        ax.axhline(1 if "prior" in m else np.nan, color="grey", lw=0.6, ls=":")
    axs[0].set_ylabel("posterior SD / prior SD")
    axs[2].set_ylabel("SD/mean (o marginal, x conditional on 9-shell k_io)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(K.FIG / "a1_a5_decomposition.png", dpi=150)

    # figure: example voxel joint posteriors
    ex = np.load(K.OUT / "tier1_example_posteriors.npz")
    P = {k[2:]: ex[k] for k in ex.files if k.startswith("P_")}
    show_arms = ["A1_D19", "A2_D49", "A3_mixA", "A8_all"]
    pairs = [("logrho", "logV"), ("vi", "kio"), ("logV", "kio")]
    fig, axs = plt.subplots(len(pairs), len(show_arms) + 1, figsize=(14, 8))
    q = ex["q"]
    for j, a in enumerate(["prior"] + show_arms):
        w = q / q.sum() if a == "prior" else ex[a][0].astype(float)
        for i, (xa, ya) in enumerate(pairs):
            ax = axs[i, j]
            def edges(c):   # node-aligned edges for k_io (mixed 1 / 5 s^-1 grid), uniform otherwise
                if c == "kio":
                    u = np.unique(P[c])
                    return np.r_[u[0] - 0.5, 0.5 * (u[1:] + u[:-1]), u[-1] + 2.5]
                return np.linspace(P[c].min(), P[c].max(), 61)
            h, xe, ye = np.histogram2d(P[xa], P[ya], bins=[edges(xa), edges(ya)], weights=w)
            h = h / (np.diff(xe)[:, None] * np.diff(ye)[None, :])   # density, so wide k_io bins are not brighter
            h = h / h.max()
            ax.pcolormesh(xe, ye, np.log10(h.T + 1e-6), vmin=-4, vmax=0, shading='flat', cmap="magma")
            hs, _, _ = np.histogram2d(P[xa], P[ya], bins=[xe, ye])
            ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), (hs.T > 0).astype(float), [0.5],
                       colors="c", linewidths=0.6)
            if i == 0:
                ax.set_title("prior" if a == "prior" else K.ARM_PRETTY[a], fontsize=9)
            ax.set_xlabel(xa, fontsize=8)
            ax.set_ylabel(ya, fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle("sub-002 cortical-GM voxel: joint posterior density (log10, max = 0), cyan = prior support", fontsize=10)
    fig.tight_layout()
    fig.savefig(K.FIG / "a1_joint_example.png", dpi=130)
    print("figures written")
