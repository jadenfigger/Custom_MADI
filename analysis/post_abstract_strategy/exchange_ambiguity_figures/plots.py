"""FIG4 figures: exchange and the number of signal features. Run compute.py first (it writes the CSVs used here).

Colours (fixed): Delta19 dark blue, Delta49 light blue, nine shells dark grey.
Outputs: fig1_two_ridges.{png,pdf}, fig2_fixing_exchange.{png,pdf}, fig3_information_count.{png,pdf}, plus
fig2_bar_values_a5.csv (values copied from the existing a5 conditional table).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compute as C  # noqa: E402

C19, C49, C9 = "#1b3a6b", "#7fb2e5", "#4a4a4a"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                     "font.family": "DejaVu Sans"})
DPI = 300


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.png", dpi=DPI)
    fig.savefig(HERE / f"{stem}.pdf")
    plt.close(fig)


def region_smooth(M, thr):
    """Smallest-cell 90% set on the binned image (mask M >= thr, raw mass), lightly smoothed (Gaussian, 1 bin) for drawing."""
    return gaussian_filter((M >= thr).astype(float), 1.0)


def fig1(lib, W, k9, thr_info):
    """Two ridges that cross: (lnV, kio) posterior mass, marginal over rho."""
    maps = {k: C.ridge_map(lib, W[k]) for k in W}
    smooth = {k: region_smooth(maps[k][2], thr_info[k]) for k in maps}
    lnV = np.log(maps["ALL9"][0])
    # display window: cells holding >1e-4 of max mass in any set
    occ = np.zeros(len(maps["ALL9"][0]), bool)
    for k in maps:
        occ |= (maps[k][2] > 1e-4 * maps[k][2].max()).any(1)
    xl = (lnV[occ].min() - 0.3, lnV[occ].max() + 0.3)
    yl = (-3, 135)

    fig, axs = plt.subplots(2, 2, figsize=(9.2, 7.6), constrained_layout=True)
    panels = [("D19", "Delta19 only (5 shells)", C19), ("D49", "Delta49 only (4 shells)", C49),
              ("ALL9", "All nine shells", C9)]
    for ax, (k, title, col) in zip(axs.ravel()[:3], panels):
        Vn, kn, M = maps[k]
        Mn = M / M.max()
        pm = ax.pcolormesh(np.log(Vn), kn, Mn.T, shading="nearest", cmap="magma", norm=matplotlib.colors.PowerNorm(0.5, 0, 1))
        Ms = smooth[k]
        ax.contour(np.log(Vn), kn, Ms.T, levels=[0.5], colors="white", linewidths=1.0)
        ax.axhline(k9, color="white", ls=":", lw=1.1)
        ax.set_title(title, loc="left", color=col if k != "ALL9" else "black", fontweight="bold")
        ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_xlabel("ln V (pL)"); ax.set_ylabel("k_io (s$^{-1}$)")
        cb = fig.colorbar(pm, ax=ax, pad=0.01, fraction=0.05)
        cb.set_label("posterior mass per cell\n(sqrt scale, max = 1)", fontsize=7)
    axs[0, 0].text(0.02, 0.95, "white line: 90% region", transform=axs[0, 0].transAxes, color="white", fontsize=7, va="top")

    ax = axs[1, 1]
    for k, col in [("D19", C19), ("D49", C49), ("ALL9", C9)]:
        Vn, kn, M = maps[k]
        Ms = smooth[k]
        ax.contourf(np.log(Vn), kn, Ms.T, levels=[0.5, 1.01], colors=[col], alpha=0.35)
    ax.axhline(k9, color=C9, ls=":", lw=1.2)
    ax.text(xl[0] + 0.1, k9 + 2, f"nine-shell k_io = {k9:.0f} s$^{{-1}}$", fontsize=8, color=C9)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("ln V (pL)"); ax.set_ylabel("k_io (s$^{-1}$)")
    ax.set_title("Overlay of 90% regions", loc="left", fontweight="bold")
    ax.legend(handles=[Patch(facecolor=C19, alpha=0.35, label="Delta19 only: 90% region"),
                       Patch(facecolor=C49, alpha=0.35, label="Delta49 only: 90% region"),
                       Patch(facecolor=C9, alpha=0.35, label="all nine shells: 90% region")],
              loc="lower left", frameon=False)
    fig.suptitle("Each time alone leaves a tilted ridge in (ln V, k_io); the nine-shell solution is where they cross\n"
                 "CDMD cortex-like class-median signal, sigma_m = 0.010934; mass marginalised over rho (computed here)",
                 fontsize=10)
    save(fig, "fig1_two_ridges")


def fig2(rho1, cond, d2, bars):
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 7.6), constrained_layout=True)
    # (a),(b) rho marginal vs conditional on k_io = k9
    for ax, k, col, title in [(axs[0, 0], "D19", C19, "(a) Delta19 only: rho"),
                              (axs[0, 1], "D49", C49, "(b) Delta49 only: rho")]:
        for lab, ls, name in [("marginal", "-", "marginal (k_io free)"), ("cond_k9", "--", "conditional on k_io = nine-shell value")]:
            s = rho1[(rho1.arm == k) & (rho1.posterior == lab)]
            ax.plot(s.rho, s.mass, color=col, ls=ls, lw=2 if lab == "marginal" else 1.6, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("rho (1e6 cells/uL)"); ax.set_ylabel("posterior mass per library node")
        ax.set_title(title, loc="left", fontweight="bold", color=col if k == "D19" else "#2b6ea8")
        ax.legend(frameon=False, loc="upper left")

    # (c) bar chart from a5 table (cortical GM, real voxels)
    ax = axs[1, 0]
    labels = ["Delta19 (3)", "Delta19 (5)", "Delta49 (3)", "Delta49 (4)"]
    arms = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all"]
    x = np.arange(len(arms))
    marg = [bars[(bars.arm == a) & (bars.metric == "marg_relsd_rho")].cortical_GM.item() * 100 for a in arms]
    cnd = [bars[(bars.arm == a) & (bars.metric == "cond_relsd_rho|k9")].cortical_GM.item() * 100 for a in arms]
    cols = [C19, C19, C49, C49]
    ax.bar(x - 0.19, marg, 0.36, color=cols, label="marginal (k_io free)")
    ax.bar(x + 0.19, cnd, 0.36, color="white", edgecolor=cols, hatch="///", lw=1.2, label="k_io fixed at nine-shell value")
    for xi, a, b in zip(x, marg, cnd):
        ax.text(xi - 0.19, a + 1.5, f"{a:.0f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, b + 1.5, f"{b:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("rho SD / mean (%)"); ax.set_ylim(0, 115)
    ax.set_title("(c) Fixing k_io helps Delta19 far more than Delta49", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=7)

    # (d) D49 conditional in (ln rho, ln V) with constant packing lines
    ax = axs[1, 1]
    rr = np.unique(d2.lnrho); vv = np.unique(d2.lnV)
    M = np.zeros((len(vv), len(rr)))
    M[np.searchsorted(vv, d2.lnV), np.searchsorted(rr, d2.lnrho)] = d2.w
    pm = ax.pcolormesh(rr, vv, M / M.max(), shading="nearest", cmap="Blues", norm=matplotlib.colors.PowerNorm(0.5, 0, 1))
    # packing fraction v_i = rho*V with rho in 1e6 cells/uL and V in pL (no extra factor), so ln V = ln v_i - ln rho
    rgrid = np.linspace(rr.min() - 0.2, rr.max() + 0.2, 50)
    for vi, ls in [(0.5, ":"), (0.7, "--"), (0.9, "-")]:
        ax.plot(rgrid, np.log(vi) - rgrid, color="#b03a2e", ls=ls, lw=1.2)
    ax.text(0.97, 0.97, "red lines: constant v_i = 0.5, 0.7, 0.9", color="#b03a2e", fontsize=7,
            transform=ax.transAxes, ha="right", va="top")
    ax.set_xlim(rr.min(), rr.max()); ax.set_ylim(vv.min(), vv.max())
    ax.set_xlabel("ln rho (rho in 1e6 cells/uL)"); ax.set_ylabel("ln V (pL)")
    ax.set_title("(d) Delta49, k_io fixed: still a packing ridge", loc="left", fontweight="bold", color="#2b6ea8")
    fig.colorbar(pm, ax=ax, pad=0.01, fraction=0.05).set_label("posterior mass (sqrt scale)", fontsize=7)

    fig.suptitle("Fixing exchange at the nine-shell value sharply narrows rho for Delta19, much less for Delta49\n"
                 "(a,b,d: CDMD cortex-like class-median signal, computed here; c: existing a5 table, cortical GM voxels)",
                 fontsize=10)
    save(fig, "fig2_fixing_exchange")


def fig3(pca, nest):
    fig = plt.figure(figsize=(9.2, 6.2), constrained_layout=True)
    ax = fig.add_subplot(111)
    spec = [("D19 (5 shells)", C19, "Delta19 only (5 shells)", "o"),
            ("D49 (4 shells)", C49, "Delta49 only (4 shells)", "s"),
            ("All 9 shells", C9, "all nine shells", "D")]
    counts = {}
    for name, col, lab, mk in spec:
        r = pca[pca.set == name].iloc[0]
        n = int(r.n_shells)
        vals = [r[f"sd{i}_over_sigma"] for i in range(1, n + 1)]
        ax.plot(range(1, n + 1), vals, color=col, marker=mk, ms=6, lw=1.6, label=lab,
                markeredgecolor="white", markeredgewidth=0.6)
        counts[name] = int(r.n_gt_sigma)
    ax.axhline(1.0, color="#b03a2e", lw=1.2, ls="--")
    ax.text(9.25, 1.08, "sigma_m = 0.010934", color="#b03a2e", fontsize=8, ha="right")
    ax.set_yscale("log"); ax.set_xticks(range(1, 10))
    ax.set_ylim(3e-3, 80)
    ax.set_xlabel("component index (singular value rank of library signal matrix)")
    ax.set_ylabel("component SD / sigma_m (log)")
    ax.annotate("2 components above sigma_m\n(3rd at 0.57 sigma_m)", xy=(2, 3.87), xytext=(2.6, 9),
                fontsize=8, color=C19, arrowprops=dict(arrowstyle="-", color=C19, lw=0.7))
    ax.annotate("4 above sigma_m (9 shells)", xy=(4, 1.25), xytext=(3.2, 0.4), fontsize=8, color=C9,
                arrowprops=dict(arrowstyle="-", color=C9, lw=0.7))
    ax.annotate("2 above sigma_m (4 shells)\n(3rd at 0.73, 4th at 0.19)", xy=(2, 4.21), xytext=(4.9, 40),
                fontsize=8, color="#2b6ea8", arrowprops=dict(arrowstyle="-", color="#2b6ea8", lw=0.7))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0))

    # inset: count of components above sigma_m vs number of b-values at one time
    ins = ax.inset_axes([0.62, 0.03, 0.24, 0.19])
    for name, col in [("D19", C19), ("D49", C49)]:
        s = nest[nest.set == name]
        ins.plot(s.n_shells, s.n_gt_sigma, color=col, marker="o", ms=4, lw=1.2)
    ins.set_xticks(range(1, 6)); ins.set_yticks([1, 2, 3, 4]); ins.set_ylim(0.5, 4.5)
    ins.set_ylabel("count > sigma_m", fontsize=6.5, labelpad=1)
    ins.tick_params(labelsize=6, pad=1)
    ins.set_title("inset: shells at one time (x) vs components above sigma_m (y)", fontsize=6.5, pad=2)
    ins.patch.set_alpha(0.9)

    ax.set_title("A single diffusion time carries about two signal features above the comparison scale; nine shells carry four",
                 loc="left", fontweight="bold", fontsize=10)
    save(fig, "fig3_information_count")


def main():
    lib = C.Lib(C.LIB)
    m = C.read_signal()
    sets = {"D19": C.D19, "D49": C.D49, "ALL9": C.ALL9}
    mv = {k: np.array([m[s] for s in v]) for k, v in sets.items()}
    W = {k: C.posterior(lib, sets[k], mv[k]) for k in sets}
    summ = pd.read_csv(HERE / "fig1_fig2_posterior_summary.csv")
    k9 = float(summ.loc[summ.arm == "ALL9", "kio_mean"].item())
    thr = {k: C.hpd_threshold(C.ridge_map(lib, W[k])[2], 0.90) for k in sets}
    fig1(lib, W, k9, thr)

    rho1 = pd.read_csv(HERE / "fig2_rho_marginal_vs_conditional.csv")
    cond = pd.read_csv(HERE / "fig2_conditional_summary.csv")
    d2 = pd.read_csv(HERE / "fig2_D49_conditional_lnrho_lnV.csv")
    a5 = pd.read_csv(ROOT_A5)
    arms = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all"]
    bars = a5[a5.arm.isin(arms) & a5.metric.isin(["marg_relsd_rho", "cond_relsd_rho|k9"])]
    bars[["arm", "metric", "cortical_GM"]].to_csv(HERE / "fig2_bar_values_a5.csv", index=False)
    fig2(rho1, cond, d2, bars)

    pca = pd.read_csv(HERE / "fig3_library_pca_gm_box.csv")
    nest = pd.read_csv(HERE / "fig3_inset_nested_shells.csv")
    fig3(pca, nest)
    print("k9", k9, "thr", thr)


ROOT_A5 = C.ROOT / "analysis/two_delta_hypotheses/outputs/a5_conditional.csv"

if __name__ == "__main__":
    main()
