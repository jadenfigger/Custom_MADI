"""Generate publication-grade figures for the Direction A Mechanistic
Cross-Validation Experiment (3D MC Neuropil Phantom -> Voronoi MADI).

Outputs (inside figures/):
  1. fig1_archetype_transfer_and_residuals.png
  2. fig2_phisoma_invariance_phase_diagram.png
  3. fig3_x3d_vs_effective_ecs.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
FIGS = HERE / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 220,
    "savefig.dpi": 240,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHELL_SHORT = ["1.5", "2.4", "3.45", "4.75", "6.0"]
SHELL_LONG = ["2.3", "4.25", "6.75", "9.85"]
SHELL_TICKS = SHELL_SHORT + SHELL_LONG


def make_fig1(payload, arch_df, hum_df):
    """fig1_archetype_transfer_and_residuals.png"""
    panels = [
        ("cortical_GM_kappa0", "Cortical GM ($\\kappa_m=0$)\n$\\phi_s=0.25, R_s=6\\,\\mu$m"),
        ("cortical_GM", "Cortical GM ($\\kappa_m=0.02$)\n$\\phi_s=0.25, R_s=6\\,\\mu$m"),
        ("glioma_core_kappa0", "Glioma Core ($\\kappa_m=0$)\n$\\phi_s=0.90, R_s=7\\,\\mu$m"),
        ("glioma_core", "Glioma Core ($\\kappa_m=0.03$)\n$\\phi_s=0.90, R_s=7\\,\\mu$m"),
        ("human", "Human Cortex\nCDMD mag $\\to$ C2 sub-02"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.8), sharex="col", sharey="row")
    x = np.arange(9)

    for col, (key, title) in enumerate(panels):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        if key == "human":
            y_c2 = payload["human_c2_s02"]
            pred_c2_sep = payload["human_afixed_c2_pred_s02"]
            pred_tr = payload["human_afixed_tr_pred_s02"]
            res_af = payload["human_afixed_tr_res_s02"]
            res_b2 = payload["human_b2shared_tr_res_s02"]
            r = hum_df[(hum_df["mode"] == "a_fixed") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-02")].iloc[0]
            v_cdmd, v_c2, vr = r["V_CDMD"], r["V_C2"], r["V_ratio"]
            k_cdmd, k_c2, exc = r["kio_CDMD"], r["kio_C2"], r["excess_tr_CDMDtoC2"]
        else:
            y_c2 = payload[f"{key}_c2_sig"]
            pred_c2_sep = payload[f"{key}_a_fixed_c2_pred"]
            pred_tr = payload[f"{key}_a_fixed_tr_pred"]
            res_af = payload[f"{key}_a_fixed_tr_res"]
            res_b2 = payload[f"{key}_B2_shared_tr_res"]
            r = arch_df[(arch_df["mode"] == "a_fixed") & (arch_df["label"] == key)].iloc[0]
            v_cdmd, v_c2, vr = r["V_CDMD"], r["V_C2"], r["V_ratio"]
            k_cdmd, k_c2, exc = r["kio_CDMD"], r["kio_C2"], r["excess_tr_CDMDtoC2"]

        # Shaded short-Delta vs long-Delta background
        for ax in (ax_top, ax_bot):
            ax.axvspan(-0.5, 4.5, color="#e8f1fa", alpha=0.55, zorder=0)
            ax.axvspan(4.5, 8.5, color="#f7f2e7", alpha=0.55, zorder=0)
            ax.axvline(4.5, color="#888888", ls=":", lw=0.9, zorder=1)

        # Top: signals
        ax_top.plot(x[:5], pred_c2_sep[:5], color="#2a7f62", lw=1.6, label="C2 sep. MADI fit")
        ax_top.plot(x[5:], pred_c2_sep[5:], color="#2a7f62", lw=1.6)
        ax_top.plot(x[:5], pred_tr[:5], color="#c0392b", lw=1.7, ls="--", label="CDMD $\\to$ C2 frozen")
        ax_top.plot(x[5:], pred_tr[5:], color="#c0392b", lw=1.7, ls="--")
        ax_top.scatter(x, y_c2, color="#1f2937", s=24, zorder=4, label="Target C2 signal")

        ax_top.set_title(title, fontweight="bold", pad=6)
        ax_top.set_ylim(0.0, 0.72)
        ax_top.grid(axis="y", alpha=0.25)

        badge_color = "#fde8e8" if vr < 0.75 else "#e6f4ea"
        badge_edge = "#c0392b" if vr < 0.75 else "#2a7f62"
        txt = (
            f"$V$: {v_cdmd:.2f} $\\to$ {v_c2:.2f} pL\n"
            f"$V_{{C2}}/V_{{CDMD}}$ = {vr:.2f}\n"
            f"$k_{{io}}$: {k_cdmd:.0f} $\\to$ {k_c2:.0f} s$^{{-1}}$"
        )
        ax_top.text(
            0.97, 0.96, txt, transform=ax_top.transAxes, ha="right", va="top",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc=badge_color, ec=badge_edge, lw=0.9),
        )
        if col == 0:
            ax_top.set_ylabel("Normalized signal $S(b)/S_0$")
            ax_top.text(0.26, 0.04, "Short $\\Delta$", transform=ax_top.transAxes, ha="center", fontsize=7.5, color="#2b5c8f")
            ax_top.text(0.77, 0.04, "Long $\\Delta$", transform=ax_top.transAxes, ha="center", fontsize=7.5, color="#8a6d3b")
        if col == 4:
            ax_top.legend(loc="lower left", frameon=True, framealpha=0.9)

        # Bottom: residuals in sigma_m units
        bar_cols = ["#c0392b" if v > 0 else "#2b6cb0" for v in res_af]
        ax_bot.axhline(0.0, color="#333333", lw=0.9)
        ax_bot.axhspan(-1.0, 1.0, color="#cccccc", alpha=0.25, zorder=0)
        ax_bot.bar(x, res_af, width=0.62, color=bar_cols, alpha=0.78, edgecolor="#222222", lw=0.4, zorder=3, label="$a_{\\mathrm{fixed}}$")
        ax_bot.scatter(x, res_b2, color="#111111", marker="D", s=16, zorder=5, label="$B_2$ ($b_0$-anchored)")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(SHELL_TICKS, rotation=45, ha="right")
        ax_bot.set_xlabel("$b$ (ms/$\\mu$m$^2$)")
        ax_bot.set_ylim(-3.2, 5.4)
        ax_bot.grid(axis="y", alpha=0.25)
        ax_bot.text(
            0.97, 0.95, f"$\\Delta\\chi^2_{{\\mathrm{{tr}}}}$ = {exc:.1f}\nshort: {res_af[:5].mean():+.2f}$\\sigma_m$",
            transform=ax_bot.transAxes, ha="right", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", lw=0.7, alpha=0.92),
        )
        if col == 0:
            ax_bot.set_ylabel("CDMD $\\to$ C2 residual ($\\sigma_m$)")
        if col == 4:
            ax_bot.legend(loc="lower left", frameon=True, framealpha=0.9)

    fig.suptitle(
        "Finite Cortical Somas Do Not Rescue Voronoi MADI Transfer; High-$\\phi_{\\mathrm{soma}}$ Glioma Restores Invariance",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGS / "fig1_archetype_transfer_and_residuals.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2(sob_df, arch_df, hum_df):
    """fig2_phisoma_invariance_phase_diagram.png"""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0))
    af = sob_df[sob_df["mode"] == "a_fixed"].copy()
    b2 = sob_df[sob_df["mode"] == "B2_shared"].copy()
    ap = sob_df[sob_df["mode"] == "a_profiled"].copy()

    bins = np.linspace(0.0, 1.0, 11)
    centers = 0.5 * (bins[:-1] + bins[1:])

    def binned_med(df, col):
        idx = pd.cut(df["phi_soma"], bins, include_lowest=True)
        g = df.groupby(idx, observed=False)[col]
        return g.median().values, g.quantile(0.25).values, g.quantile(0.75).values

    # --- Panel A: V_C2 / V_CDMD vs phi_soma
    ax = axes[0, 0]
    ax.axvspan(0.15, 0.35, color="#fee2e2", alpha=0.55, label="Cortex ($\\phi_s \\in [0.15,0.35]$)")
    ax.axvspan(0.80, 1.00, color="#dcfce7", alpha=0.55, label="Glioma / pellet ($\\phi_s \\geq 0.80$)")
    ax.axhspan(0.456, 0.534, color="#93c5fd", alpha=0.35, label="Human cortex ($0.46$–$0.53$)")
    ax.axhline(1.0, color="#111111", ls="--", lw=1.0)
    ax.axvline(0.65, color="#6b7280", ls=":", lw=1.0)

    sc = ax.scatter(af["phi_soma"], af["V_ratio"], c=af["kappa_m_um_ms"], cmap="viridis", s=11, alpha=0.45, edgecolors="none")
    cb = plt.colorbar(sc, ax=ax, pad=0.015)
    cb.set_label("$\\kappa_m$ ($\\mu$m/ms)")

    for df_m, lbl, col, ls in [
        (af, "$a_{\\mathrm{fixed}}$ median", "#111827", "-"),
        (b2, "$B_2$ ($b_0$-anchored)", "#d97706", "--"),
        (ap, "$a_{\\mathrm{profiled}}$", "#7c3aed", ":"),
    ]:
        med, q25, q75 = binned_med(df_m, "V_ratio")
        ax.plot(centers, med, color=col, lw=2.1, ls=ls, label=lbl)
        if lbl.startswith("$a_{\\mathrm{fixed}}$"):
            ax.fill_between(centers, q25, q75, color=col, alpha=0.12)

    # Overlay key benchmarks
    af_arch = arch_df[arch_df["mode"] == "a_fixed"]
    for b_lbl, marker, mcol, txt in [
        ("cortical_GM", "s", "#b91c1c", "cortical_GM"),
        ("cortical_GM_kappa0", "^", "#ef4444", "cortical_GM $\\kappa=0$"),
        ("glioma_core", "D", "#15803d", "glioma_core"),
        ("glioma_core_kappa0", "o", "#22c55e", "glioma $\\kappa=0$"),
    ]:
        row = af_arch[af_arch["label"] == b_lbl].iloc[0]
        ax.scatter([row["phi_soma"]], [row["V_ratio"]], marker=marker, s=55, color=mcol, edgecolor="black", lw=0.8, zorder=6)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.25, 1.55)
    ax.set_xlabel("Soma intracellular fraction $\\phi_{\\mathrm{soma}}$")
    ax.set_ylabel("Fitted volume ratio $V_{\\mathrm{C2}} / V_{\\mathrm{CDMD}}$")
    ax.set_title("A. Cross-Window Volume Ratio vs. $\\phi_{\\mathrm{soma}}$", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)
    ax.grid(alpha=0.25)

    # --- Panel B: Spurious apparent k_io at low/zero exchange
    ax = axes[0, 1]
    ax.axvspan(0.15, 0.35, color="#fee2e2", alpha=0.55)
    ax.axvspan(0.80, 1.00, color="#dcfce7", alpha=0.55)
    lowk = af[af["kappa_m_um_ms"] <= 0.005]
    ax.scatter(lowk["phi_soma"], lowk["kio_CDMD"], color="#2563eb", s=26, alpha=0.65, label="Sobol $\\kappa_m \\leq 0.005$ (CDMD)")
    ax.scatter(lowk["phi_soma"], lowk["kio_C2"], color="#dc2626", marker="^", s=26, alpha=0.65, label="Sobol $\\kappa_m \\leq 0.005$ (C2)")

    # Zero-exchange benchmarks
    k0_bench = af_arch[af_arch["kappa_m_um_ms"] == 0.0]
    k0_bench = k0_bench[k0_bench["v_i"] > 0.0]  # exclude free_water
    ax.scatter(k0_bench["phi_soma"], k0_bench["kio_CDMD"], facecolors="none", edgecolors="#1e3a8a", s=55, lw=1.2, label="$\\kappa_m=0$ benchmarks (CDMD)")

    # Binned median lines for lowk
    b5 = np.linspace(0, 1, 6)
    c5 = 0.5 * (b5[:-1] + b5[1:])
    g_cd = lowk.groupby(pd.cut(lowk["phi_soma"], b5, include_lowest=True), observed=False)["kio_CDMD"].median().values
    g_c2 = lowk.groupby(pd.cut(lowk["phi_soma"], b5, include_lowest=True), observed=False)["kio_C2"].median().values
    ax.plot(c5, g_cd, color="#1d4ed8", lw=2.2)
    ax.plot(c5, g_c2, color="#b91c1c", lw=2.2, ls="--")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.5, 45.0)
    ax.set_xlabel("Soma intracellular fraction $\\phi_{\\mathrm{soma}}$")
    ax.set_ylabel("Apparent MADI exchange $k_{io}$ (s$^{-1}$)")
    ax.set_title("B. Spurious Apparent Exchange at $\\kappa_m \\approx 0$ ($a_{\\mathrm{fixed}}$)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # --- Panel C: Transfer excess chi2 vs phi_soma
    ax = axes[1, 0]
    ax.axvspan(0.15, 0.35, color="#fee2e2", alpha=0.55)
    ax.axvspan(0.80, 1.00, color="#dcfce7", alpha=0.55)
    ax.axhspan(42.1, 60.0, color="#93c5fd", alpha=0.35, label="Human cortex ($42$–$60$)")
    ax.axhline(9.0, color="#b91c1c", ls="--", lw=1.0, label="Failure gate ($\\Delta\\chi^2 = 9$)")

    ax.scatter(af["phi_soma"], np.maximum(af["excess_tr_CDMDtoC2"], 0.1), color="#64748b", s=10, alpha=0.35)
    for df_m, lbl, col, ls in [
        (af, "$a_{\\mathrm{fixed}}$ median", "#111827", "-"),
        (b2, "$B_2$ ($b_0$-anchored)", "#d97706", "--"),
        (ap, "$a_{\\mathrm{profiled}}$", "#7c3aed", ":"),
    ]:
        med, q25, q75 = binned_med(df_m, "excess_tr_CDMDtoC2")
        ax.plot(centers, np.maximum(med, 0.1), color=col, lw=2.1, ls=ls, label=lbl)

    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.2, 220.0)
    ax.set_xlabel("Soma intracellular fraction $\\phi_{\\mathrm{soma}}$")
    ax.set_ylabel("CDMD $\\to$ C2 excess transfer $\\Delta\\chi^2$")
    ax.set_title("C. Cross-Protocol Transfer Failure vs. $\\phi_{\\mathrm{soma}}$", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.2)
    ax.grid(alpha=0.25, which="both")

    # --- Panel D: 2D Phase Diagram heatmap across (phi_soma, kappa_m)
    ax = axes[1, 1]
    phi_edges = np.linspace(0.0, 1.0, 9)
    kap_edges = np.linspace(0.0, 0.06, 7)
    grid = np.full((len(kap_edges) - 1, len(phi_edges) - 1), np.nan)
    for i in range(len(kap_edges) - 1):
        for j in range(len(phi_edges) - 1):
            m = (
                (af["phi_soma"] >= phi_edges[j]) & (af["phi_soma"] <= phi_edges[j + 1]) &
                (af["kappa_m_um_ms"] >= kap_edges[i]) & (af["kappa_m_um_ms"] <= kap_edges[i + 1])
            )
            if m.sum() > 0:
                grid[i, j] = af.loc[m, "V_ratio"].median()

    im = ax.imshow(
        grid, origin="lower", aspect="auto",
        extent=[0.0, 1.0, 0.0, 0.06], cmap="RdYlGn", vmin=0.45, vmax=1.15,
    )
    cb2 = plt.colorbar(im, ax=ax, pad=0.015)
    cb2.set_label("Median $V_{\\mathrm{C2}} / V_{\\mathrm{CDMD}}$ ($a_{\\mathrm{fixed}}$)")

    # Annotate cells
    phi_c = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    kap_c = 0.5 * (kap_edges[:-1] + kap_edges[1:])
    for i in range(len(kap_c)):
        for j in range(len(phi_c)):
            if np.isfinite(grid[i, j]):
                val = grid[i, j]
                tc = "black" if 0.62 <= val <= 1.05 else "white"
                ax.text(phi_c[j], kap_c[i], f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=tc, fontweight="bold")

    ax.axvline(0.65, color="black", ls="--", lw=1.2)
    ax.text(0.25, 0.055, "Neurite-corrupted\n(Cortex/WM)", ha="center", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b91c1c", alpha=0.88))
    ax.text(0.84, 0.055, "Soma-invariant\n(Glioma/Pellet)", ha="center", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#15803d", alpha=0.88))
    ax.set_xlabel("Soma intracellular fraction $\\phi_{\\mathrm{soma}}$")
    ax.set_ylabel("Membrane permeability $\\kappa_m$ ($\\mu$m/ms)")
    ax.set_title("D. 2D Phase Diagram: $V_{\\mathrm{C2}} / V_{\\mathrm{CDMD}}$ Across $(\\phi_{\\mathrm{soma}}, \\kappa_m)$", fontweight="bold")

    fig.suptitle(
        "Phase Transition of Voronoi MADI Invariance Across 1,024 3D Monte Carlo Neuropil Substrates",
        fontsize=12, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIGS / "fig2_phisoma_invariance_phase_diagram.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3(x3d_df, hum_df, resem_df):
    """fig3_x3d_vs_effective_ecs.png"""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    x_af = x3d_df[x3d_df["mode"] == "a_fixed"].reset_index(drop=True)
    x_b2 = x3d_df[x3d_df["mode"] == "B2_shared"].reset_index(drop=True)
    x_ap = x3d_df[x3d_df["mode"] == "a_profiled"].reset_index(drop=True)

    # --- Panel A: V_ratio(x3d) vs V_ratio(twin)
    ax = axes[0]
    lim = [0.35, 0.95]
    ax.plot(lim, lim, color="#444444", ls="--", lw=1.0, label="Identity ($x3d = twin$)")
    ax.scatter(x_af["V_ratio_twin"], x_af["V_ratio_x3d"], color="#1d4ed8", s=45, alpha=0.85, label="$a_{\\mathrm{fixed}}$", zorder=4)
    ax.scatter(x_b2["V_ratio_twin"], x_b2["V_ratio_x3d"], color="#d97706", marker="^", s=38, alpha=0.85, label="$B_2$ ($b_0$-anchored)", zorder=5)
    # Highlight cortical_GM (x3d_id=0) and infiltrated_edema (x3d_id=1)
    for idx, name, dx, dy in [(0, "cortical_GM", 0.015, -0.045), (1, "infiltrated_edema", -0.14, 0.03)]:
        r = x_af.iloc[idx]
        ax.scatter([r["V_ratio_twin"]], [r["V_ratio_x3d"]], facecolors="none", edgecolors="#b91c1c", s=110, lw=1.4, zorder=6)
        ax.annotate(name, (r["V_ratio_twin"], r["V_ratio_x3d"]), xytext=(r["V_ratio_twin"] + dx, r["V_ratio_x3d"] + dy),
                    fontsize=7.5, color="#991b1b", arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.8))

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Effective-medium ECS twin $V_{\\mathrm{C2}} / V_{\\mathrm{CDMD}}$")
    ax.set_ylabel("Explicit-3D packed ECS $V_{\\mathrm{C2}} / V_{\\mathrm{CDMD}}$")
    ax.set_title("A. Volume Ratio: Explicit-3D vs. Twin ECS", fontweight="bold")
    ax.text(0.04, 0.94, f"Median $\\Delta V_{{\\mathrm{{ratio}}}}$ = {x_af['delta_V_ratio_x3d_minus_twin'].median():+.3f}\n(RMS sig diff $\\approx 0.010$)",
            transform=ax.transAxes, va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.9))
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)

    # --- Panel B: Paired shift in k_io(CDMD) and excess_tr
    ax = axes[1]
    ids = np.arange(len(x_af))
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.bar(ids - 0.18, x_af["delta_kio_CDMD"], width=0.35, color="#2563eb", alpha=0.8, label="$\\Delta k_{io}$ (CDMD, s$^{-1}$)")
    ax.bar(ids + 0.18, x_af["delta_excess_tr"], width=0.35, color="#dc2626", alpha=0.75, label="$\\Delta(\\mathrm{excess}\\,\\chi^2_{\\mathrm{tr}})$")
    ax.set_xticks(ids)
    ax.set_xticklabels(["GM", "Ed"] + [str(i) for i in range(2, 16)], fontsize=7)
    ax.set_xlabel("Explicit-3D substrate pair index (0=cortical_GM, 1=edema)")
    ax.set_ylabel("Explicit-3D minus Twin difference ($a_{\\mathrm{fixed}}$)")
    ax.set_title("B. ECS Obstacle Effect on $k_{io}$ & Transfer $\\chi^2$", fontweight="bold")
    ax.text(0.04, 0.94, f"Median $\\Delta k_{{io}}$ = {x_af['delta_kio_CDMD'].median():+.1f} s$^{{-1}}$\nMedian $\\Delta\\chi^2_{{\\mathrm{{tr}}}}$ = {x_af['delta_excess_tr'].median():+.1f}",
            transform=ax.transAxes, va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.9))
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Amplitude asymmetry resolution (a_profiled vs B2_shared)
    ax = axes[2]
    # Compare a_C2 - a_CDMD across: Human sub-02, Human sub-03, Human sub-01pre, sobol_0800 (#1 match), cortical_GM, x3d median
    h_ap_02 = hum_df[(hum_df["mode"] == "a_profiled") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-02")].iloc[0]["a_diff_C2_minus_CDMD"]
    h_ap_03 = hum_df[(hum_df["mode"] == "a_profiled") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-03")].iloc[0]["a_diff_C2_minus_CDMD"]
    h_ap_01 = hum_df[(hum_df["mode"] == "a_profiled") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-01pre (2nd-mom)")].iloc[0]["a_diff_C2_minus_CDMD"]

    h_b2_02 = hum_df[(hum_df["mode"] == "B2_4block") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-02")].iloc[0]["a_diff_C2_minus_CDMD"]
    h_b2_03 = hum_df[(hum_df["mode"] == "B2_4block") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-03")].iloc[0]["a_diff_C2_minus_CDMD"]
    h_b2_01 = hum_df[(hum_df["mode"] == "B2_4block") & (hum_df["cdmd_signal"] == "CDMD mag 2nd-moment") & (hum_df["c2_subject"] == "C2 sub-01pre (2nd-mom)")].iloc[0]["a_diff_C2_minus_CDMD"]

    r_top = resem_df.iloc[0]  # sobol_0800
    r_gm = resem_df[resem_df["label"] == "cortical_GM"].iloc[0]

    cats = ["Human\nsub-02", "Human\nsub-03", "Human\nsub-01pre", "Top MC\n(sobol_0800)", "Bench.\ncortical_GM", "x3d med.\n(n=16)"]
    vals_ap = [h_ap_02, h_ap_03, h_ap_01, r_top["madi_a_diff_aprofiled"], r_gm["madi_a_diff_aprofiled"], (x_ap["a_C2_x3d"] - x_ap["a_CDMD_x3d"]).median()]
    vals_b2 = [h_b2_02, h_b2_03, h_b2_01, r_top["madi_S0_diff_B2"], r_gm["madi_S0_diff_B2"], (x_b2["a_C2_x3d"] - x_b2["a_CDMD_x3d"]).median()]

    cx = np.arange(len(cats))
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.bar(cx - 0.18, vals_ap, width=0.35, color="#7c3aed", alpha=0.82, label="$a_{\\mathrm{profiled}}$ (unanchored)")
    ax.bar(cx + 0.18, vals_b2, width=0.35, color="#d97706", alpha=0.90, label="$B_2$ ($b_0$-anchored)")
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel("Amplitude asymmetry $a_{\\mathrm{C2}} - a_{\\mathrm{CDMD}}$")
    ax.set_title("C. Amplitude Asymmetry Resolved by $B_2$ Anchoring", fontweight="bold")
    ax.set_ylim(-0.36, 0.08)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Explicit-3D Packed ECS Reinforces Window Shift; $b_0$-Anchored Bretthorst ($B_2$) Eliminates Amplitude Asymmetry",
        fontsize=11.2, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGS / "fig3_x3d_vs_effective_ecs.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    payload = np.load(TABLES / "plot_payload.npz")
    arch_df = pd.read_csv(TABLES / "archetypes_summary.csv")
    sob_df = pd.read_csv(TABLES / "sobol_phase_diagram.csv")
    x3d_df = pd.read_csv(TABLES / "x3d_vs_twin_pairs.csv")
    hum_df = pd.read_csv(TABLES / "human_b2_comparison.csv")
    resem_df = pd.read_csv(TABLES / "human_resemblance_top20.csv")

    make_fig1(payload, arch_df, hum_df)
    make_fig2(sob_df, arch_df, hum_df)
    make_fig3(x3d_df, hum_df, resem_df)


if __name__ == "__main__":
    main()
