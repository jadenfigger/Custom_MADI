"""Stage 2 figures (lead-owned). Reads stage2/out/endpoints.json, tables and fit files; writes stage2/out/fig*.png."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from endpoints import Fits, SPHERES, CONNECTED, TWINS, ELL  # noqa: E402

OUT = HERE / "out"
C1, C2c, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "savefig.dpi": 160})
R = json.loads((OUT / "endpoints.json").read_text())


def rows(name):
    with open(OUT / "tables" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig1_cytometry():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    for key, col, lab, dx in (("primary_D3_CDMD", C1, "CDMD (δ8, Δ19/49)", -0.012), ("coprimary_D3_C2", C2c, "C2 (δ6, Δ13/30)", 0.012)):
        for c in R[key]["cells"]:
            mk = "o" if c["morph"] in SPHERES or c["morph"] == "caps_iso" else ("^" if c["morph"].startswith("cap_") else "s")
            tv = c["V_cmp_pL"] if c["morph"].startswith("cap_") else c["V_cell_pL"]
            x = math.log(tv) + dx
            y = math.log(c["V_app_mean_pL"])
            ax.errorbar(x, y, yerr=[[y - c["lnV_q025"]], [c["lnV_q975"] - y]], fmt=mk, ms=5, color=col,
                        mfc=col if mk != "^" else "white", elinewidth=0.8, capsize=0, label=None)
    lim = [-2.3, 1.6]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
    ax.fill_between(lim, [l - 0.223 for l in lim], [l + 0.223 for l in lim], color=GRID, alpha=0.7, lw=0)
    ax.set_xlim(lim); ax.set_ylim(-2.2, 1.6)
    ax.set_xlabel("ln true volume [pL]  (capped twins: compartment count-mean)")
    ax.set_ylabel("ln V_app [pL]  (posterior mean, 95% CrI)")
    ax.set_title("A  Fitted vs true volume, D = 3, v_i = 0.80", loc="left", fontsize=9.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C1, marker="s", ls="", label="CDMD"), Line2D([], [], color=C2c, marker="s", ls="", label="C2"),
         Line2D([], [], color=INK2, marker="o", ls="", label="sphere / isolated capsule"),
         Line2D([], [], color=INK2, marker="s", ls="", label="connected soma + processes"),
         Line2D([], [], color=INK2, marker="^", mfc="white", ls="", label="capped twin"),
         Line2D([], [], color=INK2, ls="--", label="identity (±0.223 band)")]
    ax.legend(handles=h, fontsize=7.5, loc="upper left")
    ax = axs[1]
    for key, col, lab in (("primary_D3_CDMD", C1, "CDMD"), ("coprimary_D3_C2", C2c, "C2")):
        cs = sorted([c for c in R[key]["cells"] if c["morph"] in ELL], key=lambda c: ELL[c["morph"]])
        ell = [ELL[c["morph"]] for c in cs]
        ax.plot(ell, [c["V_app_mean_pL"] for c in cs], "-o", color=col, ms=4, label=f"V_app {lab}")
        if key == "primary_D3_CDMD":
            ax.plot(ell, [c["V_cell_pL"] for c in cs], "-", color=INK, lw=1.0, label="whole-cell volume")
            ax.plot(ell, [c["V_soma_pL"] for c in cs], ":", color=INK, lw=1.0, label="soma volume")
            sm = [c for c in R[key]["cells"] if c["morph"] == "sph_R6"]
            if sm:
                ax.axhline(sm[0]["V_app_mean_pL"], color=C3, lw=1.0, ls="--", label="V_app of isolated R=6 soma (CDMD)")
        mech = R.get("mechanism_exploratory", {})
        mx = [math.exp(mech[f"{c['morph']}|{lab}"]["mix_lnV"]) for c in cs if f"{c['morph']}|{lab}" in mech]
        if len(mx) == len(cs):
            ax.plot(ell, mx, "--", color=col, lw=1.0, label=f"V_app of disconnected soma+capsule mix {lab} (exploratory)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(list(ELL.values())); ax.set_xticklabels([str(v) for v in ELL.values()])
    ax.set_xlabel("process length ℓ [µm] (soma R = 6 µm, 6 processes, r = 1 µm)")
    ax.set_ylabel("volume [pL]")
    ax.set_title("B  ℓ-series: soma fixed, process volume varied", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_cytometry.png")
    plt.close(fig)


def fig2_locality():
    L = rows("locality.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, var in zip(axs, ("extent", "connectivity")):
        for pair, col in (("d8_D49", C1), ("d6_D30", C2c)):
            rr = sorted([r for r in L if r["variant"] == var and r["pair"] == pair and float(r["D"]) == 3.0],
                        key=lambda r: float(r["d_eff"]))
            x = [float(r["d_eff"]) for r in rr]
            ax.plot(x, [float(r["P_enc"]) for r in rr], "-o", color=col, ms=4, label=f"P(encounter) {pair}")
            ax.plot(x, [float(r["P_1d_ref"]) for r in rr], ":", color=col, lw=1.0, label=f"1-D first passage {pair}")
            ax.plot(x, [float(r["max_abs_dS"]) for r in rr], "-s", color=col, ms=4, mfc="white", label=f"max |ΔS| {pair}")
        ax.axhline(0.010934 / 5, color=INK2, lw=0.8, ls="--", label="σ_m/5")
        ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5)
        ax.set_xlabel("distance to modified region, d_enc + 2r_p [µm]")
        ax.set_title(f"{'A' if var == 'extent' else 'B'}  {var} pair, D = 3 (|ΔS| ≤ 2·UCB95(P_enc) held in all runs)",
                     loc="left", fontsize=9.5)
    axs[0].set_ylabel("probability / signal difference (fraction of S0)")
    axs[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_locality.png")
    plt.close(fig)


def fig3_exchange():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    for j, (key, col, lab) in enumerate((("primary_D3_CDMD", C1, "CDMD"), ("coprimary_D3_C2", C2c, "C2"))):
        e7 = R[key]["E7"]
        names = [m for m in SPHERES + ["caps_iso"] + CONNECTED + list(TWINS.values()) if m in e7]
        for i, m in enumerate(names):
            d = e7[m]
            y = i + (j - 0.5) * 0.3
            ax.plot([d["k_q025"], d["k_q975"]], [y, y], color=col, lw=1.2)
            ax.plot(d["k_med"], y, "o", color=col, ms=4, label=lab if i == 0 else None)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("fitted k_io [s⁻¹] (median, 95% CrI); true permeability = 0")
    ax.set_title("A  Apparent exchange at zero permeability", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5)
    ax = axs[1]
    lat = R["lattice"]
    kt = [r["k_true"] for r in lat]
    ax.plot(kt, kt, color=INK2, lw=0.8, ls="--", label="k_true")
    ax.plot(kt, [r["k_phys"] for r in lat], "o", color=INK, ms=5, label="k_phys (measured flux)")
    ax.plot(kt, [r["k_eq5_label"] for r in lat], "x", color=INK2, ms=6, label="MADI Eq. 5 label for the same p")
    for bank, col in (("CDMD", C1), ("C2", C2c)):
        y = [r.get(f"{bank}_primary_k_med") for r in lat]
        lo = [r.get(f"{bank}_primary_k_ci95")[0] for r in lat]
        hi = [r.get(f"{bank}_primary_k_ci95")[1] for r in lat]
        ax.errorbar(np.array(kt) + (2 if bank == "C2" else -2), y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt="s",
                    color=col, ms=4, elinewidth=0.8, label=f"k_fit {bank}")
    ax.set_xlabel("k_true [s⁻¹] (sphere lattice, explicit ECS)")
    ax.set_ylabel("rate [s⁻¹]")
    ax.set_title("B  Permeable positive control", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_exchange.png")
    plt.close(fig)


def fig4_timing():
    e8 = R["E8_D3"]
    names = [m for m in SPHERES + ["caps_iso"] + CONNECTED + list(TWINS.values()) if m in e8]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvspan(-0.223, 0.223, color=GRID, alpha=0.8, lw=0)
    for i, m in enumerate(names):
        d = e8[m]["lnV_mean"]
        ax.plot(d["ci90"], [i, i], color=C1, lw=1.4)
        ax.plot(d["est"], i, "o", color=C1, ms=4, label="refined banks, posterior mean (90% CI, numerical)" if i == 0 else None)
        if d.get("noise_q"):
            ax.plot(d["noise_q"][::2], [i + 0.28, i + 0.28], color=C2c, lw=1.0,
                    label="95% range under scanner noise (σ_m)" if i == 0 else None)
        u = e8[m].get("univ")
        if u:
            ax.plot(u["total_CDMD_minus_C2"]["mean"], i - 0.28, "D", color=C3, ms=3.5,
                    label="universal bank (same bank both timings)" if i == 0 else None)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("ln(V_app CDMD / V_app C2); grey band = equivalence margin ±0.223")
    ax.set_title("Timing agreement (Q4), D = 3", loc="left", fontsize=9.5)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_timing.png")
    plt.close(fig)


def fig5_profiles():
    F = Fits()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    cells = [("rad_thick_l40", C1), ("cap_thick_l40", C2c), ("small_soma", C3), ("sph_match", C5)]
    for ax, proto in zip(axs, ("CDMD", "C2")):
        for m, col in cells:
            f = F.get(f"vox_{m}_D3", proto, proto)
            if f is None:
                continue
            x, y = f["profile_lnV"], f["profile_chi2"]
            ax.plot(np.exp(x), y, "-", color=col, lw=1.2, label=m)
        ax.axvline(1.672, color=INK, lw=0.9, ls="-", label="V_cell (all four)")
        ax.axvline(0.905, color=INK, lw=0.9, ls=":", label="V_soma R = 6")
        ax.axvline(0.268, color=C3, lw=0.9, ls=":", label="V_soma R = 4 (small_soma)")
        ax.axhline(16.92, color=INK2, lw=0.8, ls="--", label="χ²₉ 95%")
        ax.set_xscale("log"); ax.set_ylim(0, 60); ax.set_xlim(0.05, 10)
        ax.set_xlabel("V [pL]")
        ax.set_title(f"{'A' if proto == 'CDMD' else 'B'}  min loss over the bank at each V, {proto}", loc="left", fontsize=9.5)
    axs[0].set_ylabel("profile χ² (σ_shell units)")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_profiles.png")
    plt.close(fig)


def fig6_g9():
    g = R["G9"]["signal"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for cell, col in (("rad_thick_l40", C1), ("rad_thin", C2c)):
        for proto, mk in (("CDMD", "o"), ("C2", "s")):
            d = np.array(g[cell][proto]["S1_minus_S025"])
            ax.plot(range(9), d, "-" + mk, color=col, ms=4, mfc=col if proto == "CDMD" else "white",
                    label=f"{cell} {proto}")
    ax.axhspan(-0.010934 / 5, 0.010934 / 5, color=GRID, alpha=0.8, lw=0, label="±σ_m/5 (G9 threshold)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(9)); ax.set_xticklabels(["s1500", "s2400", "s3450", "s4750", "s6000", "l2300", "l4250", "l6750", "l9850"], fontsize=7.5)
    ax.set_ylabel("S(ts = 1 µs) − S(ts = 0.25 µs)")
    ax.set_title("G9 step convergence (failed): intracellular signal, nine shells", loc="left", fontsize=9.5)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_g9.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig1_cytometry, fig2_locality, fig3_exchange, fig4_timing, fig5_profiles, fig6_g9):
        f()
        print("ok", f.__name__)
