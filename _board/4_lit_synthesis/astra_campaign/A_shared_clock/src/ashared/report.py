"""Figures and machine-readable report tables (prose in reports/final.md is written by the lead)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import analysis, design, inference as I, run, util  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
L_COL = {24.0: BLUE, 48.0: ORANGE, 96.0: AQUA}


def _style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 130})


def _read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def build(cfg, root: Path, run_dir: Path):
    _style()
    der, figs = root / "derived", root / "figures"
    figs.mkdir(exist_ok=True)
    out = json.loads((der / "outcomes.json").read_text())
    pc = _read_csv(der / "per_case.csv")
    sens = _read_csv(der / "sensitivity.csv")
    sizes = _read_csv(der / "null_sizes.csv")
    t = np.asarray(cfg["times_ms"], float)

    # 1. mode overlap vs delay
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    cases = {c["case_id"]: c for c in design.primary_cases(cfg)}
    for o in out["mode_overlap"]:
        col = L_COL[cases[o["case_id"]]["L"]]
        ls = "-" if cases[o["case_id"]]["D"] == 1.0 else "--"
        ax[0].plot(t, o["mode1_fraction"], color=col, lw=1.2, ls=ls, alpha=0.8)
        ax[1].plot(t, o["transient_rank_residual"], color=col, lw=1.2, ls=ls, alpha=0.8)
    ax[0].set(xlabel="delay t (ms)", ylabel="‖mode-1 term‖ / ‖transient‖", title="Lowest-mode share of the transient", ylim=(0, 1.02))
    ax[1].set(xlabel="delay t (ms)", ylabel="‖M_tr − rank1‖ / ‖M_tr‖", title="Noiseless transient: distance from rank one", yscale="log")
    for L, col in L_COL.items():
        ax[0].plot([], [], color=col, label=f"L = {int(L)} µm")
    ax[0].plot([], [], color=INK2, ls="-", label="D = 1 µm²/ms")
    ax[0].plot([], [], color=INK2, ls="--", label="D = 2 µm²/ms")
    ax[0].legend(fontsize=7, loc="lower right")
    _save(fig, figs / "fig1_mode_overlap_vs_delay.png")

    # 2. per-case power with Wilson intervals + null sizes
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    order = sorted(pc, key=lambda r: float(r["diff"]))
    y = np.arange(len(order))
    for key, col, lab, off in (("rej_joint", BLUE, "joint rank-one shared-rate", 0.15), ("rej_sep", ORANGE, "separate family (Bonferroni)", -0.15)):
        p = np.array([float(r[key]) for r in order])
        n = np.array([float(r["n"]) for r in order])
        lo, hi = analysis.wilson(p * n, n, 1.96)
        ax[0].errorbar(p, y + off, xerr=[p - lo, hi - p], fmt="o", ms=3.5, color=col, lw=1, label=lab)
    ax[0].set_yticks(y, [r["case_id"] for r in order], fontsize=6.5)
    ax[0].set(xlabel="rejection rate at σ = 0.004 (95% Wilson)", title="Power per sealed geometry (sorted by joint − separate)", xlim=(-0.02, 1.02))
    ax[0].legend(fontsize=7, loc="lower right")
    cons = [s for s in sizes if s["threshold"] == "conservative"]
    strata = sorted({s["stratum"] for s in cons}, key=lambda s: [x["stratum"] for x in cons].index(s))
    yy = np.arange(len(strata))
    for test, col, off in (("joint", BLUE, 0.12), ("separate", ORANGE, -0.12)):
        v = [next(s for s in cons if s["stratum"] == st and s["test"] == test) for st in strata]
        p = np.array([float(s["size"]) for s in v])
        hi = np.array([float(s["upper_simult_wilson"]) for s in v])
        ax[1].errorbar(p, yy + off, xerr=[np.zeros_like(p), hi - p], fmt="o", ms=3.5, color=col, lw=1)
    ax[1].axvline(0.05, color=INK2, lw=0.8, ls=":")
    ax[1].axvline(cfg["nulls"]["size_bound_max"], color="#dc3c3d", lw=0.8, ls="--")
    ax[1].text(cfg["nulls"]["size_bound_max"], -0.6, "gate 0.08 ", fontsize=7, color=INK2, ha="right")
    ax[1].set_yticks(yy, strata, fontsize=7)
    ax[1].set(xlabel="null rejection (bar to simultaneous upper bound)", title="Size on independent null draws", xlim=(0, 0.1))
    _save(fig, figs / "fig2_power_and_size.png")

    # 3. power surface heatmap (joint - separate) + each
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    rows = [(L, D) for L in cfg["primary_grid"]["L_um"] for D in cfg["primary_grid"]["D_um2_per_ms"]]
    cols = [(b, a) for b in cfg["primary_grid"]["break1_frac"] for a in range(3)]
    for k, (key, title, cmap, vmin, vmax) in enumerate((("rej_joint", "joint rejection", "Blues", 0, 1), ("rej_sep", "separate rejection", "Oranges", 0, 1),
                                                         ("diff", "joint − separate", "Blues", 0, 1))):
        Z = np.zeros((len(rows), len(cols)))
        for r in pc:
            i = rows.index((float(r["L_um"]), float(r["D"])))
            j = cols.index((float(r["break1"]), int(r["angle_index"])))
            Z[i, j] = float(r[key])
        im = ax[k].imshow(Z, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                ax[k].text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if Z[i, j] > 0.6 else INK)
        ax[k].set_xticks(range(len(cols)), [f"β₁={b}\ntri{a}" for b, a in cols], fontsize=6.5)
        ax[k].set_yticks(range(len(rows)), [f"L={int(L)}, D={int(D)}" for L, D in rows], fontsize=7)
        ax[k].set_title(title)
        ax[k].grid(False)
    _save(fig, figs / "fig3_power_surface.png")

    # 4. sensitivity
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for test, col in (("joint", BLUE), ("separate", ORANGE)):
        v = [s for s in sens if s["test"] == test]
        a = np.array([float(s["alpha"]) for s in v])
        p = np.array([float(s["power"]) for s in v])
        lo = np.array([float(s["wilson_lo"]) for s in v])
        hi = np.array([float(s["wilson_hi"]) for s in v])
        ax.errorbar(a, p, yerr=[p - lo, hi - p], fmt="o-", ms=4, lw=1.5, color=col, label=test)
    ax.axhline(0.8, color=INK2, lw=0.8, ls=":")
    ax.set(xscale="log", xlabel="added mode amplitude α (rate 0.2 ms⁻¹, w ⊥ Δr)", ylabel="power (95% Wilson)", title="Smallest detectable added mode", ylim=(-0.02, 1.02))
    ax.legend(fontsize=8)
    _save(fig, figs / "fig4_sensitivity.png")

    # 5. withheld-filter residuals
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    q_case = np.array([float(r["wh_median_Q"]) for r in pc])
    q_null = np.array([float(r["wh_null_median_Q"]) for r in pc])
    ex = np.array([float(r["wh_exceed_null95"]) for r in pc])
    colr = [L_COL[float(r["L_um"])] for r in pc]
    ax[0].scatter(q_null, q_case, c=colr, s=18, edgecolor="white", linewidth=0.6)
    m = max(q_case.max(), q_null.max()) * 1.1
    ax[0].plot([0, m], [0, m], color=AXIS, lw=0.8)
    ax[0].set(xscale="log", yscale="log", xlabel="median Q, matched rank-one null", ylabel="median Q, sealed tube", title="Withheld preparation 3: prediction error Q = Σz²")
    ax[1].bar(range(len(pc)), ex, color=colr, width=0.8)
    ax[1].axhline(0.05, color=INK2, lw=0.8, ls=":")
    ax[1].set(xlabel="case (primary-grid order)", ylabel="P(Q > null 95th pct)", title="Withheld-filter exceedance per case", ylim=(0, 1.02))
    for L, col in L_COL.items():
        ax[1].bar([], [], color=col, label=f"L = {int(L)} µm")
    ax[1].legend(fontsize=7)
    _save(fig, figs / "fig5_withheld_residuals.png")

    # 6. sealed example best fitting the scalar model
    best = out["examples"]["best_scalar_fit_case"]
    d = analysis.load(run_dir, f"04_production__{best}")
    match = next(x for x in run.prepare_tasks(cfg) if x["stage"] == "matched_null" and x["case"]["case_id"] == best)["case"]
    fig, axs = plt.subplots(3, 3, figsize=(8.5, 6.4), sharex=True)
    tt = np.linspace(0, 170, 300)
    Mfull, _ = design.tube_signal(cfg, cases[best])
    fine = design.physics.signal(design.tube_of(cases[best]), cfg["filters"], tt[1:])["M"]
    Mm = match["matched_signal"]
    lk = np.log10(match["matched_k"])
    for i in range(3):
        for j in range(3):
            a = axs[i, j]
            c = 3 * i + j
            a.plot(tt[1:], fine[i, j], color=INK2, lw=1.2, label="sealed tube (exact)")
            a.plot(t, Mm[i, j], "s", color=BLUE, ms=4, label="best rank-one shared-rate fit")
            a.plot(t, d["Y"][0, c], "o", color=ORANGE, ms=3, mfc="none", label="one noisy draw (σ=0.004)")
            a.set_title(f"prep {i + 1} → det {j + 1}", fontsize=8)
            if i == 2:
                a.set_xlabel("t (ms)")
    axs[0, 0].legend(fontsize=6)
    fig.suptitle(f"Best scalar-fitting sealed case {best}: k̂ = {1000 * 10 ** lk:.1f} s⁻¹, noiseless T = {out['examples']['best_scalar_noiseless_T']:.2f} (χ² units)", fontsize=9)
    _save(fig, figs / "fig6_best_scalar_example.png")

    # 7. secondary analyses summary
    sec = out["secondary"]
    names = list(sec)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(names))
    ax.bar(x - 0.18, [sec[n]["mean_rej_joint"] for n in names], 0.34, color=BLUE, label="joint")
    ax.bar(x + 0.18, [sec[n]["mean_rej_sep"] for n in names], 0.34, color=ORANGE, label="separate")
    ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=6.5)
    ax.set(ylabel="mean rejection rate", title="Stress and mismatch analyses (equal-weighted means)", ylim=(0, 1.05))
    ax.legend(fontsize=8)
    _save(fig, figs / "fig7_secondary.png")
    print("figures written")
