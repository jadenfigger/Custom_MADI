"""Reviewed-report figures for Study B (r02 Sol return). usage: python -I make_figures.py <study_root> <review_dir>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORIG, REV = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
FIG = REV / "figures"; FIG.mkdir(exist_ok=True)
A = np.load(REV / "tables/_arrays_for_figures.npz")
R = json.loads((REV / "independent_recompute.json").read_text())
C = json.loads((REV / "replay_and_cost.json").read_text())
cal = json.loads((ORIG / "gate/fstar_calibration.json").read_text())
ARMS = ["N", "F2", "F8", "Fstar"]; LAB = {"N": "N (narrow pulse)", "F2": "F2 (coarse)", "F8": "F8", "Fstar": "F★ (converged)"}
COL = {"N": "#257de0", "F2": "#f47230", "F8": "#00b894", "Fstar": "#f2a600"}
MK = {"N": "o", "F2": "s", "F8": "^", "Fstar": "D"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig)


# R1 continuum error vs solver cost
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for c in cal["candidates"]:
    ax.scatter(c["us_per_eval_with_jac"], c["max_signal_abs_err"], s=26, color="#bdbdbd", zorder=2)
ax.scatter([], [], s=26, color="#bdbdbd", label="gate candidates (24 fixtures, local)")
for a in ARMS:
    x = C["us_per_train_eval_with_jac_this_pc"][a]; y = C["continuum_max_abs_signal_err_128_truths"][a]
    ax.scatter(x, y, s=60, color=COL[a], marker=MK[a], edgecolor="white", linewidth=1.5, zorder=3, label=LAB[a])
    ax.annotate(LAB[a], (x, y), xytext=(6, 4), textcoords="offset points", color=INK, fontsize=8)
ax.axhline(0.02, color=INK2, ls="--", lw=1); ax.text(260, 0.023, "noise σ at SNR 50", color=INK2, fontsize=8)
ax.axhline(2e-6, color=INK2, ls=":", lw=1); ax.text(260, 2.4e-6, "F★ signal gate 2e-6", color=INK2, fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Forward cost per training-grid evaluation with Jacobian (µs, this PC)")
ax.set_ylabel("Max |S_arm − S_ref| over 128 truths, train+holdout")
ax.set_title("Continuum error vs solver cost", loc="left", color=INK)
ax.legend(fontsize=7, loc="lower left")
save(fig, "R1_continuum_error_vs_cost.png")

# R2 paired contrasts
mech = R["decision_recomputed"]["mechanistic"]
rows = [("G = F★ − N (95%, primary)", R["primary"]["G"], R["primary"]["ci95_frozen_stream"]),
        ("F★ − N (98.33%)", mech["Fstar_minus_N"]["estimate"], mech["Fstar_minus_N"]["ci98_33"]),
        ("F2 − N (98.33%)", mech["F2_minus_N"]["estimate"], mech["F2_minus_N"]["ci98_33"]),
        ("F2 − F★ (98.33%)", mech["F2_minus_Fstar"]["estimate"], mech["F2_minus_Fstar"]["ci98_33"]),
        ("F8 − N (95%)", mech["F8_minus_N_ci95"]["estimate"], mech["F8_minus_N_ci95"]["ci95"])]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for k, (lab, e, c) in enumerate(rows[::-1]):
    ax.errorbar(e, k, xerr=[[e - c[0]], [c[1] - e]], fmt="o", color=INK, ms=6, capsize=3, lw=1.6)
    ax.text(c[1] + 0.001, k + 0.18, f"{e:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]", fontsize=7, color=INK2)
ax.axvspan(-0.02, 0.02, color="#eef4fb", zorder=0); ax.axvline(0, color=INK2, lw=0.8)
for m in (-0.02, 0.02): ax.axvline(m, color=INK2, ls="--", lw=0.9)
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]]); ax.set_xlim(-0.04, 0.05)
ax.set_xlabel("Mean paired difference in capped |log τ error| (SNR 50); <0 favours first arm")
ax.set_title("Truth-cluster bootstrap contrasts (128 truths, 10,000 resamples)", loc="left", color=INK)
ax = axes[1]
q = A["quart"]
ax.scatter(A["tau"], A["d_FsN"], s=16, c=COL["Fstar"], edgecolor="white", linewidth=0.6, zorder=3)
ax.axhline(0, color=INK2, lw=0.8)
for m in (-0.02, 0.02): ax.axhline(m, color=INK2, ls="--", lw=0.9)
for t in ("T116", "T036"):
    i = int(t[1:]); ax.annotate(t, (A["tau"][i], A["d_FsN"][i]), xytext=(5, 0), textcoords="offset points", fontsize=7, color=INK)
ax.set_xscale("log"); ax.set_xlabel("True exchange time τ (ms)"); ax.set_ylabel("Truth-level d_i = mean(ℓ_F★ − ℓ_N) over 16 draws")
ax.set_title("Per-truth paired contrast, F★ − N (SNR 50)", loc="left", color=INK)
fig.tight_layout(); save(fig, "R2_paired_loss_differences.png")

# R3 bound occupancy by parameter
import csv
br = list(csv.DictReader(open(REV / "tables/bound_occupancy_by_parameter.csv")))
cols = ["f_at_lower", "f_at_upper", "Dn_at_lower", "Dn_at_upper", "De_at_lower", "De_at_upper", "tau_at_lower", "tau_at_upper"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, reg in zip(axes, ("SNR50", "SNR100")):
    x = np.arange(len(cols)); w = 0.2
    for j, a in enumerate(ARMS):
        r = next(r for r in br if r["regime"] == reg and r["arm"] == a)
        ax.bar(x + (j - 1.5) * w, [float(r[c]) for c in cols], w * 0.9, color=COL[a], label=LAB[a])
    ax.set_xticks(x, [c.replace("_at_", "\n") for c in cols], fontsize=8)
    ax.set_title(f"{reg}: fraction of fits within 0.1% of a bound", loc="left", color=INK)
axes[0].set_ylabel("Fraction of fits (2,048 per arm)"); axes[0].legend(fontsize=7)
fig.tight_layout(); save(fig, "R3_bound_occupancy_by_parameter.png")

# R4 held-out timing prediction
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
hr = A["hold_rmse"]
ax = axes[0]
vals = [R["holdout_rmse_noiseless_fit"][a] for a in ARMS]
ax.bar(range(4), vals, color=[COL[a] for a in ARMS]); ax.set_yscale("log")
ax.set_xticks(range(4), [LAB[a] for a in ARMS], fontsize=7); ax.set_ylabel("Held-out RMSE (signal units)")
ax.set_title("Noiseless fits: Δ=34 ms, δ=4/12 ms", loc="left", color=INK)
ax = axes[1]
for j, a in enumerate(ARMS):
    v = hr[:, j, 1:17].mean(1) / 0.02
    ax.boxplot(v, positions=[j], widths=0.5, showfliers=False, medianprops={"color": INK}, boxprops={"color": COL[a]}, whiskerprops={"color": COL[a]}, capprops={"color": COL[a]})
ax.set_xticks(range(4), [LAB[a] for a in ARMS], fontsize=7); ax.set_ylabel("Per-truth mean held-out RMSE / σ")
ax.set_title("SNR 50 fits (128 truths)", loc="left", color=INK)
ax = axes[2]
m = A["amix"]
ax.bar(range(4), [m[:, j, 1:17].mean() / 0.02 for j in range(4)], color=[COL[a] for a in ARMS])
ax.set_xticks(range(4), [LAB[a] for a in ARMS], fontsize=7); ax.set_ylabel("Held-out RMSE / σ")
ax.set_title("70:30 mixture, prediction only (T000–T015, SNR 50)", loc="left", color=INK)
fig.tight_layout(); save(fig, "R4_holdout_timing_prediction.png")

# R5 alternate minima
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
dc = A["altdchi"][:, 3, 1:17].ravel(); dc = dc[np.isfinite(dc)]
ax.hist(np.clip(dc, 1e-4, 1e3), bins=np.logspace(-4, 3, 36), color=COL["Fstar"])
ax.axvline(1, color=INK2, ls="--"); ax.set_xscale("log")
ax.set_xlabel("Δχ² of second-best distinct minimum (F★, SNR 50)"); ax.set_ylabel("Number of fits")
ax.set_title(f"Alternate minima: {R['near_ties_snr50']['Fstar']['frac_with_near_tie_dchi2_le_1']:.0%} of F★ fits have a near-tie (Δχ²≤1)", loc="left", color=INK)
ax = axes[1]
bt, at = A["besttau"][:, 3, 1:17].ravel(), A["alttau"][:, 3, 1:17].ravel(); ok = np.isfinite(at)
tt = np.repeat(A["tau"], 16)
ax.scatter(tt, bt, s=5, color=COL["Fstar"], alpha=0.35, label="best fit τ̂")
ax.scatter(tt[ok], at[ok], s=5, color=INK2, alpha=0.35, label="alternate-minimum τ")
ax.plot([1, 150], [1, 150], color=INK, lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("True τ (ms)"); ax.set_ylabel("Estimated τ (ms)")
ax.set_title("F★ estimates and alternate minima vs truth (SNR 50)", loc="left", color=INK); ax.legend(fontsize=7, markerscale=3)
fig.tight_layout(); save(fig, "R5_alternate_minima.png")

# R6 adverse case profile (T116), all 16 draws
fig, ax = plt.subplots(figsize=(6.6, 4))
i = 116; tg = np.exp(np.linspace(np.log(1), np.log(150), 7))
for arm, j in (("Fstar", 3), ("N", 0)):
    p = np.nanmin(A["prof"][i, j, 1:17], axis=1) / 0.02 ** 2
    p = p - p.min(axis=1, keepdims=True)
    ax.plot(tg, np.median(p, 0), marker=MK[arm], color=COL[arm], lw=2, label=f"{LAB[arm]} median over 16 draws")
    ax.fill_between(tg, np.quantile(p, .25, 0), np.quantile(p, .75, 0), color=COL[arm], alpha=0.15)
ax.axvline(A["tau"][i], color=INK, ls=":", label=f"true τ = {A['tau'][i]:.1f} ms")
ax.set_xscale("log"); ax.set_xlabel("Profiled τ (ms)"); ax.set_ylabel("Δχ² of branch-min profile (per draw)")
ax.set_title("Least favourable truth for F★ (T116, d_i = +0.10)", loc="left", color=INK); ax.legend(fontsize=7)
save(fig, "R6_adverse_case_T116_profile.png")

# R7 robustness: audit subset under 12 / 48 starts and expanded bounds + context
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
lbl = ["12_starts", "48_starts", "expanded_bounds"]
for j, a in enumerate(ARMS):
    ax.plot(range(3), [R["audit_arm_means_snr50"][l][a] for l in lbl], marker=MK[a], color=COL[a], lw=2, label=LAB[a])
ax.set_xticks(range(3), ["12 starts\nprimary bounds", "48 starts\nprimary bounds", "12 starts\nexpanded bounds"])
ax.set_ylabel("Mean capped |log τ error|, T000–T015, SNR 50"); ax.legend(fontsize=7)
ax.set_title("Robustness to starts and support (audit subset)", loc="left", color=INK)
ax = axes[1]
regs = [("noiseless", "Noiseless"), ("SNR100", "SNR 100"), ("SNR50", "SNR 50")]
ar = list(csv.DictReader(open(REV / "tables/arm_summary_recomputed.csv")))
w = 0.2
for j, a in enumerate(ARMS):
    v = [float(next(r["mean_capped_ell"] for r in ar if r["regime"] == g and r["stratum"] == "ALL" and r["arm"] == a)) for g, _ in regs]
    ax.bar(np.arange(3) + (j - 1.5) * w, v, w * 0.9, color=COL[a], label=LAB[a])
ax.set_xticks(range(3), [l for _, l in regs]); ax.set_ylabel("Mean capped |log τ error| (128 truths)")
ax.set_title("Absolute accuracy: noise dominates arm differences", loc="left", color=INK)
fig.tight_layout(); save(fig, "R7_robustness_and_accuracy.png")

# R8 negative control
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.hist(A["null_dup"], bins=80, color="#bdbdbd")
nc = R["negative_control"]
ax.axvline(nc["observed"], color=INK, lw=2, label=f"observed {nc['observed']:+.3f} (p={nc['p_two_sided']:.2f})")
for x in nc["null95"]: ax.axvline(x, color=INK2, ls="--", lw=1)
ax.set_xlabel("Mean ℓ(F★ primary) − ℓ(F★ duplicate noise), 16 truths"); ax.set_ylabel("Sign-flip null count (2^16)")
ax.set_title("Label-swap negative control: duplicate F★ fits", loc="left", color=INK); ax.legend(fontsize=7)
save(fig, "R8_negative_control.png")
print(sorted(p.name for p in FIG.iterdir()))
