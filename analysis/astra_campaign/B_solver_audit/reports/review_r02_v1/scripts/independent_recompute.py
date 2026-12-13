"""Independent recomputation of Study B summaries from the returned raw arrays.

Reads only: returned shards (raw/sol_prod/shards), truth_cache, truth_secret/truth_table.npz and config.
Does NOT import bsolver.analysis. The frozen bootstrap index stream is regenerated only to show exact
replay of the signed pipeline; a second, independent bootstrap seed checks resampling Monte Carlo error.

usage: python -I independent_recompute.py <extracted_root> <out_dir>
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RET = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
(OUT / "tables").mkdir(parents=True, exist_ok=True)

cfg = json.loads((RET / "config" / "config.json").read_text())
tt = np.load(RET / "raw/sol_prod/truth_secret/truth_table.npz")
TRUTH = tt["truth_params"]
QUART = tt["quartiles"].astype(int)
IDS = [str(x) for x in tt["truth_ids"]]
NT = len(IDS)
ARMS = ["N", "F2", "F8", "Fstar"]
CAP = float(np.log(150.0))
MARGIN = 0.02
AUD = list(range(16))
SD = RET / "raw/sol_prod/shards"
TC = RET / "raw/sol_prod/truth_cache"


def ell_from(bp, failed, tau_true):
    """Capped |log(tau_hat/tau)| with the cap assigned to failed fits."""
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.abs(np.log(bp[..., 3] / tau_true))
    out = np.minimum(raw, CAP)
    out = np.where(failed, CAP, out)
    return out, raw


# ---------------- load ----------------
ell = np.zeros((NT, 4, 33)); raw_abs = np.zeros((NT, 4, 33)); signed = np.zeros((NT, 4, 33))
failed = np.zeros((NT, 4, 33), bool); atb = np.zeros((NT, 4, 33, 4), bool)
pgrad = np.zeros((NT, 4, 33)); ntie = np.zeros((NT, 4, 33), int); altdchi = np.full((NT, 4, 33), np.nan)
alttau = np.full((NT, 4, 33), np.nan); besttau = np.zeros((NT, 4, 33)); hold_rmse = np.zeros((NT, 4, 33))
nfev = np.zeros((NT, 4, 33)); nconv = np.zeros((NT, 4, 33)); prof = np.zeros((NT, 4, 33, 2, 7))
sse = np.zeros((NT, 4, 33)); sse_recomp_max = 0.0
A48 = {}; AEXP = {}; ANEFF = np.zeros((16, 33)); ADUP = np.zeros((16, 16)); AMIX = np.zeros((16, 4, 33))
sse12_vs_48 = []; tau12_vs_48 = []
exp_bound = np.zeros((16, 4, 33, 4), bool); dup_failed = 0
for i, k in enumerate(IDS):
    tau = TRUTH[i, 3]
    ref = np.load(TC / f"{k}_ref.npz")
    d = np.load(SD / f"shard_{k}.npz")
    fl = d["primary__failed"] == 1
    e, r = ell_from(d["primary__best_params"], fl, tau)
    ell[i], raw_abs[i], failed[i] = e, r, fl
    signed[i] = np.log(d["primary__best_params"][..., 3] / tau)
    atb[i] = d["primary__at_bound_mask"] > 0
    pgrad[i] = d["primary__proj_grad_inf"]; ntie[i] = d["primary__near_tie_count"]
    altdchi[i] = d["primary__alt_min_delta_chi2"]; alttau[i] = d["primary__alt_min_tau"]
    besttau[i] = d["primary__best_params"][..., 3]
    hold_rmse[i] = np.sqrt(np.mean((d["primary__pred_holdout"] - ref["holdout_signal"][None, None, :]) ** 2, axis=-1))
    nfev[i] = d["primary__total_nfev"]; nconv[i] = d["primary__n_converged_starts"]
    prof[i] = d["primary__profile_sse"]
    sse[i] = d["primary__best_sse"]
    rec = np.sum((d["primary__pred_train"] - d["primary__y_obs"][None]) ** 2, axis=-1)
    sse_recomp_max = max(sse_recomp_max, float(np.max(np.abs(rec - sse[i]))))
    if i < 16:
        for pre, store in (("stress48", A48), ("expanded", AEXP)):
            store.setdefault("ell", np.zeros((16, 4, 33)))
            store["ell"][i] = ell_from(d[f"{pre}__best_params"], d[f"{pre}__failed"] == 1, tau)[0]
            store.setdefault("sse", np.zeros((16, 4, 33)))[i] = d[f"{pre}__best_sse"]
            store.setdefault("tau", np.zeros((16, 4, 33)))[i] = d[f"{pre}__best_params"][..., 3]
            store.setdefault("fail", np.zeros((16, 4, 33), bool))[i] = d[f"{pre}__failed"] == 1
        exp_bound[i] = d["expanded__at_bound_mask"] > 0
        ANEFF[i] = ell_from(d["neff__best_params"][0], d["neff__failed"][0] == 1, tau)[0]
        ADUP[i] = ell_from(d["negctrl_dup_fstar__best_params"][0], d["negctrl_dup_fstar__failed"][0] == 1, tau)[0]
        dup_failed += int(np.sum(d["negctrl_dup_fstar__failed"]))
        AMIX[i] = np.sqrt(np.mean((d["mixture__pred_holdout"] - ref["mix_holdout_signal"][None, None, :]) ** 2, axis=-1))

S50, S100 = slice(1, 17), slice(17, 33)
iN, iF2, iF8, iFs = 0, 1, 2, 3
tm50 = ell[:, :, S50].mean(axis=2)  # noise-within-truth average, then equal weight below
d_FsN = tm50[:, iFs] - tm50[:, iN]
d_F2N = tm50[:, iF2] - tm50[:, iN]
d_F8N = tm50[:, iF8] - tm50[:, iN]
d_F2Fs = tm50[:, iF2] - tm50[:, iFs]


def rng_from_key(*parts):
    """Same seed derivation as prereg §3.3 (re-implemented, not imported)."""
    key = "|".join(str(p) for p in parts).encode()
    words = np.frombuffer(hashlib.sha256(key).digest(), dtype="<u4")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(w) for w in words])))


B = int(cfg["statistics"]["bootstrap_resamples"])
idx_frozen = rng_from_key(cfg["root_seed"], "analysis", f"bootstrap_{B}").integers(0, NT, size=(B, NT))
idx_indep = np.random.default_rng(20261212).integers(0, NT, size=(B, NT))


def ci(v, idx, level):
    bm = v[idx].mean(axis=1); a = 1 - level
    lo, hi = np.quantile(bm, [a / 2, 1 - a / 2])
    return float(v.mean()), [float(lo), float(hi)], float(bm.std(ddof=1))


L95, LB = 0.95, 1 - 0.05 / 3
res = {"denominators": {"truths": NT, "draws_per_snr": 16, "primary_fits_per_arm": int(NT * 33),
                        "snr50_fits_per_arm": NT * 16, "arms": ARMS}}
res["sse_recompute_max_abs_diff_all_shards"] = sse_recomp_max
G, Gci, Gsd = ci(d_FsN, idx_frozen, L95)
G2, Gci2, _ = ci(d_FsN, idx_indep, L95)
res["primary"] = {"G": G, "ci95_frozen_stream": Gci, "ci95_independent_stream": Gci2, "bootstrap_sd": Gsd}

# --- primary decision (re-implemented from prereg §5) ---
lo, hi = Gci
if lo > MARGIN: verdict, sub = "supported", "persistent_meaningful_N_advantage"
elif hi < MARGIN:
    verdict = "contradicted"
    sub = ("equivalence_within_pm_0.02" if lo >= -MARGIN and hi <= MARGIN else
           "Fstar_advantage_below_minus_0.02" if hi < -MARGIN else "N_advantage_rejected_below_plus_0.02")
else: verdict, sub = "inconclusive", "ci95_straddles_plus_0.02"

mech = {}
for name, v in (("F2_minus_N", d_F2N), ("Fstar_minus_N", d_FsN), ("F2_minus_Fstar", d_F2Fs)):
    e, c, _ = ci(v, idx_frozen, LB); mech[name] = {"estimate": e, "ci98_33": c}
mech["F8_minus_N_ci95"] = dict(zip(("estimate", "ci95"), ci(d_F8N, idx_frozen, L95)[:2]))

# --- validity gates ---
fail_rate = {a: float(failed[:, j].mean()) for j, a in enumerate(ARMS)}
g12 = float(d_FsN[AUD].mean())
def gsub(store):
    t = store["ell"][:, :, S50].mean(axis=2); return float((t[:, iFs] - t[:, iN]).mean()), t
g48, t48 = gsub(A48); gexp, texp = gsub(AEXP)
rev = lambda a, b: (a > MARGIN and b < -MARGIN) or (a < -MARGIN and b > MARGIN)
res["validity"] = {"failure_rate_per_arm_all_33_vectors": fail_rate,
                   "failure_gate_pass": max(fail_rate.values()) <= 0.01,
                   "failures_in_audit_blocks": {p: int(s["fail"].sum()) for p, s in (("stress48", A48), ("expanded", AEXP))},
                   "negctrl_dup_failures": dup_failed,
                   "G_audit_12": g12, "G_audit_48": g48, "G_audit_expanded": gexp,
                   "reversal_48": rev(g12, g48), "reversal_expanded": rev(g12, gexp)}
# every pairwise arm ordering on the audit subset under 12 / 48 / expanded
t12 = tm50[AUD]
res["audit_arm_means_snr50"] = {lab: {a: float(t[:, j].mean()) for j, a in enumerate(ARMS)}
                                for lab, t in (("12_starts", t12), ("48_starts", t48), ("expanded_bounds", texp))}
res["audit_N_eff_vs_N_snr50"] = {"mean_ell_N": float(t12[:, iN].mean()), "mean_ell_N_eff": float(ANEFF[:, S50].mean()),
                                 "noiseless_mean_ell_N": float(ell[AUD, iN, 0].mean()),
                                 "noiseless_mean_ell_N_eff": float(ANEFF[:, 0].mean())}
# optimisation adequacy: does 48 starts find lower SSE than 12 on identical data?
dsse = A48["sse"] - sse[AUD]
res["starts_48_vs_12"] = {"frac_fits_48_lower_sse_by_gt_1e-10": float(np.mean(dsse < -1e-10)),
                          "frac_fits_48_lower_by_dchi2_gt_0.1_snr50": float(np.mean((dsse[:, :, S50] / 0.02 ** 2) < -0.1)),
                          "max_sse_increase_48_over_12": float(dsse.max()),
                          "frac_tau_changed_gt_1pct_snr50": float(np.mean(np.abs(np.log(A48["tau"][:, :, S50] / besttau[AUD][:, :, S50])) > 0.01))}
dsse_e = AEXP["sse"] - sse[AUD]
res["expanded_vs_primary"] = {"frac_fits_lower_sse_expanded_snr50": float(np.mean(dsse_e[:, :, S50] < -1e-10)),
                              "frac_tau_changed_gt_1pct_snr50": float(np.mean(np.abs(np.log(AEXP["tau"][:, :, S50] / besttau[AUD][:, :, S50])) > 0.01)),
                              "any_bound_frac_expanded_snr50": {a: float(exp_bound[:, j, S50].any(-1).mean()) for j, a in enumerate(ARMS)},
                              "any_bound_frac_primary_audit_snr50": {a: float(atb[AUD, j, S50].any(-1).mean()) for j, a in enumerate(ARMS)}}

# --- sensitivity ---
sens = [("all", np.ones(NT, bool)), ("first_half_T000_T063", np.arange(NT) < 64), ("second_half_T064_T127", np.arange(NT) >= 64)]
sens += [(f"leave_out_Q{q+1}", QUART != q) for q in range(4)] + [(f"only_Q{q+1}", QUART == q) for q in range(4)]
sens_rows = []
for lab, m in sens:
    v = d_FsN[m]; n = len(v)
    bi = np.random.default_rng(7 + n).integers(0, n, size=(B, n))
    e, c, _ = ci(v, bi, L95)
    sens_rows.append({"slice": lab, "n_truths": n, "G": e, "ci95_lo": c[0], "ci95_hi": c[1],
                      "decision_if_primary": "supported" if c[0] > MARGIN else ("contradicted" if c[1] < MARGIN else "inconclusive")})

# --- negative control: duplicate Fstar on independent noise, exact sign-flip ---
dup_d = ell[AUD, iFs, S50].mean(1) - ADUP.mean(1)
signs = 2.0 * ((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1) - 1.0
null = signs @ dup_d / 16
res["negative_control"] = {"observed": float(dup_d.mean()), "null95": [float(np.quantile(null, .025)), float(np.quantile(null, .975))],
                           "p_two_sided": float(np.mean(np.abs(null) >= abs(dup_d.mean())))}
# paired-contrast sign flip on the primary G (exploratory reference, Monte Carlo approx 2^16 random flips)
fl_rng = np.random.default_rng(99)
flips = fl_rng.choice([-1.0, 1.0], size=(65536, NT))
nullG = flips @ d_FsN / NT
res["primary_sign_flip_reference_exploratory"] = {"null95": [float(np.quantile(nullG, .025)), float(np.quantile(nullG, .975))],
                                                  "p_two_sided": float(np.mean(np.abs(nullG) >= abs(G)))}

# --- uncertainty decomposition ---
pair = ell[:, iFs, S50] - ell[:, iN, S50]  # (128,16)
within_var = pair.var(axis=1, ddof=1)
se_mc = float(np.sqrt(np.sum(within_var / 16)) / NT)
between_sd = float(d_FsN.std(ddof=1))
res["uncertainty_decomposition_G"] = {
    "noise_monte_carlo_se_of_G": se_mc,
    "between_truth_sd_of_d_i": between_sd,
    "design_bootstrap_sd_of_G": Gsd,
    "numerical_fstar_noiseless_mean_ell": float(ell[:, iFs, 0].mean()),
    "numerical_fstar_noiseless_max_ell": float(ell[:, iFs, 0].max()),
    "bootstrap_resampling_mc_ci_shift": [Gci2[0] - Gci[0], Gci2[1] - Gci[1]]}

# --- diagnostics: bounds, near ties, gradients, holdout, mixture, profile flatness ---
names = ["f", "Dn", "De", "tau"]
# per-parameter low/high occupancy needs best_z; reload compactly
bz_all = np.zeros((NT, 4, 33, 4))
for i, k in enumerate(IDS):
    bz_all[i] = np.load(SD / f"shard_{k}.npz")["primary__best_z"]
bound_rows = []
for reg, sl in (("noiseless", slice(0, 1)), ("SNR50", S50), ("SNR100", S100)):
    for j, a in enumerate(ARMS):
        z = bz_all[:, j, sl]
        row = {"regime": reg, "arm": a, "n_fits": int(z[..., 0].size), "any_bound": float(atb[:, j, sl].any(-1).mean())}
        for p in range(4):
            row[f"{names[p]}_at_lower"] = float((z[..., p] <= 1e-3).mean())
            row[f"{names[p]}_at_upper"] = float((z[..., p] >= 1 - 1e-3).mean())
        bound_rows.append(row)

pg = pgrad[:, :, S50]
interior = ~atb[:, :, S50].any(-1)
res["stationarity_snr50"] = {a: {"median_proj_grad_inf": float(np.median(pg[:, j])),
                                 "p99_proj_grad_inf": float(np.quantile(pg[:, j], .99)),
                                 "max_proj_grad_inf": float(pg[:, j].max()),
                                 "frac_gt_1e-6": float(np.mean(pg[:, j] > 1e-6)),
                                 "max_interior_proj_grad_inf": float(pg[:, j][interior[:, j]].max()) if interior[:, j].any() else None}
                             for j, a in enumerate(ARMS)}
res["near_ties_snr50"] = {a: {"frac_with_near_tie_dchi2_le_1": float(np.mean(ntie[:, j, S50] > 0)),
                              "frac_with_any_alt_min": float(np.mean(np.isfinite(altdchi[:, j, S50]))),
                              "median_alt_dchi2": float(np.nanmedian(altdchi[:, j, S50]))}
                          for j, a in enumerate(ARMS)}
# profile flatness (exploratory descriptive): chi2 range of min-over-branch profile across the 7 tau nodes
pmin = np.nanmin(prof, axis=3)  # (NT,4,33,7)
prange = (np.nanmax(pmin, -1) - np.nanmin(pmin, -1))
res["profile_flatness_exploratory"] = {reg: {a: float(np.mean(prange[:, j, sl] / sig ** 2 < 1.0)) for j, a in enumerate(ARMS)}
                                       for reg, sl, sig in (("SNR50", S50, 0.02), ("SNR100", S100, 0.01))}
res["holdout_rmse_over_sigma"] = {reg: {a: float(hold_rmse[:, j, sl].mean() / sig) for j, a in enumerate(ARMS)}
                                  for reg, sl, sig in (("SNR50", S50, 0.02), ("SNR100", S100, 0.01))}
res["holdout_rmse_noiseless_fit"] = {a: float(hold_rmse[:, j, 0].mean()) for j, a in enumerate(ARMS)}
res["mixture_holdout_rmse_over_sigma_snr50"] = {a: float(AMIX[:, j, S50].mean() / 0.02) for j, a in enumerate(ARMS)}
res["mixture_holdout_rmse_noiseless_fit"] = {a: float(AMIX[:, j, 0].mean()) for j, a in enumerate(ARMS)}
res["nfev_per_fit_snr50"] = {a: float(nfev[:, j, S50].mean()) for j, a in enumerate(ARMS)}
res["converged_starts_min"] = {a: int(nconv[:, j].min()) for j, a in enumerate(ARMS)}

# arm summary table (tidy)
arm_rows = []
for reg, sl in (("noiseless", slice(0, 1)), ("SNR50", S50), ("SNR100", S100)):
    for st, m in [("ALL", np.ones(NT, bool))] + [(f"Q{q+1}", QUART == q) for q in range(4)]:
        for j, a in enumerate(ARMS):
            arm_rows.append({"regime": reg, "stratum": st, "arm": a, "n_truths": int(m.sum()),
                             "mean_capped_ell": float(ell[m, j, sl].mean(1).mean()),
                             "mean_uncapped_abs_log_tau": float(raw_abs[m, j, sl].mean()),
                             "mean_signed_log_bias": float(signed[m, j, sl].mean()),
                             "tau_bound_frac": float(atb[m, j, sl, 3].mean()),
                             "any_bound_frac": float(atb[m, j, sl].any(-1).mean()),
                             "failure_frac": float(failed[m, j, sl].mean())})

# least favourable cases
order = np.argsort(-d_FsN)
adverse = []
for i in order[:5]:
    adverse.append({"truth_id": IDS[i], "f": TRUTH[i, 0], "Dn": TRUTH[i, 1], "De": TRUTH[i, 2], "tau_ms": TRUTH[i, 3],
                    "d_Fstar_minus_N": float(d_FsN[i]), "ell_N": float(tm50[i, iN]), "ell_Fstar": float(tm50[i, iFs]),
                    "ell_noiseless_N": float(ell[i, iN, 0]), "ell_noiseless_Fstar": float(ell[i, iFs, 0]),
                    "tau_bound_frac_Fstar": float(atb[i, iFs, S50, 3].mean())})
res["least_favourable_for_Fstar"] = adverse
res["most_favourable_for_Fstar"] = [{"truth_id": IDS[i], "tau_ms": TRUTH[i, 3], "d_Fstar_minus_N": float(d_FsN[i])} for i in order[::-1][:3]]
res["frac_truths_d_gt_0"] = float(np.mean(d_FsN > 0))

res["decision_recomputed"] = {"primary_verdict": verdict, "primary_subverdict": sub,
                              "mechanistic": mech,
                              "mechanistic_conditions": {"F2_gap_gt_0.02": mech["F2_minus_N"]["ci98_33"][0] > MARGIN,
                                                         "Fstar_gap_lt_0.02": mech["Fstar_minus_N"]["ci98_33"][1] < MARGIN,
                                                         "F2_minus_Fstar_gt_0.02": mech["F2_minus_Fstar"]["ci98_33"][0] > MARGIN}}

# write
(OUT / "independent_recompute.json").write_text(json.dumps(res, indent=1, default=float))
def wcsv(name, rows):
    with open(OUT / "tables" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
wcsv("arm_summary_recomputed.csv", arm_rows)
wcsv("bound_occupancy_by_parameter.csv", bound_rows)
wcsv("sensitivity_with_ci.csv", sens_rows)
wcsv("least_favourable_cases.csv", adverse)
wcsv("per_truth_contrasts.csv", [{"truth_id": IDS[i], "quartile": f"Q{QUART[i]+1}", "f": TRUTH[i, 0], "Dn": TRUTH[i, 1], "De": TRUTH[i, 2],
                                   "tau_ms": TRUTH[i, 3], **{f"ell_snr50_{a}": tm50[i, j] for j, a in enumerate(ARMS)},
                                   **{f"ell_noiseless_{a}": ell[i, j, 0] for j, a in enumerate(ARMS)},
                                   "d_Fstar_minus_N": d_FsN[i], "d_F2_minus_N": d_F2N[i], "d_F8_minus_N": d_F8N[i], "d_F2_minus_Fstar": d_F2Fs[i],
                                   "within_truth_sd_paired_FsN": float(np.sqrt(within_var[i]))} for i in range(NT)])
np.savez_compressed(OUT / "tables" / "_arrays_for_figures.npz", d_FsN=d_FsN, d_F2N=d_F2N, d_F8N=d_F8N, d_F2Fs=d_F2Fs, tau=TRUTH[:, 3],
                    quart=QUART, ell=ell, atb=atb, prof=prof, altdchi=altdchi, alttau=alttau, besttau=besttau, ntie=ntie,
                    hold_rmse=hold_rmse, amix=AMIX, a48=A48["ell"], aexp=AEXP["ell"], aneff=ANEFF, adup=ADUP, pgrad=pgrad,
                    idx_frozen_means=d_FsN[idx_frozen].mean(1), null_dup=null, dup_d=dup_d)
print(json.dumps({k: res[k] for k in ("primary", "decision_recomputed", "validity", "uncertainty_decomposition_G")}, indent=1, default=float))
