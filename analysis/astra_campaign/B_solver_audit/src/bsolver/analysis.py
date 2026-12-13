"""Integrity checks, production sentinel verification, truth joins, paired bootstrap, and frozen decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .design import generate_frozen_sobol_truths, get_holdout_grid, get_train_grid
from .estimators import EstimatorSpec, PreparedEstimator, make_standard_arm_specs
from .inference import BoundsSpec, scaled_jacobian_at_params
from .physics_ref import reference_signal_grid
from .run import load_locked_fstar_spec, verify_single_shard
from .util import atomic_write_csv, atomic_write_json, load_config, rng_from_key, sha256_file, utc_now_iso
from .verify import _combined_eval_grid, _reference_scaled_jacobian_fd


def check_production_run(project_root: Path, run_id: str, expected_n_truths: int | None = None) -> dict[str, Any]:
    """Audit shard completeness, hashes, raw SSE consistency, and frozen production sentinels."""
    cfg = load_config(project_root)
    run_dir = project_root / "raw" / run_id
    shards_dir = run_dir / "shards"
    n_truths = int(cfg["truth_design"]["n_truths"]) if expected_n_truths is None else int(expected_n_truths)

    fstar_choice = load_locked_fstar_spec(project_root)
    truth_arr, _, _ = generate_frozen_sobol_truths(cfg)
    train_grid = get_train_grid(cfg)
    eval_grid = _combined_eval_grid(cfg)
    bounds_primary = BoundsSpec.from_dict(cfg["optimization"]["bounds_primary"])

    # Check for unexpected duplicate or extraneous shard files
    npz_files = sorted(p.name for p in shards_dir.glob("shard_*.npz")) if shards_dir.exists() else []
    json_files = sorted(p.name for p in shards_dir.glob("shard_*.json")) if shards_dir.exists() else []

    missing_or_invalid: list[dict[str, Any]] = []
    valid_ids: list[str] = []
    max_sse_recompute_diff = 0.0

    for idx in range(n_truths):
        ok, msg = verify_single_shard(shards_dir, idx, cfg)
        tid = f"T{idx:03d}"
        if not ok:
            missing_or_invalid.append({"truth_id": tid, "error": msg})
            continue
        valid_ids.append(tid)
        # Recompute raw SSE from saved pred_train and y_obs on every 8th shard
        if idx % 8 == 0:
            with np.load(shards_dir / f"shard_{tid}.npz") as d:
                y_obs = d["primary__y_obs"]  # (33, 16)
                pred_tr = d["primary__pred_train"]  # (4, 33, 16)
                saved_sse = d["primary__best_sse"]  # (4, 33)
                failed = d["primary__failed"] == 1
                recomp_sse = np.sum((pred_tr - y_obs[None, :, :]) ** 2, axis=-1)
                mask = ~failed
                if np.any(mask):
                    diff = float(np.max(np.abs(recomp_sse[mask] - saved_sse[mask])))
                    max_sse_recompute_diff = max(max_sse_recompute_diff, diff)

    expected_npz_names = sorted(f"shard_T{i:03d}.npz" for i in range(n_truths))
    expected_json_names = sorted(f"shard_T{i:03d}.json" for i in range(n_truths))
    exact_file_set = (npz_files == expected_npz_names) and (json_files == expected_json_names)

    # Recheck Fstar against reference at 1 frozen sentinel per 16 truths + nearest worst derivative discrepancy
    sentinel_indices = [i for i in cfg["truth_design"]["production_sentinel_truth_indices"] if i < n_truths]
    jac_stab_path = project_root / "gate" / "jacobian_step_stability.json"
    if jac_stab_path.exists():
        with open(jac_stab_path, "r", encoding="utf-8") as f:
            jstab = json.load(f)
        wp = jstab.get("worst_fixture_params", [])
        if len(wp) == 4:
            z_wp = bounds_primary.params_to_z(np.asarray(wp, dtype=np.float64))
            dists = [
                float(np.linalg.norm(bounds_primary.params_to_z(truth_arr[i]) - z_wp))
                for i in range(n_truths)
            ]
            nearest_idx = int(np.argmin(dists))
            if nearest_idx not in sentinel_indices:
                sentinel_indices.append(nearest_idx)

    est_fstar_eval = PreparedEstimator(
        eval_grid,
        EstimatorSpec(
            name="Fstar",
            scheme=fstar_choice["scheme"],
            ramp_intervals=int(fstar_choice["ramp_intervals"]),
            n_orientation_nodes=int(fstar_choice["n_orientation_nodes"]),
        ),
    )
    cal_rule = cfg["estimators"]["Fstar_calibration_rule"]
    max_sent_sig_err = 0.0
    max_sent_jac_excess = -np.inf
    for s_idx in sentinel_indices:
        p_s = truth_arr[s_idx]
        s_ref = reference_signal_grid(p_s, eval_grid, n_u=96, rtol=1e-11, atol=1e-13)
        s_fs = est_fstar_eval.evaluate(p_s, with_jac=False)
        max_sent_sig_err = max(max_sent_sig_err, float(np.max(np.abs(s_fs - s_ref))))

        j_ref = _reference_scaled_jacobian_fd(p_s, eval_grid, bounds_primary, step_z=3e-5)
        j_fs = scaled_jacobian_at_params(est_fstar_eval, p_s, bounds_primary)
        j_allow = float(cal_rule["jacobian_abs_tol"]) + float(cal_rule["jacobian_rel_tol"]) * np.abs(j_ref)
        max_sent_jac_excess = max(max_sent_jac_excess, float(np.max(np.abs(j_fs - j_ref) - j_allow)))

    sentinels_pass = (max_sent_sig_err <= float(cal_rule["signal_abs_err_max"])) and (max_sent_jac_excess <= 0.0)
    all_valid = (
        len(missing_or_invalid) == 0
        and exact_file_set
        and (max_sse_recompute_diff <= 1e-12)
        and sentinels_pass
    )

    out = {
        "study": cfg["study"],
        "run_id": run_id,
        "checked_at_utc": utc_now_iso(),
        "expected_n_truths": n_truths,
        "valid_shard_count": len(valid_ids),
        "exact_file_set": exact_file_set,
        "missing_or_invalid": missing_or_invalid,
        "max_sse_recompute_diff": max_sse_recompute_diff,
        "sentinel_truth_indices": sentinel_indices,
        "max_sentinel_signal_err": max_sent_sig_err,
        "max_sentinel_jacobian_excess": max_sent_jac_excess,
        "sentinels_pass": sentinels_pass,
        "all_valid": all_valid,
    }
    atomic_write_json(project_root / "derived" / "check.json", out)
    return out


def _bootstrap_mean_ci(values_1d: np.ndarray, boot_idx: np.ndarray, ci_level: float) -> tuple[float, list[float]]:
    est = float(np.mean(values_1d))
    boot_means = np.mean(values_1d[boot_idx], axis=1)
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return est, [float(lo), float(hi)]


def analyze_production_run(project_root: Path, run_id: str) -> dict[str, Any]:
    """Join verified production shards with truth & holdout references, run paired bootstrap, and compute verdict."""
    cfg = load_config(project_root)
    chk = check_production_run(project_root, run_id)
    if not chk["all_valid"]:
        raise RuntimeError(f"Run {run_id} failed integrity check; refusing analysis: {chk['missing_or_invalid'][:3]}")

    run_dir = project_root / "raw" / run_id
    shards_dir = run_dir / "shards"
    ref_dir = run_dir / "truth_cache"

    truth_arr, truth_ids, quartiles = generate_frozen_sobol_truths(cfg)
    n_truths = truth_arr.shape[0]
    arm_names = list(cfg["estimators"]["arms_primary"])
    n_arms = len(arm_names)
    loss_cap = float(np.log(150.0))

    # Deterministic forward continuum error on noiseless train+holdout across all 128 truths
    fstar_choice = load_locked_fstar_spec(project_root)
    eval_grid = _combined_eval_grid(cfg)
    arm_specs = make_standard_arm_specs(
        fstar_choice["scheme"], int(fstar_choice["ramp_intervals"]), int(fstar_choice["n_orientation_nodes"])
    )
    est_eval = {k: PreparedEstimator(eval_grid, sp) for k, sp in arm_specs.items()}
    det_max_err = {k: 0.0 for k in arm_names}
    det_rmse_list = {k: [] for k in arm_names}

    # Primary arrays: shape (n_truths, n_arms, 33)
    ell_all = np.zeros((n_truths, n_arms, 33), dtype=np.float64)
    uncapped_abs_log = np.full((n_truths, n_arms, 33), np.nan, dtype=np.float64)
    signed_log_bias = np.full((n_truths, n_arms, 33), np.nan, dtype=np.float64)
    abs_err_f = np.full((n_truths, n_arms, 33), np.nan, dtype=np.float64)
    abs_err_dn = np.full((n_truths, n_arms, 33), np.nan, dtype=np.float64)
    abs_err_de = np.full((n_truths, n_arms, 33), np.nan, dtype=np.float64)
    holdout_rmse = np.full((n_truths, n_arms, 33), np.nan, dtype=np.float64)
    at_any_bound = np.zeros((n_truths, n_arms, 33), dtype=bool)
    at_tau_bound = np.zeros((n_truths, n_arms, 33), dtype=bool)
    failed_arr = np.zeros((n_truths, n_arms, 33), dtype=bool)
    near_ties_arr = np.zeros((n_truths, n_arms, 33), dtype=np.int32)

    audit_indices = [int(i) for i in cfg["truth_design"]["audit_subset_truth_indices"]]
    n_audit = len(audit_indices)
    ell_48_snr50 = np.zeros((n_audit, n_arms, 16), dtype=np.float64)
    ell_exp_snr50 = np.zeros((n_audit, n_arms, 16), dtype=np.float64)
    ell_neff_snr50 = np.zeros((n_audit, 16), dtype=np.float64)
    ell_dup_fstar_snr50 = np.zeros((n_audit, 16), dtype=np.float64)
    mix_holdout_rmse_snr50 = np.zeros((n_audit, n_arms, 16), dtype=np.float64)

    snr_vec = None
    sigma_vec = None

    for i in range(n_truths):
        tid = truth_ids[i]
        p_true = truth_arr[i]
        with np.load(ref_dir / f"{tid}_ref.npz") as rd:
            ref_tr = rd["train_signal"]
            ref_ho = rd["holdout_signal"]
            ref_both = np.concatenate([ref_tr, ref_ho])
            mix_ho = rd["mix_holdout_signal"] if "mix_holdout_signal" in rd.files else None

        for arm in arm_names:
            s_arm = est_eval[arm].evaluate(p_true)
            diff = s_arm - ref_both
            det_max_err[arm] = max(det_max_err[arm], float(np.max(np.abs(diff))))
            det_rmse_list[arm].append(float(np.sqrt(np.mean(diff * diff))))

        with np.load(shards_dir / f"shard_{tid}.npz") as sd:
            if snr_vec is None:
                snr_vec = sd["primary__snr"]
                sigma_vec = sd["primary__sigma"]
            bp = sd["primary__best_params"]  # (4, 33, 4)
            fl = sd["primary__failed"] == 1  # (4, 33)
            ab = np.any(sd["primary__at_bound_mask"] > 0, axis=-1)  # (4, 33)
            tb = sd["primary__at_bound_mask"][:, :, 3] > 0
            ph = sd["primary__pred_holdout"]  # (4, 33, 16)
            nt = sd["primary__near_tie_count"]

            failed_arr[i] = fl
            at_any_bound[i] = ab
            at_tau_bound[i] = tb
            near_ties_arr[i] = nt

            for a_idx in range(n_arms):
                for v_idx in range(33):
                    if fl[a_idx, v_idx]:
                        ell_all[i, a_idx, v_idx] = loss_cap
                    else:
                        p_hat = bp[a_idx, v_idx]
                        l_bias = float(np.log(p_hat[3] / p_true[3]))
                        signed_log_bias[i, a_idx, v_idx] = l_bias
                        uncapped_abs_log[i, a_idx, v_idx] = abs(l_bias)
                        ell_all[i, a_idx, v_idx] = min(abs(l_bias), loss_cap)
                        abs_err_f[i, a_idx, v_idx] = abs(float(p_hat[0] - p_true[0]))
                        abs_err_dn[i, a_idx, v_idx] = abs(float(p_hat[1] - p_true[1]))
                        abs_err_de[i, a_idx, v_idx] = abs(float(p_hat[2] - p_true[2]))
                        holdout_rmse[i, a_idx, v_idx] = float(
                            np.sqrt(np.mean((ph[a_idx, v_idx] - ref_ho) ** 2))
                        )

            if i in audit_indices:
                ai = audit_indices.index(i)
                # SNR=50 indices are rows 1..16
                for prefix, target_arr in (("stress48", ell_48_snr50), ("expanded", ell_exp_snr50)):
                    bp_s = sd[f"{prefix}__best_params"][:, 1:17, :]
                    fl_s = sd[f"{prefix}__failed"][:, 1:17] == 1
                    for a_idx in range(n_arms):
                        for r in range(16):
                            if fl_s[a_idx, r]:
                                target_arr[ai, a_idx, r] = loss_cap
                            else:
                                target_arr[ai, a_idx, r] = min(
                                    abs(float(np.log(bp_s[a_idx, r, 3] / p_true[3]))), loss_cap
                                )

                bp_neff = sd["neff__best_params"][0, 1:17, :]
                fl_neff = sd["neff__failed"][0, 1:17] == 1
                for r in range(16):
                    ell_neff_snr50[ai, r] = (
                        loss_cap if fl_neff[r] else min(abs(float(np.log(bp_neff[r, 3] / p_true[3]))), loss_cap)
                    )

                bp_dup = sd["negctrl_dup_fstar__best_params"][0, :, :]  # (16, 4)
                fl_dup = sd["negctrl_dup_fstar__failed"][0, :] == 1
                for r in range(16):
                    ell_dup_fstar_snr50[ai, r] = (
                        loss_cap if fl_dup[r] else min(abs(float(np.log(bp_dup[r, 3] / p_true[3]))), loss_cap)
                    )

                ph_mix = sd["mixture__pred_holdout"][:, 1:17, :]
                fl_mix = sd["mixture__failed"][:, 1:17] == 1
                for a_idx in range(n_arms):
                    for r in range(16):
                        if fl_mix[a_idx, r] or mix_ho is None:
                            mix_holdout_rmse_snr50[ai, a_idx, r] = np.nan
                        else:
                            mix_holdout_rmse_snr50[ai, a_idx, r] = float(
                                np.sqrt(np.mean((ph_mix[a_idx, r] - mix_ho) ** 2))
                            )

    # Indices in 0..32: 0 is noiseless, 1..16 is SNR=50, 17..32 is SNR=100
    idx_N = arm_names.index("N")
    idx_F2 = arm_names.index("F2")
    idx_F8 = arm_names.index("F8")
    idx_Fs = arm_names.index("Fstar")

    # Truth-level mean losses at SNR=50 (shape: n_truths, n_arms)
    truth_mean_ell_snr50 = np.mean(ell_all[:, :, 1:17], axis=2)
    truth_mean_ell_snr100 = np.mean(ell_all[:, :, 17:33], axis=2)
    truth_ell_noiseless = ell_all[:, :, 0]

    d_Fs_N = truth_mean_ell_snr50[:, idx_Fs] - truth_mean_ell_snr50[:, idx_N]
    d_F2_N = truth_mean_ell_snr50[:, idx_F2] - truth_mean_ell_snr50[:, idx_N]
    d_F8_N = truth_mean_ell_snr50[:, idx_F8] - truth_mean_ell_snr50[:, idx_N]
    d_F2_Fs = truth_mean_ell_snr50[:, idx_F2] - truth_mean_ell_snr50[:, idx_Fs]

    n_boot = int(cfg["statistics"]["bootstrap_resamples"])
    rng_boot = rng_from_key(int(cfg["root_seed"]), "analysis", f"bootstrap_{n_boot}")
    boot_idx = rng_boot.integers(0, n_truths, size=(n_boot, n_truths))

    margin = float(cfg["statistics"]["meaningful_margin"])
    g_est, g_ci95 = _bootstrap_mean_ci(d_Fs_N, boot_idx, float(cfg["statistics"]["primary_ci_level"]))

    bonf_level = float(cfg["statistics"]["secondary_bonferroni_ci_level"])
    f2_n_est, f2_n_ci9833 = _bootstrap_mean_ci(d_F2_N, boot_idx, bonf_level)
    fs_n_est, fs_n_ci9833 = _bootstrap_mean_ci(d_Fs_N, boot_idx, bonf_level)
    f2_fs_est, f2_fs_ci9833 = _bootstrap_mean_ci(d_F2_Fs, boot_idx, bonf_level)
    f8_n_est, f8_n_ci95 = _bootstrap_mean_ci(d_F8_N, boot_idx, 0.95)

    # Validity gates
    arm_fail_rates = {
        arm_names[a]: float(np.mean(failed_arr[:, a, :])) for a in range(n_arms)
    }
    max_fail_rate = max(arm_fail_rates.values())
    fail_gate_pass = max_fail_rate <= float(cfg["statistics"]["max_failure_rate_per_arm"])

    # Audit 12-start vs 48-start reversal check on audit subset (SNR=50)
    g_audit_12 = float(np.mean(d_Fs_N[audit_indices]))
    g_audit_48 = float(
        np.mean(np.mean(ell_48_snr50[:, idx_Fs, :] - ell_48_snr50[:, idx_N, :], axis=1))
    )
    g_audit_exp = float(
        np.mean(np.mean(ell_exp_snr50[:, idx_Fs, :] - ell_exp_snr50[:, idx_N, :], axis=1))
    )
    extra_starts_reversal = (g_audit_12 > margin and g_audit_48 < -margin) or (
        g_audit_12 < -margin and g_audit_48 > margin
    )
    expanded_bounds_reversal = (g_audit_12 > margin and g_audit_exp < -margin) or (
        g_audit_12 < -margin and g_audit_exp > margin
    )

    validity_pass = fail_gate_pass and chk["sentinels_pass"] and (not extra_starts_reversal)

    # Primary verdict
    if not validity_pass:
        primary_verdict = "inconclusive_pending_resolution"
        primary_subverdict = "validity_gate_triggered"
    elif g_ci95[0] > margin:
        primary_verdict = "supported"
        primary_subverdict = "persistent_meaningful_N_advantage"
    elif g_ci95[1] < margin:
        primary_verdict = "contradicted"
        if g_ci95[0] >= -margin and g_ci95[1] <= margin:
            primary_subverdict = "equivalence_within_pm_0.02"
        elif g_ci95[1] < -margin:
            primary_subverdict = "Fstar_advantage_below_minus_0.02"
        else:
            primary_subverdict = "N_advantage_rejected_below_plus_0.02"
    else:
        primary_verdict = "inconclusive"
        primary_subverdict = "ci95_straddles_plus_0.02"

    # Mechanistic secondary decision
    f8_smaller_signal_err_than_f2 = det_max_err["F8"] < det_max_err["F2"]
    mechanistic_discretization_supported = (
        f2_n_ci9833[0] > margin
        and fs_n_ci9833[1] < margin
        and f2_fs_ci9833[0] > margin
        and f8_smaller_signal_err_than_f2
    )

    # Exchangeable label-swap negative control on paired duplicate Fstar SNR=50 fits (16 audit truths)
    dup_diff_per_truth = np.mean(ell_all[audit_indices, idx_Fs, 1:17] - ell_dup_fstar_snr50, axis=1)
    obs_negctrl_mean = float(np.mean(dup_diff_per_truth))
    # Exact 2^16 = 65,536 sign-flip null distribution
    bits = ((np.arange(1 << n_audit, dtype=np.uint32)[:, None] >> np.arange(n_audit, dtype=np.uint32)) & 1).astype(
        np.float64
    )
    signs = 2.0 * bits - 1.0  # (65536, 16)
    null_means = (signs @ dup_diff_per_truth) / float(n_audit)
    negctrl_ref95 = [float(np.quantile(null_means, 0.025)), float(np.quantile(null_means, 0.975))]
    negctrl_p_two_sided = float(np.mean(np.abs(null_means) >= abs(obs_negctrl_mean)))

    # Sensitivity: split-half and leave-one-quartile-out
    sens_rows = [
        {"slice": "first_half_T000_T063", "G_mean": float(np.mean(d_Fs_N[:64]))},
        {"slice": "second_half_T064_T127", "G_mean": float(np.mean(d_Fs_N[64:]))},
        {"slice": "even_truth_indices", "G_mean": float(np.mean(d_Fs_N[0::2]))},
        {"slice": "odd_truth_indices", "G_mean": float(np.mean(d_Fs_N[1::2]))},
    ]
    for q in range(4):
        mask_keep = quartiles != q
        mask_only = quartiles == q
        sens_rows.append({"slice": f"leave_out_Q{q+1}", "G_mean": float(np.mean(d_Fs_N[mask_keep]))})
        sens_rows.append({"slice": f"only_Q{q+1}", "G_mean": float(np.mean(d_Fs_N[mask_only]))})
    atomic_write_csv(project_root / "derived" / "sensitivity.csv", sens_rows, ["slice", "G_mean"])

    # Tidy per-truth summary CSV
    per_truth_rows = []
    for i in range(n_truths):
        row = {
            "truth_id": truth_ids[i],
            "quartile": f"Q{int(quartiles[i]) + 1}",
            "f_true": float(truth_arr[i, 0]),
            "Dn_true": float(truth_arr[i, 1]),
            "De_true": float(truth_arr[i, 2]),
            "tau_true_ms": float(truth_arr[i, 3]),
            "d_Fstar_minus_N_snr50": float(d_Fs_N[i]),
            "d_F2_minus_N_snr50": float(d_F2_N[i]),
            "d_F2_minus_Fstar_snr50": float(d_F2_Fs[i]),
        }
        for a_idx, arm in enumerate(arm_names):
            row[f"ell_noiseless_{arm}"] = float(truth_ell_noiseless[i, a_idx])
            row[f"ell_snr50_{arm}"] = float(truth_mean_ell_snr50[i, a_idx])
            row[f"ell_snr100_{arm}"] = float(truth_mean_ell_snr100[i, a_idx])
            row[f"bound_frac_snr50_{arm}"] = float(np.mean(at_any_bound[i, a_idx, 1:17]))
            row[f"holdout_rmse_snr50_{arm}"] = float(np.nanmean(holdout_rmse[i, a_idx, 1:17]))
        per_truth_rows.append(row)
    atomic_write_csv(project_root / "derived" / "per_truth_summary.csv", per_truth_rows, list(per_truth_rows[0].keys()))

    # Arm summary table across SNR regimes and quartiles
    arm_rows = []
    regimes = [("noiseless", slice(0, 1), 0.0), ("SNR50", slice(1, 17), 0.02), ("SNR100", slice(17, 33), 0.01)]
    for reg_name, sl, sig_val in regimes:
        for q_label, q_mask in [("ALL", np.ones(n_truths, dtype=bool))] + [
            (f"Q{q+1}", quartiles == q) for q in range(4)
        ]:
            for a_idx, arm in enumerate(arm_names):
                sub_ell = ell_all[q_mask, a_idx, sl]
                sub_uncap = uncapped_abs_log[q_mask, a_idx, sl]
                sub_bias = signed_log_bias[q_mask, a_idx, sl]
                sub_bnd = at_any_bound[q_mask, a_idx, sl]
                sub_tbnd = at_tau_bound[q_mask, a_idx, sl]
                sub_fail = failed_arr[q_mask, a_idx, sl]
                sub_ho = holdout_rmse[q_mask, a_idx, sl]
                arm_rows.append(
                    {
                        "regime": reg_name,
                        "stratum": q_label,
                        "arm": arm,
                        "n_truths": int(np.sum(q_mask)),
                        "n_fits": int(sub_ell.size),
                        "mean_capped_ell": float(np.mean(np.mean(sub_ell, axis=1))),
                        "mean_uncapped_abs_log_tau": float(np.nanmean(sub_uncap)),
                        "mean_signed_log_tau_bias": float(np.nanmean(sub_bias)),
                        "abs_err_f": float(np.nanmean(abs_err_f[q_mask, a_idx, sl])),
                        "abs_err_Dn": float(np.nanmean(abs_err_dn[q_mask, a_idx, sl])),
                        "abs_err_De": float(np.nanmean(abs_err_de[q_mask, a_idx, sl])),
                        "any_bound_fraction": float(np.mean(sub_bnd)),
                        "tau_bound_fraction": float(np.mean(sub_tbnd)),
                        "failure_fraction": float(np.mean(sub_fail)),
                        "holdout_noiseless_rmse": float(np.nanmean(sub_ho)),
                        "holdout_rmse_over_sigma": float(np.nanmean(sub_ho) / sig_val) if sig_val > 0 else np.nan,
                    }
                )
    atomic_write_csv(project_root / "derived" / "arm_summary.csv", arm_rows, list(arm_rows[0].keys()))

    outcomes = {
        "study": cfg["study"],
        "run_id": run_id,
        "analyzed_at_utc": utc_now_iso(),
        "primary_endpoint_snr50": {
            "estimand": "G = E[ell_Fstar - ell_N] at SNR=50",
            "estimate_G": g_est,
            "ci95_truth_cluster_bootstrap": g_ci95,
            "meaningful_margin": margin,
            "verdict": primary_verdict,
            "subverdict": primary_subverdict,
        },
        "mechanistic_secondary_snr50_bonferroni_98_33": {
            "E_ell_F2_minus_N": {"estimate": f2_n_est, "ci98_33": f2_n_ci9833},
            "E_ell_Fstar_minus_N": {"estimate": fs_n_est, "ci98_33": fs_n_ci9833},
            "E_ell_F2_minus_Fstar": {"estimate": f2_fs_est, "ci98_33": f2_fs_ci9833},
            "E_ell_F8_minus_N_ci95": {"estimate": f8_n_est, "ci95": f8_n_ci95},
            "deterministic_max_signal_err": det_max_err,
            "deterministic_mean_signal_rmse": {k: float(np.mean(v)) for k, v in det_rmse_list.items()},
            "F8_signal_err_smaller_than_F2": f8_smaller_signal_err_than_f2,
            "discretization_creates_apparent_advantage": mechanistic_discretization_supported,
        },
        "validity_gates": {
            "arm_failure_rates": arm_fail_rates,
            "failure_rate_gate_pass": fail_gate_pass,
            "production_sentinels_pass": chk["sentinels_pass"],
            "extra_48_starts_substantive_reversal": extra_starts_reversal,
            "all_validity_gates_pass": validity_pass,
        },
        "audit_subset_diagnostics_snr50": {
            "n_audit_truths": n_audit,
            "G_audit_12_starts": g_audit_12,
            "G_audit_48_starts": g_audit_48,
            "G_audit_expanded_bounds": g_audit_exp,
            "expanded_bounds_reversal": expanded_bounds_reversal,
            "mean_ell_N_primary_Delta": float(np.mean(truth_mean_ell_snr50[audit_indices, idx_N])),
            "mean_ell_N_eff_Delta_minus_delta_over_3": float(np.mean(ell_neff_snr50)),
            "mixture_70_30_mean_holdout_rmse": {
                arm_names[a]: float(np.nanmean(mix_holdout_rmse_snr50[:, a, :])) for a in range(n_arms)
            },
            "negative_control_duplicate_Fstar": {
                "observed_mean_diff": obs_negctrl_mean,
                "sign_flip_null_95_limits": negctrl_ref95,
                "sign_flip_two_sided_p": negctrl_p_two_sided,
            },
        },
    }
    atomic_write_json(project_root / "derived" / "outcomes.json", outcomes)
    return outcomes
