"""Shard execution, GO-gate enforcement, atomic shard persistence, and integrity verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from .design import (
    AcquisitionGrid,
    generate_frozen_sobol_truths,
    generate_paired_observations_for_truth,
    generate_shared_multistarts,
    get_holdout_grid,
    get_train_grid,
)
from .estimators import EstimatorSpec, PreparedEstimator, make_standard_arm_specs
from .inference import BoundsSpec, fit_observation_vector
from .physics_ref import reference_signal_grid
from .util import (
    atomic_write_json,
    atomic_write_npz,
    combined_manifest_sha256,
    iter_project_code_files,
    load_config,
    sha256_file,
    sha256_tree,
    utc_now_iso,
)


def load_locked_fstar_spec(project_root: Path) -> dict[str, Any]:
    cal_path = project_root / "gate" / "fstar_calibration.json"
    if not cal_path.exists():
        raise RuntimeError("Missing gate/fstar_calibration.json; run `python cli.py verify` first.")
    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)
    return cal["selected_fstar"]


def assert_local_go_valid(project_root: Path) -> dict[str, Any]:
    go_path = project_root / "gate" / "GO.json"
    if not go_path.exists():
        raise RuntimeError("Hard local gate not passed: gate/GO.json does not exist.")
    with open(go_path, "r", encoding="utf-8") as f:
        go = json.load(f)
    if go.get("decision") != "GO":
        raise RuntimeError(f"Hard local gate decision is {go.get('decision')!r}, not 'GO'.")

    curr_cfg_hash = sha256_file(project_root / "config" / "config.json")
    if curr_cfg_hash != go.get("config_sha256"):
        raise RuntimeError("config/config.json hash changed since GO sign-off; rerun full gate.")

    code_hashes = sha256_tree(list(iter_project_code_files(project_root)), project_root)
    curr_code_manifest = combined_manifest_sha256(code_hashes)
    if curr_code_manifest != go.get("code_manifest_sha256"):
        raise RuntimeError("Source or test code changed since GO sign-off; rerun full gate.")
    return go


def prepare_reference_signals_for_truth(
    cfg: dict[str, Any],
    truth_params: np.ndarray,
    include_mixture: bool,
    train_grid: AcquisitionGrid,
    holdout_grid: AcquisitionGrid,
) -> dict[str, np.ndarray]:
    """Compute independent DOP853 reference signals (never calls estimator routines)."""
    ref_cfg = cfg["physics"]["reference_solver"]
    n_u = int(ref_cfg["n_orientation_nodes"])
    rtol = float(ref_cfg["rtol"])
    atol = float(ref_cfg["atol"])
    method = str(ref_cfg["method"])

    s_train = reference_signal_grid(truth_params, train_grid, n_u=n_u, method=method, rtol=rtol, atol=atol)
    s_hold = reference_signal_grid(truth_params, holdout_grid, n_u=n_u, method=method, rtol=rtol, atol=atol)
    out = {
        "train_signal": s_train,
        "holdout_signal": s_hold,
    }
    if include_mixture:
        mix_cfg = cfg["stress_mixture_audit"]
        w1, w2 = float(mix_cfg["weights"][0]), float(mix_cfg["weights"][1])
        mult = mix_cfg["population_2_multipliers"]
        p2 = np.array(
            [
                truth_params[0] * float(mult["f"]),
                truth_params[1] * float(mult["Dn"]),
                truth_params[2] * float(mult["De"]),
                truth_params[3] * float(mult["tau"]),
            ],
            dtype=np.float64,
        )
        s2_train = reference_signal_grid(p2, train_grid, n_u=n_u, method=method, rtol=rtol, atol=atol)
        s2_hold = reference_signal_grid(p2, holdout_grid, n_u=n_u, method=method, rtol=rtol, atol=atol)
        out["mix_train_signal"] = w1 * s_train + w2 * s2_train
        out["mix_holdout_signal"] = w1 * s_hold + w2 * s2_hold
    return out


def _fit_arm_block(
    arm_names: list[str],
    est_train_map: dict[str, PreparedEstimator],
    est_hold_map: dict[str, PreparedEstimator],
    y_obs_mat: np.ndarray,
    vec_meta: list[dict[str, Any]],
    bounds: BoundsSpec,
    root_seed: int,
    case_id: str,
    n_starts: int,
    start_stage: str,
    opt_cfg: dict[str, Any],
    compute_profile: bool,
) -> dict[str, np.ndarray]:
    """Fit a matrix of observation vectors [V, M_train] across paired arms with shared multistarts."""
    n_arms = len(arm_names)
    n_vecs, m_train = y_obs_mat.shape
    m_hold = est_hold_map[arm_names[0]].grid.size
    n_prof = int(opt_cfg["profile_tau_grid_points_per_branch"])

    best_params = np.full((n_arms, n_vecs, 4), np.nan, dtype=np.float64)
    best_z = np.full((n_arms, n_vecs, 4), np.nan, dtype=np.float64)
    best_sse = np.full((n_arms, n_vecs), np.nan, dtype=np.float64)
    proj_grad_inf = np.full((n_arms, n_vecs), np.nan, dtype=np.float64)
    bound_dist_z = np.full((n_arms, n_vecs, 4), np.nan, dtype=np.float64)
    at_bound_mask = np.zeros((n_arms, n_vecs, 4), dtype=np.uint8)
    failed = np.zeros((n_arms, n_vecs), dtype=np.uint8)
    near_tie_count = np.zeros((n_arms, n_vecs), dtype=np.int32)
    alt_min_tau = np.full((n_arms, n_vecs), np.nan, dtype=np.float64)
    alt_min_delta_chi2 = np.full((n_arms, n_vecs), np.nan, dtype=np.float64)
    total_nfev = np.zeros((n_arms, n_vecs), dtype=np.int32)
    n_converged_starts = np.zeros((n_arms, n_vecs), dtype=np.int32)
    all_starts_z = np.full((n_arms, n_vecs, n_starts, 4), np.nan, dtype=np.float64)
    all_starts_sse = np.full((n_arms, n_vecs, n_starts), np.nan, dtype=np.float64)
    all_starts_status = np.zeros((n_arms, n_vecs, n_starts), dtype=np.int32)
    pred_train = np.full((n_arms, n_vecs, m_train), np.nan, dtype=np.float64)
    pred_holdout = np.full((n_arms, n_vecs, m_hold), np.nan, dtype=np.float64)
    profile_tau_grid = np.full((n_arms, n_vecs, n_prof), np.nan, dtype=np.float64)
    profile_sse = np.full((n_arms, n_vecs, 2, n_prof), np.nan, dtype=np.float64)

    for v_idx in range(n_vecs):
        v_info = vec_meta[v_idx]
        starts_z = generate_shared_multistarts(
            root_seed=root_seed,
            case_id=case_id,
            vec_tag=str(v_info["tag"]),
            n_starts=n_starts,
            stage=start_stage,
        )
        y_vec = y_obs_mat[v_idx]
        sigma = float(v_info["sigma"])
        for a_idx, arm in enumerate(arm_names):
            res = fit_observation_vector(
                estimator_train=est_train_map[arm],
                y_obs=y_vec,
                starts_z=starts_z,
                bounds=bounds,
                sigma=sigma,
                estimator_holdout=est_hold_map[arm],
                ftol=float(opt_cfg["ftol"]),
                xtol=float(opt_cfg["xtol"]),
                gtol=float(opt_cfg["gtol"]),
                max_nfev=int(opt_cfg["max_nfev"]),
                boundary_tol=float(opt_cfg["boundary_flag_transformed_frac"]),
                near_tie_delta_chi2=float(opt_cfg["near_tie_delta_chi2"]),
                compute_profile=compute_profile,
                profile_grid_pts=n_prof,
            )
            best_params[a_idx, v_idx] = res["best_params"]
            best_z[a_idx, v_idx] = res["best_z"]
            best_sse[a_idx, v_idx] = res["best_sse"]
            proj_grad_inf[a_idx, v_idx] = res["proj_grad_inf"]
            bound_dist_z[a_idx, v_idx] = res["bound_dist_z"]
            at_bound_mask[a_idx, v_idx] = res["at_bound_mask"].astype(np.uint8)
            failed[a_idx, v_idx] = 1 if res["failed"] else 0
            near_tie_count[a_idx, v_idx] = res["near_tie_count"]
            alt_min_tau[a_idx, v_idx] = res["alt_min_tau"]
            alt_min_delta_chi2[a_idx, v_idx] = res["alt_min_delta_chi2"]
            total_nfev[a_idx, v_idx] = res["total_nfev"]
            n_converged_starts[a_idx, v_idx] = res["n_converged_starts"]
            all_starts_z[a_idx, v_idx] = res["all_starts_z"]
            all_starts_sse[a_idx, v_idx] = res["all_starts_sse"]
            all_starts_status[a_idx, v_idx] = res["all_starts_status"]
            pred_train[a_idx, v_idx] = res["pred_train"]
            pred_holdout[a_idx, v_idx] = res["pred_holdout"]
            profile_tau_grid[a_idx, v_idx] = res["profile_tau_grid"]
            profile_sse[a_idx, v_idx] = res["profile_sse"]

    return {
        "y_obs": y_obs_mat,
        "snr": np.array([float(m["snr"]) for m in vec_meta], dtype=np.float64),
        "sigma": np.array([float(m["sigma"]) for m in vec_meta], dtype=np.float64),
        "draw_id": np.array([int(m["draw_id"]) for m in vec_meta], dtype=np.int32),
        "best_params": best_params,
        "best_z": best_z,
        "best_sse": best_sse,
        "proj_grad_inf": proj_grad_inf,
        "bound_dist_z": bound_dist_z,
        "at_bound_mask": at_bound_mask,
        "failed": failed,
        "near_tie_count": near_tie_count,
        "alt_min_tau": alt_min_tau,
        "alt_min_delta_chi2": alt_min_delta_chi2,
        "total_nfev": total_nfev,
        "n_converged_starts": n_converged_starts,
        "all_starts_z": all_starts_z,
        "all_starts_sse": all_starts_sse,
        "all_starts_status": all_starts_status,
        "pred_train": pred_train,
        "pred_holdout": pred_holdout,
        "profile_tau_grid": profile_tau_grid,
        "profile_sse": profile_sse,
    }


def execute_single_truth_shard(
    cfg: dict[str, Any],
    fstar_choice: dict[str, Any],
    truth_idx: int,
    ref_signals: dict[str, np.ndarray],
    out_dir: Path,
    include_audit_stress: bool | None = None,
) -> dict[str, Any]:
    """Run estimator inference for one truth shard without receiving truth parameter values."""
    t0 = time.perf_counter()
    proc = psutil.Process()
    rss_start = proc.memory_info().rss

    root_seed = int(cfg["root_seed"])
    truth_id = f"T{int(truth_idx):03d}"
    audit_indices = set(int(i) for i in cfg["truth_design"]["audit_subset_truth_indices"])
    is_audit = (int(truth_idx) in audit_indices) if include_audit_stress is None else bool(include_audit_stress)

    train_grid = get_train_grid(cfg)
    holdout_grid = get_holdout_grid(cfg)

    n_u = int(fstar_choice["n_orientation_nodes"])
    arm_specs = make_standard_arm_specs(
        fstar_scheme=fstar_choice["scheme"],
        fstar_ramp_intervals=int(fstar_choice["ramp_intervals"]),
        n_orientation_nodes=n_u,
    )
    arm_names = list(cfg["estimators"]["arms_primary"])
    est_train = {k: PreparedEstimator(train_grid, arm_specs[k]) for k in arm_names}
    est_hold = {k: PreparedEstimator(holdout_grid, arm_specs[k]) for k in arm_names}

    opt_cfg = cfg["optimization"]
    bounds_primary = BoundsSpec.from_dict(opt_cfg["bounds_primary"])
    snr_levels = [float(s) for s in cfg["noise_design"]["snr_levels"]]
    n_draws = int(cfg["noise_design"]["n_draws_per_snr"])

    y_obs_mat, vec_meta = generate_paired_observations_for_truth(
        root_seed=root_seed,
        truth_id=truth_id,
        noiseless_train=ref_signals["train_signal"],
        snr_levels=snr_levels,
        n_draws=n_draws,
        stage="prod_obs",
    )

    arrays_to_save: dict[str, np.ndarray] = {}
    prim = _fit_arm_block(
        arm_names=arm_names,
        est_train_map=est_train,
        est_hold_map=est_hold,
        y_obs_mat=y_obs_mat,
        vec_meta=vec_meta,
        bounds=bounds_primary,
        root_seed=root_seed,
        case_id=truth_id,
        n_starts=int(opt_cfg["n_starts_primary"]),
        start_stage="multistart_primary",
        opt_cfg=opt_cfg,
        compute_profile=True,
    )
    for k, v in prim.items():
        arrays_to_save[f"primary__{k}"] = v

    if is_audit:
        # 1) 48-start stress check on identical primary observations
        s48 = _fit_arm_block(
            arm_names=arm_names,
            est_train_map=est_train,
            est_hold_map=est_hold,
            y_obs_mat=y_obs_mat,
            vec_meta=vec_meta,
            bounds=bounds_primary,
            root_seed=root_seed,
            case_id=truth_id,
            n_starts=int(opt_cfg["n_starts_stress_audit"]),
            start_stage="multistart_48",
            opt_cfg=opt_cfg,
            compute_profile=False,
        )
        for k, v in s48.items():
            arrays_to_save[f"stress48__{k}"] = v

        # 2) Expanded support bounds on identical primary observations
        bounds_exp = BoundsSpec.from_dict(opt_cfg["bounds_expanded_audit"])
        sexp = _fit_arm_block(
            arm_names=arm_names,
            est_train_map=est_train,
            est_hold_map=est_hold,
            y_obs_mat=y_obs_mat,
            vec_meta=vec_meta,
            bounds=bounds_exp,
            root_seed=root_seed,
            case_id=truth_id,
            n_starts=int(opt_cfg["n_starts_primary"]),
            start_stage="multistart_expanded",
            opt_cfg=opt_cfg,
            compute_profile=False,
        )
        for k, v in sexp.items():
            arrays_to_save[f"expanded__{k}"] = v

        # 3) 70:30 orientation/exchange heterogeneity mixture (prediction-only)
        y_mix, mix_meta = generate_paired_observations_for_truth(
            root_seed=root_seed,
            truth_id=truth_id,
            noiseless_train=ref_signals["mix_train_signal"],
            snr_levels=snr_levels,
            n_draws=n_draws,
            stage="prod_mix_obs",
        )
        smix = _fit_arm_block(
            arm_names=arm_names,
            est_train_map=est_train,
            est_hold_map=est_hold,
            y_obs_mat=y_mix,
            vec_meta=mix_meta,
            bounds=bounds_primary,
            root_seed=root_seed,
            case_id=truth_id,
            n_starts=int(opt_cfg["n_starts_primary"]),
            start_stage="multistart_mix",
            opt_cfg=opt_cfg,
            compute_profile=False,
        )
        for k, v in smix.items():
            arrays_to_save[f"mixture__{k}"] = v

        # 4) Secondary N sensitivity using Delta - delta/3
        neff_spec = EstimatorSpec(name="N_eff", scheme="narrow_eff", ramp_intervals=0, n_orientation_nodes=n_u)
        sneff = _fit_arm_block(
            arm_names=["N_eff"],
            est_train_map={"N_eff": PreparedEstimator(train_grid, neff_spec)},
            est_hold_map={"N_eff": PreparedEstimator(holdout_grid, neff_spec)},
            y_obs_mat=y_obs_mat,
            vec_meta=vec_meta,
            bounds=bounds_primary,
            root_seed=root_seed,
            case_id=truth_id,
            n_starts=int(opt_cfg["n_starts_primary"]),
            start_stage="multistart_primary",
            opt_cfg=opt_cfg,
            compute_profile=False,
        )
        for k, v in sneff.items():
            arrays_to_save[f"neff__{k}"] = v

        # 5) Exchangeable label-swap negative control: duplicate Fstar fits from independent SNR=50 noise
        y_dup_all, dup_meta_all = generate_paired_observations_for_truth(
            root_seed=root_seed,
            truth_id=truth_id,
            noiseless_train=ref_signals["train_signal"],
            snr_levels=[float(cfg["noise_design"]["primary_snr"])],
            n_draws=n_draws,
            stage="prod_negctrl_dup_obs",
        )
        # Keep only the 16 noisy SNR=50 draws (rows 1..16)
        sdup = _fit_arm_block(
            arm_names=["Fstar"],
            est_train_map={"Fstar": est_train["Fstar"]},
            est_hold_map={"Fstar": est_hold["Fstar"]},
            y_obs_mat=y_dup_all[1:],
            vec_meta=dup_meta_all[1:],
            bounds=bounds_primary,
            root_seed=root_seed,
            case_id=truth_id,
            n_starts=int(opt_cfg["n_starts_primary"]),
            start_stage="multistart_negctrl_dup",
            opt_cfg=opt_cfg,
            compute_profile=False,
        )
        for k, v in sdup.items():
            arrays_to_save[f"negctrl_dup_fstar__{k}"] = v

    npz_path = out_dir / f"shard_{truth_id}.npz"
    json_path = out_dir / f"shard_{truth_id}.json"
    if npz_path.exists() or json_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing shard artifact for {truth_id} in {out_dir}")

    atomic_write_npz(npz_path, compressed=True, **arrays_to_save)
    npz_hash = sha256_file(npz_path)
    npz_bytes = int(npz_path.stat().st_size)

    rss_end = proc.memory_info().rss
    elapsed_s = float(time.perf_counter() - t0)

    meta_payload = {
        "study": cfg["study"],
        "truth_idx": int(truth_idx),
        "truth_id": truth_id,
        "is_audit_subset": is_audit,
        "arms_primary": arm_names,
        "n_primary_vectors": int(y_obs_mat.shape[0]),
        "fstar_spec": fstar_choice,
        "npz_file": npz_path.name,
        "npz_sha256": npz_hash,
        "npz_bytes": npz_bytes,
        "array_shapes": {k: list(v.shape) for k, v in sorted(arrays_to_save.items())},
        "elapsed_seconds": elapsed_s,
        "rss_start_bytes": int(rss_start),
        "rss_end_bytes": int(rss_end),
        "completed_at_utc": utc_now_iso(),
    }
    atomic_write_json(json_path, meta_payload)
    return meta_payload


def verify_single_shard(shards_dir: Path, truth_idx: int, cfg: dict[str, Any]) -> tuple[bool, str]:
    """Validate integrity, SHA-256 hash, finiteness of observations, and array shapes of one shard."""
    truth_id = f"T{int(truth_idx):03d}"
    json_path = shards_dir / f"shard_{truth_id}.json"
    npz_path = shards_dir / f"shard_{truth_id}.npz"

    if not json_path.exists() or not npz_path.exists():
        return False, f"Missing shard file(s) for {truth_id}"

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        return False, f"Invalid JSON for {truth_id}: {exc}"

    if meta.get("truth_id") != truth_id or int(meta.get("truth_idx", -1)) != int(truth_idx):
        return False, f"Truth ID mismatch in {json_path.name}"

    actual_sha = sha256_file(npz_path)
    if actual_sha != meta.get("npz_sha256"):
        return False, f"SHA-256 mismatch for {npz_path.name}: expected {meta.get('npz_sha256')}, observed {actual_sha}"

    n_vecs_expected = 1 + len(cfg["noise_design"]["snr_levels"]) * int(cfg["noise_design"]["n_draws_per_snr"])
    n_arms_expected = len(cfg["estimators"]["arms_primary"])

    try:
        with np.load(npz_path) as data:
            for k, expected_shape in meta["array_shapes"].items():
                if k not in data.files:
                    return False, f"Missing array {k} in {npz_path.name}"
                if list(data[k].shape) != list(expected_shape):
                    return False, f"Shape mismatch for {k} in {npz_path.name}"
            y_obs = data["primary__y_obs"]
            if y_obs.shape != (n_vecs_expected, 16) or not np.all(np.isfinite(y_obs)):
                return False, f"Invalid primary__y_obs in {npz_path.name}"
            bp = data["primary__best_params"]
            if bp.shape != (n_arms_expected, n_vecs_expected, 4):
                return False, f"Invalid primary__best_params shape in {npz_path.name}"
            failed = data["primary__failed"]
            nonfailed = failed == 0
            if not np.all(np.isfinite(bp[nonfailed])):
                return False, f"Non-finite best_params on non-failed fit in {npz_path.name}"
    except Exception as exc:
        return False, f"Corrupted NPZ payload {npz_path.name}: {exc}"

    return True, "OK"


def ensure_run_scaffold(project_root: Path, run_id: str) -> Path:
    """Create or load a production/canary run directory and pre-cache noiseless reference signals."""
    assert_local_go_valid(project_root)
    cfg = load_config(project_root)
    run_dir = project_root / "raw" / run_id
    shards_dir = run_dir / "shards"
    ref_dir = run_dir / "truth_cache"
    secret_dir = run_dir / "truth_secret"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    secret_dir.mkdir(parents=True, exist_ok=True)

    truth_arr, truth_ids, quartiles = generate_frozen_sobol_truths(cfg)
    secret_npz = secret_dir / "truth_table.npz"
    if not secret_npz.exists():
        atomic_write_npz(
            secret_npz,
            compressed=True,
            truth_params=truth_arr,
            quartiles=quartiles,
            truth_ids=np.asarray(truth_ids),
        )

    return run_dir


def run_shards_cli(
    project_root: Path,
    run_id: str,
    truth_indices: list[int],
) -> dict[str, Any]:
    """Execute specified truth shard indices (resuming/skipping already-verified shards)."""
    go_record = assert_local_go_valid(project_root)
    cfg = load_config(project_root)
    fstar_choice = load_locked_fstar_spec(project_root)
    run_dir = ensure_run_scaffold(project_root, run_id)
    shards_dir = run_dir / "shards"
    ref_dir = run_dir / "truth_cache"

    truth_arr, _, _ = generate_frozen_sobol_truths(cfg)
    train_grid = get_train_grid(cfg)
    holdout_grid = get_holdout_grid(cfg)
    audit_set = set(int(i) for i in cfg["truth_design"]["audit_subset_truth_indices"])

    executed = []
    skipped = []
    for idx in truth_indices:
        ok, _ = verify_single_shard(shards_dir, idx, cfg)
        if ok:
            skipped.append(idx)
            continue

        truth_id = f"T{idx:03d}"
        ref_npz = ref_dir / f"{truth_id}_ref.npz"
        is_audit = idx in audit_set
        if ref_npz.exists():
            with np.load(ref_npz) as rd:
                ref_signals = {k: rd[k] for k in rd.files}
        else:
            ref_signals = prepare_reference_signals_for_truth(
                cfg=cfg,
                truth_params=truth_arr[idx],
                include_mixture=is_audit,
                train_grid=train_grid,
                holdout_grid=holdout_grid,
            )
            atomic_write_npz(ref_npz, compressed=True, **ref_signals)

        meta = execute_single_truth_shard(
            cfg=cfg,
            fstar_choice=fstar_choice,
            truth_idx=idx,
            ref_signals=ref_signals,
            out_dir=shards_dir,
            include_audit_stress=is_audit,
        )
        executed.append(meta["truth_id"])

    # Update state file with pending IDs and next exact command
    completed_ids = []
    pending_ids = []
    for idx in range(int(cfg["truth_design"]["n_truths"])):
        ok, _ = verify_single_shard(shards_dir, idx, cfg)
        tid = f"T{idx:03d}"
        if ok:
            completed_ids.append(tid)
        else:
            pending_ids.append(tid)

    state = {
        "study": cfg["study"],
        "run_id": run_id,
        "go_sha256": sha256_file(project_root / "gate" / "GO.json"),
        "go_code_manifest_sha256": go_record["code_manifest_sha256"],
        "completed_count": len(completed_ids),
        "pending_count": len(pending_ids),
        "pending_truth_ids": pending_ids,
        "next_command": (
            f"python cli.py check --run-id {run_id}"
            if not pending_ids
            else f"python cli.py run --run-id {run_id} --truth-index {int(pending_ids[0][1:])}"
        ),
        "updated_at_utc": utc_now_iso(),
    }
    atomic_write_json(run_dir / "state.json", state)
    return {"run_id": run_id, "executed": executed, "skipped": skipped, "pending_count": len(pending_ids)}
