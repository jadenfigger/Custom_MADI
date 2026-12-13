"""Hard local verification gate (V01..V17), Fstar calibration, shard profiling, and GO/NO-GO sign-off."""

from __future__ import annotations

import copy
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from .design import (
    AcquisitionGrid,
    build_grid_from_pairs,
    generate_paired_observations_for_truth,
    generate_shared_multistarts,
    get_holdout_grid,
    get_rich_verification_grid,
    get_train_grid,
    get_verification_fixtures,
)
from .estimators import EstimatorSpec, PreparedEstimator, make_standard_arm_specs
from .inference import BoundsSpec, fit_observation_vector, scaled_jacobian_at_params
from .physics_ref import (
    analytic_equal_scalar_diffusivity_grid,
    analytic_zero_exchange_grid,
    build_exchange_matrix,
    gauss_legendre_01,
    numerical_b_closure,
    pwc_discrete_expm_reference,
    reference_first_ramp_state,
    reference_narrow_pulse_ode_grid,
    reference_signal_grid,
    reference_time_ordered_expm_grid,
)
from .run import execute_single_truth_shard, prepare_reference_signals_for_truth, verify_single_shard
from .util import (
    atomic_write_csv,
    atomic_write_json,
    capture_environment,
    combined_manifest_sha256,
    iter_project_code_files,
    load_config,
    rng_from_key,
    sha256_file,
    sha256_tree,
    utc_now_iso,
)


def _combined_eval_grid(cfg: dict[str, Any]) -> AcquisitionGrid:
    tr = get_train_grid(cfg)
    ho = get_holdout_grid(cfg)
    return AcquisitionGrid(
        name="train_plus_holdout",
        Delta_ms=np.concatenate([tr.Delta_ms, ho.Delta_ms]),
        delta_ms=np.concatenate([tr.delta_ms, ho.delta_ms]),
        b_ms_um2=np.concatenate([tr.b_ms_um2, ho.b_ms_um2]),
    )


def _reference_scaled_jacobian_fd(
    params: np.ndarray,
    grid: AcquisitionGrid,
    bounds: BoundsSpec,
    step_z: float = 3e-5,
) -> np.ndarray:
    """Centered finite differences of DOP853 reference in unit-scaled coordinates z (one-sided at box bounds)."""
    z0 = bounds.params_to_z(params)
    j_ref = np.empty((grid.size, 4), dtype=np.float64)
    s0 = None
    for j in range(4):
        if z0[j] - step_z >= 0.0 and z0[j] + step_z <= 1.0:
            zp = z0.copy()
            zm = z0.copy()
            zp[j] += step_z
            zm[j] -= step_z
            sp = reference_signal_grid(bounds.z_to_params(zp), grid, n_u=96, rtol=1e-12, atol=1e-14)
            sm = reference_signal_grid(bounds.z_to_params(zm), grid, n_u=96, rtol=1e-12, atol=1e-14)
            j_ref[:, j] = (sp - sm) / (2.0 * step_z)
        elif z0[j] - step_z < 0.0:
            # Forward 2nd-order one-sided difference at lower bound: (-3 f0 + 4 f1 - f2) / (2h)
            if s0 is None:
                s0 = reference_signal_grid(params, grid, n_u=96, rtol=1e-12, atol=1e-14)
            z1 = z0.copy()
            z2 = z0.copy()
            z1[j] += step_z
            z2[j] += 2.0 * step_z
            s1 = reference_signal_grid(bounds.z_to_params(z1), grid, n_u=96, rtol=1e-12, atol=1e-14)
            s2 = reference_signal_grid(bounds.z_to_params(z2), grid, n_u=96, rtol=1e-12, atol=1e-14)
            j_ref[:, j] = (-3.0 * s0 + 4.0 * s1 - s2) / (2.0 * step_z)
        else:
            # Backward 2nd-order one-sided difference at upper bound: (3 f0 - 4 f_{-1} + f_{-2}) / (2h)
            if s0 is None:
                s0 = reference_signal_grid(params, grid, n_u=96, rtol=1e-12, atol=1e-14)
            z1 = z0.copy()
            z2 = z0.copy()
            z1[j] -= step_z
            z2[j] -= 2.0 * step_z
            s1 = reference_signal_grid(bounds.z_to_params(z1), grid, n_u=96, rtol=1e-12, atol=1e-14)
            s2 = reference_signal_grid(bounds.z_to_params(z2), grid, n_u=96, rtol=1e-12, atol=1e-14)
            j_ref[:, j] = (3.0 * s0 - 4.0 * s1 + s2) / (2.0 * step_z)
    return j_ref


def calibrate_and_select_fstar(
    cfg: dict[str, Any],
    fixtures_24: list[dict[str, Any]],
    eval_grid: AcquisitionGrid,
    ref_signals_24: list[np.ndarray],
    ref_jacs_24: list[np.ndarray],
    bounds: BoundsSpec,
    project_root: Path,
) -> dict[str, Any]:
    """Benchmark candidate F_K and CF4_K solvers + orientation node counts, pick minimum-cost gate passer."""
    cal_rule = cfg["estimators"]["Fstar_calibration_rule"]
    sig_tol = float(cal_rule["signal_abs_err_max"])
    ref_tol = float(cal_rule["refinement_change_max"])
    jac_abs_tol = float(cal_rule["jacobian_abs_tol"])
    jac_rel_tol = float(cal_rule["jacobian_rel_tol"])

    candidates = [
        ("pwc", 2, 32),
        ("pwc", 8, 32),
        ("pwc", 32, 32),
        ("pwc", 64, 32),
        ("pwc", 128, 32),
        ("pwc", 256, 32),
        ("pwc", 512, 32),
        ("cf4", 2, 32),
        ("cf4", 4, 32),
        ("cf4", 8, 32),
        ("cf4", 16, 32),
        ("cf4", 32, 32),
        ("cf4", 8, 64),
        ("cf4", 16, 64),
    ]

    records: list[dict[str, Any]] = []
    for scheme, k_int, n_u in candidates:
        spec = EstimatorSpec(name=f"{scheme}_K{k_int}_U{n_u}", scheme=scheme, ramp_intervals=k_int, n_orientation_nodes=n_u)
        spec_refined = EstimatorSpec(
            name=f"{scheme}_K{2*k_int}_U{2*n_u}",
            scheme=scheme,
            ramp_intervals=2 * k_int,
            n_orientation_nodes=2 * n_u,
        )
        est = PreparedEstimator(eval_grid, spec)
        est_ref = PreparedEstimator(eval_grid, spec_refined)

        # Warmup
        _ = est.evaluate(fixtures_24[0]["params"], with_jac=True)

        t0 = time.perf_counter()
        n_bench_loops = 10
        for _ in range(n_bench_loops):
            for fx in fixtures_24:
                _ = est.evaluate(fx["params"], with_jac=True)
        us_per_eval_with_jac = (time.perf_counter() - t0) * 1e6 / (n_bench_loops * len(fixtures_24))

        max_sig_err = 0.0
        max_refine_diff = 0.0
        max_jac_excess = -np.inf
        max_jac_abs_err = 0.0
        worst_jac_fixture_id = ""
        worst_jac_params: list[float] = []

        for idx_f, fx in enumerate(fixtures_24):
            s_cand, j_theta = est.evaluate(fx["params"], with_jac=True)
            s_doubled = est_ref.evaluate(fx["params"], with_jac=False)
            sig_err = float(np.max(np.abs(s_cand - ref_signals_24[idx_f])))
            ref_diff = float(np.max(np.abs(s_doubled - s_cand)))
            max_sig_err = max(max_sig_err, sig_err)
            max_refine_diff = max(max_refine_diff, ref_diff)

            j_scaled = j_theta * bounds.scales[None, :]
            j_ref = ref_jacs_24[idx_f]
            j_err = np.abs(j_scaled - j_ref)
            j_allow = jac_abs_tol + jac_rel_tol * np.abs(j_ref)
            excess = float(np.max(j_err - j_allow))
            if excess > max_jac_excess:
                max_jac_excess = excess
                worst_jac_fixture_id = fx["id"]
                worst_jac_params = [float(v) for v in fx["params"]]
            max_jac_abs_err = max(max_jac_abs_err, float(np.max(j_err)))

        passes = (max_sig_err <= sig_tol) and (max_refine_diff <= ref_tol) and (max_jac_excess <= 0.0)
        records.append(
            {
                "label": spec.name,
                "scheme": scheme,
                "ramp_intervals": int(k_int),
                "n_orientation_nodes": int(n_u),
                "n_time_steps": est.n_steps,
                "exp_evals_per_call": est.exp_evals_per_call,
                "us_per_eval_with_jac": float(us_per_eval_with_jac),
                "max_signal_abs_err": max_sig_err,
                "max_refinement_doubling_change": max_refine_diff,
                "max_jacobian_abs_err": max_jac_abs_err,
                "max_jacobian_gate_excess": max_jac_excess,
                "worst_jac_fixture_id": worst_jac_fixture_id,
                "worst_jac_params": worst_jac_params,
                "passes_all_fstar_gates": bool(passes),
            }
        )

    # Filter eligible Fstar candidates (exclude F2/F8 coarse challenge labels, require passing all gates)
    eligible = [
        r
        for r in records
        if r["passes_all_fstar_gates"] and not (r["scheme"] == "pwc" and r["ramp_intervals"] < 32)
    ]
    if not eligible:
        selected = None
    else:
        # Select least numerical cost (exp_evals_per_call), tie-breaking by measured wall-clock time
        eligible.sort(key=lambda r: (r["exp_evals_per_call"], r["us_per_eval_with_jac"]))
        selected = eligible[0]

    # Plot continuum error vs solver cost exhibit
    fig_path = project_root / "figures" / "fig_gate_error_vs_cost.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=160)

    pwc_recs = [r for r in records if r["scheme"] == "pwc"]
    cf4_recs = [r for r in records if r["scheme"] == "cf4" and r["n_orientation_nodes"] == 32]
    cf4_64 = [r for r in records if r["scheme"] == "cf4" and r["n_orientation_nodes"] == 64]

    for ax_idx, x_key, x_label in (
        (0, "exp_evals_per_call", "2x2 matrix exponentials per 32-point grid call"),
        (1, "us_per_eval_with_jac", "Measured wall-clock time with Jacobian (us / call)"),
    ):
        ax = axes[ax_idx]
        ax.loglog(
            [r[x_key] for r in pwc_recs],
            [max(r["max_signal_abs_err"], 1e-16) for r in pwc_recs],
            "o-",
            label="Piecewise-constant F_K (U=32)",
        )
        ax.loglog(
            [r[x_key] for r in cf4_recs],
            [max(r["max_signal_abs_err"], 1e-16) for r in cf4_recs],
            "s-",
            label="4th-order Magnus CF4_K (U=32)",
        )
        if cf4_64:
            ax.loglog(
                [r[x_key] for r in cf4_64],
                [max(r["max_signal_abs_err"], 1e-16) for r in cf4_64],
                "^--",
                label="4th-order Magnus CF4_K (U=64)",
            )
        if selected is not None:
            ax.scatter(
                [selected[x_key]],
                [max(selected["max_signal_abs_err"], 1e-16)],
                s=130,
                facecolors="none",
                edgecolors="crimson",
                linewidths=2.0,
                label=f"Selected F*: {selected['label']}",
            )
        ax.axhline(sig_tol, color="black", linestyle=":", linewidth=1.1, label="F* signal gate (2e-6)")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Max |S_solver - S_ref| across 24 fixtures (dimensionless)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.suptitle("B_solver_audit Local Gate: Continuum Signal Error vs. Numerical & Wall-Clock Cost", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    out = {
        "calibrated_at_utc": utc_now_iso(),
        "candidates": records,
        "selected_fstar": selected,
        "figure_path": "figures/fig_gate_error_vs_cost.png",
    }
    atomic_write_json(project_root / "gate" / "fstar_calibration.json", out)
    return out


def run_verification_suite(project_root: Path) -> dict[str, Any]:
    """Execute all 17 mandatory verification checks (V01..V17) and write gate/verification.{json,csv}."""
    cfg = load_config(project_root)
    capture_environment(project_root)
    gates = cfg["verification_gates"]
    root_seed = int(cfg["root_seed"])

    fixtures = get_verification_fixtures()
    fx_int = fixtures["interior"]
    fx_edge = fixtures["edge"]
    fx_24 = fixtures["all_24"]
    fx_rec = fixtures["recovery"]

    train_grid = get_train_grid(cfg)
    holdout_grid = get_holdout_grid(cfg)
    eval_grid = _combined_eval_grid(cfg)
    rich_grid = get_rich_verification_grid(cfg)
    bounds_primary = BoundsSpec.from_dict(cfg["optimization"]["bounds_primary"])

    rows: list[dict[str, Any]] = []

    def record_test(
        test_id: str,
        stage: str,
        inputs: str,
        seed: str,
        expected: float | str,
        observed: float | str,
        tolerance: float | str,
        units: str,
        passed: bool,
        runtime_s: float,
        artifact_path: str = "gate/verification.json",
    ) -> None:
        rows.append(
            {
                "test_id": test_id,
                "stage": stage,
                "inputs": inputs,
                "seed": seed,
                "expected_value": expected,
                "observed_value": observed,
                "tolerance": tolerance,
                "units": units,
                "pass_fail": "PASS" if passed else "FAIL",
                "runtime_s": round(float(runtime_s), 6),
                "artifact_path": artifact_path,
            }
        )

    # Precompute primary DOP853 reference signals and FD Jacobians on 24 fixtures
    ref_signals_24: list[np.ndarray] = []
    ref_min_pops_24: list[float] = []
    for fx in fx_24:
        sig, min_pop = reference_signal_grid(fx["params"], eval_grid, n_u=96, rtol=1e-11, atol=1e-13, return_min_pop=True)
        ref_signals_24.append(sig)
        ref_min_pops_24.append(min_pop)

    ref_jacs_24 = [_reference_scaled_jacobian_fd(fx["params"], eval_grid, bounds_primary, step_z=3e-5) for fx in fx_24]

    # Calibrate F* first so all 4 arms (N, F2, F8, F*) are locked for every check
    t_cal = time.perf_counter()
    cal_out = calibrate_and_select_fstar(cfg, fx_24, eval_grid, ref_signals_24, ref_jacs_24, bounds_primary, project_root)
    t_cal_elapsed = time.perf_counter() - t_cal
    sel = cal_out["selected_fstar"]
    if sel is None:
        fstar_scheme, fstar_k, n_u_fit = "cf4", 8, 32
    else:
        fstar_scheme = sel["scheme"]
        fstar_k = int(sel["ramp_intervals"])
        n_u_fit = int(sel["n_orientation_nodes"])

    arm_specs = make_standard_arm_specs(fstar_scheme, fstar_k, n_orientation_nodes=n_u_fit)
    arms_eval = {name: PreparedEstimator(eval_grid, sp) for name, sp in arm_specs.items()}

    # V01: Column conservation (1^T Q = 0) and detailed balance (Q p = 0) to 1e-13
    t0 = time.perf_counter()
    max_cons_bal = 0.0
    for fx in fx_24:
        p, Q = build_exchange_matrix(float(fx["params"][0]), float(fx["params"][3]))
        col_sum = float(np.max(np.abs(np.sum(Q, axis=0))))
        bal = float(np.max(np.abs(Q @ p)))
        max_cons_bal = max(max_cons_bal, col_sum, bal)
    tol = float(gates["conservation_and_balance_tol"])
    record_test(
        "V01_conservation_and_balance",
        "physics_algebra",
        "24_fixtures(16_interior+8_edge)",
        "deterministic",
        0.0,
        max_cons_bal,
        tol,
        "ms^-1",
        np.isfinite(max_cons_bal) and max_cons_bal <= tol,
        time.perf_counter() - t0,
    )

    # V02: b and q(t) closure across train, holdout, and rich grids to 1e-12
    t0 = time.perf_counter()
    max_b_err = 0.0
    for g in (eval_grid, rich_grid):
        for i in range(g.size):
            b_num = numerical_b_closure(float(g.Delta_ms[i]), float(g.delta_ms[i]), float(g.b_ms_um2[i]))
            max_b_err = max(max_b_err, abs(b_num - float(g.b_ms_um2[i])))
        for sp in arm_specs.values():
            est_g = PreparedEstimator(g, sp)
            max_b_err = max(max_b_err, float(np.max(np.abs(est_g.integrated_b() - g.b_ms_um2))))
    tol = float(gates["b_and_q_closure_tol"])
    record_test(
        "V02_b_and_q_closure",
        "waveform",
        "train+holdout+rich_grids_all_solvers",
        "deterministic",
        0.0,
        max_b_err,
        tol,
        "ms/um^2",
        np.isfinite(max_b_err) and max_b_err <= tol,
        time.perf_counter() - t0,
    )

    # V03: b=0 signal unity to 1e-11
    t0 = time.perf_counter()
    b0_grid = build_grid_from_pairs("b0_check", [[19.0, 8.0], [49.0, 8.0], [34.0, 4.0], [34.0, 12.0]], [0.0])
    arms_b0 = {name: PreparedEstimator(b0_grid, sp) for name, sp in arm_specs.items()}
    max_b0_err = 0.0
    for fx in fx_24:
        s_ref0 = reference_signal_grid(fx["params"], b0_grid, n_u=96)
        max_b0_err = max(max_b0_err, float(np.max(np.abs(s_ref0 - 1.0))))
        for est0 in arms_b0.values():
            s0 = est0.evaluate(fx["params"], with_jac=False)
            max_b0_err = max(max_b0_err, float(np.max(np.abs(s0 - 1.0))))
    tol = float(gates["b0_unity_tol"])
    record_test(
        "V03_b0_signal_unity",
        "physics_invariants",
        "24_fixtures_x_4_timings_b0",
        "deterministic",
        1.0,
        1.0 + max_b0_err,
        tol,
        "dimensionless",
        np.isfinite(max_b0_err) and max_b0_err <= tol,
        time.perf_counter() - t0,
    )

    # V04: Nonnegative populations within 1e-11 and real signal in [0, 1] within 1e-10
    t0 = time.perf_counter()
    min_pop_all = min(ref_min_pops_24)
    max_sig_bound_violation = 0.0
    for idx_f, fx in enumerate(fx_24):
        sr = ref_signals_24[idx_f]
        max_sig_bound_violation = max(
            max_sig_bound_violation,
            float(max(0.0, -np.min(sr), np.max(sr) - 1.0)),
        )
        for est in arms_eval.values():
            pops = est.evaluate(fx["params"], return_populations=True)
            min_pop_all = min(min_pop_all, float(np.min(pops)))
            sa = est.evaluate(fx["params"], with_jac=False)
            max_sig_bound_violation = max(
                max_sig_bound_violation,
                float(max(0.0, -np.min(sa), np.max(sa) - 1.0)),
            )
    pop_neg_violation = max(0.0, -min_pop_all)
    obs_v04 = max(pop_neg_violation, max_sig_bound_violation)
    passed_v04 = (pop_neg_violation <= float(gates["population_nonneg_tol"])) and (
        max_sig_bound_violation <= float(gates["signal_unit_interval_tol"])
    )
    record_test(
        "V04_nonnegative_and_unit_interval",
        "physics_invariants",
        "24_fixtures_x_32_acquisitions_all_solvers",
        "deterministic",
        0.0,
        obs_v04,
        float(gates["signal_unit_interval_tol"]),
        "dimensionless",
        passed_v04,
        time.perf_counter() - t0,
    )

    # V05: Zero exchange vs analytic stick powder integral + extracellular exponential to 1e-9
    t0 = time.perf_counter()
    max_k0_err = 0.0
    arms_k0 = {
        name: PreparedEstimator(
            eval_grid,
            EstimatorSpec(
                name=f"{name}_k0",
                scheme=sp.scheme,
                ramp_intervals=sp.ramp_intervals,
                n_orientation_nodes=sp.n_orientation_nodes,
                zero_exchange=True,
            ),
        )
        for name, sp in arm_specs.items()
    }
    for fx in fx_24:
        p = fx["params"]
        s_ana = analytic_zero_exchange_grid(float(p[0]), float(p[1]), float(p[2]), eval_grid.b_ms_um2)
        s_ref_k0 = reference_signal_grid(p, eval_grid, n_u=96, zero_exchange=True)
        max_k0_err = max(max_k0_err, float(np.max(np.abs(s_ref_k0 - s_ana))))
        for est_k0 in arms_k0.values():
            max_k0_err = max(max_k0_err, float(np.max(np.abs(est_k0.evaluate(p) - s_ana))))
    tol = float(gates["zero_exchange_and_equal_scalar_D_tol"])
    record_test(
        "V05_zero_exchange_limit",
        "analytic_limit",
        "24_fixtures_k_eq_0",
        "deterministic",
        0.0,
        max_k0_err,
        tol,
        "dimensionless",
        np.isfinite(max_k0_err) and max_k0_err <= tol,
        time.perf_counter() - t0,
    )

    # V06: Equal scalar diffusivities vs exp(-b*D) to 1e-9
    t0 = time.perf_counter()
    max_eqd_err = 0.0
    for fx in fx_24:
        p = fx["params"]
        d_val = float(p[1])
        s_ana = analytic_equal_scalar_diffusivity_grid(d_val, eval_grid.b_ms_um2)
        s_ref_eq = reference_signal_grid(p, eval_grid, n_u=96, equal_scalar_D=d_val)
        max_eqd_err = max(max_eqd_err, float(np.max(np.abs(s_ref_eq - s_ana))))
        for name, sp in arm_specs.items():
            est_eq = PreparedEstimator(
                eval_grid,
                EstimatorSpec(
                    name=f"{name}_eqD",
                    scheme=sp.scheme,
                    ramp_intervals=sp.ramp_intervals,
                    n_orientation_nodes=sp.n_orientation_nodes,
                    equal_scalar_D=d_val,
                ),
            )
            max_eqd_err = max(max_eqd_err, float(np.max(np.abs(est_eq.evaluate(p) - s_ana))))
    tol = float(gates["zero_exchange_and_equal_scalar_D_tol"])
    record_test(
        "V06_equal_scalar_diffusivity_limit",
        "analytic_limit",
        "24_fixtures_equal_scalar_D",
        "deterministic",
        0.0,
        max_eqd_err,
        tol,
        "dimensionless",
        np.isfinite(max_eqd_err) and max_eqd_err <= tol,
        time.perf_counter() - t0,
    )

    # V07: Failing mutant injection: a <-> c transposition at f != 0.5 caught by balance & signal discrepancy
    t0 = time.perf_counter()
    mut_est = PreparedEstimator(
        eval_grid,
        EstimatorSpec(
            name="Fstar_mutant_ac",
            scheme=fstar_scheme,
            ramp_intervals=fstar_k,
            n_orientation_nodes=n_u_fit,
            transpose_a_c_mutant=True,
        ),
    )
    min_mutant_signal_discrepancy = np.inf
    min_mutant_balance_discrepancy = np.inf
    for idx_f, fx in enumerate(fx_int):
        f_val, _, _, tau_val = [float(x) for x in fx["params"]]
        k = 1.0 / tau_val
        # Transposed a_mut = f*k, c_mut = (1-f)*k
        Q_mut = np.array([[-f_val * k, (1.0 - f_val) * k], [f_val * k, -(1.0 - f_val) * k]])
        p_vec = np.array([f_val, 1.0 - f_val])
        min_mutant_balance_discrepancy = min(min_mutant_balance_discrepancy, float(np.max(np.abs(Q_mut @ p_vec))))
        s_mut = mut_est.evaluate(fx["params"])
        min_mutant_signal_discrepancy = min(
            min_mutant_signal_discrepancy, float(np.max(np.abs(s_mut - ref_signals_24[idx_f])))
        )
    # Mutant must be reliably caught (every f != 0.5 interior fixture shows discrepancy >> 1e-4)
    mutant_caught = (min_mutant_balance_discrepancy > 1e-3) and (min_mutant_signal_discrepancy > 1e-3)
    record_test(
        "V07_mutant_a_c_transposition_caught",
        "bug_injection",
        "16_interior_fixtures_f_neq_0.5",
        "deterministic",
        ">0.001_discrepancy_caught",
        min_mutant_signal_discrepancy,
        1e-3,
        "dimensionless",
        mutant_caught,
        time.perf_counter() - t0,
    )

    # V08: Shrinking delta = 1 -> 0.1 -> 0.01 ms at fixed Delta and b converges to N with final error < 0.001
    t0 = time.perf_counter()
    b_shells = cfg["grids"]["train"]["b_shells_ms_per_um2"]
    max_errs_by_delta: list[float] = []
    for small_d in (1.0, 0.1, 0.01):
        g_shrink = build_grid_from_pairs(f"shrink_{small_d}", [[19.0, small_d], [49.0, small_d]], b_shells)
        est_n_sh = PreparedEstimator(g_shrink, arm_specs["N"])
        max_e = 0.0
        for fx in fx_int:
            s_ref_sh = reference_signal_grid(fx["params"], g_shrink, n_u=96)
            s_n_sh = est_n_sh.evaluate(fx["params"])
            max_e = max(max_e, float(np.max(np.abs(s_ref_sh - s_n_sh))))
        max_errs_by_delta.append(max_e)
    monotonic_conv = (max_errs_by_delta[0] > max_errs_by_delta[1] > max_errs_by_delta[2])
    tol = float(gates["shrinking_delta_final_err_max"])
    record_test(
        "V08_narrow_pulse_shrinking_delta",
        "asymptotic_limit",
        f"16_interior_delta_[1,0.1,0.01]_errs={[round(e,7) for e in max_errs_by_delta]}",
        "deterministic",
        0.0,
        max_errs_by_delta[2],
        tol,
        "dimensionless",
        monotonic_conv and (max_errs_by_delta[2] < tol),
        time.perf_counter() - t0,
    )

    # V09: Chronological order check at end of first ramp + reversed-order mutant detection
    t0 = time.perf_counter()
    u_test, _ = gauss_legendre_01(n_u_fit)
    est_fstar = arms_eval["Fstar"]
    est_rev_mut = PreparedEstimator(
        eval_grid,
        EstimatorSpec(
            name="Fstar_rev_mutant",
            scheme=fstar_scheme,
            ramp_intervals=fstar_k,
            n_orientation_nodes=n_u_fit,
            reverse_ramp_mutant=True,
        ),
    )
    max_ramp1_err = 0.0
    max_rev_mutant_err = 0.0
    for fx in fx_int:
        m_ref1 = reference_first_ramp_state(fx["params"], 19.0, 8.0, 6.0, u_test)
        m_fstar1 = est_fstar.evaluate_first_ramp_state(fx["params"], 19.0, 8.0, 6.0, u_test)
        m_rev1 = est_rev_mut.evaluate_first_ramp_state(fx["params"], 19.0, 8.0, 6.0, u_test)
        max_ramp1_err = max(max_ramp1_err, float(np.max(np.abs(m_fstar1 - m_ref1))))
        max_rev_mutant_err = max(max_rev_mutant_err, float(np.max(np.abs(m_rev1 - m_ref1))))
    passed_v09 = (max_ramp1_err <= 2e-6) and (max_rev_mutant_err > 1e-4)
    record_test(
        "V09_chronological_first_ramp_order",
        "time_ordering",
        f"16_interior_t_eq_delta_rev_mut_err={max_rev_mutant_err:.3e}",
        "deterministic",
        0.0,
        max_ramp1_err,
        2e-6,
        "dimensionless",
        passed_v09,
        time.perf_counter() - t0,
    )

    # V10: Cross-validate adaptive reference under tighter tolerance + Clenshaw-Curtis AND time-ordered expm to <= 1e-8
    t0 = time.perf_counter()
    max_ref_xval = 0.0
    for idx_f, fx in enumerate(fx_24):
        s_tight_cc = reference_signal_grid(
            fx["params"], eval_grid, n_u=193, quad_rule="clenshaw_curtis", method="DOP853", rtol=1e-13, atol=1e-15
        )
        s_expm_cc = reference_time_ordered_expm_grid(fx["params"], eval_grid, n_ramp_steps=128, n_u=129)
        max_ref_xval = max(
            max_ref_xval,
            float(np.max(np.abs(ref_signals_24[idx_f] - s_tight_cc))),
            float(np.max(np.abs(ref_signals_24[idx_f] - s_expm_cc))),
        )
    tol = float(gates["reference_cross_val_tol"])
    record_test(
        "V10_reference_cross_validation",
        "reference_truth",
        "24_fixtures_DOP853_vs_tight_CC193_and_MagnusExpm128",
        "deterministic",
        0.0,
        max_ref_xval,
        tol,
        "dimensionless",
        np.isfinite(max_ref_xval) and max_ref_xval <= tol,
        time.perf_counter() - t0,
    )

    # V11: Fstar max absolute signal error <= 2e-6 and <= 1e-6 change on doubling refinement
    passed_v11 = (
        sel is not None
        and sel["max_signal_abs_err"] <= float(gates["fstar_signal_err_max"])
        and sel["max_refinement_doubling_change"] <= float(gates["fstar_refinement_change_max"])
    )
    obs_v11 = float(sel["max_signal_abs_err"]) if sel is not None else np.nan
    record_test(
        "V11_fstar_convergence_and_signal_gate",
        "fstar_calibration",
        f"selected={sel['label'] if sel else 'NONE'}_refine_diff={sel['max_refinement_doubling_change'] if sel else 'nan'}",
        "deterministic",
        0.0,
        obs_v11,
        float(gates["fstar_signal_err_max"]),
        "dimensionless",
        passed_v11,
        t_cal_elapsed,
        artifact_path="gate/fstar_calibration.json",
    )

    # V12: Scaled Jacobian columns vs centered/one-sided FD of reference + step stability across h in {1e-4,3e-5,1e-5,3e-6}
    t0 = time.perf_counter()
    step_stability: dict[str, float] = {}
    for h_step in (1e-4, 3e-5, 1e-5, 3e-6):
        j_fd_h = _reference_scaled_jacobian_fd(fx_int[0]["params"], eval_grid, bounds_primary, step_z=h_step)
        j_an_0 = scaled_jacobian_at_params(est_fstar, fx_int[0]["params"], bounds_primary)
        step_stability[f"h_{h_step:.0e}"] = float(np.max(np.abs(j_an_0 - j_fd_h)))

    max_jac_excess = float(sel["max_jacobian_gate_excess"]) if sel is not None else np.inf
    atomic_write_json(
        project_root / "gate" / "jacobian_step_stability.json",
        {
            "fixture": fx_int[0]["id"],
            "params": [float(v) for v in fx_int[0]["params"]],
            "max_abs_diff_by_step_z": step_stability,
            "all_24_max_gate_excess": max_jac_excess,
            "worst_fixture_id": sel["worst_jac_fixture_id"] if sel else "",
            "worst_fixture_params": sel["worst_jac_params"] if sel else [],
        },
    )
    record_test(
        "V12_jacobian_vs_reference_fd",
        "derivatives",
        f"24_fixtures_centered_interior_onesided_bounds_steps={step_stability}",
        "deterministic",
        "<=0.0_excess_over_5e-5+0.002|dS|",
        max_jac_excess,
        0.0,
        "dimensionless",
        np.isfinite(max_jac_excess) and max_jac_excess <= 0.0,
        time.perf_counter() - t0,
        artifact_path="gate/jacobian_step_stability.json",
    )

    # V13: F2 and F8 vs their own defined discrete scipy.linalg.expm operators to 1e-10
    t0 = time.perf_counter()
    max_f2_f8_disc = 0.0
    for fx in fx_24:
        s_f2_ref = pwc_discrete_expm_reference(fx["params"], eval_grid, ramp_intervals=2, n_u=n_u_fit)
        s_f8_ref = pwc_discrete_expm_reference(fx["params"], eval_grid, ramp_intervals=8, n_u=n_u_fit)
        max_f2_f8_disc = max(
            max_f2_f8_disc,
            float(np.max(np.abs(arms_eval["F2"].evaluate(fx["params"]) - s_f2_ref))),
            float(np.max(np.abs(arms_eval["F8"].evaluate(fx["params"]) - s_f8_ref))),
        )
    tol = float(gates["f2_f8_discrete_operator_tol"])
    record_test(
        "V13_f2_f8_discrete_operator_exactness",
        "discrete_operators",
        "24_fixtures_F2_F8_vs_scipy_expm",
        "deterministic",
        0.0,
        max_f2_f8_disc,
        tol,
        "dimensionless",
        np.isfinite(max_f2_f8_disc) and max_f2_f8_disc <= tol,
        time.perf_counter() - t0,
    )

    # V14: Optimizer recovery on 2 distinct interior fixtures over richer 80-point grid (noiseless + 32 draws at SNR 2000)
    t0 = time.perf_counter()
    est_fstar_rich = PreparedEstimator(rich_grid, arm_specs["Fstar"])
    max_cond = 0.0
    max_tau_rel_err = 0.0
    max_other_abs_err = 0.0
    max_med_log_tau_snr2000 = 0.0
    n_snr2000 = int(gates["rich_grid_snr2000_draws"])

    for fx in fx_rec:
        p_true = fx["params"]
        j_rich = scaled_jacobian_at_params(est_fstar_rich, p_true, bounds_primary)
        cond_val = float(np.linalg.cond(j_rich))
        max_cond = max(max_cond, cond_val)

        y_clean = reference_signal_grid(p_true, rich_grid, n_u=96)
        starts12 = generate_shared_multistarts(root_seed, fx["id"], "rich_noiseless", 12, stage="gate_opt")
        fit0 = fit_observation_vector(est_fstar_rich, y_clean, starts12, bounds_primary, compute_profile=False)
        p_hat = fit0["best_params"]
        max_tau_rel_err = max(max_tau_rel_err, abs(float(p_hat[3] - p_true[3])) / float(p_true[3]))
        max_other_abs_err = max(max_other_abs_err, float(np.max(np.abs(p_hat[:3] - p_true[:3]))))

        # 32 Gaussian draws at SNR=2000
        sigma_2000 = 1.0 / 2000.0
        log_errs = []
        for d_idx in range(n_snr2000):
            rng_d = rng_from_key(root_seed, "gate_snr2000", fx["id"], d_idx)
            y_noisy = y_clean + rng_d.normal(0.0, sigma_2000, size=rich_grid.size)
            st_d = generate_shared_multistarts(root_seed, fx["id"], f"snr2000_{d_idx}", 12, stage="gate_opt")
            fit_d = fit_observation_vector(
                est_fstar_rich, y_noisy, st_d, bounds_primary, sigma=sigma_2000, compute_profile=False
            )
            log_errs.append(abs(float(np.log(fit_d["best_params"][3] / p_true[3]))))
        max_med_log_tau_snr2000 = max(max_med_log_tau_snr2000, float(np.median(log_errs)))

    passed_v14 = (
        max_cond < float(gates["rich_grid_condition_number_max"])
        and max_tau_rel_err < float(gates["rich_grid_noiseless_tau_rel_err_max"])
        and max_other_abs_err < float(gates["rich_grid_noiseless_other_abs_err_max"])
        and max_med_log_tau_snr2000 < float(gates["rich_grid_snr2000_median_abs_log_tau_max"])
    )
    record_test(
        "V14_optimizer_recovery_noiseless_and_snr2000",
        "optimizer_recovery",
        f"2_fixtures_80pt_cond={max_cond:.1f}_otherErr={max_other_abs_err:.4e}_medSNR2000={max_med_log_tau_snr2000:.4e}",
        str(root_seed),
        0.0,
        max_tau_rel_err,
        float(gates["rich_grid_noiseless_tau_rel_err_max"]),
        "relative_tau_err",
        passed_v14,
        time.perf_counter() - t0,
    )

    # V15: N-only noiseless control generated by independent constant-coefficient ODE
    t0 = time.perf_counter()
    est_n_rich = PreparedEstimator(rich_grid, arm_specs["N"])
    max_n_tau_rel = 0.0
    max_n_other_abs = 0.0
    for fx in fx_rec:
        p_true = fx["params"]
        y_n_ode = reference_narrow_pulse_ode_grid(p_true, rich_grid, n_u=96)
        starts12 = generate_shared_multistarts(root_seed, fx["id"], "rich_N_ode", 12, stage="gate_opt")
        fit_n = fit_observation_vector(est_n_rich, y_n_ode, starts12, bounds_primary, compute_profile=False)
        p_hat = fit_n["best_params"]
        max_n_tau_rel = max(max_n_tau_rel, abs(float(p_hat[3] - p_true[3])) / float(p_true[3]))
        max_n_other_abs = max(max_n_other_abs, float(np.max(np.abs(p_hat[:3] - p_true[:3]))))
    passed_v15 = (
        max_n_tau_rel < float(gates["rich_grid_noiseless_tau_rel_err_max"])
        and max_n_other_abs < float(gates["rich_grid_noiseless_other_abs_err_max"])
    )
    record_test(
        "V15_optimizer_narrow_pulse_ode_control",
        "optimizer_recovery",
        f"2_fixtures_80pt_N_ode_otherErr={max_n_other_abs:.4e}",
        str(root_seed),
        0.0,
        max_n_tau_rel,
        float(gates["rich_grid_noiseless_tau_rel_err_max"]),
        "relative_tau_err",
        passed_v15,
        time.perf_counter() - t0,
    )

    # V16: Truth outside restricted test interval -> boundary flag & elevated residual detection
    t0 = time.perf_counter()
    p_out = fx_rec[1]["params"]  # f=0.62, tau=42 ms
    y_out = reference_signal_grid(p_out, rich_grid, n_u=96)
    restricted_bounds = BoundsSpec(f=(0.05, 0.95), Dn=(0.5, 3.5), De=(0.2, 2.5), tau_ms=(1.0, 18.0))
    st_out = generate_shared_multistarts(root_seed, "REC_01_restricted", "oob_tau", 12, stage="gate_opt")
    fit_oob = fit_observation_vector(est_fstar_rich, y_out, st_out, restricted_bounds, compute_profile=False)
    oob_detected = bool(fit_oob["at_tau_bound"]) and (float(fit_oob["best_sse"]) > 1e-5)
    record_test(
        "V16_optimizer_out_of_bounds_detection",
        "censoring_detection",
        f"tau_true=42_restricted_[1,18]_at_tau_bound={fit_oob['at_tau_bound']}",
        str(root_seed),
        ">1e-5_SSE_and_tau_bound_flag",
        float(fit_oob["best_sse"]),
        1e-5,
        "SSE",
        oob_detected,
        time.perf_counter() - t0,
    )

    # V17: Identical reruns <= 1e-10, exact seed assignments under reversed task order, corrupted shard rejection
    t0 = time.perf_counter()
    s_run1 = est_fstar.evaluate(fx_int[0]["params"])
    s_run2 = est_fstar.evaluate(fx_int[0]["params"])
    rerun_diff = float(np.max(np.abs(s_run1 - s_run2)))

    # Reversed task order check
    fwd_obs = {}
    for cid in ("CASE_A", "CASE_B", "CASE_C"):
        y_m, _ = generate_paired_observations_for_truth(root_seed, cid, s_run1[:16], (50.0,), 4, stage="order_test")
        st_m = generate_shared_multistarts(root_seed, cid, "snr50_d00", 12, stage="order_test")
        fwd_obs[cid] = (y_m, st_m)
    rev_diff = 0.0
    for cid in ("CASE_C", "CASE_B", "CASE_A"):
        y_m, _ = generate_paired_observations_for_truth(root_seed, cid, s_run1[:16], (50.0,), 4, stage="order_test")
        st_m = generate_shared_multistarts(root_seed, cid, "snr50_d00", 12, stage="order_test")
        rev_diff = max(rev_diff, float(np.max(np.abs(y_m - fwd_obs[cid][0]))), float(np.max(np.abs(st_m - fwd_obs[cid][1]))))

    # Corrupted shard rejection check
    tmp_corrupt_dir = project_root / "gate" / "tmp_corrupt_check"
    if tmp_corrupt_dir.exists():
        shutil.rmtree(tmp_corrupt_dir)
    tmp_corrupt_dir.mkdir(parents=True, exist_ok=True)
    tiny_cfg = copy.deepcopy(cfg)
    tiny_cfg["noise_design"]["n_draws_per_snr"] = 1
    tiny_cfg["optimization"]["n_starts_primary"] = 2
    ref_tiny = prepare_reference_signals_for_truth(
        tiny_cfg, fx_int[0]["params"], include_mixture=False, train_grid=train_grid, holdout_grid=holdout_grid
    )
    execute_single_truth_shard(
        cfg=tiny_cfg,
        fstar_choice=sel,
        truth_idx=99,
        ref_signals=ref_tiny,
        out_dir=tmp_corrupt_dir,
        include_audit_stress=False,
    )
    ok_clean, _ = verify_single_shard(tmp_corrupt_dir, 99, tiny_cfg)
    # Tamper with NPZ payload by rewriting one entry inside the zip archive
    npz_file = tmp_corrupt_dir / "shard_T099.npz"
    with np.load(npz_file) as orig_npz:
        tampered = {k: orig_npz[k].copy() for k in orig_npz.files}
    tampered["primary__y_obs"][0, 0] += 0.12345
    np.savez_compressed(npz_file, **tampered)
    ok_corrupt, corrupt_msg = verify_single_shard(tmp_corrupt_dir, 99, tiny_cfg)
    shutil.rmtree(tmp_corrupt_dir)

    passed_v17 = (
        rerun_diff <= float(gates["deterministic_rerun_tol"])
        and rev_diff == 0.0
        and ok_clean
        and (not ok_corrupt)
        and ("SHA-256 mismatch" in corrupt_msg)
    )
    record_test(
        "V17_reproducibility_seed_order_and_corruption",
        "integrity_determinism",
        f"rerun_diff={rerun_diff:.1e}_rev_order_diff={rev_diff:.1e}_corrupt_rejected={not ok_corrupt}",
        str(root_seed),
        0.0,
        max(rerun_diff, rev_diff),
        float(gates["deterministic_rerun_tol"]),
        "dimensionless",
        passed_v17,
        time.perf_counter() - t0,
    )

    all_passed = all(r["pass_fail"] == "PASS" for r in rows)
    fieldnames = [
        "test_id",
        "stage",
        "inputs",
        "seed",
        "expected_value",
        "observed_value",
        "tolerance",
        "units",
        "pass_fail",
        "runtime_s",
        "artifact_path",
    ]
    atomic_write_csv(project_root / "gate" / "verification.csv", rows, fieldnames)
    summary = {
        "study": cfg["study"],
        "verified_at_utc": utc_now_iso(),
        "total_tests": len(rows),
        "passed_tests": sum(1 for r in rows if r["pass_fail"] == "PASS"),
        "failed_tests": sum(1 for r in rows if r["pass_fail"] != "PASS"),
        "all_passed": all_passed,
        "selected_fstar": sel,
        "tests": rows,
    }
    atomic_write_json(project_root / "gate" / "verification.json", summary)
    return summary


def run_profile_and_sign_gate(project_root: Path) -> dict[str, Any]:
    """Profile paired noise vector (2, 12, 48 starts) + >=3 repeats of representative shard after warmup, then sign GO/NO-GO."""
    cfg = load_config(project_root)
    ver_path = project_root / "gate" / "verification.json"
    if not ver_path.exists():
        ver_summary = run_verification_suite(project_root)
    else:
        import json as _json

        with open(ver_path, "r", encoding="utf-8") as f:
            ver_summary = _json.load(f)

    sel = ver_summary["selected_fstar"]
    if sel is None:
        raise RuntimeError("Fstar calibration did not select a valid solver.")

    root_seed = int(cfg["root_seed"])
    train_grid = get_train_grid(cfg)
    holdout_grid = get_holdout_grid(cfg)
    bounds_primary = BoundsSpec.from_dict(cfg["optimization"]["bounds_primary"])
    arm_specs = make_standard_arm_specs(
        sel["scheme"], int(sel["ramp_intervals"]), n_orientation_nodes=int(sel["n_orientation_nodes"])
    )
    est_train = {k: PreparedEstimator(train_grid, sp) for k, sp in arm_specs.items()}
    est_hold = {k: PreparedEstimator(holdout_grid, sp) for k, sp in arm_specs.items()}

    # Use a hand-set non-production interior fixture for profiling so zero production cases run before GO
    fx_prof = get_verification_fixtures()["interior"][5]["params"]
    ref_prof = prepare_reference_signals_for_truth(
        cfg, fx_prof, include_mixture=True, train_grid=train_grid, holdout_grid=holdout_grid
    )
    y_mat, v_meta = generate_paired_observations_for_truth(
        root_seed, "PROF_FIXTURE", ref_prof["train_signal"], (50.0, 100.0), 16, stage="gate_profile"
    )
    y_one = y_mat[1]  # first SNR=50 draw

    single_vector_profiles: dict[str, Any] = {}
    for n_st in (2, 12, 48):
        starts_z = generate_shared_multistarts(root_seed, "PROF_FIXTURE", f"v1_st{n_st}", n_st, stage="gate_profile")
        arm_stats = {}
        for arm in cfg["estimators"]["arms_primary"]:
            t0 = time.perf_counter()
            res = fit_observation_vector(
                estimator_train=est_train[arm],
                y_obs=y_one,
                starts_z=starts_z,
                bounds=bounds_primary,
                sigma=0.02,
                estimator_holdout=est_hold[arm],
                compute_profile=(n_st == 12),
            )
            dt = time.perf_counter() - t0
            arm_stats[arm] = {
                "elapsed_s": round(float(dt), 6),
                "total_nfev": int(res["total_nfev"]),
                "total_njev": int(res["total_njev"]),
                "nfev_per_start": round(float(res["total_nfev"]) / n_st, 2),
                "n_converged_starts": int(res["n_converged_starts"]),
            }
        single_vector_profiles[f"starts_{n_st}"] = arm_stats

    # Representative primary shard benchmark: 1 warmup + 3 timed repeats (full 33 vectors x 4 arms x 12 starts + profiles)
    bench_dir = project_root / "gate" / "tmp_shard_benchmark"
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    bench_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    peak_rss_bytes = proc.memory_info().rss

    # Warmup run
    _ = execute_single_truth_shard(
        cfg=cfg,
        fstar_choice=sel,
        truth_idx=900,
        ref_signals=ref_prof,
        out_dir=bench_dir,
        include_audit_stress=False,
    )
    peak_rss_bytes = max(peak_rss_bytes, proc.memory_info().rss)

    shard_times: list[float] = []
    shard_bytes_list: list[int] = []
    for rep in range(3):
        meta_rep = execute_single_truth_shard(
            cfg=cfg,
            fstar_choice=sel,
            truth_idx=901 + rep,
            ref_signals=ref_prof,
            out_dir=bench_dir,
            include_audit_stress=False,
        )
        shard_times.append(float(meta_rep["elapsed_seconds"]))
        shard_bytes_list.append(int(meta_rep["npz_bytes"]))
        peak_rss_bytes = max(peak_rss_bytes, int(meta_rep["rss_end_bytes"]), proc.memory_info().rss)

    # Also time reference DOP853 generation for one truth (train + holdout)
    t_ref0 = time.perf_counter()
    _ = prepare_reference_signals_for_truth(
        cfg, fx_prof, include_mixture=False, train_grid=train_grid, holdout_grid=holdout_grid
    )
    ref_gen_s = float(time.perf_counter() - t_ref0)

    shutil.rmtree(bench_dir)

    median_primary_shard_s = float(np.median(shard_times))
    worst_primary_shard_s = float(np.max(shard_times))
    bytes_per_primary_shard = int(np.median(shard_bytes_list))

    # Project full 128-shard study workload conservatively:
    # Each primary shard runs 132 arm fits x 12 starts = 1,584 starts (+132 profiles) + ref_gen_s.
    # Each of the 16 audit shards ALSO runs:
    # - 48-start stress (4x primary starts)
    # - expanded bounds (1x primary starts)
    # - 70:30 mixture (1x primary starts + extra ref_gen_s)
    # - N_eff (0.25x primary starts)
    # - duplicate Fstar SNR=50 (16/132 ~= 0.12x primary starts)
    # Total audit shard multiplier ~= 1 + 4 + 1 + 1 + 0.25 + 0.15 = 7.4x primary shard!
    audit_multiplier = 7.5
    est_audit_shard_median_s = audit_multiplier * median_primary_shard_s + 2.0 * ref_gen_s
    est_audit_shard_worst_s = audit_multiplier * worst_primary_shard_s + 2.0 * ref_gen_s

    total_serial_median_s = 112.0 * (median_primary_shard_s + ref_gen_s) + 16.0 * est_audit_shard_median_s
    total_serial_worst_s = 112.0 * (worst_primary_shard_s + ref_gen_s) + 16.0 * est_audit_shard_worst_s

    profile_payload = {
        "profiled_at_utc": utc_now_iso(),
        "selected_fstar": sel,
        "single_paired_vector_snr50": single_vector_profiles,
        "reference_generation_seconds_per_truth": round(ref_gen_s, 4),
        "primary_shard_benchmark_3_repeats_after_warmup": {
            "repeat_elapsed_seconds": [round(x, 4) for x in shard_times],
            "median_elapsed_seconds": round(median_primary_shard_s, 4),
            "worst_elapsed_seconds": round(worst_primary_shard_s, 4),
            "peak_resident_memory_bytes": int(peak_rss_bytes),
            "peak_resident_memory_mb": round(peak_rss_bytes / (1024.0 * 1024.0), 2),
            "compressed_bytes_per_primary_shard": bytes_per_primary_shard,
        },
        "production_workload_projection": {
            "n_total_shards": 128,
            "n_primary_only_shards": 112,
            "n_audit_plus_primary_shards": 16,
            "audit_shard_multiplier_conservative": audit_multiplier,
            "projected_audit_shard_worst_seconds": round(est_audit_shard_worst_s, 2),
            "projected_total_serial_core_hours_median": round(total_serial_median_s / 3600.0, 4),
            "projected_total_serial_core_hours_conservative_worst": round(total_serial_worst_s / 3600.0, 4),
            "projected_total_raw_storage_mb": round(
                (112 * bytes_per_primary_shard + 16 * bytes_per_primary_shard * 7.5) / (1024.0 * 1024.0), 2
            ),
            "recommended_sol_array_layout": {
                "sharding": "128 Slurm array tasks (1 truth ID per task, keeping all arms paired)",
                "cpus_per_task": 1,
                "mem_per_task": "4G",
                "recommended_walltime_with_4x_headroom_htc": f"0-{max(1, min(4, int(np.ceil(4.0 * est_audit_shard_worst_s / 3600.0)))):02d}:00:00",
                "fits_within_htc_4h_limit": bool(4.0 * est_audit_shard_worst_s < 4.0 * 3600.0),
            },
        },
    }
    atomic_write_json(project_root / "gate" / "profile.json", profile_payload)

    # Automated GO / NO-GO sign-off tied to hashes
    code_hashes = sha256_tree(list(iter_project_code_files(project_root)), project_root)
    code_manifest_sha = combined_manifest_sha256(code_hashes)
    cfg_sha = sha256_file(project_root / "config" / "config.json")
    prereg_sha = sha256_file(project_root / "prereg.md")
    env_sha = sha256_file(project_root / "environment" / "environment.json")
    ver_sha = sha256_file(project_root / "gate" / "verification.json")
    prof_sha = sha256_file(project_root / "gate" / "profile.json")

    mem_ok = (peak_rss_bytes / (1024.0 ** 3)) <= 4.0
    decision = "GO" if (ver_summary.get("all_passed", False) and mem_ok) else "NO-GO"

    gate_record = {
        "study": cfg["study"],
        "decision": decision,
        "signed_at_utc": utc_now_iso(),
        "all_verification_tests_passed": bool(ver_summary.get("all_passed", False)),
        "passed_tests": int(ver_summary.get("passed_tests", 0)),
        "total_tests": int(ver_summary.get("total_tests", 0)),
        "peak_ram_under_4gb": bool(mem_ok),
        "selected_fstar": sel,
        "config_sha256": cfg_sha,
        "prereg_sha256": prereg_sha,
        "environment_sha256": env_sha,
        "verification_sha256": ver_sha,
        "profile_sha256": prof_sha,
        "code_manifest_sha256": code_manifest_sha,
        "code_file_hashes": code_hashes,
        "sol_status": "BLOCKED-SOL",
        "sol_block_record": "sol/BLOCKED_SOL.json",
    }
    out_file = project_root / "gate" / ("GO.json" if decision == "GO" else "NOGO.json")
    atomic_write_json(out_file, gate_record)
    return {"verification": ver_summary, "profile": profile_payload, "gate_record": gate_record}
