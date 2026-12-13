"""Independent pytest unit suite for B_solver_audit physics, analytic Frechet derivatives, and gate rules."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bsolver.design import build_grid_from_pairs, generate_frozen_sobol_truths, get_train_grid  # noqa: E402
from bsolver.estimators import EstimatorSpec, PreparedEstimator  # noqa: E402
from bsolver.inference import BoundsSpec, fit_observation_vector  # noqa: E402
from bsolver.physics_ref import (  # noqa: E402
    analytic_equal_scalar_diffusivity_grid,
    analytic_zero_exchange_grid,
    build_exchange_matrix,
    numerical_b_closure,
    reference_first_ramp_state,
    reference_signal_grid,
)
from bsolver.util import load_config  # noqa: E402


def test_frozen_sobol_hash_and_ranges():
    cfg = load_config(PROJECT_ROOT)
    arr, tids, quarts = generate_frozen_sobol_truths(cfg)
    assert arr.shape == (128, 4)
    assert len(tids) == 128 and tids[0] == "T000" and tids[-1] == "T127"
    assert [int(np.sum(quarts == q)) for q in range(4)] == [32, 32, 32, 32]
    assert np.all((arr[:, 0] >= 0.22) & (arr[:, 0] <= 0.78))
    assert np.all((arr[:, 1] >= 1.2) & (arr[:, 1] <= 2.9))
    assert np.all((arr[:, 2] >= 0.45) & (arr[:, 2] <= 1.8))
    assert np.all((arr[:, 3] >= 5.0) & (arr[:, 3] <= 120.0))


def test_frozen_truths_tolerate_ulp_drift_but_reject_design_change(monkeypatch):
    """r02: a 1-ULP libm difference (as seen on Linux/Sol) must not change the truths; a real design change must fail."""
    import bsolver.design as design

    cfg = load_config(PROJECT_ROOT)
    frozen, _, _ = generate_frozen_sobol_truths(cfg)
    real_exp = np.exp
    monkeypatch.setattr(design.np, "exp", lambda x: np.nextafter(real_exp(x), np.inf))
    drifted, _, _ = generate_frozen_sobol_truths(cfg)
    assert drifted.tobytes() == frozen.tobytes()
    monkeypatch.setattr(design.np, "exp", real_exp)

    bad = copy.deepcopy(cfg)
    bad["truth_design"]["ranges"]["tau_ms_log_uniform"] = [5.0, 121.0]
    with pytest.raises(RuntimeError, match="disagrees with frozen truths"):
        generate_frozen_sobol_truths(bad)


def test_conservation_closure_and_analytic_limits():
    cfg = load_config(PROJECT_ROOT)
    grid = get_train_grid(cfg)
    params = np.array([0.35, 2.3, 0.85, 18.0], dtype=np.float64)

    p, Q = build_exchange_matrix(params[0], params[3])
    assert np.max(np.abs(Q.sum(axis=0))) < 1e-15
    assert np.max(np.abs(Q @ p)) < 1e-15

    for i in range(grid.size):
        b_int = numerical_b_closure(float(grid.Delta_ms[i]), float(grid.delta_ms[i]), float(grid.b_ms_um2[i]))
        assert abs(b_int - float(grid.b_ms_um2[i])) < 1e-13

    # Zero-exchange check
    s_ana_k0 = analytic_zero_exchange_grid(params[0], params[1], params[2], grid.b_ms_um2)
    s_ref_k0 = reference_signal_grid(params, grid, n_u=96, zero_exchange=True)
    est_cf4_k0 = PreparedEstimator(
        grid, EstimatorSpec(name="cf4_k0", scheme="cf4", ramp_intervals=4, n_orientation_nodes=32, zero_exchange=True)
    )
    assert np.max(np.abs(s_ref_k0 - s_ana_k0)) < 1e-10
    assert np.max(np.abs(est_cf4_k0.evaluate(params) - s_ana_k0)) < 1e-10

    # Equal scalar D check
    s_ana_eq = analytic_equal_scalar_diffusivity_grid(1.6, grid.b_ms_um2)
    est_cf4_eq = PreparedEstimator(
        grid, EstimatorSpec(name="cf4_eq", scheme="cf4", ramp_intervals=4, n_orientation_nodes=32, equal_scalar_D=1.6)
    )
    assert np.max(np.abs(est_cf4_eq.evaluate(params) - s_ana_eq)) < 1e-11


def test_analytic_frechet_jacobian_matches_fd_to_1e_9():
    cfg = load_config(PROJECT_ROOT)
    grid = get_train_grid(cfg)
    for spec in (
        EstimatorSpec(name="N", scheme="narrow", ramp_intervals=0, n_orientation_nodes=32),
        EstimatorSpec(name="F2", scheme="pwc", ramp_intervals=2, n_orientation_nodes=32),
        EstimatorSpec(name="CF4_4", scheme="cf4", ramp_intervals=4, n_orientation_nodes=32),
    ):
        est = PreparedEstimator(grid, spec)
        p0 = np.array([0.42, 2.25, 0.90, 22.0], dtype=np.float64)
        _, j_an = est.evaluate(p0, with_jac=True)

        eps = 1e-6
        j_fd = np.empty_like(j_an)
        for col in range(4):
            pp = p0.copy()
            pm = p0.copy()
            if col < 3:
                pp[col] += eps
                pm[col] -= eps
            else:
                pp[3] = p0[3] * np.exp(eps)
                pm[3] = p0[3] * np.exp(-eps)
            j_fd[:, col] = (est.evaluate(pp) - est.evaluate(pm)) / (2.0 * eps)

        assert np.max(np.abs(j_an - j_fd)) < 1e-9


def test_mutants_caught_at_asymmetric_fraction_and_first_ramp():
    grid = build_grid_from_pairs("g", [[19.0, 8.0], [49.0, 8.0]], [1.0, 3.5, 6.0])
    p0 = np.array([0.30, 2.5, 0.75, 10.0], dtype=np.float64)
    s_ref = reference_signal_grid(p0, grid, n_u=96)

    est_ok = PreparedEstimator(grid, EstimatorSpec(name="ok", scheme="cf4", ramp_intervals=8, n_orientation_nodes=32))
    est_ac = PreparedEstimator(
        grid,
        EstimatorSpec(name="ac", scheme="cf4", ramp_intervals=8, n_orientation_nodes=32, transpose_a_c_mutant=True),
    )
    assert np.max(np.abs(est_ok.evaluate(p0) - s_ref)) < 1e-7
    assert np.max(np.abs(est_ac.evaluate(p0) - s_ref)) > 1e-2

    u_nodes = np.linspace(0.1, 0.9, 9)
    m_ref1 = reference_first_ramp_state(p0, 19.0, 8.0, 6.0, u_nodes)
    est_ok16 = PreparedEstimator(grid, EstimatorSpec(name="ok16", scheme="cf4", ramp_intervals=16, n_orientation_nodes=32))
    est_rev = PreparedEstimator(
        grid,
        EstimatorSpec(name="rev", scheme="cf4", ramp_intervals=8, n_orientation_nodes=32, reverse_ramp_mutant=True),
    )
    err_k8 = float(np.max(np.abs(est_ok.evaluate_first_ramp_state(p0, 19.0, 8.0, 6.0, u_nodes) - m_ref1)))
    err_k16 = float(np.max(np.abs(est_ok16.evaluate_first_ramp_state(p0, 19.0, 8.0, 6.0, u_nodes) - m_ref1)))
    assert err_k8 < 1e-6
    assert err_k16 < err_k8 / 12.0  # 4th-order O(h^4) scaling on ramp 1
    assert np.max(np.abs(est_rev.evaluate_first_ramp_state(p0, 19.0, 8.0, 6.0, u_nodes) - m_ref1)) > 1e-3


def test_end_to_end_mini_post_return_pipeline(tmp_path: Path):
    """Smoke-test check + analyze on a 2-truth mini synthetic fixture in an isolated temp folder."""
    from bsolver.analysis import check_production_run
    from bsolver.run import execute_single_truth_shard, prepare_reference_signals_for_truth, verify_single_shard

    cfg = load_config(PROJECT_ROOT)
    mini_cfg = {
        **cfg,
        "noise_design": {**cfg["noise_design"], "n_draws_per_snr": 1},
        "optimization": {**cfg["optimization"], "n_starts_primary": 2, "n_starts_stress_audit": 3},
    }
    fstar_choice = {"label": "cf4_K4_U32", "scheme": "cf4", "ramp_intervals": 4, "n_orientation_nodes": 32}
    tr = get_train_grid(mini_cfg)
    from bsolver.design import get_holdout_grid

    ho = get_holdout_grid(mini_cfg)
    ref_sig = prepare_reference_signals_for_truth(
        mini_cfg, np.array([0.4, 2.2, 0.9, 20.0]), include_mixture=False, train_grid=tr, holdout_grid=ho
    )
    execute_single_truth_shard(mini_cfg, fstar_choice, 16, ref_sig, tmp_path, include_audit_stress=False)
    ok, msg = verify_single_shard(tmp_path, 16, mini_cfg)
    assert ok, msg


def test_sol_packaging_and_control_verify_end_to_end(tmp_path: Path):
    import json
    import shutil
    import subprocess
    import bsolver.report as rep
    from bsolver.util import combined_manifest_sha256, iter_project_code_files, sha256_file, sha256_tree

    # Stage an isolated miniature copy of the study tree to exercise prepare_sol_bundle_and_status + sol/control.py
    for rel_dir in ("src", "tests", "config", "environment", "gate", "sol", "reports"):
        src_d = PROJECT_ROOT / rel_dir
        if src_d.exists():
            shutil.copytree(src_d, tmp_path / rel_dir)
    for rel_file in ("cli.py", "README.md", "prereg.md"):
        shutil.copyfile(PROJECT_ROOT / rel_file, tmp_path / rel_file)

    # Refresh mock GO.json in tmp_path to match current code hashes
    code_hashes = sha256_tree(list(iter_project_code_files(tmp_path)), tmp_path)
    go_path = tmp_path / "gate" / "GO.json"
    go_data = json.loads(go_path.read_text(encoding="utf-8"))
    go_data["code_file_hashes"] = code_hashes
    go_data["code_manifest_sha256"] = combined_manifest_sha256(code_hashes)
    go_data["config_sha256"] = sha256_file(tmp_path / "config" / "config.json")
    go_path.write_text(json.dumps(go_data, indent=2) + "\n", encoding="utf-8")

    out = rep.prepare_sol_bundle_and_status(tmp_path)
    assert (tmp_path / out["study_zip"]).exists()
    assert (tmp_path / "sol" / "HANDOFF.md").exists()
    assert (tmp_path / "status.md").exists()
    assert (tmp_path / "reports" / "status.md").exists()

    for mode in ("verify", "canary-run", "canary"):
        proc = subprocess.run(
            [sys.executable, "sol/control.py", mode],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mode} failed: {proc.stderr}\n{proc.stdout}"
    assert (tmp_path / "raw" / "canary.ok").exists()
