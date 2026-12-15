"""Unit tests for the CDMD estimator audit (synthetic inputs only; no subject data read)."""
import sys
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
sys.path.insert(0, str(STUDY))
import audit_core as AC  # noqa: E402


def _box_region(shape=(20, 20, 20)):
    x, y, z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    keep = ((x - 10) ** 2 + (y - 10) ** 2 + (z - 10) ** 2) < 64
    return np.flatnonzero(keep.ravel()), shape


def test_config_frozen_estimator():
    cfg = AC.load_config()
    est = cfg["estimator"]
    assert est["sigma_m"] == 0.010934 and est["vi_min"] == 0.40 and est["vi_max"] == 0.99
    assert est["include_free_water"] is False and est["trust_floor"] is None
    assert cfg["primary_arms"] == ["A1_D19", "A2_D49"]
    assert cfg["step1"]["pilot_n"] == 256
    assert "hippocampus" not in cfg["regions"]


def test_stratified_order_is_permutation_and_deterministic():
    ras, shape = _box_region()
    o1, o2 = AC.stratified_order(ras, shape), AC.stratified_order(ras.copy(), shape)
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(np.sort(o1), np.arange(len(ras)))


def test_stratified_prefix_is_balanced_across_strata():
    ras, shape = _box_region()
    order = AC.stratified_order(ras, shape)
    x, y, z = np.unravel_index(ras[order[:256]], shape)
    xs, ys = x >= np.median(np.unravel_index(ras, shape)[0]), y >= np.median(np.unravel_index(ras, shape)[1])
    counts = np.bincount(xs.astype(int) * 2 + ys.astype(int), minlength=4)
    assert counts.min() == counts.max() == 64


def test_stratified_order_nested():
    ras, shape = _box_region()
    order = AC.stratified_order(ras, shape)
    assert set(order[:256]) <= set(order[:1024])


def test_posterior_matches_prior_explainer():
    import prior_explainer as PE
    rng = np.random.default_rng(1)
    L = rng.uniform(0.05, 0.6, (500, 3))
    q = rng.uniform(0.1, 1, 500)
    m = L[rng.integers(0, 500, 40)] + rng.normal(0, 0.01, (40, 3))
    np.testing.assert_allclose(AC.posterior_weights(m, L, q, PE.SIGMA_M), PE.posterior(m, L, q), rtol=0, atol=0)


def test_pair_statistics():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert AC.opposite_pairs(x, x) == (0, 6, 0)
    assert AC.opposite_pairs(x, -x) == (6, 6, 0)
    s = AC.repeat_scale(np.zeros(4), np.array([1.0, -1.0, 1.0, -1.0]))
    assert s["mean_shift"] == 0 and s["s_w"] == pytest.approx(np.sqrt(4 / 8))
    assert s["margin"] == pytest.approx(1.96 * np.sqrt(2) * np.sqrt(0.5))


def test_interventions_act_as_specified():
    import run_step2 as S2
    m = np.full((2, 3), 0.5)
    ivs = dict(S2.interventions(3))
    assert len(ivs) == 1 + 3 * 4 + 2 + 2
    np.testing.assert_array_equal(ivs["reference"](m), m)
    np.testing.assert_allclose(ivs["shell1_add+0.001"](m), [[0.5, 0.501, 0.5]] * 2)
    np.testing.assert_allclose(ivs["shell2_frac-0.01"](m), [[0.5, 0.5, 0.495]] * 2)
    np.testing.assert_allclose(ivs["baseline_frac+0.01"](m), m / 1.01)
    np.testing.assert_allclose(ivs["allshell_add-0.001"](m), m - 0.001)
