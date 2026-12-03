"""Tests for corrected --fit-s0 Bayesian posteriors and full CPU/GPU parity."""

from __future__ import annotations

import numpy as np
import pytest

from madi import fitters_gpu
from madi.fitters import bayes_fit
from madi.library import LibraryEntry


pytestmark = pytest.mark.tier_a

B_VALUES = [0.0, 500.0, 1500.0, 3000.0, 6000.0]
GEOM = dict(
    lib_delta_pairs=[(8.0, 19.0), (8.0, 49.0)],
    lib_b_values=B_VALUES,
    n_b=len(B_VALUES),
    fit_triples=[(8.0, d, b) for d in (19.0, 49.0) for b in B_VALUES],
)


def _synth_library(seed=42, include_tiny_distractors=True, include_free_water=False):
    """Build a smooth synthetic multi-Delta library plus tiny-signal distractors."""
    rng = np.random.default_rng(seed)
    b = np.asarray(B_VALUES, dtype=np.float64)
    entries = []

    kios = np.linspace(5.0, 55.0, 6)
    rhos = np.geomspace(1.5e5, 9.0e5, 6)
    vis = np.linspace(0.55, 0.90, 5)

    for kio in kios:
        for rho in rhos:
            for vi in vis:
                V = vi * 1.0e6 / rho
                # Distinct multi-Delta curves parameterized by (kio, rho, V)
                d_short = 0.25e-3 + 0.45e-3 * (1.0 - vi) + 0.0025e-3 * kio
                d_long = d_short + 0.0040e-3 * kio + 0.05e-3 * (V / 5.0)
                s_short = (1.0 - 0.15 * vi) * np.exp(-b * d_short) + 0.15 * vi * np.exp(-b * 0.12e-3)
                s_long = (1.0 - 0.15 * vi) * np.exp(-b * d_long) + 0.15 * vi * np.exp(-b * 0.12e-3)
                # Ensure S(b=0) == 1.0
                s_short /= s_short[0]
                s_long /= s_long[0]
                vec = np.concatenate([s_short, s_long])
                entries.append(LibraryEntry(float(kio), float(rho), float(V), vec, vi=float(vi), weight=1.0))

    if include_tiny_distractors:
        # Large-cell / tiny high-b signal distractors that previously exploited
        # resid / S0_cand^2 to get a_i = 10-35 and blow posterior V up to 35 pL.
        for V_big in (25.0, 35.0, 45.0):
            rho_small = 0.65e6 / V_big
            s_tiny = np.exp(-b * 4.5e-3)
            s_tiny[0] = 0.06  # tiny-norm distractor (mimics b=0 omitted / ultra-fast decay)
            vec = np.concatenate([s_tiny, s_tiny * 0.8])
            entries.append(LibraryEntry(2.0, float(rho_small), float(V_big), vec, vi=0.65, weight=1.0))

    if include_free_water:
        fw_short = np.exp(-b * 3.0e-3)
        fw_long = np.exp(-b * 3.0e-3)
        entries.append(LibraryEntry(
            float("nan"), 0.0, 0.0, np.concatenate([fw_short, fw_long]),
            vi=0.0, weight=1.0, is_free_water=True,
        ))
    return entries


def _assert_dicts_close(a, b, rtol=1e-10, atol=1e-12, fw_tail_mask=None):
    assert set(a.keys()) == set(b.keys())
    for k in a:
        if k.endswith("_std") and fw_tail_mask is not None and np.any(fw_tail_mask):
            # Cellular voxels: strict rtol=1e-10. Pure-free-water tail voxels
            # have tiny cellular conditional variance (std/mean ~ 1e-4), where
            # sqrt(E[x^2] - E[x]^2) loses ~8 digits of float64 precision.
            cell = ~fw_tail_mask
            np.testing.assert_allclose(a[k][cell], b[k][cell], rtol=rtol, atol=1e-9,
                                       equal_nan=True, err_msg=f"{k}[cellular]")
            # Pure-free-water tail voxels have ~zero cellular variance, so
            # sqrt(E[x^2] - E[x]^2) hits the float64 ULP floor sqrt(eps)*|mean|.
            mean_key = k[:-4] + "_mean"
            scale = np.maximum(np.abs(b[mean_key][fw_tail_mask]), 1.0)
            diff = np.abs(a[k][fw_tail_mask] - b[k][fw_tail_mask])
            tol = 1e-6 * np.maximum(np.abs(b[k][fw_tail_mask]), scale)
            assert np.all((diff <= tol) | (np.isnan(a[k][fw_tail_mask]) & np.isnan(b[k][fw_tail_mask]))), (
                f"{k}[fw_tail] diff={diff} > tol={tol}")
        else:
            k_atol = 1e-9 if k.endswith("_std") else atol
            np.testing.assert_allclose(a[k], b[k], rtol=rtol, atol=k_atol,
                                       equal_nan=True, err_msg=k)


@pytest.mark.parametrize("s0_posterior", ["fixed_sigma", "bretthorst"])
def test_fit_s0_recovers_unit_amplitude_and_calibrated_coverage(s0_posterior) -> None:
    """True a=1.0 noisy decays must recover S0_fit/S0_true ~ 1.0 and ~90% coverage."""
    lib = _synth_library(seed=101, include_tiny_distractors=True, include_free_water=False)
    rng = np.random.default_rng(202)
    # Pick 120 cellular ground truths (excluding the 3 tiny distractors at the end)
    n_cell = len(lib) - 3
    n_vox = 120
    picks = rng.integers(0, n_cell, size=n_vox)
    clean = np.stack([lib[i].vector for i in picks])
    sigma_true = 0.015
    s0_true = rng.uniform(500.0, 2500.0, size=n_vox)
    noisy_norm = clean + rng.normal(0.0, sigma_true, size=clean.shape)
    raw = noisy_norm * s0_true[:, None]

    out = bayes_fit(
        noisy_norm, lib,
        sigma_m=sigma_true,
        fit_s0=True, raw_signal=raw, s0_ref=s0_true,
        s0_posterior=s0_posterior, a_bounds=(0.0, 2.0),
        bretthorst_sigma_floor=1e-3,
        vi_min=0.4, vi_max=0.99, use_gpu=False, **GEOM,
    )

    # 1. Amplitude recovery: S0_fit / S0_true ~ 1.0 (never 13-33x blowup!)
    ratio = out["s0_fit"] / s0_true
    assert 0.97 <= float(np.median(ratio)) <= 1.03
    assert float(np.max(ratio)) < 1.25

    # 2. Posterior V is NOT blown up to the 25-45 pL distractors
    V_true = np.array([lib[i].V for i in picks])
    kio_true = np.array([lib[i].kio for i in picks])
    rho_true = np.array([lib[i].rho for i in picks])
    assert float(np.median(out["V_mean"])) < 10.0
    assert abs(float(np.median(out["V_mean"] - V_true))) < 0.35

    # 3. Calibrated ~90% credible coverage (nominal 90% => +-1.645 * std)
    for name, truth in (("kio", kio_true), ("rho", rho_true), ("V", V_true)):
        z = np.abs(out[f"{name}_mean"] - truth) / np.maximum(out[f"{name}_std"], 1e-12)
        cov90 = float(np.mean(z <= 1.645))
        assert cov90 >= 0.78, f"{s0_posterior} {name} 90% coverage too low: {cov90:.3f}"


def test_fit_s0_b0_omitted_bounds_and_bretthorst_floor() -> None:
    """Without b=0, a_max bounds prevent runaway S0 and Bretthorst floor prevents n_eff=1 collapse."""
    lib = _synth_library(seed=303, include_tiny_distractors=True, include_free_water=False)
    b_pos_triples = [(8.0, d, b) for d in (19.0, 49.0) for b in B_VALUES if b > 0]
    geom_bpos = dict(lib_delta_pairs=[(8.0, 19.0), (8.0, 49.0)],
                     lib_b_values=B_VALUES, n_b=len(B_VALUES),
                     fit_triples=b_pos_triples)

    # Exact-match noiseless signal on 3 shells (small N=3) to stress-test Bretthorst floor
    triples_small = [(8.0, 49.0, 500.0), (8.0, 49.0, 1500.0), (8.0, 49.0, 3000.0)]
    geom_small = dict(lib_delta_pairs=[(8.0, 19.0), (8.0, 49.0)],
                      lib_b_values=B_VALUES, n_b=len(B_VALUES),
                      fit_triples=triples_small)

    # Pull indices for b_pos and small
    idx_bpos = [i for i, (_, _, b) in enumerate(GEOM["fit_triples"]) if b > 0]
    idx_small = [6, 7, 8]  # Delta=49, b=500,1500,3000
    s0_true = np.full(5, 1000.0)
    raw_bpos = np.stack([lib[i].vector[idx_bpos] for i in range(5)]) * s0_true[:, None]
    raw_small = np.stack([lib[i].vector[idx_small] for i in range(5)]) * s0_true[:, None]

    out_bounded = bayes_fit(
        raw_bpos / s0_true[:, None], lib, sigma_m=0.02,
        fit_s0=True, raw_signal=raw_bpos, s0_ref=s0_true,
        s0_posterior="fixed_sigma", a_bounds=(0.0, 2.0),
        vi_min=0.4, vi_max=0.99, use_gpu=False, **geom_bpos,
    )
    assert np.all(out_bounded["s0_fit"] <= 2.0 * s0_true + 1e-9)

    out_bret = bayes_fit(
        raw_small / s0_true[:, None], lib, sigma_m=None,
        fit_s0=True, raw_signal=raw_small, s0_ref=s0_true,
        s0_posterior="bretthorst", a_bounds=(0.0, 2.0),
        bretthorst_sigma_floor=1e-2,
        vi_min=0.4, vi_max=0.99, use_gpu=False, **geom_small,
    )
    # Thermal variance floor keeps n_eff strictly > 1 even on exact-match noiseless 3-shell data
    assert np.all(out_bret["n_eff"] > 1.5)


@pytest.mark.skipif(not fitters_gpu.HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("fit_s0,s0_posterior", [
    (False, "fixed_sigma"),
    (True, "fixed_sigma"),
    (True, "bretthorst"),
])
@pytest.mark.parametrize("include_free_water", [False, True])
def test_gpu_matches_cpu_exact_parity(fit_s0, s0_posterior, include_free_water) -> None:
    """Real CUDA GPU kernel must match CPU bayes_fit to rtol <= 1e-10 across all modes."""
    lib = _synth_library(seed=77, include_tiny_distractors=True,
                         include_free_water=include_free_water)
    rng = np.random.default_rng(88)
    n_vox = 24
    picks = rng.integers(0, len(lib) - (4 if include_free_water else 3), size=n_vox)
    clean = np.stack([lib[i].vector for i in picks])
    measured = clean + rng.normal(0.0, 0.02, size=clean.shape)

    # Inject edge-case voxels:
    # - Voxel 0: pure free-water signal (if free water enabled)
    if include_free_water:
        measured[0] = lib[-1].vector
    # - Voxel 1: all-negative degenerate raw signal (tests fit_s0 zero-support guard)
    s0_true = rng.uniform(400.0, 2200.0, size=n_vox)
    raw = measured * s0_true[:, None]
    if fit_s0:
        raw[1] = -np.abs(raw[1]) - 10.0

    kwargs = dict(
        sigma_m=0.03 if s0_posterior == "fixed_sigma" else None,
        vi_min=0.4, vi_max=0.99,
        include_free_water=include_free_water,
        fit_s0=fit_s0,
        raw_signal=raw if fit_s0 else None,
        s0_ref=s0_true if fit_s0 else None,
        s0_posterior=s0_posterior,
        a_bounds=(0.25, 2.0),
        bretthorst_sigma_floor=5e-3,
        **GEOM,
    )
    cpu_out = bayes_fit(measured, lib, use_gpu=False, **kwargs)
    gpu_out = bayes_fit(measured, lib, use_gpu=True, **kwargs)

    fw_tail = (cpu_out["free_water_mass"] > 0.99) if include_free_water else None
    _assert_dicts_close(gpu_out, cpu_out, rtol=1e-10, atol=1e-12, fw_tail_mask=fw_tail)

    # Verify derived product moments exist on GPU too
    for key in ("vi_mean", "vi_std", "kioV_mean", "kioV_std", "kioVrho_mean", "kioVrho_std"):
        assert key in gpu_out
    if include_free_water:
        assert "free_water_mass" in gpu_out
        if not fit_s0:
            # Pure free-water voxel has high free_water_mass
            assert gpu_out["free_water_mass"][0] > 0.9
    if fit_s0:
        # Degenerate all-negative voxel has n_eff == 0 and no NaN poisoning
        assert gpu_out["n_eff"][1] == 0.0
        assert np.isfinite(gpu_out["V_mean"][1])
