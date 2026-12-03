"""
madi.fitters — pluggable voxel-fitting methods for MADI
=======================================================

The original point-estimate matcher (``match_voxels_batch`` /
``match_voxels_batch_fits0`` in :mod:`madi.library`) picks the single
library entry with the smallest residual per voxel — a maximum-a-posteriori
(MAP) estimate under a flat prior.  This module adds two alternatives that
combine *all* library entries per voxel:

``BayesFitter``
    Soft posterior over the library.  Weight each entry by a Gaussian
    likelihood ``w_i ∝ exp(-||m - s_i||² / (2 σ_m²))``, then report the
    posterior mean and standard deviation of each parameter.

``AMICOFitter``
    AMICO-style constrained regression.  Solve
    ``x* = argmin_{x≥0} ||D x - m||² + λ₁||x||₁ + λ₂||x||²``, normalize the
    weights, and report weighted parameter means / stds plus an effective
    number of atoms ``n_eff = 1/Σ w_i²``.

All three share the same candidate-filtering / (Δ,b)-subsetting logic
(``_build_candidate_lib_matrix`` in :mod:`madi.library`) and the same
free-S₀ semantics as the MAP matcher, so their outputs are directly
comparable.  See ``docs/fitting_methods.md`` for the math and guidance.

``calibrate_sigma_m``
    Picks σ_m for ``bayes_fit`` by target ``n_eff`` instead of by noise
    level, bisecting on a voxel subsample. Needed because the fixed-S₀ and
    free-S₀ (``fit_s0=True``) residuals are on different scales (S₀ fitted
    per candidate absorbs the dominant mismatch term in the latter), so the
    same σ_m does not give comparable posterior sharpness in both — see
    ``docs/fitting_methods.md`` § "σ_m calibration".

The fitters return ``dict``s of flat per-voxel maps so that
``scripts/fit_data.py`` can dispatch on ``--method`` and write whichever
maps a given method produces.
"""

from __future__ import annotations

import time
import warnings
from typing import Optional

import numpy as np

from .library import _build_candidate_lib_matrix, _voxel_slices
from . import fitters_gpu


# Default residual-noise std on the normalized signal, used when the user
# gives neither --sigma-m nor enough info to auto-estimate it.  2% of the
# S/S0 signal is a deliberately rough placeholder.
DEFAULT_SIGMA_M = 0.02

# Default elastic-net penalties for AMICO: pure ridge (no L1) with a light
# L2 shrinkage.  Chosen to be a gentle, well-conditioned starting point.
DEFAULT_LAMBDA1 = 0.0
DEFAULT_LAMBDA2 = 0.01


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _weighted_moments(w, vals):
    """Weighted mean and std of per-atom values ``vals`` under weights ``w``.

    Atoms with a non-finite value (the free-water atom's undefined k_io, and
    every quantity built from it) are left out of that quantity's moments and
    the remaining weights are renormalised per voxel, so the result is the
    mean *conditional on the cellular component*.  A voxel whose entire
    posterior mass sits on such atoms gets NaN rather than a false zero.  With
    all-finite ``vals`` this is exactly ``w @ vals``.
    """
    ok = np.isfinite(vals)
    if ok.all():
        mean = w @ vals
        mean2 = w @ (vals ** 2)
    else:
        wc, v = w[:, ok], vals[ok]
        mass = wc.sum(axis=1)
        undefined = (mass <= 0.0) & (w.sum(axis=1) > 0.0)
        safe = np.where(mass > 0.0, mass, 1.0)
        mean = np.where(undefined, np.nan, (wc @ v) / safe)
        mean2 = np.where(undefined, np.nan, (wc @ (v ** 2)) / safe)
    return mean, np.sqrt(np.maximum(mean2 - mean ** 2, 0.0))   # clip tiny negatives


def _weighted_mean_std(w, kios, rhos, Vs, derived=False):
    """Posterior/weighted mean and std of each parameter.

    Parameters
    ----------
    w : (n_vox, n_lib) row-normalized weights (each row sums to 1).
    kios, rhos, Vs : (n_lib,) parameter values per library entry.
    derived : also return the posterior mean/std of the per-entry derived
        quantities vi = rho*V*1e-6, kioV and kioVrho.  These are expectations
        of the product (sum_i w_i rho_i V_i), not products of the marginal
        means, so they differ from ``derive_voxelwise_biomarkers`` applied to
        ``kio_mean``/``rho_mean``/``V_mean``.

    Returns
    -------
    dict with kio_mean/rho_mean/V_mean and kio_std/rho_std/V_std (plus
    vi_*, kioV_*, kioVrho_* when ``derived``), each (n_vox,).
    """
    atoms = [("kio", kios), ("rho", rhos), ("V", Vs)]
    if derived:
        kioV = kios * Vs
        atoms += [("vi", rhos * Vs * 1.0e-6), ("kioV", kioV),
                  ("kioVrho", kioV * rhos)]
    out = {}
    for name, vals in atoms:
        out[f"{name}_mean"], out[f"{name}_std"] = _weighted_moments(w, vals)
    return out


def estimate_sigma_m(sigma_rician, s0_median, mean_n_dir):
    """Propagate Rician σ through shell averaging and S₀ normalization.

    Each shell's measured value is a mean over ``mean_n_dir`` directions
    (so its noise std shrinks by ``sqrt(mean_n_dir)``) and is then divided
    by S₀ (median ``s0_median``).  This gives the approximate residual
    noise std on the normalized S/S₀ signal:

        σ_m ≈ σ_rician / (S0_median · sqrt(mean_n_dir))
    """
    if sigma_rician is None or s0_median is None or s0_median <= 0:
        return None
    mean_n_dir = max(float(mean_n_dir), 1.0)
    return float(sigma_rician) / (float(s0_median) * np.sqrt(mean_n_dir))


# ---------------------------------------------------------------------------
# Method 1: Bayesian posterior-mean fitting
# ---------------------------------------------------------------------------

def prepare_bayes_candidates(
    library, *,
    lib_delta_pairs, lib_b_values, n_b,
    fit_triples,
    vi_min=0.5, vi_max=0.95, rho_max=None,
    include_free_water=False,
):
    """Candidate matrix for ``bayes_fit``, built once and reusable.

    Returns ``(lib_mat, kios, rhos, Vs, quadrature_weights)`` -- pass it as
    ``candidates=`` to ``bayes_fit`` / ``calibrate_sigma_m`` to skip the
    per-call rebuild (``calibrate_sigma_m`` alone calls ``bayes_fit`` ~27
    times on the same library).
    """
    return _build_candidate_lib_matrix(
        library, lib_delta_pairs, lib_b_values, n_b,
        vi_min, vi_max, rho_max, fit_triples,
        include_free_water=include_free_water,
        return_weights=True, require_weights=True)


def _resolve_s0_ref(M, fit_triples, measured_batch=None, s0_ref=None):
    """Return a strictly candidate-independent positive per-voxel scale s0_ref.

    Anchors the free-S0 noise scale on measured data rather than on each
    candidate's fitted S0_cand, preventing tiny-signal candidates from
    receiving an a_i^2-inflated noise variance.
    """
    n_vox = M.shape[0]
    fallback = np.maximum(np.max(M, axis=1), 1e-30)

    if s0_ref is not None:
        ref = np.asarray(s0_ref, dtype=np.float64)
        if ref.shape != (n_vox,):
            raise ValueError(f"s0_ref must have shape ({n_vox},), got {ref.shape}")
        return np.where(np.isfinite(ref) & (ref > 0.0), ref, fallback)

    b0_cols = [i for i, (_, _, b) in enumerate(fit_triples) if abs(float(b)) < 1e-9]
    if b0_cols:
        b0_mean = np.mean(M[:, b0_cols], axis=1)
        return np.where(np.isfinite(b0_mean) & (b0_mean > 0.0), b0_mean, fallback)

    if measured_batch is not None and measured_batch.shape == M.shape:
        mb = np.asarray(measured_batch, dtype=np.float64)
        j_max = np.argmax(mb, axis=1)
        row_idx = np.arange(n_vox)
        mb_max = mb[row_idx, j_max]
        m_at = M[row_idx, j_max]
        valid = np.isfinite(mb_max) & (mb_max > 1e-6) & np.isfinite(m_at) & (m_at > 0.0)
        inferred = np.where(valid, m_at / np.where(valid, mb_max, 1.0), fallback)
        return np.maximum(inferred, 1e-30)

    return fallback


def _bayes_posterior(log_w, resid, S0_cand, kios_arr, rhos_arr, Vs_arr):
    """Posterior weights and summaries for one block of voxels (CPU)."""
    # Posterior weights in log-space, stabilized by per-voxel max subtraction.
    #
    # Degenerate-voxel guard (free-S0 only): if EVERY candidate is masked to
    # -inf for a voxel (no library entry gives a positive fitted S0 — e.g. a
    # background/low-SNR voxel after Rician correction), that voxel's whole
    # log_w row is -inf. Subtracting the row max (-inf - (-inf)) is a NaN,
    # which then poisons that voxel's outputs — route those rows to an
    # explicit zero-weight result instead (same "no support" convention
    # amico_fit already uses for degenerate voxels).
    row_max = np.max(log_w, axis=1, keepdims=True)
    invalid = ~np.isfinite(row_max)
    log_w_shifted = log_w - np.where(invalid, 0.0, row_max)
    w = np.exp(log_w_shifted)
    w = np.where(invalid, 0.0, w)
    w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-300)
    n_eff = np.where(invalid[:, 0], 0.0,
                      1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-300))

    out = _weighted_mean_std(w, kios_arr, rhos_arr, Vs_arr, derived=True)

    # Posterior-weighted mean residual (inf entries carry zero weight; guard
    # the 0·inf → nan that would otherwise appear).
    resid_finite = np.where(np.isfinite(resid), resid, 0.0)
    out["residual"] = np.sum(w * resid_finite, axis=1)
    out["n_eff"] = n_eff

    if S0_cand is not None:
        out["s0_fit"] = np.sum(w * S0_cand, axis=1)

    undefined_kio = ~np.isfinite(kios_arr)
    if undefined_kio.any():
        out["free_water_mass"] = w[:, undefined_kio].sum(axis=1)
    return out


def bayes_fit(
    measured_batch,
    library,
    *,
    sigma_m,
    lib_delta_pairs, lib_b_values, n_b,
    fit_triples,
    vi_min=0.5, vi_max=0.95, rho_max=None,
    include_free_water=False,
    log_space=False, s_floor=1e-3,
    fit_s0=False, raw_signal=None, s0_ref=None,
    s0_posterior="fixed_sigma", a_bounds=(0.0, 2.0),
    bretthorst_sigma_floor=1e-3,
    use_gpu=None,
    voxel_chunk=None, candidates=None,
):
    """Bayesian posterior-mean fit over the full candidate library.

    Weights ``w_i ∝ π_i exp(-r_i / (2 σ_m²))`` in fixed-S₀ mode, where
    ``r_i = ||m - s_i||²``.

    In free-S₀ mode (``fit_s0=True``), the raw signal ``M`` is anchored on a
    strictly candidate-independent per-voxel reference scale ``s0_ref``
    (measured b=0 intensity when available, or robust positive voxel scale),
    giving normalized data ``m = M / s0_ref`` and relative candidate amplitude
    ``a_i = clip((m·s_i)/(s_i·s_i), a_min, a_max)`` (with ``a_unc <= 0``
    excluded). Two posteriors are supported via ``s0_posterior``:

    - ``"fixed_sigma"`` (default): bounded-amplitude profile likelihood on the
      fixed ``s0_ref`` scale, ``log w_i = log π_i - ||m - a_i s_i||² / (2 σ_m²)``.
    - ``"bretthorst"``: Student-t marginalization over unknown σ (Jeffreys
      prior, B2) with a thermal variance floor ``σ̂_i² = max(Q_i/(N-1), σ_floor²)``,
      ``log w_i = log π_i - 0.5 log(s_i·s_i) - ((N-1)/2) log(σ̂_i²)``.

    ``use_gpu`` : None (default) = use CUDA if available, else CPU. The
    GPU path (``fitters_gpu.bayes_fit_gpu``) is an exact reordering of this
    function's math — same output to float64 precision, including derived
    joint product moments (``vi_*``, ``kioV_*``, ``kioVrho_*``), free-water
    support, and both ``fit_s0`` posterior modes.
    """
    if candidates is None:
        candidates = prepare_bayes_candidates(
            library, lib_delta_pairs=lib_delta_pairs,
            lib_b_values=lib_b_values, n_b=n_b, fit_triples=fit_triples,
            vi_min=vi_min, vi_max=vi_max, rho_max=rho_max,
            include_free_water=include_free_water)
    lib_mat, kios_arr, rhos_arr, Vs_arr, quadrature_weights = candidates

    if s0_posterior not in ("fixed_sigma", "bretthorst"):
        raise ValueError(f"Unknown s0_posterior={s0_posterior!r}; expected 'fixed_sigma' or 'bretthorst'.")
    if not (fit_s0 and s0_posterior == "bretthorst"):
        if sigma_m is None or sigma_m <= 0:
            raise ValueError(f"sigma_m must be > 0, got {sigma_m}")
    else:
        if bretthorst_sigma_floor <= 0:
            raise ValueError(f"bretthorst_sigma_floor must be > 0, got {bretthorst_sigma_floor}")

    if use_gpu is None:
        use_gpu = fitters_gpu.HAS_CUDA
    if use_gpu and not fitters_gpu.HAS_CUDA:
        raise RuntimeError("use_gpu=True but CUDA is not available.")

    if fit_s0:
        if raw_signal is None:
            raise ValueError("fit_s0=True requires raw_signal.")
        M = raw_signal.astype(np.float64)            # (n_vox, n_feat)
        R = lib_mat.astype(np.float64)               # (n_lib, n_feat)
        if s0_posterior == "bretthorst" and M.shape[1] < 2:
            raise ValueError("Bretthorst free-S0 posterior requires at least 2 features (N >= 2).")
        s0_ref_arr = _resolve_s0_ref(M, fit_triples, measured_batch=measured_batch, s0_ref=s0_ref)

        if use_gpu:
            return fitters_gpu.bayes_fit_gpu(
                M, R, kios_arr, rhos_arr, Vs_arr, sigma_m,
                fit_s0=True, quadrature_weights=quadrature_weights,
                s0_ref=s0_ref_arr, s0_posterior=s0_posterior,
                a_bounds=a_bounds, bretthorst_sigma_floor=bretthorst_sigma_floor,
            )

        rr = np.maximum(np.sum(R * R, axis=1), 1e-30)
        log_rr = np.log(rr)
        n_vox = M.shape[0]
        n_feat = M.shape[1]
        a_min = float(a_bounds[0]) if (a_bounds is not None and a_bounds[0] is not None) else 0.0
        a_max = float(a_bounds[1]) if (a_bounds is not None and a_bounds[1] is not None) else None
        floor2 = float(bretthorst_sigma_floor) ** 2
    else:
        if log_space:
            lib_m = np.log(np.clip(lib_mat, s_floor, 1.0))
        else:
            lib_m = lib_mat.astype(np.float64)

        if use_gpu:
            measured = (np.log(np.clip(measured_batch, s_floor, 1.0))
                        if log_space else measured_batch.astype(np.float64))
            return fitters_gpu.bayes_fit_gpu(
                measured, lib_m, kios_arr, rhos_arr, Vs_arr, sigma_m,
                fit_s0=False, quadrature_weights=quadrature_weights,
            )

        l2 = np.sum(lib_m ** 2, axis=1, keepdims=True).T
        n_vox = measured_batch.shape[0]

    log_quad = np.log(quadrature_weights)[None, :]
    parts = []
    for sl in _voxel_slices(n_vox, voxel_chunk):
        if fit_s0:
            s0r = s0_ref_arr[sl]                         # (n_chunk,)
            mc = M[sl] / s0r[:, None]                    # candidate-independent normalized signal
            mm_norm = np.sum(mc * mc, axis=1, keepdims=True)
            mr_norm = mc @ R.T                           # (n_chunk, n_lib)
            a_unc = mr_norm / rr[None, :]
            pos = a_unc > 0.0
            a = np.maximum(a_unc, a_min)
            if a_max is not None:
                a = np.minimum(a, a_max)
            q_norm = np.maximum(mm_norm - 2.0 * a * mr_norm + (a * a) * rr[None, :], 0.0)

            S0_cand = np.where(pos, a * s0r[:, None], 0.0)
            resid = np.where(pos, q_norm * (s0r[:, None] ** 2), np.inf)

            if s0_posterior == "bretthorst":
                sig2 = np.maximum(q_norm / float(n_feat - 1), floor2)
                log_lik = -0.5 * log_rr[None, :] - 0.5 * float(n_feat - 1) * np.log(sig2)
                log_w = np.where(pos, log_quad + log_lik, -np.inf)
                del sig2, log_lik
            else:
                log_w = np.where(pos, log_quad - q_norm / (2.0 * sigma_m ** 2), -np.inf)
            del mc, mm_norm, mr_norm, a_unc, pos, a, q_norm
        else:
            if log_space:
                measured = np.log(np.clip(measured_batch[sl], s_floor, 1.0))
            else:
                measured = measured_batch[sl].astype(np.float64)
            m2 = np.sum(measured ** 2, axis=1, keepdims=True)
            resid = np.maximum(m2 + l2 - 2.0 * measured @ lib_m.T, 0.0)
            S0_cand = None
            log_w = log_quad - resid / (2.0 * sigma_m ** 2)

        parts.append(_bayes_posterior(
            log_w, resid, S0_cand, kios_arr, rhos_arr, Vs_arr))
        del resid, log_w, S0_cand

    return {key: np.concatenate([part[key] for part in parts])
            for key in parts[0]}


def calibrate_sigma_m(
    measured_batch,
    library,
    *,
    lib_delta_pairs, lib_b_values, n_b,
    fit_triples,
    target_n_eff,
    fit_s0=False,
    raw_signal=None,
    s0_ref=None,
    s0_posterior="fixed_sigma",
    a_bounds=(0.0, 2.0),
    bretthorst_sigma_floor=1e-3,
    vi_min=0.5, vi_max=0.95, rho_max=None,
    sigma_lo=1e-5, sigma_hi=1.0,
    n_iter=25,
    sample_size=1500,
    rng_seed=0,
    use_gpu=None,
    verbose=True,
    include_free_water=False,
    voxel_chunk=None, candidates=None,
):
    """Bisect σ_m so ``median(n_eff)`` over a voxel subsample hits ``target_n_eff``.

    ``n_eff = 1/Σw_i²`` grows monotonically with σ_m under either S0
    convention (larger σ_m flattens the posterior toward uniform weights),
    so a plain bisection converges regardless of how the fixed- vs free-S0
    residual scales differ from each other — this sidesteps needing a
    closed-form noise-propagation correction for ``fit_s0``, whose residual
    (``S0`` fitted per candidate) is systematically smaller than the
    fixed-S0 residual by an amount that depends on the library's local
    geometry, not just measurement noise, so no such closed form exists.

    Runs on a random subsample of ``sample_size`` voxels (not the full
    volume), since only the aggregate (median) n_eff is needed, not
    per-voxel outputs.

    The candidate matrix does not depend on σ_m, so it is built once here (or
    taken from ``candidates``, a ``prepare_bayes_candidates`` return) and
    reused by every bisection step.  The subsample is drawn from the *whole*
    ``measured_batch`` and the median is taken over that whole subsample, so
    this stays a global statistic regardless of ``voxel_chunk`` (which only
    bounds the work matrices inside each ``bayes_fit`` call).

    Returns the calibrated σ_m (float).
    """
    if target_n_eff <= 0:
        raise ValueError(f"target_n_eff must be > 0, got {target_n_eff}")
    if fit_s0 and raw_signal is None:
        raise ValueError("fit_s0=True requires raw_signal.")

    if candidates is None:
        candidates = prepare_bayes_candidates(
            library, lib_delta_pairs=lib_delta_pairs,
            lib_b_values=lib_b_values, n_b=n_b, fit_triples=fit_triples,
            vi_min=vi_min, vi_max=vi_max, rho_max=rho_max,
            include_free_water=include_free_water)

    n_vox = measured_batch.shape[0]
    n_sample = min(sample_size, n_vox)
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(n_vox, size=n_sample, replace=False)
    measured_sub = measured_batch[idx]
    raw_sub = raw_signal[idx] if fit_s0 else None
    s0_ref_sub = np.asarray(s0_ref, dtype=np.float64)[idx] if (fit_s0 and s0_ref is not None) else None

    def median_n_eff(sigma_m):
        out = bayes_fit(
            measured_sub, library,
            sigma_m=sigma_m,
            lib_delta_pairs=lib_delta_pairs, lib_b_values=lib_b_values,
            n_b=n_b, fit_triples=fit_triples,
            vi_min=vi_min, vi_max=vi_max, rho_max=rho_max,
            include_free_water=include_free_water,
            fit_s0=fit_s0, raw_signal=raw_sub, s0_ref=s0_ref_sub,
            s0_posterior=s0_posterior, a_bounds=a_bounds,
            bretthorst_sigma_floor=bretthorst_sigma_floor,
            use_gpu=use_gpu, voxel_chunk=voxel_chunk, candidates=candidates,
        )
        n_eff = out["n_eff"]
        valid = n_eff[n_eff > 0]
        return float(np.median(valid)) if valid.size else 0.0

    n_eff_lo = median_n_eff(sigma_lo)
    n_eff_hi = median_n_eff(sigma_hi)
    if not (n_eff_lo <= target_n_eff <= n_eff_hi):
        raise ValueError(
            f"target_n_eff={target_n_eff:g} is outside the achievable range "
            f"[{n_eff_lo:g}, {n_eff_hi:g}] for σ_m in "
            f"[{sigma_lo:g}, {sigma_hi:g}] on this {n_sample}-voxel sample; "
            f"widen sigma_lo/sigma_hi.")

    log_lo, log_hi = np.log(sigma_lo), np.log(sigma_hi)
    for i in range(n_iter):
        log_mid = 0.5 * (log_lo + log_hi)
        sigma_mid = float(np.exp(log_mid))
        n_eff_mid = median_n_eff(sigma_mid)
        if verbose:
            print(f"    calibrate_sigma_m [{i+1}/{n_iter}]: "
                  f"σ_m={sigma_mid:.4g} -> median n_eff={n_eff_mid:.1f} "
                  f"(target {target_n_eff:g})")
        if n_eff_mid < target_n_eff:
            log_lo = log_mid
        else:
            log_hi = log_mid

    return float(np.exp(0.5 * (log_lo + log_hi)))


# ---------------------------------------------------------------------------
# Method 2: AMICO-style NNLS with elastic-net regularization
# ---------------------------------------------------------------------------

def _make_nnls_solver(D, lambda2, lambda1):
    """Return a per-voxel solver for pure NNLS + ridge (λ₁ folded in).

    Solves ``argmin_{x≥0} ||D x - m||² + λ₁·1ᵀx + λ₂||x||²`` via an
    augmented least-squares system passed to ``scipy.optimize.nnls``.

    The ridge term augments the design with ``sqrt(λ₂)·I``.  The (linear,
    for x≥0) L1 term is folded in by completing the square:
    ``λ₂||x||² + λ₁·1ᵀx = λ₂||x - c||² + const`` with
    ``c = -λ₁/(2 λ₂) · 1``; this only works when ``λ₂ > 0``.
    """
    from scipy.optimize import nnls

    n_feat, n_lib = D.shape
    if lambda2 <= 0:
        # Pure NNLS (λ₁ must be 0 here; callers guarantee it).
        A = D
        b_lower = None
    else:
        A = np.vstack([D, np.sqrt(lambda2) * np.eye(n_lib)])
        if lambda1 > 0:
            c = -(lambda1 / (2.0 * lambda2)) * np.ones(n_lib)
            b_lower = np.sqrt(lambda2) * c
        else:
            b_lower = np.zeros(n_lib)

    def solve(m):
        if b_lower is None:
            b = m
        else:
            b = np.concatenate([m, b_lower])
        x, _ = nnls(A, b)
        return x

    return solve


def _make_elasticnet_solver(D, lambda1, lambda2):
    """Return a per-voxel solver using sklearn's positive ElasticNet.

    Maps our objective ``||D x - m||² + λ₁||x||₁ + λ₂||x||²`` onto
    sklearn's ``(1/2n)||y-Xw||² + α·l1·||w||₁ + (α(1-l1)/2)||w||²`` with
    ``n = n_feat`` samples:

        a = λ₁/(2n),  b = λ₂/n,  α = a + b,  l1_ratio = a/(a+b)
    """
    from sklearn.linear_model import ElasticNet

    n_feat = D.shape[0]
    a = lambda1 / (2.0 * n_feat)
    b = lambda2 / n_feat
    alpha = a + b
    l1_ratio = a / (a + b) if alpha > 0 else 0.0
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, positive=True,
                       fit_intercept=False, max_iter=10000, tol=1e-5)

    def solve(m):
        model.fit(D, m)
        return np.maximum(model.coef_, 0.0)

    return solve


def amico_fit(
    measured_batch,
    library,
    *,
    lambda1=DEFAULT_LAMBDA1, lambda2=DEFAULT_LAMBDA2,
    lib_delta_pairs, lib_b_values, n_b,
    fit_triples,
    vi_min=0.5, vi_max=0.95, rho_max=None,
    fit_s0=False, raw_signal=None,
    verbose=True, progress_every=2000,
    use_gpu=None,
    gpu_chunk_voxels=fitters_gpu.DEFAULT_GPU_CHUNK_VOXELS,
    gpu_n_iters=fitters_gpu.DEFAULT_AMICO_ITERS,
    gpu_tol=fitters_gpu.DEFAULT_AMICO_TOL,
):
    """AMICO-style elastic-net NNLS fit.

    Per voxel, solve ``argmin_{x≥0} ||D x - m||² + λ₁||x||₁ + λ₂||x||²``
    where ``D`` has the (subset) library vectors as columns, then normalize
    ``w = x/Σx`` and report weighted parameter means/stds.

    With ``fit_s0`` the un-normalized signal is used as ``m``; because the
    weights ``x`` are unconstrained in magnitude they absorb the per-voxel
    amplitude, so ``Σx`` plays the role of the fitted S₀ (returned as
    ``s0_fit``) — the same "S₀ as a free linear parameter" semantics as the
    MAP free-S₀ matcher.

    ``use_gpu`` : None (default) = use CUDA if available, else CPU. Unlike
    the MAP/Bayes GPU paths, this one is an *approximation*: it replaces the
    CPU's exact per-voxel ``scipy.optimize.nnls`` solve with a fixed/
    adaptive-iteration FISTA (accelerated projected-gradient) solve of the
    same elastic-net objective — see ``madi.fitters_gpu`` module docstring.
    ``gpu_chunk_voxels``/``gpu_n_iters``/``gpu_tol`` tune that solver and
    are ignored on the CPU path.

    Returns
    -------
    dict with keys kio_mean, rho_mean, V_mean, kio_std, rho_std, V_std,
    residual (``||D x - m||²`` at the solution), n_eff (``1/Σ w²``), and —
    when ``fit_s0`` — s0_fit (``Σx``).
    """
    lib_mat, kios_arr, rhos_arr, Vs_arr = _build_candidate_lib_matrix(
        library, lib_delta_pairs, lib_b_values, n_b,
        vi_min, vi_max, rho_max, fit_triples)

    if fit_s0:
        if raw_signal is None:
            raise ValueError("fit_s0=True requires raw_signal.")
        M = raw_signal.astype(np.float64)
    else:
        M = measured_batch.astype(np.float64)

    if use_gpu is None:
        use_gpu = fitters_gpu.HAS_CUDA
    if use_gpu:
        if not fitters_gpu.HAS_CUDA:
            raise RuntimeError("use_gpu=True but CUDA is not available.")
        out = fitters_gpu.amico_fit_gpu(
            M, lib_mat, kios_arr, rhos_arr, Vs_arr,
            lambda1=lambda1, lambda2=lambda2,
            n_iters=gpu_n_iters, tol=gpu_tol,
            gpu_chunk_voxels=gpu_chunk_voxels, verbose=verbose)
        if not fit_s0:
            del out["s0_fit"]
        return out

    D = np.ascontiguousarray(lib_mat.T, dtype=np.float64)  # (n_feat, n_lib)

    n_vox = M.shape[0]
    n_lib = D.shape[1]

    if lambda1 > 0.0:
        if lambda2 <= 0.0:
            solve = _make_elasticnet_solver(D, lambda1, lambda2)
        else:
            solve = _make_nnls_solver(D, lambda2, lambda1)
    else:
        solve = _make_nnls_solver(D, lambda2, 0.0)

    kio_mean = np.zeros(n_vox); rho_mean = np.zeros(n_vox); V_mean = np.zeros(n_vox)
    kio_std = np.zeros(n_vox);  rho_std = np.zeros(n_vox);  V_std = np.zeros(n_vox)
    residual = np.zeros(n_vox); n_eff = np.zeros(n_vox);    s0_fit = np.zeros(n_vox)

    t0 = time.time()
    for v in range(n_vox):
        m = M[v]
        x = solve(m)
        s = x.sum()
        residual[v] = float(np.sum((D @ x - m) ** 2))
        s0_fit[v] = s
        if s <= 0:
            # No support (e.g. an air voxel) — leave means/stds at 0.
            continue
        w = x / s
        kio_mean[v] = w @ kios_arr
        rho_mean[v] = w @ rhos_arr
        V_mean[v]   = w @ Vs_arr
        kio_std[v] = np.sqrt(max(w @ (kios_arr ** 2) - kio_mean[v] ** 2, 0.0))
        rho_std[v] = np.sqrt(max(w @ (rhos_arr ** 2) - rho_mean[v] ** 2, 0.0))
        V_std[v]   = np.sqrt(max(w @ (Vs_arr ** 2)   - V_mean[v] ** 2, 0.0))
        n_eff[v] = 1.0 / np.sum(w ** 2)

        if verbose and progress_every and (v + 1) % progress_every == 0:
            el = time.time() - t0
            rate = (v + 1) / el
            eta = (n_vox - v - 1) / rate if rate > 0 else float("nan")
            print(f"    AMICO: {v+1}/{n_vox} voxels "
                  f"({rate:.0f} vox/s, ETA {eta:.0f}s)", flush=True)

    out = dict(
        kio_mean=kio_mean, rho_mean=rho_mean, V_mean=V_mean,
        kio_std=kio_std, rho_std=rho_std, V_std=V_std,
        residual=residual, n_eff=n_eff,
    )
    if fit_s0:
        out["s0_fit"] = s0_fit
    return out
