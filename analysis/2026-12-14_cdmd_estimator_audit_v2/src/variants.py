"""Step 4 estimation variants (one factor at a time from the saved baseline) and their noise calibration.

Calibration evidence, fixed before any variant is fitted and never tuned on human A1/A2 agreement:
  * thermal sigma (absolute, per scan): robust SD of successive b=0 pair differences / sqrt(2) inside the brain,
    median over the 49 pairs of the 50 individual (not averaged) real-part b=0 volumes (raw/A/noise). The real-part
    background is zero-filled, so a background estimate is impossible. Relative thermal noise per voxel is
    sigma_abs / S0_v. Motion-correction interpolation can shrink this estimate (lower bracket).
  * temporal sigma (relative, per scan): prep sidecar sigma_b0_over_S0_median = median temporal SD / mean of the 50
    individual b=0 volumes (no sqrt(50) reduction; includes physiological fluctuation and drift: upper bracket).
    It sets the error of the 50-volume baseline average: eps ~ N(0, sigma_temp^2 / n_b0).
  * discrepancy sigma_d (per scan): sqrt(max(rms_GM^2 - (sigma_abs / S0_GM)^2 * mean_j 1/n_j, 0)) with rms_GM the A8
    nine-shell grey-matter residual RMS per dof (analysis/cdmd_cohort/outputs/sigma/sigma_summary.csv) and n_j the
    A8 direction counts. Calibrated on A8 residuals, independent of the A1/A2 ordering.
"""
from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np
import torch
from scipy.special import i0e, i1e

import core

A8_NDIR = np.array([32, 64, 64, 64, 64, 32, 64, 64, 64], float)


@lru_cache(maxsize=None)
def sigma_summary() -> dict:
    rows = csv.DictReader((core.REPO / core.cfg()["calibration"]["sigma_summary"]).open(encoding="utf-8-sig"))
    return {(r["sub"], r["ses"], r["part"]): r for r in rows}


def noise_record(sub, ses) -> dict:
    with np.load(core.RAW_ROOT / "A" / "noise" / f"{sub}_{ses}.npz") as z:
        return {k: z[k] for k in ("sigma_abs", "sigma_temporal_rel", "s0_cortex_median")}


def calibration(sub, ses, arm, part="real", noise=None) -> dict:
    noise = noise or noise_record(sub, ses)
    D = core.cfg()["arms"][arm][0]
    side = core.prep_sidecar(sub, ses, D, part)["b0_noise"]
    counts = core.shell_counts(sub, ses, D, part)
    rms = float(sigma_summary()[(sub, ses, "real")]["median_rms_GM"])
    sa, s0gm = float(noise["sigma_abs"]), float(noise["s0_cortex_median"])
    th_gm = sa / s0gm
    return dict(sigma_abs=sa, sigma_th_rel_cortex=th_gm, sigma_temp=float(side["sigma_b0_over_S0_median"]),
                sigma_temp_q75=float(side["sigma_b0_over_S0_iqr"][1]), n_b0=int(side["n_b0_volumes"]),
                n_dir={b: n for b, n in counts["shells"].items()},
                sigma_d=float(np.sqrt(max(rms ** 2 - th_gm ** 2 * np.mean(1 / A8_NDIR), 0.0))), rms_GM=rms)


def shell_ndir(cal, fit_triples):
    return np.array([cal["n_dir"][str(int(round(b)))] for (_d, _D, b) in fit_triples], float)


def covariance_loglik(cal, fit_triples, sigma_d, s0_vox):
    """Per-voxel covariance (sigma_abs/S0_v)^2 / n_dir_j on the diagonal (thermal, direction-count dependent),
    + sigma_temp^2 / n_b0 * m m^T (shared baseline average, measured m), + sigma_d^2 I (model discrepancy)."""
    th_v = torch.from_numpy((cal["sigma_abs"] / np.asarray(s0_vox, float)) ** 2)
    inv_n = torch.from_numpy(1.0 / shell_ndir(cal, fit_triples))
    eb = cal["sigma_temp"] ** 2 / cal["n_b0"]
    n = len(fit_triples)
    pairs_cache = {}

    def ll(x, cand, sl):
        key = id(cand)
        if key not in pairs_cache:
            pairs_cache[key] = (cand.t_L[:, :, None] * cand.t_L[:, None, :]).reshape(cand.t_L.shape[0], n * n)
        S = torch.diag_embed(th_v[sl][:, None] * inv_n[None, :] + sigma_d ** 2)
        S = S + eb * x[:, :, None] * x[:, None, :]
        A = torch.linalg.inv(S)
        mAm = torch.einsum("ci,cij,cj->c", x, A, x)
        Am = torch.einsum("cij,cj->ci", A, x)
        sAs = A.reshape(x.shape[0], n * n) @ pairs_cache[key].T
        return -0.5 * (mAm[:, None] - 2 * Am @ cand.t_L.T + sAs)
    return ll


def rician_mean(nu, sigma):
    """E|nu + sigma (z1 + i z2)| (stable, exponentially scaled Bessel functions)."""
    t = np.asarray(nu, float) ** 2 / (4.0 * np.asarray(sigma, float) ** 2)
    return sigma * np.sqrt(np.pi / 2.0) * ((1.0 + 2.0 * t) * i0e(t) + 2.0 * t * i1e(t))


class RicianCandidates:
    """Candidates whose signal is replaced by its Rician mean at relative thermal noise sigma_n."""

    def __init__(self, cand, sigma_n):
        self.__dict__.update(cand.__dict__)
        self.t_L = torch.from_numpy(rician_mean(cand.L, sigma_n))
        self.t_L2 = (self.t_L ** 2).sum(1)


def bounded_bounds(cal, stress=False):
    """Calibrated: amplitude 1 +/- 3 SD of the 50-volume baseline average at the 75th-percentile voxel."""
    if stress:
        return (0.95, 1.05)
    s = cal["sigma_temp_q75"] / np.sqrt(cal["n_b0"])
    return (1.0 - 3.0 * s, 1.0 + 3.0 * s)


def fit_bayes(m, cand, **kw):
    """madi.fitters.bayes_fit (CPU) on normalized data: raw_signal = m and s0_ref = 1 for every voxel."""
    from madi.fitters import bayes_fit
    _lib, meta = core.library()
    out = bayes_fit(m, None, sigma_m=core.cfg()["estimator"]["sigma_m"], lib_delta_pairs=meta["delta_pairs"],
                    lib_b_values=meta["b_values"], n_b=meta["n_b"], fit_triples=cand.fit_triples,
                    fit_s0=True, raw_signal=m, s0_ref=np.ones(len(m)), use_gpu=False, voxel_chunk=256,
                    candidates=(cand.L, cand.k, cand.rho, cand.V, cand.q), **kw)
    return np.c_[out["kio_mean"], out["rho_mean"], out["V_mean"], out["vi_mean"]]


def fit_rician(m, cand, sigma_v, bin_rel=0.02):
    """V4: Gaussian width sigma_m around the Rician-mean candidate signal at each voxel's thermal noise. Voxels are
    grouped in log bins of 2 % in sigma (candidate transform evaluated at the bin's geometric centre)."""
    sm = core.cfg()["estimator"]["sigma_m"]
    lo = np.log(np.asarray(sigma_v, float))
    b = np.floor((lo - lo.min()) / np.log1p(bin_rel)).astype(int)
    out = np.empty((len(m), 4))
    for k in np.unique(b):
        sel = b == k
        centre = np.exp(lo.min() + (k + 0.5) * np.log1p(bin_rel))
        out[sel] = core.fit(m[sel], RicianCandidates(cand, centre), loglik=core.gaussian_loglik(sm))["means"]
    return out


def run_variant(name, m, cand, cal, s0_vox):
    """Posterior means (k, rho, V, v_i). m is S0-normalized real-part data (magnitude data for V4*)."""
    if name in ("V0_baseline", "V4u_magnitude_uncorrected"):
        return core.fit(m, cand)["means"]
    if name.startswith("V1"):
        f = {"V1_thermal_disc": 1.0, "V1s_disc_half": 0.5, "V1s_disc_double": 2.0}[name]
        return core.fit(m, cand, loglik=covariance_loglik(cal, cand.fit_triples, f * cal["sigma_d"], s0_vox))["means"]
    if name.startswith("V2"):
        return fit_bayes(m, cand, s0_posterior="fixed_sigma", a_bounds=bounded_bounds(cal, name.startswith("V2s")))
    if name == "V3_bretthorst":
        return fit_bayes(m, cand, s0_posterior="bretthorst")
    if name == "V4_magnitude_rician":
        return fit_rician(m, cand, cal["sigma_abs"] / np.asarray(s0_vox, float))
    if name == "V4s_magnitude_rician_temporal":
        return fit_rician(m, cand, np.full(len(m), cal["sigma_temp"]))
    raise KeyError(name)
