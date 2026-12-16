"""Dictionary controls (internal estimator validation only: the same dictionary generates and fits the data, so
these are never independent biological or physical validation). No new Monte Carlo: inputs are existing
dictionary entries, plus pseudo-random measurement noise drawn with fixed seeds.

* rdr2_reproduction: RDR §2 positive-control table (original 369-geometry library, noiseless, V0) as an
  implementation check of the candidate ordering and posterior code. Must match the RDR integers exactly.
* noisy_controls: every refined geometry at k = 60, 65, 70 s^-1, R replicates, noise generated with the
  acquisition, noise, baseline and reconstruction assumptions of the variant being tested:
  real-part family: m = (s + e) / (1 + eps), e_j ~ N(0, sigma_rel^2 / n_dir_j), eps ~ N(0, sigma_rel^2 / n_b0);
  magnitude family: per direction |s + sigma (z1 + i z2)| averaged over n_dir directions (isotropic nu = s, the
  same approximation the V4 model makes), divided by the mean of n_b0 magnitude b=0 draws.
* csf_mixture: s_mix = (1 - f) s + f s_freewater (library free-water atom), f in {0, .05, .10, .20}, real-part noise.
"""
from __future__ import annotations

import numpy as np

import core
import variants as VA

ARM_TRIPLES = {"A1_D19": [(8.0, 19.0, 2400.0), (8.0, 19.0, 4750.0), (8.0, 19.0, 6000.0)],
               "A2_D49": [(8.0, 49.0, 2300.0), (8.0, 49.0, 4250.0), (8.0, 49.0, 6750.0)]}
NDIR = {"A1_D19": np.array([64, 64, 64.0]), "A2_D49": np.array([32, 64, 64.0])}


def rdr2_reproduction(arm: str) -> dict:
    cand = core.Candidates(ARM_TRIPLES[arm], lib_path=core.cfg()["controls"]["original_library"])
    out = {"n_geometries": cand.G}
    for lo, hi in core.cfg()["controls"]["rdr2_steps"]:
        K = []
        for rate in (lo, hi):
            j = np.argmax(cand.kgrid == rate, axis=1)
            if not np.all(cand.kgrid[np.arange(cand.G), j] == rate):
                raise RuntimeError(f"rate {rate} missing from a geometry")
            m = cand.L.reshape(cand.G, cand.nk, -1)[np.arange(cand.G), j]
            K.append(core.fit(m, cand)["means"][:, 0])
        step = K[1] - K[0]
        out[f"{lo}-{hi}"] = dict(step=step)
    return out


def cohort_calibration(arm: str, part: str = "real", noise_level: str = "thermal") -> dict:
    """Median over first visits of the per-scan calibration, expressed for S0 = 1: sigma_abs is the relative thermal
    noise in cortex (or the temporal sigma for the upper-bracket stress level)."""
    cals = [VA.calibration(s, ses, arm, part) for s, ses in core.scans("first")]
    c = {k: float(np.median([x[k] for x in cals]))
         for k in ("sigma_th_rel_cortex", "sigma_temp", "sigma_temp_q75", "sigma_d")}
    c["sigma_abs"] = c["sigma_th_rel_cortex"] if noise_level == "thermal" else c["sigma_temp"]
    c.update(n_b0=int(np.median([x["n_b0"] for x in cals])), n_dir=cals[0]["n_dir"], noise_level=noise_level)
    return c


def generate(arm, cand, rates, R, seed, family, cal, f_csf=0.0, s_fw=None):
    """Noisy inputs (G, len(rates), R, 3) for every geometry at each rate. Per-direction noise cal['sigma_abs'] (S0 = 1),
    baseline average error eps ~ N(0, sigma_temp^2 / n_b0)."""
    rng = np.random.default_rng(seed)
    G = cand.G
    S = np.empty((G, len(rates), cand.L.shape[1]))
    for i, rate in enumerate(rates):
        j = np.argmax(cand.kgrid == rate, axis=1)
        assert np.all(cand.kgrid[np.arange(G), j] == rate)
        S[:, i] = cand.L.reshape(G, cand.nk, -1)[np.arange(G), j]
    if f_csf:
        S = (1 - f_csf) * S + f_csf * s_fw[None, None, :]
    S = np.broadcast_to(S[:, :, None, :], (G, len(rates), R, S.shape[-1]))
    sr, nb, nd = cal["sigma_abs"], cal["n_b0"], NDIR[arm]
    eps = rng.normal(size=S.shape[:3] + (1,)) * (cal["sigma_temp"] / np.sqrt(nb))
    if family == "real":
        e = rng.normal(size=S.shape) * (sr / np.sqrt(nd))
        return (S + e) / (1 + eps)
    if family == "magnitude":
        out = np.empty(S.shape)
        for c, n in enumerate(nd.astype(int)):
            z = rng.normal(size=S.shape[:3] + (n, 2)) * sr
            out[..., c] = np.hypot(S[..., c, None] + z[..., 0], z[..., 1]).mean(-1)
        return out / (1 + eps)
    raise KeyError(family)


def free_water_signal(arm) -> np.ndarray:
    from madi.fitters import prepare_bayes_candidates
    lib, meta = core.library()
    L, kios, *_ = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=ARM_TRIPLES[arm], vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=True)
    fw = ~np.isfinite(np.asarray(kios, float))
    assert fw.sum() == 1
    return np.asarray(L, float)[fw][0]
