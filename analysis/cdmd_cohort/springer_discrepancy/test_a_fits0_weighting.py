"""Why does fit_data --fit-s0 (Bayes) move GM so far?  Compare its candidate weighting with a profile likelihood.

fit_data/madi.fitters (fit_s0=True) weights candidate i by exp(-||M/S0_i - s_i||^2 / 2 sigma_m^2), S0_i = M.s_i/s_i.s_i,
i.e. by SSE_i^profile / a_i^2 with a_i = S0_i / S0_measured: the residual is measured in units of each candidate's
OWN fitted S0, so a candidate that needs a large amplitude (low predicted signal) is granted a proportionally larger
noise level.  The noise is fixed in raw units, so the profile likelihood is exp(-||m - a_i s_i||^2 / 2 sigma_m^2)
on m = M / S0_measured (Test A 'free' mode).

On a random sample of region voxels (A8_all and A2_D49) this script
  1. reproduces the production <arm>_bayes_sigopt_fits0 posterior means with the fit_data weighting (validation),
  2. reports posterior means and posterior-mean amplitude a under both weightings, by region.

    python analysis/cdmd_cohort/springer_discrepancy/test_a_fits0_weighting.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import test_a_likelihood as T
from test_a_likelihood import C, SIGMA_M, prepare_bayes_candidates, load_library, load_library_meta

N_SAMPLE = 3000
REGIONS = ["cortical_GM", "cerebral_WM"]


def posterior(logq, chi, vals):
    logw = logq[None, :] - chi / 2
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    # per-entry values (n_lib,) -> w @ v; per voxel-x-entry values (n_vox, n_lib), e.g. the amplitude -> row sums
    return ({k: (w @ v if v.ndim == 1 else np.sum(w * v, axis=1)) for k, v in vals.items()},
            1.0 / np.sum(w ** 2, axis=1))


def main():
    rng = np.random.default_rng(20261017)
    lib = load_library(str(T.LIB))
    meta = load_library_meta(str(T.LIB))
    geom = C.get_geom(T.SUB, T.SES, T.PART)
    reg_idx = geom.region_idx()
    rows_out = []
    for arm in ["A8_all", "A2_D49"]:
        measured, fit_triples, mask_idx, shape, mask_path = T.load_arm(arm, meta["b_values"])
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        logq = np.log(q)
        ras2row = T.native_rows_for_ras(mask_path, mask_idx, shape)
        folder = T.FITS / f"{arm}_bayes_sigopt_fits0"
        ref = {p: C.load_ras(folder / f"{p}_mean.nii.gz", dtype=np.float64)[0].ravel() for p in ("kio", "rho", "V")}
        ref_s0 = C.load_ras(folder / "s0_fit_map.nii.gz", dtype=np.float64)[0].ravel()
        stem = T.ARMS_DIR / f"{T.SUB}_{T.SES}_part-real_arm-{arm}_acq-delta{T.ARMS[arm][0]}_dwi.nii.gz"
        s0_meas = C.load_ras(stem, vol=0, dtype=np.float64)[0].ravel()
        for reg in REGIONS:
            ras = rng.choice(reg_idx[reg], size=min(N_SAMPLE, len(reg_idx[reg])), replace=False)
            m = measured[ras2row[ras]]
            m2 = np.sum(m * m, axis=1, keepdims=True)
            l2 = np.sum(L * L, axis=1)[None, :]
            ms = m @ L.T
            a = ms / l2
            sse = np.maximum(m2 - ms ** 2 / l2, 0.0)
            ok = a > 0
            vals = dict(kio=kios, rho=rhos, V=Vs)
            res = {}
            for name, chi in (("fitdata_fits0", np.where(ok, sse / np.where(ok, a, 1) ** 2, np.inf) / SIGMA_M ** 2),
                              ("profile", np.where(ok, sse, np.inf) / SIGMA_M ** 2)):
                pm, neff = posterior(logq, chi, {**vals, "a": np.where(ok, a, 0.0)})
                res[name] = (pm, neff)
            pm, _ = res["fitdata_fits0"]
            s0_ratio_ref = ref_s0[ras] / s0_meas[ras]
            val = {p: float(np.max(np.abs(pm[p] - ref[p][ras]) / np.abs(ref[p][ras]))) for p in ("kio", "rho", "V")}
            val["a"] = float(np.max(np.abs(pm["a"] - s0_ratio_ref) / s0_ratio_ref))
            print(f"[fits0] {arm} {reg}: max rel diff vs {folder.name}: {val}", flush=True)
            for name, (pm, neff) in res.items():
                rows_out.append(dict(arm=arm, region=reg, weighting=name, n_vox=len(ras),
                                     med_kio=np.median(pm["kio"]), med_rho_1e6=np.median(pm["rho"]) / 1e6,
                                     med_V=np.median(pm["V"]), med_post_amp=np.median(pm["a"]),
                                     med_n_eff=np.median(neff),
                                     validation_max_rel_diff=(max(val.values()) if name == "fitdata_fits0" else np.nan)))
    df = pd.DataFrame(rows_out)
    df.to_csv(T.OUT / "test_a_fits0_weighting.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
