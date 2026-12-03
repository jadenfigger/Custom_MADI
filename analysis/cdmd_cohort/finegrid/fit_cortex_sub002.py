"""Posterior means of k_io, rho and V for every cortical-GM voxel of sub-002 (ses-01, part-real) with the 2x rho/V
library, for the five protocols of Fig. 3.

Same posterior as scripts/fit_data.py --method bayes (prepare_bayes_candidates with v_i 0.40-0.99 and no free water,
quadrature prior, Gaussian likelihood, sigma_m = 0.010934, fixed S0), evaluated through prior_explainer.posterior in
voxel chunks. Check: the same computation with the ORIGINAL library is compared with the saved fit maps for A8_all.

Writes analysis/cdmd_cohort/abstract/cache/means_rhoV2x_sub-002.npz (keys ras_idx, <arm>_{kio,rho,V}; rho in
cells/uL, matching the fit NIfTIs).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/fit_cortex_sub002.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi_update"))
import posterior_width as PW  # noqa: E402  (prior_explainer, common, fit_data, madi on the path)
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

C = PW.C
SUB = "sub-002"
ARMS = ["A6_D19_all", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
FINE = C.REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
OUT = HERE.parent / "abstract" / "cache" / f"means_rhoV2x_{SUB}.npz"
CHUNK = 400


def posterior_means(lib_path, arm, ras):
    lib, meta = load_library(str(lib_path)), load_library_meta(str(lib_path))
    measured, fit_triples, mask_idx, shape, mask_path = PW.load_arm(SUB, arm, meta["b_values"])
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    L, q = np.asarray(L, float), np.asarray(q, float)
    P = np.c_[np.asarray(kios, float), np.asarray(rhos, float), np.asarray(Vs, float)]
    rows = PW.PE.native_rows(mask_path, mask_idx, shape, ras)
    assert (rows >= 0).all(), "cortical voxel outside the fit mask"
    m = np.asarray(measured, float)[rows]
    out = np.empty((len(rows), 3))
    for s in range(0, len(rows), CHUNK):
        out[s:s + CHUNK] = PW.PE.posterior(m[s:s + CHUNK], L, q) @ P
    return out


def main():
    ras = C.get_geom(SUB, "ses-01", "real").region_idx()["cortical_GM"]
    # pipeline check: original library vs the saved fit maps
    chk = posterior_means(PW.PE.LIB, "A8_all", ras)
    f = C.fit_folder(SUB, "ses-01", "real", "A8_all", "bayes")
    for j, p in enumerate(("kio", "rho", "V")):
        saved = C.load_ras(f / f"{p}_mean.nii.gz", dtype=np.float64)[0].ravel()[ras]
        rel = np.abs(chk[:, j] - saved) / np.maximum(np.abs(saved), 1e-12)
        print(f"  check A8_all {p}: max relative difference to the saved fit {rel.max():.2e}", flush=True)
    res = {"ras_idx": ras}
    for arm in ARMS:
        mm = posterior_means(FINE, arm, ras)
        for j, p in enumerate(("kio", "rho", "V")):
            res[f"{arm}_{p}"] = mm[:, j]
        print(f"  {arm}: cortical median k_io {np.median(mm[:, 0]):.1f}, rho {np.median(mm[:, 1]) / 1e6:.3f}, "
              f"V {np.median(mm[:, 2]):.3f}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **res)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
