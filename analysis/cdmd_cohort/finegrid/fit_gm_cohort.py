"""Cohort refit with the 2x rho/V library, restricted to the five grey-matter regions the abstract uses.

Jobs: 14 part-real ses-01 sessions + 7 part-real ses-02 rescans, x 7 protocols = 147. For each job and each voxel of
cortical GM, caudate, putamen, hippocampus and cerebellar cortex (inclusion mask, common.Geom): posterior mean and SD of
k_io, rho, V and v_i = rho V 1e-6, and n_eff = 1 / sum(w^2). The posterior is the one of scripts/fit_data.py
--method bayes (prepare_bayes_candidates, v_i 0.40-0.99, no free water, quadrature prior, Gaussian likelihood,
sigma_m = 0.010934, fixed S0), computed through prior_explainer.posterior; finegrid/fit_cortex_sub002.py checked that
this reproduces the saved fit maps (relative difference 6e-8 with the original library).

Output per job: analysis/cdmd_cohort/finegrid/fits/<sub>_<ses>_<arm>.npz with ras_idx (flat index into the canonical
RAS volume), region (index into GM below), mean_* / sd_* (rho in cells/uL), n_eff. Existing outputs are skipped, so the
run can be restarted. Parallel: --worker i --nworkers n splits the job list.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/fit_gm_cohort.py [--worker 0 --nworkers 1]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi_update"))
import posterior_width as PW  # noqa: E402  (prior_explainer, common, fit_data, madi on the path)
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

C = PW.C
LIB = C.REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
OUT = HERE / "fits"
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
CHUNK = 400


def jobs():
    sess = [(f"sub-{n:03d}", "ses-01") for n in range(1, C.N_REAL + 1)] + \
           [(f"sub-{n:03d}", "ses-02") for n in range(1, C.N_RESCAN + 1)]
    return [(s, ses, a) for s, ses in sess for a in ARMS]


def run_job(lib, meta, sub, ses, arm, cand_cache):
    out = OUT / f"{sub}_{ses}_{arm}.npz"
    if out.is_file():
        return None
    t0 = time.time()
    reg = C.get_geom(sub, ses, "real").region_idx()
    ras = np.concatenate([reg[r] for r in GM])
    region = np.concatenate([np.full(len(reg[r]), i, np.int8) for i, r in enumerate(GM)])
    measured, fit_triples, mask_idx, shape, mask_path = PW.load_arm(sub, arm, meta["b_values"], ses=ses)
    key = tuple(map(tuple, fit_triples))
    if key not in cand_cache:
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        kios, rhos, Vs = (np.asarray(a, float) for a in (kios, rhos, Vs))
        P = np.c_[kios, rhos, Vs, rhos * Vs * 1e-6]
        cand_cache[key] = (np.asarray(L, float), np.asarray(q, float), P, P ** 2)
    L, q, P, P2 = cand_cache[key]
    rows = PW.PE.native_rows(mask_path, mask_idx, shape, ras)
    assert (rows >= 0).all(), f"{sub} {ses}: GM voxel outside the fit mask"
    m = np.asarray(measured, float)[rows]
    mean = np.empty((len(rows), 4))
    m2 = np.empty((len(rows), 4))
    neff = np.empty(len(rows))
    for s in range(0, len(rows), CHUNK):
        W = PW.PE.posterior(m[s:s + CHUNK], L, q)
        mean[s:s + CHUNK] = W @ P
        m2[s:s + CHUNK] = W @ P2
        neff[s:s + CHUNK] = 1.0 / (W ** 2).sum(1)
    sd = np.sqrt(np.clip(m2 - mean ** 2, 0, None))
    names = ("kio", "rho", "V", "vi")
    np.savez_compressed(out, ras_idx=ras, region=region, n_eff=neff.astype(np.float32),
                        **{f"mean_{n}": mean[:, j] for j, n in enumerate(names)},
                        **{f"sd_{n}": sd[:, j].astype(np.float32) for j, n in enumerate(names)})
    return time.time() - t0, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="run at most this many jobs (timing test)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    mine = jobs()[a.worker::a.nworkers]
    todo = [j for j in mine if not (OUT / f"{j[0]}_{j[1]}_{j[2]}.npz").is_file()][:a.limit]
    print(f"worker {a.worker}/{a.nworkers}: {len(todo)} of {len(mine)} jobs to do", flush=True)
    if not todo:
        return
    lib, meta = load_library(str(LIB)), load_library_meta(str(LIB))
    cache = {}
    for i, (sub, ses, arm) in enumerate(todo, 1):
        r = run_job(lib, meta, sub, ses, arm, cache)
        if r:
            print(f"  [{a.worker}] {i}/{len(todo)} {sub} {ses} {arm}: {r[1]} voxels, {r[0]:.0f} s", flush=True)


if __name__ == "__main__":
    main()
