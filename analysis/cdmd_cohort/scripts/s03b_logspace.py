"""Step 3b-log: posterior/prior spread in the coordinates where the prior is flat.

Why. The library grid is uniform in log(rho), log(V) and linear in k_io. Its quadrature weights make the joint prior uniform in
physical (rho, V, k_io) inside the v_i = rho*V*1e-6 band [0.40, 0.99]. On that hyperbolic band the marginal prior of rho
(and of V) is proportional to 1/rho, i.e. log-uniform over ~3 decades, while k_io and v_i are uniform in linear units
(see pi_update/prior_explainer_marginals.png). A linear SD of a log-uniform variable is set by its top decade, so the
linear "posterior SD / prior SD" for rho and V mostly reflects where a posterior lands, not how narrow it is. For example,
V's linear ratio is ~0.01 for every arm, and a single-Delta rho posterior that sits in the high-rho tail can exceed 1.
The informative, scale-free measure is SD(log rho)_posterior / SD(log rho)_prior (same for V): the fraction of the prior's
log-width that remains. For k_io and v_i, whose prior is flat in linear units, the linear ratio is kept.

What. fit_data.py saves only linear posterior moments, so the posterior is recomputed for every finished part-real Bayes
fit, exactly as fit_data.py does it:
  - data: fit_data.load_dwi_and_average on the arm-subset NIfTIs;
  - candidates and quadrature weights: madi.fitters.prepare_bayes_candidates (v_i 0.40-0.99, no rho cap, no free water);
  - weights: w_i ~ q_i exp(-SSE_i / 2 sigma_m^2), with sigma_m 0.010934.
This is done over the inclusion-mask voxels of the 9 regions.
Validation per fit: the recomputed linear posterior mean and SD of rho, and the mean of k_io, are compared with the production
maps (rho_mean, rho_std, kio_mean); the 99th percentile of the relative difference is stored and must be < 1e-3.

Outputs: outputs/prior_shrinkage_log.csv (per session x arm x region voxel medians; incremental, keyed by fit timing.json
mtime) and outputs/prior_info_log.json (prior SDs of log rho, log V, k_io, v_i).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time

import numpy as np
import pandas as pd

import common as C

sys.path.insert(0, str(C.REPO))
sys.path.insert(0, str(C.REPO / "scripts"))

LIB = C.REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
SIGMA_M = C.SIGMA_M
VI_MIN, VI_MAX = 0.40, 0.99
ARM_DELTAS = {"A1_D19": [19], "A2_D49": [49], "A3_mixA": [19, 49], "A4_mixB": [19, 49], "A8_all": [19, 49]}
CHUNK = 1000
VALID_TOL = 1e-3


def _row_map(mask_path, mask_idx, shape):
    """RAS-canonical flat voxel index -> row of fit_data's measured matrix (-1 = not in mask).
    Same mapping as springer_discrepancy/test_a_likelihood.native_rows_for_ras."""
    import nibabel as nib
    img = nib.load(str(mask_path))
    idx_native = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    idx_img = nib.as_closest_canonical(nib.Nifti1Image(idx_native.astype(np.float64), img.affine))
    idx_ras = np.rint(np.asanyarray(idx_img.dataobj)).astype(np.int64).ravel()
    row_of_native = np.full(int(np.prod(shape)), -1, np.int64)
    row_of_native[np.ravel_multi_index(mask_idx, shape)] = np.arange(len(mask_idx[0]))
    return row_of_native[idx_ras]


def _load_arm(FD, sub, ses, arm, lib_b_values):
    arms_dir = C.PREP / sub / ses / "dwi" / "arms"
    specs = []
    for D in ARM_DELTAS[arm]:
        stem = arms_dir / f"{sub}_{ses}_part-real_arm-{arm}_acq-delta{D}_dwi"
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
    mask_path, _ = C.seg_files(sub, ses, "real")
    with contextlib.redirect_stdout(io.StringIO()):
        measured, fit_triples, _aff, mask_idx, shape, _ = FD.load_dwi_and_average(
            specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None)
    return np.asarray(measured, float), fit_triples, mask_idx, shape, mask_path


def _wsd(x, w):
    w = w / w.sum()
    m = np.sum(w * x)
    return float(np.sqrt(np.sum(w * (x - m) ** 2)))


def run(force=False):
    t0 = time.time()
    import fit_data as FD
    from madi.fitters import prepare_bayes_candidates
    from madi.library import load_library, load_library_meta

    f_out = C.OUTPUTS / "prior_shrinkage_log.csv"
    old = pd.read_csv(f_out) if (f_out.exists() and not force) else pd.DataFrame()
    done = {k: g for k, g in old.groupby(["sub", "ses", "arm"])} if len(old) else {}

    lib = load_library(str(LIB))
    meta = load_library_meta(str(LIB))
    cand = {}  # arm -> (L, params, q); candidate columns depend on the arm only
    prior = None
    rows, n_new, n_reuse = [], 0, 0
    for sub, ses in C.all_sessions():
        if "real" not in C.parts_for(sub) or not C.geom_available(sub, ses, "real"):
            continue
        geom = None
        for arm in C.BAYES_ARMS:
            fdir = C.fit_folder(sub, ses, "real", arm, "bayes")
            if not C.fit_ok(fdir):
                continue
            mt = C.fit_mtime(fdir)
            g = done.get((sub, ses, arm))
            if g is not None and len(g) == len(C.REGION_NAMES) and (g.fit_mtime == mt).all():
                rows.extend(g.to_dict("records"))
                n_reuse += 1
                continue
            measured, fit_triples, mask_idx, shape, mask_path = _load_arm(FD, sub, ses, arm, meta["b_values"])
            if arm not in cand:
                L, kios, rhos, Vs, q = prepare_bayes_candidates(
                    lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
                    fit_triples=fit_triples, vi_min=VI_MIN, vi_max=VI_MAX, rho_max=None, include_free_water=False)
                rho = np.asarray(rhos, float) / C.RHO_SCALE
                V = np.asarray(Vs, float)
                par = dict(kio=np.asarray(kios, float), rho=rho, V=V, vi=rho * V, lnrho=np.log(rho), lnV=np.log(V))
                q = np.asarray(q, float)
                cand[arm] = (np.asarray(L, float), par, q)
                if prior is None:
                    prior = {k: _wsd(v, q) for k, v in par.items()}
                    prior["note"] = ("prior SDs under the quadrature weights; ratios use lnrho/lnV for rho/V and linear "
                                     "units for kio/vi")
                    (C.OUTPUTS / "prior_info_log.json").write_text(json.dumps(prior, indent=2), encoding="utf-8")
            L, par, q = cand[arm]
            logq = np.log(q)
            l2 = (L ** 2).sum(1)
            Xmat = np.stack([par[k] for k in ("kio", "rho", "V", "vi", "lnrho", "lnV")], 1)
            X2 = Xmat ** 2
            if geom is None:
                geom = C.get_geom(sub, ses, "real")
            ridx = geom.region_idx()
            rmap = _row_map(mask_path, mask_idx, shape)
            prod = {k: C.load_ras(fdir / f"{k}.nii.gz", dtype=np.float64)[0].ravel() for k in ("rho_mean", "rho_std", "kio_mean")}
            for region in C.REGION_NAMES:
                ras = ridx[region]
                r = rmap[ras]
                keep = r >= 0
                ras, r = ras[keep], r[keep]
                M = measured[r]
                mom1 = np.empty((len(r), 6))
                mom2 = np.empty((len(r), 6))
                for s in range(0, len(r), CHUNK):
                    m = M[s:s + CHUNK]
                    sse = np.clip((m ** 2).sum(1)[:, None] + l2[None, :] - 2.0 * m @ L.T, 0, None)
                    lw = logq[None, :] - sse / (2.0 * SIGMA_M ** 2)
                    lw -= lw.max(1, keepdims=True)
                    W = np.exp(lw)
                    W /= W.sum(1, keepdims=True)
                    mom1[s:s + CHUNK] = W @ Xmat
                    mom2[s:s + CHUNK] = W @ X2
                sd = np.sqrt(np.clip(mom2 - mom1 ** 2, 0, None))
                # validation against production maps (same voxels)
                pr_mean = prod["rho_mean"][ras] / C.RHO_SCALE
                pr_sd = prod["rho_std"][ras] / C.RHO_SCALE
                pk = prod["kio_mean"][ras]
                with np.errstate(divide="ignore", invalid="ignore"):
                    e1 = np.abs(mom1[:, 1] - pr_mean) / np.abs(pr_mean)
                    e2 = np.abs(sd[:, 1] - pr_sd) / np.abs(pr_sd)
                    e3 = np.abs(mom1[:, 0] - pk) / np.maximum(np.abs(pk), 1e-6)
                err = float(np.nanpercentile(np.concatenate([e1, e2, e3]), 99)) if len(r) else np.nan
                rows.append(dict(sub=sub, ses=ses, part="real", arm=arm, region=region, n_vox=len(r), fit_mtime=mt,
                                 sdratio_log_rho=C.nanmed(sd[:, 4] / prior["lnrho"]),
                                 sdratio_log_V=C.nanmed(sd[:, 5] / prior["lnV"]),
                                 sdratio_lin_rho=C.nanmed(sd[:, 1] / prior["rho"]),
                                 sdratio_lin_V=C.nanmed(sd[:, 2] / prior["V"]),
                                 sdratio_kio=C.nanmed(sd[:, 0] / prior["kio"]),
                                 sdratio_vi=C.nanmed(sd[:, 3] / prior["vi"]),
                                 valid_p99_relerr=err))
                if np.isfinite(err) and err > VALID_TOL:
                    C.note(f"step 3b-log: {sub} {ses} {arm} {region}: recomputed posterior differs from production "
                           f"(p99 rel err {err:.2e})")
            n_new += 1
            print(f"  3b-log {sub} {ses} {arm}: {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(f_out, index=False, float_format="%.6g")  # checkpoint
    if not rows:
        C.note("step 3b-log: no part-real Bayes fits found")
        return None
    out = pd.DataFrame(rows)
    out.to_csv(f_out, index=False, float_format="%.6g")
    print(f"step 3b-log: {n_new} fits recomputed, {n_reuse} reused, {time.time() - t0:.0f}s; "
          f"max p99 validation error {out.valid_p99_relerr.max():.2e}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    run(**vars(ap.parse_args()))
