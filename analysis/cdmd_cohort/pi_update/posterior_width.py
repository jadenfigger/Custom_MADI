"""Posterior width relative to the prior, per voxel, for the seven protocols in five grey-matter regions.

Width = (posterior 90% credible interval) / (prior 90% interval), on a log10 scale for rho and V (scale parameters
spanning ~3 decades) and a linear scale for k_io. 1 = the data did not narrow the prior; it does not depend on where the
estimate lies, unlike SD / mean. Prior 90% intervals (library quadrature prior, v_i 0.4-0.99): k_io 6-125 s^-1,
rho 10^-1.86 - 10^0.86 x 10^6 cells/uL, V 10^-1.04 - 10^1.69 pL.

Posteriors are recomputed exactly as scripts/fit_data.py --method bayes does (prepare_bayes_candidates, quadrature
prior, Gaussian likelihood, sigma_m = 0.010934) for up to N_VOX random voxels per region (inclusion mask), sub-001..014
ses-01 part-real. Per subject and region the median voxel width is stored.

Writes pi_update/posterior_width.csv.  Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/posterior_width.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prior_explainer as PE  # noqa: E402  (repo / scripts paths, native_rows, posterior)
import common as C  # noqa: E402
import fit_data as FD  # noqa: E402
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

ARMS = {"A1_D19": [19], "A6_D19_all": [19], "A2_D49": [49], "A7_D49_all": [49], "A3_mixA": [19, 49],
        "A4_mixB": [19, 49], "A8_all": [19, 49]}
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]
N_VOX = 400
OUT = HERE / "posterior_width.csv"


def load_arm(sub, arm, lib_b_values, ses="ses-01"):
    d = C.PREP / sub / ses / "dwi" / "arms"
    specs = []
    for D in ARMS[arm]:
        stem = d / f"{sub}_{ses}_part-real_arm-{arm}_acq-delta{D}_dwi"
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
    mask_path, _ = C.seg_files(sub, ses, "real")
    measured, fit_triples, _aff, mask_idx, shape, _ = FD.load_dwi_and_average(
        specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None)
    return np.asarray(measured, float), fit_triples, mask_idx, shape, mask_path


def interval_width(W, x_sorted_order, x_sorted, lo=0.05, hi=0.95):
    """Weighted 5-95% interval width per row of W (n_vox, n_entries), entries presorted by x."""
    cw = np.cumsum(W[:, x_sorted_order], axis=1)
    cw /= cw[:, -1:]
    i_lo = (cw < lo).sum(1)
    i_hi = np.minimum((cw < hi).sum(1), cw.shape[1] - 1)
    return x_sorted[i_hi] - x_sorted[i_lo]


def main():
    lib = load_library(str(PE.LIB))
    meta = load_library_meta(str(PE.LIB))
    rows = []
    prior_w = None
    for sub in SUBS:
        reg = C.get_geom(sub, "ses-01", "real").region_idx()
        rng = np.random.default_rng(20261024)
        pick = {r: (rng.choice(reg[r], N_VOX, replace=False) if len(reg[r]) > N_VOX else reg[r]) for r in GM}
        for arm in ARMS:
            measured, fit_triples, mask_idx, shape, mask_path = load_arm(sub, arm, meta["b_values"])
            L, kios, rhos, Vs, q = prepare_bayes_candidates(
                lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
                fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
            L = np.asarray(L, float)
            q = np.asarray(q, float)
            par = {"kio": np.asarray(kios, float), "rho": np.log10(np.asarray(rhos, float) / 1e6),
                   "V": np.log10(np.asarray(Vs, float))}
            order = {k: np.argsort(v) for k, v in par.items()}
            if prior_w is None:
                prior_w = {k: float(interval_width(q[None, :], order[k], par[k][order[k]])[0]) for k in par}
                print("prior 90% widths (k_io linear, rho/V log10):", prior_w, flush=True)
            for region in GM:
                r_idx = PE.native_rows(mask_path, mask_idx, shape, pick[region])
                m = measured[r_idx[r_idx >= 0]]
                W = PE.posterior(m, L, q)
                rec = dict(sub=sub, arm=arm, region=region, n_vox=len(m))
                for k in par:
                    w = interval_width(W, order[k], par[k][order[k]]) / prior_w[k]
                    rec[f"width_{k}"] = float(np.median(w))
                rows.append(rec)
            print(f"  {sub} {arm}", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.5g")
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format="%.5g")
    print(df.groupby(["arm"])[["width_kio", "width_rho", "width_V"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
