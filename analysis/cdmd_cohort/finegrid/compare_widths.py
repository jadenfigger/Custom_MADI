"""Posterior-to-prior 90% width and effective entry count for sub-002 with the original and the 2x rho/V library.

Same voxels (seed 20261024, 400 per region), regions, posterior and interval definition as
pi_update/posterior_width.py; prior widths are recomputed for each library. Writes finegrid/compare_widths_sub-002.csv.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/compare_widths.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi_update"))
import posterior_width as PW  # noqa: E402  (prior_explainer, common, fit_data, madi on the path)
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

C = PW.C
SUB = "sub-002"
REGIONS = ["cortical_GM", "putamen"]
LIBS = {"original": PW.PE.LIB, "rhoV2x": C.REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"}


def main():
    reg = C.get_geom(SUB, "ses-01", "real").region_idx()
    rng = np.random.default_rng(20261024)                      # same draw order as posterior_width.py
    pick = {r: (rng.choice(reg[r], PW.N_VOX, replace=False) if len(reg[r]) > PW.N_VOX else reg[r]) for r in PW.GM}
    rows = []
    for lname, path in LIBS.items():
        lib, meta = load_library(str(path)), load_library_meta(str(path))
        prior_w = None
        for arm in PW.ARMS:
            measured, fit_triples, mask_idx, shape, mask_path = PW.load_arm(SUB, arm, meta["b_values"])
            L, kios, rhos, Vs, q = prepare_bayes_candidates(
                lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
                fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
            L, q = np.asarray(L, float), np.asarray(q, float)
            par = {"kio": np.asarray(kios, float), "rho": np.log10(np.asarray(rhos, float) / 1e6),
                   "V": np.log10(np.asarray(Vs, float))}
            order = {k: np.argsort(v) for k, v in par.items()}
            if prior_w is None:
                prior_w = {k: float(PW.interval_width(q[None, :], order[k], par[k][order[k]])[0]) for k in par}
            for region in REGIONS:
                r_idx = PW.PE.native_rows(mask_path, mask_idx, shape, pick[region])
                W = PW.PE.posterior(measured[r_idx[r_idx >= 0]], L, q)
                rec = dict(library=lname, arm=arm, region=region, n_candidates=len(q),
                           n_eff=float(np.median(1 / (W ** 2).sum(1))))
                for k in par:
                    rec[f"width_{k}"] = float(np.median(PW.interval_width(W, order[k], par[k][order[k]]) / prior_w[k]))
                    rec[f"mean_{k}"] = float(np.median(W @ (10 ** par[k] if k != "kio" else par[k])))
                rows.append(rec)
            print(f"  {lname} {arm}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "compare_widths_sub-002.csv", index=False, float_format="%.4g")
    piv = df.pivot_table(index=["region", "arm"], columns="library",
                         values=["n_eff", "width_kio", "width_rho", "width_V", "mean_kio", "mean_rho", "mean_V"])
    pd.set_option("display.width", 250)
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
