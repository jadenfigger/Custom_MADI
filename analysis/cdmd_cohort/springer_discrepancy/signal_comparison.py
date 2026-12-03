"""Measured S/S0 (regional medians) next to the library signal at Springer's GM/WM points and at our fits, plus the
per-column median residual (measured - best library entry, fixed S0) of the MAP fit.

Library entries for the parameter points are the nearest (log distance in rho, V, k_io) candidates.

    python analysis/cdmd_cohort/springer_discrepancy/signal_comparison.py                # A8_all, b >= 1500
    python analysis/cdmd_cohort/springer_discrepancy/signal_comparison.py --set lowb     # L8_all, 14 shells
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import test_a_likelihood as T
from test_a_likelihood import C, prepare_bayes_candidates, load_library, load_library_meta

PTS = {**T.POINTS,
       "ours_GM_A8": dict(rho=1.098e6, V=0.762, kio=61.7),     # sub-001 A8 Bayes cortical GM medians
       "ours_WM_A8": dict(rho=1.147e6, V=0.546, kio=24.0)}     # sub-001 A8 Bayes cerebral WM medians
ARM = {"highb": "A8_all", "lowb": "L8_all"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(T.SETS), default="highb")
    which = ap.parse_args().set
    cfg, arm = T.SETS[which], ARM[which]
    lib = load_library(str(cfg["library"]))
    meta = load_library_meta(str(cfg["library"]))
    geom = C.get_geom(T.SUB, T.SES, T.PART)
    measured, fit_triples, mask_idx, shape, mask_path = T.load_arm(arm, meta["b_values"], cfg["arms_dir"],
                                                                   cfg["arms"])
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    ras2row = T.native_rows_for_ras(mask_path, mask_idx, shape)
    cols = [f"D{int(D)}_b{int(b)}" for _, D, b in fit_triples]
    l2 = np.sum(L * L, axis=1)
    rows = []
    for reg in ["cortical_GM", "cerebral_WM"]:
        m = measured[ras2row[geom.region_idx()[reg]]]
        rows.append(dict(series=f"measured {reg} median", **dict(zip(cols, np.median(m, axis=0)))))
        rows.append(dict(series=f"measured {reg} p10", **dict(zip(cols, np.percentile(m, 10, axis=0)))))
        rows.append(dict(series=f"measured {reg} p90", **dict(zip(cols, np.percentile(m, 90, axis=0)))))
        best = np.concatenate([np.argmin(l2[None, :] - 2.0 * m[i:i + 2000] @ L.T, axis=1)
                               for i in range(0, len(m), 2000)])
        resid = m - L[best]
        rows.append(dict(series=f"MAP residual {reg} median (measured - fit)",
                         **dict(zip(cols, np.median(resid, axis=0)))))
        rows.append(dict(series=f"MAP residual {reg} median |.| / sigma_m",
                         **dict(zip(cols, np.median(np.abs(resid), axis=0) / T.SIGMA_M))))
    for name, p in PTS.items():
        k = T.nearest_entry(kios, rhos, Vs, p)
        rows.append(dict(series=f"library {name} (k {kios[k]:.0f}, rho {rhos[k]/1e6:.3f}e6, V {Vs[k]:.2f})",
                         **dict(zip(cols, L[k]))))
    fw = [x for x in lib if x.is_free_water][0]
    e = np.asarray(fw.vector, float)[T._grid_columns(fit_triples, meta["delta_pairs"], meta["b_values"], meta["n_b"])]
    rows.append(dict(series="library free water", **dict(zip(cols, e))))
    df = pd.DataFrame(rows)
    df.to_csv(T.OUT / f"signal_comparison_{arm}.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
