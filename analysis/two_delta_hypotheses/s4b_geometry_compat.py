"""A4 follow-up: is the nine-shell geometry compatible with each single-Delta dataset on its own (prior-free)?

Per voxel: geometry g* = library (rho, V) node nearest the A8 posterior mean (log rho, log V). For each protocol,
profile -2 log L of that geometry = [min over k_io of SSE at g*] - [global min SSE], in units of sigma^2, using both
sigma_m (published) and the measured full-average noise (outputs/a3_noise_splits.csv, per shell).
Also the same for the single-Delta protocol's OWN posterior-mean geometry, as a reference.
Writes outputs/a4_geometry_compat.csv.  Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s4b_geometry_compat.py
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

import core as K
import s3_calibration as A3


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        cand = {arm: K.candidates(arm) for arm in K.ARMS}
    nz = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).sigma_full.median()
    L8, q8, P8, _ = cand["A8_all"]
    geo = np.round(P8["logrho"], 9) * 1e3 + np.round(P8["logV"], 9)
    ug, ginv = np.unique(geo, return_inverse=True)
    order = np.argsort(ginv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(ginv[order])) + 1]
    gr, gv = P8["logrho"][order][starts], P8["logV"][order][starts]
    rows = []
    for sub in K.SUBS:
        z, key = A3.load_shells(sub)
        m8 = z["full"][A3.arm_cols("A8_all", key)].T
        lr, lv = np.empty(len(m8)), np.empty(len(m8))
        for c0 in range(0, len(m8), 100):
            W8 = K.weights_from_sse(K.sse(m8[c0:c0 + 100], L8), q8)
            lr[c0:c0 + 100], lv[c0:c0 + 100] = W8 @ P8["logrho"], W8 @ P8["logV"]
        gstar = np.argmin((gr[None, :] - lr[:, None]) ** 2 + (gv[None, :] - lv[:, None]) ** 2, 1)
        for arm in K.ARMS:
            L, q, P, trip = cand[arm]
            m = z["full"][A3.arm_cols(arm, key)].T
            sig = np.array([nz[(float(D), float(b))] for _, D, b in trip])
            for lik, s in (("sigma_m", np.full(len(trip), K.SIGMA_M)), ("measured", sig)):
                d_star, d_own, smin = (np.empty(len(m)) for _ in range(3))
                for c0 in range(0, len(m), 100):
                    c = slice(c0, c0 + 100)
                    S = K.sse(m[c] / s, L / s)                    # chi^2 units directly
                    smin[c] = S.min(1)
                    prof = np.minimum.reduceat(S[:, order], starts, axis=1)   # profile over k_io per geometry
                    n = len(S)
                    d_star[c] = prof[np.arange(n), gstar[c]] - smin[c]
                    W = K.weights_from_sse(S * K.SIGMA_M ** 2, q)
                    own = np.argmin((gr[None, :] - (W @ P["logrho"])[:, None]) ** 2 +
                                    (gv[None, :] - (W @ P["logV"])[:, None]) ** 2, 1)
                    d_own[c] = prof[np.arange(n), own] - smin[c]
                    del S, W, prof
                for r, reg in enumerate(K.GM):
                    sl = z["region"] == r
                    rows.append(dict(sub=sub, arm=arm, lik=lik, region=reg,
                                     d_nine_median=float(np.median(d_star[sl])),
                                     frac_nine_in_95pt=float(np.mean(d_star[sl] <= 3.84)),
                                     frac_nine_in_95sim=float(np.mean(d_star[sl] <= 7.81)),
                                     d_own_median=float(np.median(d_own[sl])),
                                     chi2_min_median=float(np.median(smin[sl])), n_shell=len(trip)))
        print(sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "a4_geometry_compat.csv", index=False)
    print(df.groupby(["lik", "arm"])[["d_nine_median", "frac_nine_in_95pt", "frac_nine_in_95sim", "d_own_median",
                                      "chi2_min_median"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
