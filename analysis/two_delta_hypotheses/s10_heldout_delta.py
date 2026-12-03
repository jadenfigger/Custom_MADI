"""C3 (MADI part): does a fit at one diffusion time predict the other?

Per voxel (14 subjects x 600 voxels), fit all shells of one Delta (A6 = Delta19, five shells; A7 = Delta49, four shells)
with the published posterior, and predict the other Delta's shells by the posterior-predictive mean (entry order is
identical across protocols, so the prediction is W @ L_other).  Score in chi^2 with the measured per-shell noise
(outputs/a3_noise_splits.csv), against two references: the other Delta's own best fit (chi^2_min of A7 / A6), and the
nine-shell fit's chi^2 restricted to those shells.  Residual pattern per held-out shell reported.
Writes outputs/c3_heldout_delta.csv.  Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s10_heldout_delta.py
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
        cand = {arm: K.candidates(arm) for arm in ("A6_D19_all", "A7_D49_all", "A8_all")}
    nz = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).sigma_full.median()
    rows, shell_rows = [], []
    for sub in K.SUBS:
        z, key = A3.load_shells(sub)
        for src, dst in (("A6_D19_all", "A7_D49_all"), ("A7_D49_all", "A6_D19_all")):
            Ls, qs, _, _ = cand[src]
            Ld, _, _, td = cand[dst]
            L8, q8, _, t8 = cand["A8_all"]
            sig = np.array([nz[(float(D), float(b))] for _, D, b in td])
            ms = z["full"][A3.arm_cols(src, key)].T
            md = z["full"][A3.arm_cols(dst, key)].T
            m8 = z["full"][A3.arm_cols("A8_all", key)].T
            cols8 = [list(t8).index(t) for t in td]
            pred, own, nine = (np.empty_like(md) for _ in range(3))
            for c0 in range(0, len(md), 100):
                c = slice(c0, c0 + 100)
                W = K.weights_from_sse(K.sse(ms[c], Ls), qs)
                pred[c] = W @ Ld
                S = K.sse(md[c] / sig, Ld / sig)
                own[c] = Ld[S.argmin(1)]
                W8 = K.weights_from_sse(K.sse(m8[c], L8), q8)
                nine[c] = W8 @ L8[:, cols8]
            chi = lambda p: (((md - p) / sig) ** 2).sum(1)
            for r, reg in enumerate(K.GM):
                s = z["region"] == r
                rows.append(dict(sub=sub, fit=src, predict=dst, region=reg, n_shell=len(td),
                                 chi2_heldout=float(np.median(chi(pred)[s])), chi2_own_best=float(np.median(chi(own)[s])),
                                 chi2_nine_on_these=float(np.median(chi(nine)[s]))))
                for j, (_, D, b) in enumerate(td):
                    shell_rows.append(dict(sub=sub, fit=src, region=reg, Delta=D, b=b,
                                           resid_heldout=float(np.median(((md - pred) / sig)[s, j])),
                                           resid_nine=float(np.median(((md - nine) / sig)[s, j]))))
        print(sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "c3_heldout_delta.csv", index=False)
    pd.DataFrame(shell_rows).to_csv(K.OUT / "c3_heldout_delta_shells.csv", index=False)
    print(df.groupby(["fit", "region"])[["chi2_heldout", "chi2_own_best", "chi2_nine_on_these"]].median().round(2).to_string())
    sh = pd.DataFrame(shell_rows).groupby(["fit", "Delta", "b", "region"])[["resid_heldout", "resid_nine"]].median()
    print(sh.unstack("region").round(2).to_string())


if __name__ == "__main__":
    main()
