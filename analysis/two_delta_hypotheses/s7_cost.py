"""C1 / explanations 3 and 5: does the two-Delta advantage survive realistic noise and honest cost accounting?

Truths: 40 grey-matter voxels (8 per region, interleaved, seeded 20261103), truth = library entry nearest the voxel's nine-shell
posterior mean (as in s3_calibration.py).  For every protocol and scenario, NREP synthetic datasets
m = S_truth + N(0, diag(sigma_shell^2)) are refitted, and the median posterior SD/mean (and SD of ln(rho/V), ln v_i)
is reported, with 90% coverage of the truth.

Data-noise scenarios (sigma per shell; measured values from outputs/a3_noise_splits.csv, median over sub x region):
  measured     : each shell's measured full-average noise (32-direction shells ~sqrt(2) noisier)
  equal_volume : every shell at the 64-direction noise level (each protocol 192 volumes)
  te_short_T2_{70,90,110} : as `measured`, but Delta19-only protocols get sigma / exp(25 ms / T2) — a dedicated short-TE
                 scan (TE 77 -> ~52 ms is an ASSUMED placeholder; the real minimum TE is not in the release)
Likelihood: `published` (fixed sigma_m = 0.010934, every shell) or `calibrated` (the true per-shell sigma).
Writes outputs/c1_cost.csv.  Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s7_cost.py [--nrep 200]
"""
from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np
import pandas as pd

import core as K
import s3_calibration as A3

SEED = 20261103


def fit_summ(m, L, q, P, sig_lik, truth):
    s = K.SIGMA_M / sig_lik                                   # rescale columns so weights_from_sse can use sigma_m
    W = K.weights_from_sse(K.sse(m * s, L * s), q)
    out = {}
    for p in ("rho", "V", "kio", "vi"):
        mu, sd = K.wmoments(W, P[p])
        x = P[p]
        cdf = W @ ((x < truth[p]) + 0.5 * (x == truth[p]))
        out[f"{p}_relsd"] = float(np.median(sd / mu))
        out[f"{p}_cover90"] = float(np.mean((cdf >= 0.05) & (cdf <= 0.95)))
        out[f"{p}_relbias"] = float(np.median(mu / truth[p] - 1))
    for name, x in (("sdlog_diff", P["logrho"] - P["logV"]), ("sdlog_vi", P["logrho"] + P["logV"])):
        out[name] = float(np.median(K.wmoments(W, x)[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=150)
    ap.add_argument("--ntruth", type=int, default=8, help="per region")
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        cand = {arm: K.candidates(arm) for arm in K.ARMS}
    nz = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).sigma_full.median()
    nd = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).n_dirs.median()
    sig64 = float(nz[[k for k in nz.index if nd[k] >= 64]].median())   # 64-direction shells
    rng = np.random.default_rng(SEED)
    L8, q8, P8, _ = cand["A8_all"]
    ps = np.array([np.sqrt(np.cov(P8[p], aweights=q8)) for p in ("logrho", "logV", "kio")])
    X8 = np.stack([P8["logrho"], P8["logV"], P8["kio"]], 1) / ps
    truths = []
    for i in range(a.ntruth):                     # interleaved by region
        for r in range(len(K.GM)):
            sub = rng.choice(K.SUBS)
            z, key = A3.load_shells(sub)
            v = int(rng.choice(np.flatnonzero(z["region"] == r)))
            F = A3.post_summ(z["full"][A3.arm_cols("A8_all", key), v][None, :], L8, q8, P8)
            mu = np.array([F["logrho"][0][0], F["logV"][0][0], F["kio"][0][0]]) / ps
            truths.append((K.GM[r], int(np.argmin(((X8 - mu) ** 2).sum(1)))))
    rows = []
    for it, (region, t) in enumerate(truths):
        truth = {p: P8[p][t] for p in ("rho", "V", "kio", "vi")}
        for arm in K.ARMS:
            L, q, P, trip = cand[arm]
            meas_sig = np.array([nz[(float(D), float(b))] for _, D, b in trip])
            single19 = all(D == 19 for _, D, _ in trip)
            scen = {"measured": meas_sig, "equal_volume": np.full(len(trip), sig64)}
            for T2 in (70, 90, 110):
                scen[f"te_short_T2_{T2}"] = meas_sig / (np.exp(25 / T2) if single19 else 1.0)
            for sname, sig in scen.items():
                noise = rng.normal(0, 1, (a.nrep, len(trip))) * sig
                m = L[t][None, :] + noise
                for lik, sl in (("published", np.full(len(trip), K.SIGMA_M)), ("calibrated", sig)):
                    if lik == "published" and sname.startswith("te_short"):
                        continue
                    rows.append(dict(truth=it, region=region, arm=arm, scenario=sname, likelihood=lik,
                                     **fit_summ(m, L, q, P, sl, truth)))
        if (it + 1) % 5 == 0:
            print(f"truth {it + 1}/{len(truths)}", flush=True)
            pd.DataFrame(rows).to_csv(K.OUT / "c1_cost.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "c1_cost.csv", index=False)
    summ = df.groupby(["scenario", "likelihood", "arm"])[
        ["rho_relsd", "V_relsd", "kio_relsd", "sdlog_diff", "rho_cover90", "kio_cover90", "rho_relbias", "kio_relbias"]
    ].median().round(3)
    print(summ.to_string())
    summ.to_csv(K.OUT / "c1_cost_summary.csv")


if __name__ == "__main__":
    main()
