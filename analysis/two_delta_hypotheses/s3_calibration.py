"""A3: audit the noise model and the posterior scale against repeats.

(a) Measured noise.  Within-session odd/even direction splits (s2_extract_shells.py) give independent repeats of every
    shell average with no registration: sigma_full(shell) = robust SD(m_A - m_B) / 2.  Compared with sigma_m = 0.010934
    and the b0-based estimate in the prep JSON.
(b) Between-session signal (near-model-free).  ses-02 shell averages are trilinearly interpolated into ses-01 space with
    the cohort registration (analysis/cdmd_cohort/outputs/registration); the variance of m1 - m2 is compared with the
    thermal prediction sigma^2 (1 + sum w^2) to give the repositioning + physiological excess, per shell.
(c) Parameter-level split repeat.  Posterior means of the two half datasets under the unchanged pipeline (sigma_m):
    s^2 = (theta_A - theta_B)^2 / 2 estimates the sampling variance of the posterior mean at half-data noise.
(d) Simulation.  50 voxels (10 per region interleaved, across subjects, seeded); truth = library entry nearest the nine-shell
    posterior mean (scaled log rho, log V, k_io); 300 synthetic datasets per voxel, protocol and noise level
    {sigma_m, sigma_emp, sqrt(2) sigma_emp}, refitted through the identical posterior; spread of the posterior mean,
    mean posterior SD, 90% interval coverage and bias.
Coordinates: log rho, log V (natural log) and k_io; v_i also reported.  Seeds: 20261102 (+ per-voxel offsets).
Writes outputs/a3_*.csv.  Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s3_calibration.py [--nrep 500]
"""
from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np
import pandas as pd

import core as K

SEED = 20261102
PARS = ["logrho", "logV", "kio", "vi"]


def load_shells(sub, ses="ses-01"):
    z = np.load(K.OUT / f"shells_{sub}_{ses}.npz")
    key = {(float(d), float(b)): i for i, (d, b) in enumerate(z["shells"])}
    return z, key


def arm_cols(arm, key):
    trip = K.candidates(arm)[3]
    return [key[(float(D), float(b))] for _, D, b in trip]


def noise_from_splits():
    rows = []
    for sub in K.SUBS:
        z, key = load_shells(sub)
        d = z["half"][:, 0, :] - z["half"][:, 1, :]           # (shell, vox)
        for (D, b), i in key.items():
            for r, reg in enumerate(K.GM):
                x = d[i, z["region"] == r]
                mad = 1.4826 * np.median(np.abs(x - np.median(x)))
                rows.append(dict(sub=sub, Delta=D, b=b, region=reg, n_dirs=int(z["n_dirs"][i].sum()),
                                 sigma_full=mad / 2, sigma_full_sd=np.std(x) / 2))
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "a3_noise_splits.csv", index=False)
    return df


def between_session_signal():
    import nibabel as nib
    rows = []
    for sub in K.RESCAN:
        T = np.loadtxt(K.REPO / f"analysis/cdmd_cohort/outputs/registration/{sub}_ses02_to_ses01.txt")
        g1, g2 = K.C.get_geom(sub, "ses-01", "real"), K.C.get_geom(sub, "ses-02", "real")
        z, key = load_shells(sub)
        ras = z["ras"]
        ijk1 = np.array(np.unravel_index(ras, g1.shape))
        world = g1.affine @ np.r_[ijk1, np.ones((1, ijk1.shape[1]))]
        ijk2 = np.linalg.solve(g2.affine, T @ world)[:3]
        base = np.floor(ijk2).astype(int)
        frac = ijk2 - base
        for D in (19, 49):
            f1 = K.C.prep_file(sub, "ses-01", "real", D)
            f2 = K.C.prep_file(sub, "ses-02", "real", D)
            bv = np.loadtxt(K.C.prep_file(sub, "ses-01", "real", D, "bval")).ravel()
            bv2 = np.loadtxt(K.C.prep_file(sub, "ses-02", "real", D, "bval")).ravel()
            a1 = K.C.load_ras(f1, None, np.float64)[0]
            a2 = K.C.load_ras(f2, None, np.float64)[0]
            n1 = a1[..., 1:] / a1[..., :1]
            n2 = a2[..., 1:] / a2[..., :1]
            keep2 = g2.keep
            vals, sumw2 = 0, 0
            ok = np.ones(len(ras), bool)
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        w = (np.where(dx, frac[0], 1 - frac[0]) * np.where(dy, frac[1], 1 - frac[1]) *
                             np.where(dz, frac[2], 1 - frac[2]))
                        ii = np.clip(base[0] + dx, 0, g2.shape[0] - 1)
                        jj = np.clip(base[1] + dy, 0, g2.shape[1] - 1)
                        kk = np.clip(base[2] + dz, 0, g2.shape[2] - 1)
                        ok &= keep2[ii, jj, kk]
                        vals = vals + w[:, None] * n2[ii, jj, kk]
                        sumw2 = sumw2 + w ** 2
            m1 = n1.reshape(-1, n1.shape[-1])[ras]
            for c, b in enumerate(bv[1:]):
                c2 = int(np.argmin(np.abs(bv2[1:] - b)))
                if (float(D), float(b)) not in key:
                    continue
                i = key[(float(D), float(b))]
                dfull = z["half"][i, 0] - z["half"][i, 1]
                for r, reg in enumerate(K.GM):
                    s = (z["region"] == r) & ok
                    d = m1[s, c] - vals[s, c2]
                    sig = 1.4826 * np.median(np.abs(dfull[s] - np.median(dfull[s]))) / 2
                    var_obs = (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2
                    var_pred = sig ** 2 * (1 + np.median(sumw2[s]))
                    rows.append(dict(sub=sub, Delta=D, b=b, region=reg, n=int(s.sum()), sigma_within=sig,
                                     var_between_obs=var_obs, var_thermal_pred=var_pred,
                                     excess_ratio=var_obs / var_pred, median_sumw2=float(np.median(sumw2[s])),
                                     mean_diff=float(np.median(d))))
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "a3_between_session_signal.csv", index=False)
    return df


def post_summ(m, L, q, P, truth=None):
    """Posterior mean/SD per parameter; with `truth`, also the posterior CDF at the truth (mid-rank for ties), so
    that the 90% central interval covers the truth iff 0.05 <= CDF <= 0.95 (no quantile sorting needed)."""
    W = K.weights_from_sse(K.sse(m, L), q)
    out = {}
    for p in PARS:
        mu, sd = K.wmoments(W, P[p])
        out[p] = (mu, sd)
        if truth is not None:
            x = P[p]
            out[p + "_cdf"] = W @ ((x < truth[p]) + 0.5 * (x == truth[p]))
    return out


def split_retest():
    rows = []
    for sub in K.SUBS:
        z, key = load_shells(sub)
        for arm in K.ARMS:
            L, q, P, _ = K.candidates(arm)
            cols = arm_cols(arm, key)
            for h in (0, 1):
                pass
            A = post_summ(z["half"][cols, 0, :].T, L, q, P)
            B = post_summ(z["half"][cols, 1, :].T, L, q, P)
            F = post_summ(z["full"][cols].T, L, q, P)
            for r, reg in enumerate(K.GM):
                s = z["region"] == r
                rec = dict(sub=sub, arm=arm, region=reg)
                for p in PARS:
                    rec[f"{p}_s2_split"] = float(np.median((A[p][0][s] - B[p][0][s]) ** 2 / 2))
                    rec[f"{p}_postvar_half"] = float(np.median((A[p][1][s] ** 2 + B[p][1][s] ** 2) / 2))
                    rec[f"{p}_postvar_full"] = float(np.median(F[p][1][s] ** 2))
                rows.append(rec)
        print("split", sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "a3_split_retest.csv", index=False)
    return df


def simulate(nrep, sig_emp, nvox_per_region=10):
    rng = np.random.default_rng(SEED)
    L8, q8, P8, _ = K.candidates("A8_all")
    ps = np.array([np.sqrt(np.cov(P8[p], aweights=q8)) for p in ("logrho", "logV", "kio")])
    X8 = np.stack([P8["logrho"], P8["logV"], P8["kio"]], 1) / ps
    picks = []
    for i in range(nvox_per_region):              # interleaved by region so partial output covers all regions
        for r in range(len(K.GM)):
            sub = rng.choice(K.SUBS)
            z, key = load_shells(sub)
            ids = np.flatnonzero(z["region"] == r)
            picks.append((sub, r, int(rng.choice(ids))))
    rows = []
    levels = {"sigma_m": K.SIGMA_M, "sigma_emp": sig_emp, "sigma_emp_half": np.sqrt(2) * sig_emp}
    for iv, (sub, r, v) in enumerate(picks):
        z, key = load_shells(sub)
        m8 = z["full"][arm_cols("A8_all", key), v][None, :]
        F = post_summ(m8, L8, q8, P8)
        mu = np.array([F["logrho"][0][0], F["logV"][0][0], F["kio"][0][0]]) / ps
        t = int(np.argmin(((X8 - mu) ** 2).sum(1)))
        truth = {p: P8[p][t] for p in PARS}
        # library index of the truth entry in each arm's candidate set: identical order across arms
        for arm in K.ARMS:
            L, q, P, _ = K.candidates(arm)
            assert P["kio"][t] == truth["kio"] and P["logV"][t] == truth["logV"]
            for lev, sg in levels.items():
                noise = rng.normal(0, sg, (nrep, L.shape[1]))
                S = post_summ(L[t][None, :] + noise, L, q, P, truth=truth)
                rec = dict(vox=iv, sub=sub, region=K.GM[r], arm=arm, level=lev, sigma=sg)
                for p in PARS:
                    mus, sds = S[p]
                    cdf = S[p + "_cdf"]
                    rec[f"{p}_truth"] = truth[p]
                    rec[f"{p}_spread"] = float(np.std(mus))
                    rec[f"{p}_postsd"] = float(np.sqrt(np.mean(sds ** 2)))
                    rec[f"{p}_bias"] = float(np.mean(mus) - truth[p])
                    rec[f"{p}_cover90"] = float(np.mean((cdf >= 0.05) & (cdf <= 0.95)))
                    rec[f"{p}_relsd_lin"] = float(np.mean(sds / np.abs(mus))) if p in ("kio", "vi") else np.nan
                rows.append(rec)
        print(f"sim voxel {iv + 1}/{len(picks)}", flush=True)
        pd.DataFrame(rows).to_csv(K.OUT / "a3_simulation.csv", index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=300)
    ap.add_argument("--nvox", type=int, default=10, help="per region")
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        for arm in K.ARMS:
            K.candidates(arm)
    nz = noise_from_splits()
    sig_emp = float(np.sqrt(np.mean(nz.groupby(["Delta", "b"]).sigma_full.median().loc[
        [(float(D), float(b)) for _, D, b in K.candidates("A8_all")[3]]] ** 2)))
    print(f"empirical full-data shell noise (RMS over the 9 A8 shells, median over sub x region): {sig_emp:.5f} "
          f"(sigma_m = {K.SIGMA_M})", flush=True)
    if "between" not in a.skip:
        bs = between_session_signal()
        print(bs.groupby(["Delta", "b"]).excess_ratio.median().round(2).to_string(), flush=True)
    if "split" not in a.skip:
        split_retest()
    if "sim" not in a.skip:
        simulate(a.nrep, sig_emp, a.nvox)


if __name__ == "__main__":
    main()
