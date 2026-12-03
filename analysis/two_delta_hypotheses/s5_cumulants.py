"""B2: cumulant (DKI-type) summaries of each single-Delta decay, and the information content of the library.

Part 1  Per subject x region: region-mean decay (mean over the region's sampled voxels of the b0-normalised shell
signal), fitted separately at each Delta by weighted least squares on ln S (weights S^2, i.e. sigma_lnS ~ sigma/S).
  dki2500 : ln S = -bD + (bD)^2 K/6,  300 <= b <= 2500   (Delta19: 350,800,1500,2400; Delta49: 950,2300 = exactly
            determined, 2 shells for 2 parameters, no residual dof)
  dki3500 : same model, 300 <= b <= 3500                 (adds Delta19 b=3450)
  cum3    : ln S = -c1 b + c2 b^2/2 - c3 b^3/6, 300 <= b <= 6750 (Delta19: 350..6000, 7 shells; Delta49: 950,2300,4250,
            6750, 4 shells); D = c1, K = 3 c2/c1^2, c3 reported
  abs2    : 2-term model on the abstract's own shells (Delta19: 1500..6000; Delta49: 2300..9850)
b is handled in ms/um^2 (= b[s/mm^2]/1000) so D is in um^2/ms; c3 is the coefficient of -b^3/6 in those units.
Bootstrap: voxels resampled with replacement within region (200 resamples, seed 20261102), region-mean refitted; SD
reported.  Voxelwise fits (valid when all shell signals > 0) summarised by median / IQR.
Part 2  PCA of the (noiseless) library signal matrix restricted to the GM box (0.2<=V<=5 pL, 0.1<=rho<=5, kio<=130)
for A6_D19_all, A7_D49_all, A8_all, unweighted and q-weighted; 2-/3-term cumulant fit residuals on A6 (Delta19) and
A7 (Delta49) shells for all box entries, in units of sigma_m.
Writes outputs/b2_cumulants.csv, b2_cumulant_ratios.csv, b2_library_pca.csv, b2_cumulant_fit_residuals.csv.
Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s5_cumulants.py
"""
from __future__ import annotations

import contextlib
import io
import time

import numpy as np
import pandas as pd

import core as K

T0 = time.time()
SEED = 20261102
NBOOT = 200
SETS = {   # variant -> (order, {Delta: list of b})
    "dki2500": (2, {19: [350, 800, 1500, 2400], 49: [950, 2300]}),
    "dki3500": (2, {19: [350, 800, 1500, 2400, 3450], 49: [950, 2300]}),
    "cum3": (3, {19: [350, 800, 1500, 2400, 3450, 4750, 6000], 49: [950, 2300, 4250, 6750]}),
    "abs2": (2, {19: [1500, 2400, 3450, 4750, 6000], 49: [2300, 4250, 6750, 9850]}),
}


def wls_cumulant(S, b, order):
    """Batched weighted LS of ln S on [-b, b^2/2, -b^3/6][:order]; S (m, ns) positive, b (ns,) in ms/um^2.
    Returns c (m, order); rows with non-positive S -> NaN."""
    S = np.atleast_2d(S)
    bad = ~(S > 0).all(1)
    Sg = np.where(bad[:, None], 1.0, S)
    X = np.stack([-b, b ** 2 / 2, -b ** 3 / 6][:order], 1)           # (ns, order)
    y = np.log(Sg)
    w = Sg ** 2
    A = np.einsum("ms,sj,sk->mjk", w, X, X)
    r = np.einsum("ms,sj,ms->mj", w, X, y)
    c = np.linalg.solve(A, r[..., None])[..., 0]
    c[bad] = np.nan
    return c


def DK(c):
    D = c[:, 0]
    Kk = 3 * c[:, 1] / D ** 2
    c3 = c[:, 2] if c.shape[1] > 2 else np.full(len(c), np.nan)
    return D, Kk, c3


def load(sub):
    z = np.load(K.OUT / f"shells_{sub}_ses-01.npz")
    key = {(int(d), int(b)): i for i, (d, b) in enumerate(z["shells"])}
    return z["full"], z["region"], key


def part1():
    rng = np.random.default_rng(SEED)
    rows = []
    for sub in K.SUBS:
        full, region, key = load(sub)
        for r, reg in enumerate(K.GM):
            F = full[:, region == r]                        # (shell, nvox)
            nv = F.shape[1]
            idx = rng.integers(0, nv, (NBOOT, nv))
            boot = np.stack([F[:, ix].mean(1) for ix in idx])   # (NBOOT, shell)
            mean = F.mean(1)
            for var, (order, bs) in SETS.items():
                for D_, bl in bs.items():
                    cols = [key[(D_, b)] for b in bl]
                    b = np.array(bl, float) / 1000
                    c = wls_cumulant(mean[cols][None], b, order)
                    d, k, c3 = DK(c)
                    cb = wls_cumulant(boot[:, cols], b, order)
                    db, kb, c3b = DK(cb)
                    cv = wls_cumulant(F[cols].T, b, order)
                    dv, kv, c3v = DK(cv)
                    ok = np.isfinite(dv)
                    rows.append(dict(sub=sub, region=reg, Delta=D_, variant=var, order=order, n_shells=len(bl),
                                     exactly_determined=len(bl) == order, D=d[0], K=k[0], c3=c3[0],
                                     D_bootsd=np.nanstd(db, ddof=1), K_bootsd=np.nanstd(kb, ddof=1),
                                     c3_bootsd=np.nanstd(c3b, ddof=1), n_vox=nv, n_vox_valid=int(ok.sum()),
                                     vox_D_median=np.nanmedian(dv), vox_K_median=np.nanmedian(kv),
                                     vox_K_q25=np.nanpercentile(kv, 25), vox_K_q75=np.nanpercentile(kv, 75),
                                     vox_c3_median=np.nanmedian(c3v)))
        print("cumulants", sub, f"{time.time() - T0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "b2_cumulants.csv", index=False)
    return df


def part1_ratios(df):
    rows = []
    for var in SETS:
        for reg in K.GM + ["ALL_REGIONS"]:
            d = df[(df.variant == var) & ((df.region == reg) if reg != "ALL_REGIONS" else True)]
            a = d[d.Delta == 19].set_index(["sub", "region"])
            c = d[d.Delta == 49].set_index(["sub", "region"])
            agg = (lambda x: x.groupby(level="sub").median()) if reg == "ALL_REGIONS" else (lambda x: x)
            dr = agg(c.D / a.D)
            kr = agg(c.K / a.K)
            kd = agg(c.K - a.K)
            vkr = agg(c.vox_K_median / a.vox_K_median)
            q = lambda x: (np.nanmedian(x), np.nanpercentile(x, 25), np.nanpercentile(x, 75))
            rec = dict(variant=var, region=reg, n_subjects=int(len(dr)),
                       D19_median=np.nanmedian(a.D), D49_median=np.nanmedian(c.D),
                       K19_median=np.nanmedian(a.K), K49_median=np.nanmedian(c.K),
                       frac_K49_lt_K19=float(np.mean(kd < 0)), frac_D49_lt_D19=float(np.mean(dr < 1)))
            for nm, x in (("D49_over_D19", dr), ("K49_over_K19", kr), ("K49_minus_K19", kd),
                          ("voxmedian_K49_over_K19", vkr)):
                m, lo, hi = q(x.values)
                rec.update({f"{nm}_median": m, f"{nm}_q25": lo, f"{nm}_q75": hi})
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(K.OUT / "b2_cumulant_ratios.csv", index=False)
    return out


def cands(arm):
    with contextlib.redirect_stdout(io.StringIO()):
        return K.candidates(arm)


def part2():
    pca, res = [], []
    keep = None
    for arm in ["A6_D19_all", "A7_D49_all", "A8_all"]:
        L, q, P, trip = cands(arm)
        if keep is None:
            keep = (P["V"] >= 0.2) & (P["V"] <= 5) & (P["rho"] >= 0.1) & (P["rho"] <= 5) & (P["kio"] <= 130)
            print(f"fine library: {len(keep)} entries; GM-box {keep.sum()}")
        X = L[keep]
        w = q[keep] / q[keep].sum()
        for wname in ("unweighted", "q_weighted"):
            if wname == "unweighted":
                Xc = X - X.mean(0)
                sv = np.linalg.svd(Xc, compute_uv=False)
                sd = sv / np.sqrt(len(X) - 1)
                tot = (Xc ** 2).sum() / (len(X) - 1)
            else:
                mu = w @ X
                Xc = (X - mu) * np.sqrt(w)[:, None]
                sv = np.linalg.svd(Xc, compute_uv=False)
                sd = sv
                tot = (Xc ** 2).sum()
            rec = dict(arm=arm, weighting=wname, n_entries=int(keep.sum()), n_shells=L.shape[1],
                       n_gt_sigma=int((sd > K.SIGMA_M).sum()), n_gt_sigma_over3=int((sd > K.SIGMA_M / 3).sum()))
            for i in range(9):
                rec[f"sd{i + 1}"] = sd[i] if i < len(sd) else np.nan
                rec[f"sd{i + 1}_over_sigma"] = sd[i] / K.SIGMA_M if i < len(sd) else np.nan
                rec[f"varfrac{i + 1}"] = sd[i] ** 2 / tot if i < len(sd) else np.nan
            pca.append(rec)
        if arm in ("A6_D19_all", "A7_D49_all"):
            b = np.array([t[2] for t in trip]) / 1000
            pos = (X > 0).all(1)          # ln S needs positive signal; a few library entries have tiny negative values
            Xall, X = X, X[pos]
            for order in (2, 3):
                c = wls_cumulant(X, b, order)
                Xb = np.stack([-b, b ** 2 / 2, -b ** 3 / 6][:order], 1)
                fit = np.exp(c @ Xb.T)
                r = (X - fit) / K.SIGMA_M
                rms = np.sqrt((r ** 2).mean(1))            # RMS over shells
                eu = np.sqrt((r ** 2).sum(1))              # Euclidean residual norm / sigma_m
                D, Kk, _ = DK(c)
                res.append(dict(arm=arm, Delta=int(trip[0][1]), model=f"{order}-term", n_shells=len(b),
                                dof=len(b) - order, n_entries=int(pos.sum()), n_excluded_nonpositive=int((~pos).sum()),
                                rms_over_shells_median=np.median(rms), rms_over_shells_p95=np.percentile(rms, 95),
                                rms_over_shells_max=rms.max(),
                                euclid_norm_median=np.median(eu), euclid_norm_p95=np.percentile(eu, 95),
                                lib_D_median=np.median(D), lib_K_median=np.median(Kk),
                                lib_D_p05_p95=f"{np.percentile(D, 5):.3f}..{np.percentile(D, 95):.3f}",
                                lib_K_p05_p95=f"{np.percentile(Kk, 5):.3f}..{np.percentile(Kk, 95):.3f}"))
    pca = pd.DataFrame(pca)
    res = pd.DataFrame(res)
    pca.to_csv(K.OUT / "b2_library_pca.csv", index=False)
    res.to_csv(K.OUT / "b2_cumulant_fit_residuals.csv", index=False)
    return pca, res


def main():
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
    df = part1()
    rat = part1_ratios(df)
    print("\n=== b2 cumulant ratios (median over subjects; region-mean fits) ===")
    cols = ["variant", "region", "n_subjects", "D19_median", "D49_median", "K19_median", "K49_median",
            "D49_over_D19_median", "D49_over_D19_q25", "D49_over_D19_q75",
            "K49_over_K19_median", "K49_over_K19_q25", "K49_over_K19_q75", "frac_K49_lt_K19",
            "voxmedian_K49_over_K19_median"]
    print(rat[cols].round(3).to_string(index=False))
    print("\n=== median bootstrap SDs of region-mean fits ===")
    print(df.groupby(["variant", "Delta"])[["D_bootsd", "K_bootsd", "c3_bootsd"]].median().round(4).to_string())
    print("\nexactly determined fits (Delta49 dki2500/dki3500 = 2 shells for 2 parameters):",
          df[df.exactly_determined].groupby(["variant", "Delta"]).size().to_dict())
    pca, res = part2()
    print("\n=== b2 library PCA (GM box), SD of components across entries (signal units) ===")
    c = ["arm", "weighting", "n_entries", "n_shells", "n_gt_sigma", "n_gt_sigma_over3"] + [f"sd{i}" for i in range(1, 10)]
    print(pca[c].round(5).to_string(index=False))
    print("\n=== same, in units of sigma_m ===")
    c = ["arm", "weighting"] + [f"sd{i}_over_sigma" for i in range(1, 10)]
    print(pca[c].round(2).to_string(index=False))
    print("\n=== cumulant fits to noiseless library signals (GM box); residual / sigma_m ===")
    print(res.round(3).to_string(index=False))
    print(f"\nruntime {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
