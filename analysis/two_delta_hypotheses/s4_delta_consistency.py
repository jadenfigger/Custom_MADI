"""A4: are the Delta=19 and Delta=49 data mutually consistent under the single-compartment-exchange model?

All fits use the abstract's posterior path (core.py): fine library, quadrature prior, Gaussian likelihood, sigma_m = 0.010934,
signals = outputs/shells_<sub>_ses-01.npz `full` (600 sampled grey-matter voxels per subject, 14 subjects, 5 regions).

(i)  Posterior-predictive residuals of the nine-shell (A8_all) fit, in units of sigma_m.  r = m - W@L (posterior-mean
     prediction, "exp") and the mean over 50 posterior draws of (m - L[entry]) ("draw"; entries drawn from W, seed 20261102).
     Median over voxels per subject x region x shell -> a4_residuals_by_shell.csv; the same pooled over the shells of a
     b-range per Delta (b<3000, 3000-6000, >6000) -> a4_residuals_by_brange.csv.  Block means r19 / r49 (mean over the
     Delta19 / Delta49 shell medians) per subject x region, paired Wilcoxon signed-rank of r19 - r49 across the 14 subjects
     per region -> a4_residual_block_test.csv.  Figure figures/a4_residuals_by_shell.png.
(ii) Single-Delta all-shell fits (A6_D19_all, A7_D49_all): 90% intervals (weighted 5-95% quantiles) of k_io and V per
     voxel; per subject x region fraction of voxels whose A6 and A7 intervals overlap (k_io; V; both), median interval
     ends -> a4_overlap_voxel.csv.  Same on region-mean signals (`full` averaged over the voxels of each subject x region,
     fitted with the unchanged sigma_m) for A6, A7 and A8 -> a4_overlap_regionmean.csv.
(iii) Delta-specific apparent k_io at the nine-shell geometry: per voxel, the A8 posterior means of (log rho, log V) pick
     the nearest library entry (Euclidean in log rho, log V); the slice = all entries with exactly that rho and V.  Under
     the A6 / A7 / A8 posterior weights restricted to the slice (renormalised) -> mean and SD of k_io; also the marginal
     k_io posterior means and the slice's unrestricted posterior mass -> a4_conditional_kio.csv.
Voxels are processed in chunks of 100 (weight matrix chunk x n_entries).  Seed 20261102 (draws).
Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s4_delta_consistency.py
"""
from __future__ import annotations

import contextlib
import io
import time

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import core as K  # noqa: E402
from s3_calibration import arm_cols, load_shells  # noqa: E402

SEED = 20261102
CH = 100
NDRAW = 50
QS = [0.05, 0.95]
SIG = K.SIGMA_M


def logw(S, q):
    lw = np.log(q)[None, :] - S / (2 * SIG ** 2)
    return lw - lw.max(1, keepdims=True)


def slice_stats(lw, g, gsel, kio):
    """k_io mean/SD under weights restricted to the slice g == gsel (renormalised) and the slice's posterior mass."""
    mask = g[None, :] == gsel[:, None]
    lws = np.where(mask, lw, -np.inf)
    mx = lws.max(1)
    ws = np.exp(lws - mx[:, None])
    tot = ws.sum(1)
    ws /= tot[:, None]
    mu, sd = K.wmoments(ws, kio)
    logmass = mx + np.log(tot) - np.log(np.exp(lw).sum(1))
    return mu, sd, logmass


def overlap(lo1, hi1, lo2, hi2):
    return (lo1 <= hi2) & (lo2 <= hi1)


def main():
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        cand = {a: K.candidates(a) for a in ("A6_D19_all", "A7_D49_all", "A8_all")}
    arms = ["A6_D19_all", "A7_D49_all", "A8_all"]
    P = cand["A8_all"][2]
    for a in arms:                                   # identical candidate order across arms
        assert np.array_equal(cand[a][2]["kio"], P["kio"]) and np.array_equal(cand[a][2]["logV"], P["logV"])
    kio, V, logrho, logV = P["kio"], P["V"], P["logrho"], P["logV"]
    _, g = np.unique(np.stack([P["rho"], P["V"]], 1), axis=0, return_inverse=True)
    g = g.ravel()
    print(f"{len(kio)} entries, {g.max() + 1} distinct (rho, V) geometries, median slice size "
          f"{int(np.median(np.bincount(g)))}", flush=True)
    trip8 = cand["A8_all"][3]
    shell_lab = [f"{int(D)}/{int(b)}" for _, D, b in trip8]
    shell_D = np.array([int(D) for _, D, b in trip8])
    shell_b = np.array([float(b) for _, D, b in trip8])
    rng = np.random.default_rng(SEED)

    res_rows, vox_rows, ov_rows, rm_rows, cond_rows = [], [], [], [], []
    res_store = {}                                    # (sub, region) -> (exp (nv, 9), draw (nv, 9)) in sigma units
    for sub in K.SUBS:
        z, key = load_shells(sub)
        cols = {a: arm_cols(a, key) for a in arms}
        full = z["full"]
        region = z["region"]
        nv = full.shape[1]
        M = {a: full[cols[a]].T for a in arms}        # (nv, n_shell)
        res_e, res_d = np.zeros((nv, 9)), np.zeros((nv, 9))
        iv = {a: {p: np.zeros((nv, 2)) for p in ("kio", "V")} for a in arms[:2]}
        cd = {k: np.zeros(nv) for k in [f"{a}_{s}" for a in arms for s in ("geom_mu", "geom_sd", "logmass", "marg")]}
        for s0 in range(0, nv, CH):
            sl = slice(s0, min(nv, s0 + CH))
            # --- A8: residuals, geometry pick, slice stats
            L, q = cand["A8_all"][0], cand["A8_all"][1]
            m = M["A8_all"][sl]
            lw = logw(K.sse(m, L), q)
            W = np.exp(lw)
            W /= W.sum(1, keepdims=True)
            res_e[sl] = (m - W @ L) / SIG
            cw = np.cumsum(W, 1)
            for i in range(m.shape[0]):
                idx = np.searchsorted(cw[i], rng.random(NDRAW) * cw[i, -1])
                res_d[s0 + i] = (m[i][None, :] - L[np.minimum(idx, len(q) - 1)]).mean(0) / SIG
            mr, mv = W @ logrho, W @ logV
            near = ((logrho[None, :] - mr[:, None]) ** 2 + (logV[None, :] - mv[:, None]) ** 2).argmin(1)
            gsel = g[near]
            mu, sd, lm = slice_stats(lw, g, gsel, kio)
            cd["A8_all_geom_mu"][sl], cd["A8_all_geom_sd"][sl], cd["A8_all_logmass"][sl] = mu, sd, lm
            cd["A8_all_marg"][sl] = W @ kio
            del W, cw, lw
            # --- A6 / A7: intervals, slice stats
            for a in arms[:2]:
                L, q = cand[a][0], cand[a][1]
                m = M[a][sl]
                lw = logw(K.sse(m, L), q)
                W = np.exp(lw)
                W /= W.sum(1, keepdims=True)
                iv[a]["kio"][sl] = K.wquantiles(W, kio, QS)
                iv[a]["V"][sl] = K.wquantiles(W, V, QS)
                cd[f"{a}_marg"][sl] = W @ kio
                del W
                mu, sd, lm = slice_stats(lw, g, gsel, kio)
                cd[f"{a}_geom_mu"][sl], cd[f"{a}_geom_sd"][sl], cd[f"{a}_logmass"][sl] = mu, sd, lm
                del lw
        # --- region-mean signals
        for r, reg in enumerate(K.GM):
            s = region == r
            res_store[(sub, reg)] = (res_e[s], res_d[s])
            # per-shell medians
            for ver, R in (("exp", res_e[s]), ("draw", res_d[s])):
                for j in range(9):
                    res_rows.append(dict(sub=sub, region=reg, version=ver, shell=shell_lab[j], Delta=shell_D[j],
                                         b=shell_b[j], n_vox=int(s.sum()), median_resid_sigma=float(np.median(R[:, j]))))
            # (ii) voxel overlap
            o_k = overlap(*iv["A6_D19_all"]["kio"][s].T, *iv["A7_D49_all"]["kio"][s].T)
            o_v = overlap(*iv["A6_D19_all"]["V"][s].T, *iv["A7_D49_all"]["V"][s].T)
            rec = dict(sub=sub, region=reg, n_vox=int(s.sum()), frac_overlap_kio=o_k.mean(),
                       frac_overlap_V=o_v.mean(), frac_overlap_both=(o_k & o_v).mean(),
                       frac_overlap_either=(o_k | o_v).mean())
            for a, tag in (("A6_D19_all", "A6"), ("A7_D49_all", "A7")):
                for p in ("kio", "V"):
                    rec[f"{tag}_{p}_lo_med"] = float(np.median(iv[a][p][s, 0]))
                    rec[f"{tag}_{p}_hi_med"] = float(np.median(iv[a][p][s, 1]))
            ov_rows.append(rec)
            # (iii) conditional kio
            rec = dict(sub=sub, region=reg, n_vox=int(s.sum()))
            for a, tag in (("A6_D19_all", "A6"), ("A7_D49_all", "A7"), ("A8_all", "A8")):
                rec[f"kio_{tag}_geom_med"] = float(np.median(cd[f"{a}_geom_mu"][s]))
                rec[f"kio_{tag}_geom_sd_med"] = float(np.median(cd[f"{a}_geom_sd"][s]))
                rec[f"kio_{tag}_marg_med"] = float(np.median(cd[f"{a}_marg"][s]))
                rec[f"slice_mass_{tag}_med"] = float(np.median(np.exp(cd[f"{a}_logmass"][s])))
                rec[f"slice_log10mass_{tag}_med"] = float(np.median(cd[f"{a}_logmass"][s]) / np.log(10))
            for tag in ("A6", "A7"):
                rec[f"ratio_geom_{tag}_over_A8_med"] = float(np.median(cd[f"{tag_arm(tag)}_geom_mu"][s] /
                                                                         cd["A8_all_geom_mu"][s]))
                rec[f"ratio_geom_{tag}_over_A8_ofmed"] = rec[f"kio_{tag}_geom_med"] / rec["kio_A8_geom_med"]
                rec[f"ratio_marg_{tag}_over_A8_med"] = float(np.median(cd[f"{tag_arm(tag)}_marg"][s] /
                                                                         cd["A8_all_marg"][s]))
                rec[f"ratio_marg_{tag}_over_A8_ofmed"] = rec[f"kio_{tag}_marg_med"] / rec["kio_A8_marg_med"]
            cond_rows.append(rec)
        # region-mean fit
        mm = {a: np.stack([full[cols[a]][:, region == r].mean(1) for r in range(len(K.GM))]) for a in arms}
        qr = {}
        for a in arms:
            L, q = cand[a][0], cand[a][1]
            W = K.weights_from_sse(K.sse(mm[a], L), q)
            qr[a] = dict(kio=K.wquantiles(W, kio, QS), V=K.wquantiles(W, V, QS), kio_mean=W @ kio, V_mean=W @ V)
        for r, reg in enumerate(K.GM):
            rec = dict(sub=sub, region=reg)
            for a, tag in (("A6_D19_all", "A6"), ("A7_D49_all", "A7"), ("A8_all", "A8")):
                for p in ("kio", "V"):
                    rec[f"{tag}_{p}_lo"], rec[f"{tag}_{p}_hi"] = qr[a][p][r]
                    rec[f"{tag}_{p}_mean"] = qr[a][f"{p}_mean"][r]
            ok_k = bool(overlap(rec["A6_kio_lo"], rec["A6_kio_hi"], rec["A7_kio_lo"], rec["A7_kio_hi"]))
            ok_v = bool(overlap(rec["A6_V_lo"], rec["A6_V_hi"], rec["A7_V_lo"], rec["A7_V_hi"]))
            rec.update(overlap_kio=ok_k, overlap_V=ok_v, overlap_both=ok_k and ok_v)
            rm_rows.append(rec)
        print(f"{sub} done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ write + summarise
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    res = pd.DataFrame(res_rows)
    res.to_csv(K.OUT / "a4_residuals_by_shell.csv", index=False)

    # b-range bins per Delta (pooled over voxels and shells in the bin)
    brs = [("b<3000", lambda b: b < 3000), ("3000-6000", lambda b: (b >= 3000) & (b <= 6000)),
           ("b>6000", lambda b: b > 6000)]
    br_rows = []
    for (sub, reg), (Re, Rd) in res_store.items():
        for D in (19, 49):
            for name, f in brs:
                sel = (shell_D == D) & f(shell_b)
                if not sel.any():
                    continue
                br_rows.append(dict(sub=sub, region=reg, Delta=D, brange=name, n_shells=int(sel.sum()),
                                    median_exp=float(np.median(Re[:, sel])), median_draw=float(np.median(Rd[:, sel]))))
    br = pd.DataFrame(br_rows)
    br.to_csv(K.OUT / "a4_residuals_by_brange.csv", index=False)

    # block means + Wilcoxon
    blk = (res.assign(blk=np.where(res.Delta == 19, "r19", "r49"))
           .groupby(["sub", "region", "version", "blk"]).median_resid_sigma.mean().unstack("blk").reset_index())
    blk_vox = []
    for (sub, reg), (Re, Rd) in res_store.items():       # voxel-level block means, median over voxels
        blk_vox.append(dict(sub=sub, region=reg, r19_vox_exp=float(np.median(Re[:, shell_D == 19].mean(1))),
                            r49_vox_exp=float(np.median(Re[:, shell_D == 49].mean(1)))))
    blk_vox = pd.DataFrame(blk_vox)
    tests = []
    for reg in K.GM:
        for ver in ("exp", "draw"):
            d = blk[(blk.region == reg) & (blk.version == ver)].sort_values("sub")
            st = wilcoxon(d.r19.values, d.r49.values)
            tests.append(dict(region=reg, version=ver, n_sub=len(d), median_r19=d.r19.median(), median_r49=d.r49.median(),
                              median_diff=(d.r19 - d.r49).median(), n_r19_gt_r49=int((d.r19 > d.r49).sum()),
                              wilcoxon_stat=float(st.statistic), p=float(st.pvalue)))
        d = blk_vox[blk_vox.region == reg].sort_values("sub")
        st = wilcoxon(d.r19_vox_exp.values, d.r49_vox_exp.values)
        tests.append(dict(region=reg, version="exp_voxelblock", n_sub=len(d), median_r19=d.r19_vox_exp.median(),
                          median_r49=d.r49_vox_exp.median(), median_diff=(d.r19_vox_exp - d.r49_vox_exp).median(),
                          n_r19_gt_r49=int((d.r19_vox_exp > d.r49_vox_exp).sum()), wilcoxon_stat=float(st.statistic),
                          p=float(st.pvalue)))
    tests = pd.DataFrame(tests)
    tests.to_csv(K.OUT / "a4_residual_block_test.csv", index=False)

    ov = pd.DataFrame(ov_rows)
    ov.to_csv(K.OUT / "a4_overlap_voxel.csv", index=False)
    rm = pd.DataFrame(rm_rows)
    rm.to_csv(K.OUT / "a4_overlap_regionmean.csv", index=False)
    cond = pd.DataFrame(cond_rows)
    cond.to_csv(K.OUT / "a4_conditional_kio.csv", index=False)

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 5, figsize=(21, 4.2), sharey=True)
    rj = np.random.default_rng(SEED)
    x = np.arange(9)
    for ax, reg in zip(axs, K.GM):
        d = res[(res.region == reg) & (res.version == "exp")]
        for j, lab in enumerate(shell_lab):
            v = d[d["shell"] == lab].median_resid_sigma.values
            ax.scatter(j + rj.uniform(-0.18, 0.18, len(v)), v, s=14, color="#5b7fa6", alpha=0.75, zorder=3)
            ax.hlines(np.median(v), j - 0.3, j + 0.3, color="#b5403a", lw=2, zorder=4)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(np.flatnonzero(np.diff(shell_D))[0] + 0.5, color="0.6", lw=0.8, ls=":")  # Delta19 | Delta49 blocks
        ax.set_xticks(x)
        ax.set_xticklabels(shell_lab, rotation=60, ha="right", fontsize=8)
        ax.set_title(reg.replace("_", " "))
        ax.set_xlabel("shell (Δ ms / b s/mm²)")
    axs[0].set_ylabel("median residual m - W@L (units of σ_m)")
    fig.suptitle("A8 (nine-shell) posterior-mean residuals; points = subjects, red = median over subjects", y=1.0)
    fig.tight_layout()
    fig.savefig(K.FIG / "a4_residuals_by_shell.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- printed summaries
    f3 = lambda x: f"{x:.3f}"
    print("\n=== (i) block residual test (units of sigma_m; paired Wilcoxon of r19 - r49 over 14 subjects) ===")
    print(tests.to_string(index=False, float_format=f3))
    print("\nmedian residual (sigma_m) per shell, median over subjects [exp version]")
    t = res[res.version == "exp"].groupby(["region", "shell"], sort=False).median_resid_sigma.median().unstack("shell")
    print(t[shell_lab].to_string(float_format=f3))
    print("\nmedian residual (sigma_m) per shell, median over subjects [draw version]")
    t = res[res.version == "draw"].groupby(["region", "shell"], sort=False).median_resid_sigma.median().unstack("shell")
    print(t[shell_lab].to_string(float_format=f3))
    print("\nb-range residuals (exp), median over subjects")
    t = br.groupby(["region", "Delta", "brange"], sort=False)[["median_exp", "median_draw"]].median()
    print(t.unstack(["Delta", "brange"]).round(3).to_string())

    print("\n=== (ii) voxel-level 90% interval overlap A6 vs A7, median over subjects ===")
    cols_ = [c for c in ov.columns if c not in ("sub", "n_vox")]
    print(ov.groupby("region", sort=False)[cols_[1:]].median().to_string(float_format=lambda x: f"{x:.4g}"))
    print("\nregion-mean fits: fraction of the 14 subjects with overlapping A6/A7 intervals; median interval ends")
    g_ = rm.groupby("region", sort=False)
    t = g_[["overlap_kio", "overlap_V", "overlap_both"]].mean()
    for c in [c for c in rm.columns if c.endswith(("_lo", "_hi"))]:
        t[c] = g_[c].median()
    print(t.to_string(float_format=lambda x: f"{x:.4g}"))

    print("\n=== (iii) conditional (nine-shell geometry) k_io, median over subjects ===")
    cc = [c for c in cond.columns if c not in ("sub", "region", "n_vox")]
    print(cond.groupby("region", sort=False)[cc].median().T.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\nruntime {time.time() - t0:.0f}s")


def tag_arm(tag):
    return {"A6": "A6_D19_all", "A7": "A7_D49_all", "A8": "A8_all"}[tag]


if __name__ == "__main__":
    main()
