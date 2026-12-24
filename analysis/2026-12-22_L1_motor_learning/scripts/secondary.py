"""Prespecified secondary prediction analyses, temporal/spatial analyses. Writes results/secondary.csv, results/temporal.csv, results/misc.json"""
import sys, os, json, numpy as np, pandas as pd
from scipy import stats
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import *
b = beh(); C, y = data(b); N = b.index
contrast = lambda mp, k=2, h="LR", col="median": (lambda m, c: (m - c))(*nets(deltas(mp, k, col), h))
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); q[j] = min(1, run)
    return q
def jobs():
    J = []; add = lambda fam, name, C_, x, y_: J.append((fam, name, None if C_ is None else np.asarray(C_, float), np.asarray(x, float), np.asarray(y_, float)))
    for mp in ("FSOMA", "MD"): add("S1 other maps, 30 min contrast", mp, C, contrast(mp)[N], y)
    for mp in ("FNEURITE", "FSOMA", "MD"): add("S2 24 h contrast (concurrent)", mp, C, contrast(mp, 3)[N], y)
    m, c = nets(deltas("FNEURITE"))
    add("S3 components", "motor alone", C, m[N], y); add("S3 components", "control alone", C, c[N], y); add("S3 components", "motor | control", np.column_stack([C, c[N]]), m[N], y)
    add("S4 laterality", "contralateral (R) contrast", C, contrast("FNEURITE", 2, "R")[N], y); add("S4 laterality", "ipsilateral (L) contrast", C, contrast("FNEURITE", 2, "L")[N], y)
    x = contrast("FNEURITE")[N]
    add("S5 outcomes", "correct seq/s", np.log(b.cps_end), x, np.log(b.cps_ret)); add("S5 outcomes", "authors' % offline gain (no covariate)", None, x, b.offline_gain_pct)
    S = pd.read_csv(HERE + "/work/behavior_sequences.csv"); a8 = np.log(S[S.beh_session == "ses-02"].groupby("subject").iti.mean())[N]
    add("S5 outcomes", "all 8 retest blocks", C, x, a8)
    k = ((b.acc_end >= .5) & (b.acc_ret >= .5)).values; add("S6 exclusions", f"accuracy>=50% both windows (n={k.sum()})", C[k], x[k], y[k])
    d = pd.read_csv(HERE + "/work/roi_long.csv"); d = d[d["map"] == "FNEURITE"].pivot(index="subject", columns=["mri_ses", "roi"], values="median")
    for r in [r for r in d[1].columns if r.startswith("published:fig_2c")]: add("S7 published clusters", r.split("/")[1][:-2], C, (d[2][r] - d[1][r])[N], y)
    mm, cc = nets(d[1]); add("S8 baseline-adjusted", "30 min contrast | baseline contrast", np.column_stack([C, (mm - cc)[N]]), x, y)
    mb, mc = nets(deltas("FNEURITE", 2, "mean")); add("S0 robustness", "mean instead of median", C, (mb - mc)[N], y)
    q = HERE + "/work/raw_qc.csv"
    if os.path.exists(q):
        Q = pd.read_csv(q).pivot(index="subject", columns="mri_ses", values=["b0_drift_pct", "b0_instability_pct"]).reindex(N); h = Q.notna().all(axis=1).values; Q = Q[h]
        add("S9 QC-adjusted", f"contrast | delta drift, delta instability (n={h.sum()})", np.column_stack([C[h], Q["b0_drift_pct"][2] - Q["b0_drift_pct"][1], Q["b0_instability_pct"][2] - Q["b0_instability_pct"][1]]), x[h], y[h])
        add("S9 QC-adjusted", f"contrast, same people, no QC terms (n={h.sum()})", C[h], x[h], y[h])
    return J
def run(j): return dict(family=j[0], analysis=j[1], **test(*j[2:], nperm=4000, nboot=4000))
def temporal():
    d = pd.read_csv(HERE + "/work/roi_long.csv"); out = []
    for mp, g in d.groupby("map"):
        w = g.pivot(index="subject", columns=["roi", "mri_ses"], values="median"); w = w * (1000 if mp == "MD" else 1)
        V = {r: w[r] for r in w.columns.get_level_values(0).unique()}
        for h, hn in (("LR", "both"), ("R", "contra"), ("L", "ipsi")):
            f = lambda grp: sum(V[r] for r in V if r.startswith(grp + ":") and r[-1] in h) / sum(r.startswith(grp + ":") and r[-1] in h for r in V)
            V[f"net:motor:{hn}"], V[f"net:control:{hn}"] = f("motor"), f("control"); V[f"net:motor-control:{hn}"] = V[f"net:motor:{hn}"] - V[f"net:control:{hn}"]
        V["net:motor contra-ipsi"] = V["net:motor:contra"] - V["net:motor:ipsi"]
        for r, v in V.items():
            a, c, e = v[2] - v[1], v[3] - v[1], v[3] - v[2]; t = lambda z: stats.ttest_1samp(z, 0)
            ci = lambda z: 1.96 * 0 + stats.t.ppf(.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
            out.append(dict(map=mp, roi=r, base=v[1].mean(), d30=a.mean(), d30_ci=ci(a), p30=t(a).pvalue, d24=c.mean(), d24_ci=ci(c), p24=t(c).pvalue, rec=e.mean(), rec_ci=ci(e), p_rec=t(e).pvalue,
                            n_same_sign30=int(max((a > 0).sum(), (a < 0).sum())), r_d30_base=np.corrcoef(a, v[1])[0, 1], r_d30_d24=np.corrcoef(a, c)[0, 1]))
    T = pd.DataFrame(out); atlas = T.roi.str.match(r"(motor|control|extra):")
    for p in ("p30", "p24", "p_rec"): T.loc[atlas, p + "_holm"] = holm(T.loc[atlas, p].values)
    return T
def parcels():
    P = np.load(HERE + "/work/parcels.npz"); F = pd.read_csv(HERE + "/work/functional_parcels.csv"); cen = pd.read_csv(os.path.abspath(HERE + "/../../data/external/griffa_zenodo_20527091/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv"))[["R", "A", "S"]].values
    out = {}; rng = np.random.default_rng(3)
    def surrogate_p(u, v, n=2000):
        """variogram-free spatial null: random 3-D rotations of centroids within hemisphere, nearest-parcel reassignment"""
        ok = np.isfinite(u) & np.isfinite(v); u, v, xyz = u[ok], v[ok], cen[ok].copy(); L = xyz[:, 0] < 0; r = stats.spearmanr(u, v)[0]; nul = []
        for _ in range(n):
            q, _r = np.linalg.qr(rng.normal(size=(3, 3))); q *= np.sign(np.diag(_r)); u2 = np.empty_like(u)
            for h, Q in ((L, q), (~L, np.diag([-1, 1, 1]) @ q @ np.diag([-1, 1, 1]))):
                z = xyz[h] - xyz[h].mean(0); z = z / np.linalg.norm(z, axis=1)[:, None]
                u2[h] = u[h][np.argmax(z @ (z @ Q).T, axis=1)]
            nul.append(stats.spearmanr(u2, v)[0])
        return float(r), float((1 + (np.abs(nul) >= abs(r)).sum()) / (n + 1))
    for mp in ("MD", "FNEURITE", "FSOMA"):
        X = P[mp]; d30, d24 = np.nanmean(X[:, 1] - X[:, 0], 0), np.nanmean(X[:, 2] - X[:, 0], 0); t30 = stats.ttest_1samp(X[:, 1] - X[:, 0], 0, nan_policy="omit").statistic
        out[mp] = dict(frac_parcels_positive_30=float(np.nanmean(d30 > 0)), frac_parcels_positive_24=float(np.nanmean(d24 > 0)), task_vs_d30=surrogate_p(np.asarray(t30, float), F.task_T.values), z_vs_d30=surrogate_p(np.asarray(t30, float), cen[:, 2]))
        a = X[:, 1] - X[:, 0]; g = np.nanmean(a, 1, keepdims=True); a = np.where(np.isfinite(a), a, 0)
        out[mp]["subject_var_explained_by_global"] = float(1 - ((a - g) ** 2).sum() / ((a - a.mean(0)) ** 2).sum())
        out[mp]["global_d30_t_p"] = [float(q) for q in stats.ttest_1samp(g.ravel(), 0)]
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R_ = pd.DataFrame(ex.map(run, jobs()))
    R_["p_holm"] = np.nan
    for f, i in R_.groupby("family").groups.items(): R_.loc[i, "p_holm"] = holm(R_.loc[i, "p_perm"].values)
    R_.to_csv(HERE + "/results/secondary.csv", index=False); print(R_[["family", "analysis", "n", "dR2_loo", "p_perm", "p_holm", "beta_per_sd", "partial_r"]].round(3).to_string())
    T = temporal(); T.to_csv(HERE + "/results/temporal.csv", index=False); pd.options.display.width = 250
    print(T[T.roi.str.match("net|motor|control|extra|global")][["map", "roi", "base", "d30", "d30_ci", "p30", "p30_holm", "d24", "p24", "rec", "p_rec", "r_d30_base", "r_d30_d24"]].round(4).to_string())
    m = parcels(); json.dump(m, open(HERE + "/results/parcels.json", "w"), indent=1); print(json.dumps(m, indent=1))
