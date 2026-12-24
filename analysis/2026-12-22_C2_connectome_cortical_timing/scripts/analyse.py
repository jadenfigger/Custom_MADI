"""Frozen primary, secondary and control analyses from per-visit parcel tables.
Usage: python -B analyse.py <study> [--subjects 3,4,5,6,7 --out name]"""
import argparse, functools, itertools, json, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("study"); ap.add_argument("--subjects", default="1,2,3,4,5,6,7"); ap.add_argument("--out", default="results")
A = ap.parse_args(); st = A.study; SUB = [int(x) for x in A.subjects.split(",")]; cfg = json.load(open(f"{st}/config.json"))
B = [1000, 2500, 5000, 7500, 10000]; NP = cfg["n_moran"]; rng = np.random.default_rng(cfg["seed"]); nS = len(SUB); P = len(CODES)
Z = {(s, e): np.load(f"{st}/work/{tag(s,e)}_parcels.npz") for s in SUB for e in (1, 2)}
keys = [tuple(int(x) for x in k) for k in Z[SUB[0], 1]["keys"]]; K = {k: i for i, k in enumerate(keys)}
hemi = lambda f: np.stack([[Z[s, e][f] for e in (1, 2)] for s in SUB])             # sub, ses, 62, ...
bil = lambda f: hemi(f).reshape(nS, 2, 2, P, *Z[SUB[0], 1][f].shape[1:]).mean(2)     # sub, ses, 31, ...
nvox = hemi("n").reshape(nS, 2, 2, P); keep = (nvox >= cfg["min_voxels_per_hemisphere_parcel"]).all((0, 1, 2)); kp = np.flatnonzero(keep)
names = [NAMES[i] for i in kp]; ix = {r: names.index(cfg["regions"][r]) for r in ("V1", "S1", "M1") if cfg["regions"][r] in names}
cen = np.nanmean(hemi("cen"), (0, 1)).reshape(2, P, 3)
def dist(k):
    d = np.zeros((2, len(k), len(k)))
    for h in (0, 1): d[h] = np.linalg.norm(cen[h][k][:, None] - cen[h][k][None], axis=2)
    return d.mean(0)
def moran_basis(k):
    d = dist(k); W = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0); n = len(k); C = np.eye(n) - 1 / n; w, V = np.linalg.eigh(C @ W @ C)
    q = np.abs(V.sum(0)) < 1e-6; q &= ~np.isclose(np.abs(V).std(0), 0); V = V[:, q]; assert V.shape[1] == n - 1; return V
def loso_z(M):  # M (..., sub, parcel) -> mean Fisher z over participants, and r's
    M = M - M.mean(-1, keepdims=True); o = (M.sum(-2, keepdims=True) - M) / (M.shape[-2] - 1)
    r = (M * o).sum(-1) / np.sqrt((M ** 2).sum(-1) * (o ** 2).sum(-1)); return np.arctanh(np.clip(r, -.999999, .999999)).mean(-1), r
def P1(Tse, k, nperm=NP, boot=False):  # Tse sub,ses,parcel(k)
    M = Tse.mean(1); z, r = loso_z(M); V = moran_basis(k); c = (M - M.mean(1, keepdims=True)) @ V; null = np.empty(nperm)
    for i in range(0, nperm, 1000):
        m = min(1000, nperm - i); null[i:i + m] = loso_z((c * rng.choice([-1., 1.], (m,) + c.shape)) @ V.T)[0]
    g = Tse.mean(0); bs = []
    for _ in range(cfg["n_bootstrap"] if boot else 0):
        q = rng.integers(0, len(M), len(M)); rr = [np.corrcoef(M[i], M[[j for j in range(len(M)) if j != i]].mean(0))[0, 1] for i in q]; bs.append(np.mean(np.arctanh(rr)))
    within = [np.corrcoef(Tse[i, 0], Tse[i, 1])[0, 1] for i in range(len(M))]
    btw = [np.corrcoef(Tse[i, 0], Tse[j, 1])[0, 1] for i in range(len(M)) for j in range(len(M)) if i != j]
    return dict(mean_r=float(np.tanh(z)), p=float((1 + (null >= z).sum()) / (1 + nperm)), null95=float(np.tanh(np.quantile(null, .95))), ci95=[float(x) for x in np.tanh(np.quantile(bs, [.025, .975]))] if boot else None,
                r_each=[round(float(x), 3) for x in r], group_ses_r=float(np.corrcoef(g[0], g[1])[0, 1]), within_visit_r=float(np.mean(within)), between_person_r=float(np.mean(btw)),
                parcel_sd=float(M.mean(0).std(ddof=1)), n_parcels=len(k), grand_mean=float(M.mean()), grand_mean_each=[round(float(x), 5) for x in M.mean(1)])
def signflip(x):
    s = np.array(list(itertools.product([-1, 1], repeat=len(x)))); o = np.abs((s * x).mean(1)); return float((o >= abs(x.mean()) - 1e-15).mean())
@functools.lru_cache(None)
def mdd_factor(n):
    f = lambda d: 1 - stats.nct.cdf(stats.t.ppf(1 - .0125, n - 1), n - 1, d) + stats.nct.cdf(-stats.t.ppf(1 - .0125, n - 1), n - 1, d)
    ds = np.linspace(0.1, 15, 3000); return float(ds[np.argmax(f(ds) >= .8)])
def summ(x, margin=cfg["equivalence_margin_T"], cls=True):
    x = np.asarray(x, float); n = len(x); m, se = x.mean(), x.std(ddof=1) / np.sqrt(n); q = lambda a: [float(m - stats.t.ppf(1 - a / 2, n - 1) * se), float(m + stats.t.ppf(1 - a / 2, n - 1) * se)]
    # minimum detectable difference: two-sided alpha .025, 80% power, noncentral t
    mdd = mdd_factor(n) * se
    r = dict(mean=float(m), sd=float(x.std(ddof=1)), ci975=q(.025), ci90=q(.10), p_signflip=signflip(x), p_t=float(2 * stats.t.sf(abs(m / se), n - 1)), each=[round(float(v), 5) for v in x], mdd=mdd)
    if cls: r["class"] = "different" if r["ci975"][0] * r["ci975"][1] > 0 else ("equivalent" if max(map(abs, r["ci90"])) < margin else "insufficient sensitivity")
    return r
def P2(Tse, ix):
    d2 = lambda a, b: (Tse[:, 0, ix[a]] - Tse[:, 0, ix[b]]) * (Tse[:, 1, ix[a]] - Tse[:, 1, ix[b]]); M = Tse.mean(1)
    o = {f"{a}-{b}": summ(M[:, ix[a]] - M[:, ix[b]]) for a, b in (("S1", "V1"), ("S1", "M1"), ("V1", "M1"))}
    o["Q"] = summ(d2("S1", "V1") - d2("S1", "M1"), cls=False); o["d2_S1V1"] = float(d2("S1", "V1").mean()); o["d2_S1M1"] = float(d2("S1", "M1").mean())
    if o["V1-M1"]["class"] != "different": o["answer"] = "not answerable (V1 and M1 not distinguished)"
    else: o["answer"] = ("S1 nearer M1" if o["Q"]["mean"] > 0 else "S1 nearer V1") if o["Q"]["p_signflip"] < .025 else "not resolved"
    o["region_T"] = {r: summ(M[:, ix[r]], cls=False) for r in ix}; return o
def holm(p):
    o = np.argsort(p); a = np.maximum.accumulate(np.array(p)[o] * (len(p) - np.arange(len(p)))); r = np.empty(len(p)); r[o] = np.minimum(a, 1); return r
T = {k[2:]: bil(k) for k in Z[SUB[0], 1].files if k.startswith("T_")}; base = T["base"][:, :, kp]
R = {"subjects": SUB, "parcels": names, "excluded_parcels": [NAMES[i] for i in range(P) if not keep[i]], "P1": {}, "P2": {}, "controls": {}}
for bi, b in enumerate(B):
    R["P1"][b] = P1(base[..., bi], kp, boot=True); R["P2"][b] = P2(base[..., bi], ix)
pr = [(b, c) for b in (2500, 5000) for c in ("S1-V1", "S1-M1", "V1-M1")]
for (b, c), h in zip(pr, holm([R["P2"][b][c]["p_signflip"] for b, c in pr])): R["P2"][b][c]["p_holm6"] = float(h)
# controls
anat = np.stack([bil(f)[:, :, kp] for f in ("thick", "wm", "csf")], -1)
def ctl(name, X, k=kp):
    nm = [NAMES[i] for i in k]; jx = {r: nm.index(cfg["regions"][r]) for r in ix}; R["controls"][name] = {}
    for b in (2500, 5000):
        Y = X[..., B.index(b)]
        if not np.isfinite(Y).all(): R["controls"][name][b] = "missing values"; continue
        p, q = P1(Y, k, 2000), P2(Y, jx); g0, g1 = base[..., B.index(b)].mean((0, 1)), Y.mean((0, 1)); same = [kp.tolist().index(i) for i in k]
        R["controls"][name][b] = dict(P1_r=p["mean_r"], P1_p=p["p"], group_ses_r=p["group_ses_r"], parcel_sd=p["parcel_sd"], grand_mean=p["grand_mean"], map_r_with_primary=float(np.corrcoef(g0[same], g1)[0, 1]),
            **{c: [q[c]["mean"], q[c]["ci975"], q[c]["class"]] for c in ("S1-V1", "S1-M1", "V1-M1")}, Q_p=q["Q"]["p_signflip"], Q=q["Q"]["mean"], answer=q["answer"])
ctl("C1", base - base[..., :1])
for c in ("C2", "C3", "C4", "C5", "C6", "C7", "C10", "half0", "half1"): ctl(c, T[c][:, :, kp])
k8 = np.array([i for i in kp if NAMES[i] not in cfg["vulnerable_parcels"]]); ctl("C8", T["base"][:, :, k8], k8)
ctl("T1lab", T["T1lab"][:, :, kp])
for a in "xyz":
    for sg in "+-": ctl(f"C9_{a}{sg}", T[f"C9_{a}{sg}"][:, :, kp])
def resid(Y, X):  # per participant and visit, regress across parcels, return residual + adjusted R2
    out = np.empty_like(Y); r2 = np.empty(Y.shape[:2])
    for i in range(Y.shape[0]):
        for j in range(2):
            D_ = np.c_[np.ones(Y.shape[2]), stats.zscore(X[i, j], axis=0)]; bt = np.linalg.lstsq(D_, Y[i, j], rcond=None)[0]; out[i, j] = Y[i, j] - D_ @ bt
            n, p = D_.shape; r2[i, j] = 1 - (out[i, j].var() / Y[i, j].var()) * (n - 1) / (n - p)
    return out, r2
ctl("C11", np.stack([resid(base[..., i], anat)[0] for i in range(5)], -1))
R["C11_adjR2"] = {b: float(resid(base[..., B.index(b)], anat)[1].mean()) for b in (2500, 5000)}
R["survival"] = {b: {c: bool(R["controls"][c][b]["P1_p"] < cfg["survival_p"] and R["controls"][c][b]["map_r_with_primary"] > 0) for c in cfg["survival_controls"]} for b in (2500, 5000)}
R["P1_verdict"] = {b: dict(p_ok=R["P1"][b]["p"] < .025, repeat_ok=R["P1"][b]["group_ses_r"] >= .7, survives=all(R["survival"][b].values())) for b in (2500, 5000)}
# static adjustment (static predictors from the OTHER visit)
L = bil("L")[:, :, kp]; swap = L[:, ::-1]; R["static"] = {}
for D_ in (27, 45):
    X = np.stack([swap[..., K[D_, b]] for b in cfg["static_predictors_b"]], -1)
    for lab_, XX in ((f"static{D_}", X), (f"static{D_}+anatomy", np.concatenate([X, anat], -1))):
        R["static"][lab_] = {}
        for b in B:
            Y, r2 = resid(base[..., B.index(b)], XX); p = P1(Y, kp, 5000); jv = Y.mean(1)
            R["static"][lab_][b] = dict(adjR2_mean=float(r2.mean()), adjR2_each=[round(float(v), 3) for v in r2.mean(1)], resid_P1_r=p["mean_r"], resid_P1_p=p["p"], resid_group_ses_r=p["group_ses_r"], resid_within_visit_r=p["within_visit_r"],
                resid_sd_over_raw_sd=float(p["parcel_sd"] / R["P1"][b]["parcel_sd"]), resid_contrasts={c: summ(jv[:, ix[c[:2]]] - jv[:, ix[c[3:]]])["ci975"] for c in ("S1-V1", "S1-M1", "V1-M1")})
# early / late
E = {}; lin = lambda D_: L[..., K[D_, 5000]] + (7350 - 5000) / 2500 * (L[..., K[D_, 7500]] - L[..., K[D_, 5000]])
for b, D0 in ((1000, 12), (2500, 12), (5000, 15), (7350, 20)):
    l0 = L[..., K[D0, b]]; l27, l45 = (lin(27), lin(45)) if b == 7350 else (L[..., K[27, b]], L[..., K[45, b]])
    early, late = (l27 - l0) / (27 - D0), (l45 - l27) / 18; cur = late - early
    g = lambda x: summ(x.mean((1, 2)) * 1000, cls=False)
    row = {"units": "1e-3 per ms", "cortex_early": g(early), "cortex_late": g(late), "cortex_curvature": g(cur), "regions": {}}
    for r in ix: row["regions"][r] = {n: {k_: summ(x[..., ix[r]].mean(1) * 1000, cls=False)[k_] for k_ in ("mean", "ci975", "p_signflip")} for n, x in (("early", early), ("late", late), ("curvature", cur))}
    for n, x in (("early", early), ("late", late), ("curvature", cur)):
        q = P1(x, kp, 5000); row[f"P1_{n}"] = dict(r=q["mean_r"], p=q["p"], ses=q["group_ses_r"])
    pv = np.array([stats.ttest_1samp(cur[..., j].mean(1), 0).pvalue for j in range(len(kp))]); o = np.sort(pv); m = o <= .05 * np.arange(1, len(o) + 1) / len(o); row["n_parcels_curvature_fdr"] = int((pv <= o[m].max()).sum()) if m.any() else 0
    c_, e_, l_ = row["cortex_curvature"], row["cortex_early"], row["cortex_late"]
    row["saturation_criterion_met"] = bool(e_["ci975"][0] * e_["ci975"][1] > 0 and c_["ci975"][0] * c_["ci975"][1] > 0 and abs(l_["mean"]) < abs(e_["mean"]))
    if b == 7350: row["interp_shift_lnE_from_7500"] = float((lin(27) - L[..., K[27, 7500]]).mean())
    E[b] = row; np.savez(f"{st}/work/{A.out}_early_late_{b}.npz", early=early, late=late)
R["early_late"] = E
# region x b, and parcel tests
G = base.mean(1); R["b_pattern"] = {"map_r_between_b": np.round(np.corrcoef(G.mean(0).T), 3).tolist(), "b": B}
sl = (G[..., 2] - G[..., 0]) / 4; R["b_pattern"]["slope_per_1000_b1000_to_5000"] = {"cortex": summ(sl.mean(1), cls=False), "P1": {k_: v for k_, v in P1((base[..., 2] - base[..., 0]) / 4, kp, 5000).items() if k_ in ("mean_r", "p", "group_ses_r")}}
cen_ = G - G.mean(1, keepdims=True); ctr = cen_ - cen_.mean(2, keepdims=True); R["b_pattern"]["interaction_P1"] = {b: {k_: v for k_, v in P1(((base - base.mean(2, keepdims=True)) - (base - base.mean(2, keepdims=True)).mean(3, keepdims=True))[..., i], kp, 2000).items() if k_ in ("mean_r", "p", "group_ses_r")} for i, b in enumerate(B)}
# directional
R2 = bil("R2")[:, :, kp]; R["directional"] = {}
for b in B:
    r27, r45 = R2[..., K[27, b]], R2[..., K[45, b]]; bad = int(((r27 <= 0) | (r45 <= 0)).sum()); Adir = .5 * (np.log(np.where(r45 > 0, r45, np.nan)) - np.log(np.where(r27 > 0, r27, np.nan)))
    ok = np.isfinite(Adir).all((0, 1)); q = P1(Adir[..., ok], kp[ok], 5000); R["directional"][b] = dict(nonpositive_cells=bad, parcels=int(ok.sum()), cortex=summ(Adir[..., ok].mean((1, 2)), cls=False), P1_r=q["mean_r"], P1_p=q["p"], group_ses_r=q["group_ses_r"],
        r_with_T_map=float(np.corrcoef(Adir[..., ok].mean((0, 1)), base[..., ok, B.index(b)].mean((0, 1)))[0, 1]), regions={r: float(Adir[..., ix[r]].mean()) for r in ix}, r_static_anisotropy_with_T=float(np.corrcoef(r27.mean((0, 1)), base[..., B.index(b)].mean((0, 1)))[0, 1]))
# reliability
rows = []; Lh = hemi("T_base")
for i, c in enumerate(kp):
    for bi, b in enumerate(B):
        x = base[:, :, i, bi]; d = x[:, 1] - x[:, 0]; sw = np.sqrt((d ** 2).mean() / 2); msb = 2 * x.mean(1).var(ddof=1); mse = d.var(ddof=1) / 2; m = x.mean(1); se = m.std(ddof=1) / np.sqrt(nS); tq = stats.t.ppf(.975, nS - 1)
        rows.append(dict(parcel=names[i], dkt_code=int(c and CODES[c] or CODES[c]), b=b, T_mean=m.mean(), T_sd_between=m.std(ddof=1), T_ci95_lo=m.mean() - tq * se, T_ci95_hi=m.mean() + tq * se, p_t=stats.ttest_1samp(m, 0).pvalue, within_sd=sw, repeatability_coef=1.96 * np.sqrt(2) * sw,
            ICC31=(msb - mse) / (msb + mse), T_left=Lh[:, :, c, bi].mean(), T_right=Lh[:, :, P + c, bi].mean(), T_ses1=x[:, 0].mean(), T_ses2=x[:, 1].mean(), floor_shift=(T["C5"][:, :, c, bi] - x).mean(), floor_limited=bool(abs((T["C5"][:, :, c, bi] - x).mean()) > cfg["floor_limited_T_change"]),
            mean_voxels=float(nvox[:, :, :, c].sum(2).mean())))
df = pd.DataFrame(rows)
df["q_fdr"] = np.nan
for b in B:
    q = df.b == b; p = df.loc[q, "p_t"].values; o = np.argsort(p); a = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]; z = np.empty(len(p)); z[o] = a; df.loc[q, "q_fdr"] = z
df.to_csv(f"{st}/outputs/{A.out}_parcel_summary.csv", index=False, float_format="%.6g")
R["n_sig_parcels_fdr"] = {b: {"pos": int(((df.b == b) & (df.q_fdr < .05) & (df.T_mean > 0)).sum()), "neg": int(((df.b == b) & (df.q_fdr < .05) & (df.T_mean < 0)).sum())} for b in B}
R["median_ICC31"] = {b: float(df[df.b == b].ICC31.median()) for b in B}; R["median_within_sd"] = {b: float(df[df.b == b].within_sd.median()) for b in B}; R["n_floor_limited"] = {b: int(df[df.b == b].floor_limited.sum()) for b in B}
cov = {n: bil(n)[:, :, kp].mean((0, 1)) for n in ("thick", "wm", "csf", "gm", "adc", "s0")}
R["map_covariates_r"] = {b: {n: float(np.corrcoef(v, base[..., i].mean((0, 1)))[0, 1]) for n, v in cov.items()} for i, b in enumerate(B)}
json.dump(R, open(f"{st}/outputs/{A.out}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)); print("written", A.out)
