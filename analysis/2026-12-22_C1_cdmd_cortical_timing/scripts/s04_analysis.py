"""All preregistered statistics. Reads work/par_*.npz; writes tables/*.csv and tables/results.json."""
import json, itertools, numpy as np, pandas as pd
from scipy import stats
from c1common import *
from s03_parcels import VAR, INT
rng = np.random.default_rng(20261222); RES = {}
TT = [f"{s}_{e}" for s, e in SESSIONS]; BASE = np.arange(14); RE1, RE2 = np.arange(7), np.arange(14, 21)
def load(part):
    d = [np.load(WORK/f"par_{t}_{part}.npz") for t in TT]; return {k: np.stack([x[k] for x in d]) for k in d[0].files}
R, M = load("real"), load("mag")
# eligibility (real sessions)
elig = (R["nvox"].min(0) >= 50) & (R["edge"].max(0) <= .10); RES["eligible"] = int(elig.sum()); RES["ineligible"] = [f"{HEMI[i]}_{NAME[i]}" for i in np.flatnonzero(~elig)]
E = np.flatnonzero(elig); ix = {(h, n): i for i, (h, n) in enumerate(zip(HEMI, NAME))}
V1, S1, M1 = [[ix[h, n] for h in "LR"] for n in ("pericalcarine", "postcentral", "precentral")]
Tof = lambda X, m="logspline_log1p", v="prim": X["Y"][:, INT.index(m), VAR.index(v), ..., 2:] - X["Y"][:, INT.index(m), VAR.index(v), ..., :2]   # (sess, half, parcel, 2)
T = Tof(R); s = T[BASE][:, 0][:, E].std(1, ddof=1).mean(0); RES["scale_s_2500_5000"] = s.tolist()

def signflip(x):
    x = np.asarray(x, float); n = len(x); sg = np.array(list(itertools.product((1, -1), repeat=n))); m = np.abs(sg @ x)/n
    return float((m >= abs(x.mean()) - 1e-12).mean())
def boot(x, f=np.mean):
    x = np.asarray(x, float); return [float(v) for v in stats.bootstrap((x,), f, n_resamples=9999, method="BCa", random_state=np.random.default_rng(1)).confidence_interval]
def summ(x): x = np.asarray(x, float); return dict(mean=float(x.mean()), ci=boot(x), p_signflip=signflip(x), n_pos=int((x > 0).sum()), n=len(x), values=x.tolist())
def cvD(A, B, sc=s):
    """A,B (n,NP,2) independent; returns hemisphere-mean (d2(M1,S1), d2(V1,S1))"""
    f = lambda a, b: np.mean([(((A[:, i]-A[:, j])/sc)*((B[:, i]-B[:, j])/sc)).sum(-1) for i, j in zip(a, b)], 0)
    return f(M1, S1), f(V1, S1)
def D(A, B, sc=s): a, b = cvD(A, B, sc); return a-b

# ---------- primary
dm, dv = cvD(T[BASE, 1], T[BASE, 2]); RES["primary"] = dict(D=summ(dm-dv), d2_M1S1=summ(dm), d2_V1S1=summ(dv))
RES["primary_by_hemi"] = {h: summ([((((T[p, 1, M1[k]]-T[p, 1, S1[k]])*(T[p, 2, M1[k]]-T[p, 2, S1[k]]) - (T[p, 1, V1[k]]-T[p, 1, S1[k]])*(T[p, 2, V1[k]]-T[p, 2, S1[k]]))/s**2).sum()) for p in BASE]) for k, h in enumerate("LR")}
RES["primary_by_b"] = {b: summ(D(T[BASE, 1][..., [k]], T[BASE, 2][..., [k]], s[[k]])) for k, b in enumerate((2500, 5000))}
hm = lambda X, r: X[:, r].mean(1)
RES["signed_diffs"] = {f"{n}_{b}": summ((hm(T[BASE, 0], a)-hm(T[BASE, 0], S1))[:, k]) for n, a in (("V1-S1", V1), ("M1-S1", M1)) for k, b in enumerate((2500, 5000))}
RES["roi_means"] = {n: dict(T=hm(T[BASE, 0], a).mean(0).tolist(), sd=hm(T[BASE, 0], a).std(0, ddof=1).tolist()) for n, a in (("V1", V1), ("S1", S1), ("M1", M1))}
# ---------- robustness of the primary
rb = {"rescan_cross_session": D(T[RE1, 0], T[RE2, 0]), "rescan_ses02_halves": D(T[RE2, 1], T[RE2, 2])}
for m in INT: rb["interp_"+m] = D(Tof(R, m)[BASE, 1], Tof(R, m)[BASE, 2])
for v in VAR[1:]: rb["variant_"+v] = D(Tof(R, v=v)[BASE, 1], Tof(R, v=v)[BASE, 2])
for m in INT: rb["pvc_"+m] = D(Tof(R, m, "pvc")[BASE, 1], Tof(R, m, "pvc")[BASE, 2])
COV = lambda X, keys: np.stack([X[k] for k in keys], -1)
def resid(Tm, X, quad=False):
    """regress over eligible parcels within each session; Tm (n,NP,2) X (n,NP,k)"""
    out = np.full_like(Tm, np.nan)
    for i in range(len(Tm)):
        x = X[i][E]; x = (x-x.mean(0))/x.std(0); x = np.c_[np.ones(len(E)), x] if not quad else np.c_[np.ones(len(E)), x, x**2]
        out[i][E] = Tm[i][E] - x @ np.linalg.lstsq(x, Tm[i][E], rcond=None)[0]
    return out
AN = COV(R, ("thick", "curv", "fw", "fc")); adj = {h: resid(T[:, h], AN) for h in range(3)}
rb["anat_adjusted"] = D(adj[1][BASE], adj[2][BASE]); rb["anat_adjusted_rescan"] = D(adj[0][RE1], adj[0][RE2])
for q in ("thick", "curv", "fw", "fc"): rb["adj_"+q] = D(resid(T[:, 1], COV(R, (q,)))[BASE], resid(T[:, 2], COV(R, (q,)))[BASE])
aq = {h: resid(T[:, h], AN, True) for h in (1, 2)}; rb["anat_adjusted_quadratic"] = D(aq[1][BASE], aq[2][BASE])
Tp = Tof(R, v="pvc"); rb["pvc_rescan"] = D(Tp[RE1, 0], Tp[RE2, 0])
rb["pvc_plus_thickcurv"] = D(resid(Tp[:, 1], COV(R, ("thick", "curv")))[BASE], resid(Tp[:, 2], COV(R, ("thick", "curv")))[BASE])
TM = Tof(M); rb["magnitude"] = D(TM[BASE, 1], TM[BASE, 2]); rb["magnitude_rescan"] = D(TM[RE1, 0], TM[RE2, 0])
nat = lambda X, h, i, j: np.log(X["S"][:, 0, h, :, i]) - np.log(X["S"][:, 0, h, :, j])      # native nearly matched shells, no interpolation
for n, i, j in (("native_49b2300_19b2400", 11, 5), ("native_49b4250_19b4750", 12, 7), ("native_49b6750_19b6000", 13, 8)):
    A, B = nat(R, 1, i, j)[BASE][..., None], nat(R, 2, i, j)[BASE][..., None]; sc = nat(R, 0, i, j)[BASE][:, E].std(1, ddof=1).mean(0, keepdims=True); rb[n] = D(A, B, sc)
RES["robustness"] = {k: summ(v) for k, v in rb.items()}
pd.DataFrame([(k, v["mean"], *v["ci"], v["p_signflip"], v["n_pos"], v["n"]) for k, v in {"PRIMARY": RES["primary"]["D"], **RES["robustness"]}.items()],
             columns="analysis D_mean ci_lo ci_hi p_signflip n_positive n".split()).to_csv(TAB/"primary_and_robustness.csv", index=False)
# leave-one-parcel label permutation: is V1-vs-M1 asymmetry about S1 unusual among random parcel triplets? (group mean D per triplet of names)
names = [n for n in DK.values() if all(elig[ix[h, n]] for h in "LR")]
def dgrid(A, B):
    G = np.zeros((len(names), len(names)))
    for h in "LR":
        k = [ix[h, n] for n in names]; a = A[:, k]/s; b = B[:, k]/s; G += np.einsum("pijk,pijk->ij", a[:, :, None]-a[:, None], b[:, :, None]-b[:, None])/len(A)/2
    return G
G = dgrid(T[BASE, 1], T[BASE, 2]); nn = [names.index(n) for n in ("pericalcarine", "postcentral", "precentral")]
trip = np.array([G[c, b]-G[a, b] for a, b, c in itertools.permutations(range(len(names)), 3)]); obs = G[nn[2], nn[1]]-G[nn[0], nn[1]]
RES["label_null"] = dict(observed=float(obs), frac_triplets_abs_ge=float((np.abs(trip) >= abs(obs)).mean()), triplet_sd=float(trip.std()),
   rank_V1_among_S1_neighbours=int(1+(np.delete(G[nn[1]], nn[1]) < G[nn[1], nn[0]]).sum()), rank_M1_among_S1_neighbours=int(1+(np.delete(G[nn[1]], nn[1]) < G[nn[1], nn[2]]).sum()), n_other=len(names)-1)
pd.DataFrame(G, names, names).to_csv(TAB/"cv_distance_matrix_DK_hemimean.csv")

# ---------- reliability
def cen(X): return X - X[:, E].mean(1, keepdims=True)
def rel(A, B):
    """A,B (7,NP): session maps. between-parcel variance = cross-session covariance; error var = half var of the centred difference"""
    a, b = cen(A)[:, E], cen(B)[:, E]; cov = (a*b).sum(1)/(len(E)-1); err = ((a-b)**2).sum(1)/(len(E)-1)/2
    r = np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)]); return cov, err, r
def lopo(X): 
    X = cen(X)[:, E]; return np.array([np.corrcoef(X[i], np.delete(X, i, 0).mean(0))[0, 1] for i in range(len(X))])
RES["reliability"] = {}
def relblock(name, X, Xh=None):
    o = {}
    for k in range(X.shape[-1]):
        c, e, r = rel(X[RE1][..., k], X[RE2][..., k]); L = lopo(X[BASE][..., k])
        pn = [np.mean([np.corrcoef(cen(X[RE1][..., k])[i, E], cen(X[RE2][..., k])[i, E[rng.permutation(len(E))]])[0, 1] for i in range(7)]) for _ in range(2000)]
        o[k] = dict(between_sd=float(np.sqrt(max(c.mean(), 0))), rescan_sd=float(np.sqrt(e.mean())), var_ratio=float(c.mean()/e.mean()), var_ratio_ci=[float(q) for q in np.percentile([(lambda j: c[j].mean()/e[j].mean())(rng.integers(0, 7, 7)) for _ in range(5000)], (2.5, 97.5))],
                    icc_map=float(c.mean()/(c.mean()+e.mean())), rescan_r=r.tolist(), rescan_r_mean=float(r.mean()), perm_p=float((np.sum(np.array(pn) >= r.mean())+1)/2001), lopo_r_mean=float(L.mean()), lopo_r_min=float(L.min()), lopo_ci=boot(L))
    RES["reliability"][name] = o
relblock("T_prim", T[:, 0]); relblock("T_pvc", Tp[:, 0]); relblock("T_anat_adjusted", adj[0]); relblock("T_magnitude", TM[:, 0])
relblock("lnS19", R["Y"][:, 0, 0, 0, :, :2]); relblock("lnS49", R["Y"][:, 0, 0, 0, :, 2:]); relblock("ADC19", R["adc"][:, 0][..., None])

# ---------- variance split: parcel / participant / participant x parcel / rescan residual, 7 pairs (method of moments)
vs = []
for k, b in enumerate((2500, 5000)):
    X = np.stack([T[RE1, 0][:, E, k], T[RE2, 0][:, E, k]], 2); P, Q, r = X.shape
    m = X.mean((0, 1, 2)); mp = X.mean((1, 2)); mq = X.mean((0, 2)); mpq = X.mean(2); mps = X.mean(1)
    MSe = ((X-mpq[:, :, None]-mps[:, None]+mp[:, None, None])**2).sum()/(P*(Q-1)*(r-1)); MSs = Q*((mps-mp[:, None])**2).sum()/(P*(r-1))
    MSpq = r*((mpq-mp[:, None]-mq+m)**2).sum()/((P-1)*(Q-1)); MSq = P*r*((mq-m)**2).sum()/(Q-1); MSp = Q*r*((mp-m)**2).sum()/(P-1)
    v = dict(parcel=(MSq-MSpq)/(P*r), participant=(MSp-MSpq-MSs+MSe)/(Q*r), participant_x_parcel=(MSpq-MSe)/r, scan_global=(MSs-MSe)/Q, residual=MSe)
    tot = sum(max(x, 0) for x in v.values()); vs += [(b, n, x, max(x, 0)/tot) for n, x in v.items()]
pd.DataFrame(vs, columns="b component variance fraction".split()).to_csv(TAB/"variance_components.csv", index=False); RES["variance"] = [(b, n, float(x), float(f)) for b, n, x, f in vs]
def icc1(a, b): 
    m = (a+b)/2; msb = 2*m.var(ddof=1); mse = ((a-b)**2).sum()/2/len(a); return (msb-mse)/(msb+mse)
cT = cen(T[:, 0]); ic = np.full((NP, 2, 2), np.nan)
for i in E:
    for k in range(2): ic[i, k] = icc1(T[RE1, 0, i, k], T[RE2, 0, i, k]), icc1(cT[RE1, i, k], cT[RE2, i, k])
RES["individual_icc_median"] = dict(raw=np.nanmedian(ic[..., 0], 0).tolist(), map_centred=np.nanmedian(ic[..., 1], 0).tolist())

# ---------- whole cortex: bilateral and spatial nulls. Sphere centroids from s05 (sub-002 sphere.reg)
cz = np.load(WORK/"centroids.npz")["xyz"]                # NP x 3 unit vectors
pairs = [(ix["L", n], ix["R", n]) for n in names]; Lp, Rp = map(np.array, zip(*pairs))
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation as Ro
def spins(idx, n, g):
    x = cz[idx]; return np.array([linear_sum_assignment(-(x @ r.T @ x.T))[1] for r in Ro.random(n, random_state=g).as_matrix()])
spL, spR = spins(Lp, 5000, 11), spins(Rp, 5000, 12)
def spin_r(x, y, sp):  # x,y over names
    r = np.corrcoef(x, y)[0, 1]; q = np.array([np.corrcoef(x, y[i])[0, 1] for i in sp]); return float(r), float((np.sum(np.abs(q) >= abs(r))+1)/(len(sp)+1))
RES["bilateral"] = {}
for nme, X in (("T_prim", T[:, 0]), ("T_pvc", Tp[:, 0]), ("T_anat_adjusted", adj[0]), ("lnS19", R["Y"][:, 0, 0, 0, :, :2])):
    gm = cen(X[BASE]).mean(0); o = {}
    for k, b in enumerate((2500, 5000)):
        r, p = spin_r(gm[Lp, k], gm[Rp, k], spR); w = np.array([np.corrcoef(X[i, Lp, k], X[i, Rp, k])[0, 1] for i in BASE]); o[b] = dict(group_r=r, p_spin=p, within_participant_r=summ(w))
    RES["bilateral"][nme] = o
hom = []                                              # homologue vs other contralateral distances, cross-validated
for i in BASE:
    a, b = T[i, 1]/s, T[i, 2]/s; d = ((a[Lp][:, None]-a[Rp][None])*(b[Lp][:, None]-b[Rp][None])).sum(-1); hom.append(d[~np.eye(len(Lp), dtype=bool)].mean()-np.trace(d)/len(Lp))
RES["homologue_advantage"] = summ(hom)
gm = cen(T[BASE, 0]).mean(0)
conf = {"thick": R["thick"], "curv": R["curv"], "fw": R["fw"], "fc": R["fc"], "snr": R["snr"], "nvox": np.log(R["nvox"]), "ADC19": R["adc"][:, 0], "ADC49": R["adc49"][:, 0], "lnS19_2500": R["Y"][:, 0, 0, 0, :, 0], "lnS19_5000": R["Y"][:, 0, 0, 0, :, 1]}
rows = []
for nme, X in (("T_prim", T[:, 0]), ("T_pvc", Tp[:, 0])):
    g_ = cen(X[BASE]).mean(0)
    for c, Z in conf.items():
        z = Z[BASE].mean(0)
        for k, b in enumerate((2500, 5000)):
            x = (g_[Lp, k]+g_[Rp, k])/2; y = (z[Lp]+z[Rp])/2; r, p = spin_r(x, y, spL); w = [np.corrcoef(X[i, E, k], Z[i, E])[0, 1] for i in BASE]
            rows.append((nme, c, b, r, p, np.mean(w), signflip(np.arctanh(w))))
pd.DataFrame(rows, columns="map covariate b group_r_hemimean p_spin mean_within_participant_r p_signflip".split()).to_csv(TAB/"map_vs_confounds.csv", index=False)
an_r2 = [[1-adj[0][i, E, k].var()/T[i, 0][E, k].var() for k in range(2)] for i in BASE]; RES["anatomy_R2_within_participant"] = np.mean(an_r2, 0).tolist()

# ---------- beyond ADC and single-time attenuation
Xh = {h: np.stack([R["adc"][:, h], R["Y"][:, 0, 0, h, :, 0], R["Y"][:, 0, 0, h, :, 1]], -1) for h in range(3)}
bey = 0.5*(resid(T[:, 2], Xh[1])+resid(T[:, 1], Xh[2])); relblock("T_beyond_ADC_S19", bey); beyq = 0.5*(resid(T[:, 2], Xh[1], True)+resid(T[:, 1], Xh[2], True)); relblock("T_beyond_ADC_S19_quadratic", beyq)
Xa = {h: np.concatenate([Xh[h], AN], -1) for h in range(3)}; relblock("T_beyond_ADC_S19_anatomy", 0.5*(resid(T[:, 2], Xa[1])+resid(T[:, 1], Xa[2])))
RES["beyond_R2"] = [float(np.mean([1-bey[i, E, k].var()/T[i, 0][E, k].var() for i in BASE])) for k in range(2)]
lnS = np.log(np.where(R["S"][:, 0, 0] > 0, R["S"][:, 0, 0], np.nan))
F0 = Xh[0]; F49 = np.concatenate([F0, R["Y"][:, 0, 0, 0, :, 2:]], -1); F19 = np.concatenate([F0, lnS[..., [4, 6]]], -1)       # +49ms(2500,5000) vs +19ms b1500,b3450
def ident(F):
    """LOPO nearest-centroid (pooled within-parcel LDA metric) over eligible hemisphere-parcels; returns per-participant top-1"""
    X = F[BASE][:, E]; X = X-X.mean(1, keepdims=True); acc = []
    for i in BASE:
        tr = np.delete(X, i, 0); mu = tr.mean(0); w = (tr-mu).reshape(-1, X.shape[-1]); P_ = np.linalg.inv(w.T@w/(len(w)-len(E)))
        d = X[i][:, None]-mu[None]; d2 = np.einsum("ijk,kl,ijl->ij", d, P_, d); acc.append((NAME[E][d2.argmin(1)] == NAME[E]).mean())
    return np.array(acc)
ac = {"base": ident(F0), "plus49": ident(F49), "plus19": ident(F19), "T_only": ident(T[:, 0])}
RES["identification"] = {k: summ(v) for k, v in ac.items()}; RES["identification"]["plus49_minus_base"] = summ(ac["plus49"]-ac["base"]); RES["identification"]["plus49_minus_plus19"] = summ(ac["plus49"]-ac["plus19"]); RES["identification"]["chance"] = 2/len(E)

# ---------- negative controls and floors
nullT = R["Y"][:, 0, 0, 1, :, :2]-R["Y"][:, 0, 0, 2, :, :2]
RES["ctl_pseudoT_halves"] = dict(lopo=[float(lopo(nullT[BASE][..., k]).mean()) for k in range(2)], sd_ratio=[float(nullT[BASE][:, E, k].std(1).mean()/s[k]) for k in range(2)],
     V1_S1=summ(hm(nullT[BASE], V1)[:, 0]-hm(nullT[BASE], S1)[:, 0]))
from scipy.interpolate import CubicSpline
from interp import B19, TARGETS
def drop(j):
    k = np.array([i for i in range(8) if i != j]); y = np.concatenate([np.zeros(lnS.shape[:2]+(1,)), lnS[..., 1:9][..., k]], -1)
    return CubicSpline(np.log1p(np.r_[0, B19[k]]), y, axis=-1)(np.log1p(TARGETS))
RES["ctl_interp_only"] = {}
for nme, j, k in (("drop2400_at2500", 4, 0), ("drop3450_at2500", 5, 0), ("drop4750_at5000", 6, 1)):
    x = drop(j)[..., k]-R["Y"][:, 0, 0, 0, :, k]; x = x[BASE]; RES["ctl_interp_only"][nme] = dict(mean=float(x[:, E].mean()), regional_sd_over_s=float(x.mean(0)[E].std()/s[k]), r_with_T=float(np.corrcoef(cen(x).mean(0)[E], gm[E, k])[0, 1]),
        V1_S1=float((hm(x, V1)-hm(x, S1)).mean()), M1_S1=float((hm(x, M1)-hm(x, S1)).mean()))
isp = np.stack([T_ for T_ in (Tof(R, m)[:, 0] for m in ("logspline_log1p", "logspline", "logpchip"))]); isprd = np.ptp(isp, 0); RES["interp_spread_mean"] = isprd[BASE][:, E].mean((0, 1)).tolist()
RES["interp_map_agreement"] = {m: [float(np.corrcoef(cen(Tof(R, m)[BASE, 0]).mean(0)[E, k], gm[E, k])[0, 1]) for k in range(2)] for m in INT[1:]}
RES["floor"] = {p_: {n: (X["ctl"][:, i, :]/X["ctl"][:, i, :1] if n != "air" else X["ctl"][:, i, :]/X["ctl"][:, 1, :1])[BASE].mean(0).round(5).tolist() for i, n in enumerate(("ventricle", "deepWM", "air"))} for p_, X in (("real", R), ("mag", M))}
# common b-scale error that would cancel the M1/V1 asymmetry: dT/dlnb at each target from the curves
def TatB(X, f):
    out = []
    for b, sl in ((B19, slice(1, 9)), (np.array([.2, .95, 2.3, 4.25, 6.75, 9.85, 13.5, 17.8]), slice(9, 17))):
        k = b <= 10; y = np.concatenate([np.zeros(lnS.shape[:2]+(1,)), lnS[..., sl][..., k]], -1); out.append(CubicSpline(np.log1p(np.r_[0, b[k]]), y, axis=-1)(np.log1p(TARGETS*f)))
    return out[1]-out[0]
sl = (TatB(R, 1.05)-TatB(R, .95))/.1; RES["bscale"] = {r: dict(dT_per_10pct=(0.1*hm(sl[BASE], a).mean(0)).tolist()) for r, a in (("V1", V1), ("S1", S1), ("M1", M1))}
fr = {}
for f in (.9, .95, 1.05, 1.1):
    for r, a in (("V1", V1), ("S1", S1), ("M1", M1)):
        A, B = T[BASE, 1].copy(), T[BASE, 2].copy(); dlt = (TatB(R, f)-TatB(R, 1.))[BASE]
        for i in a: A[:, i] += dlt[:, i]; B[:, i] += dlt[:, i]
        fr[f"{r}x{f}"] = summ(D(A, B))
RES["bscale_D"] = {k: {q: v[q] for q in ("mean", "p_signflip")} for k, v in fr.items()}
# participant-level nuisance: rotation spread
mo = json.loads((WORK/"motion.json").read_text()) if (WORK/"motion.json").exists() else None
if mo:
    x = np.array([mo[t] for t in TT[:14]]); dd = np.array(RES["primary"]["D"]["values"]); RES["motion"] = dict(rot_deg=x.tolist(), spearman_with_D=[float(q) for q in stats.spearmanr(x, dd)], spearman_with_meanT5000=[float(q) for q in stats.spearmanr(x, T[BASE, 0][:, E, 1].mean(1))])
RES["mag_vs_real_map_r"] = [float(np.corrcoef(cen(TM[BASE, 0]).mean(0)[E, k], gm[E, k])[0, 1]) for k in range(2)]

# ---------- tables for C3
rows = []
for part, X in (("real", R), ("mag", M)):
    TX = Tof(X); sp = np.ptp(np.stack([Tof(X, m)[:, 0] for m in ("logspline_log1p", "logspline", "logpchip")]), 0); TPV = Tof(X, v="pvc")
    for i, t in enumerate(TT):
        for p in range(NP):
            for k, b in enumerate((2500, 5000)):
                y = X["Y"][i, 0, 0, 0, p]; rows.append((t[:7], t[8:], part, HEMI[p], NAME[p], LABELS[p], b, TX[i, 0, p, k], X["se_T"][i, p, k], sp[i, p, k], TX[i, 1, p, k], TX[i, 2, p, k], TPV[i, 0, p, k],
                    adj[0][i, p, k] if part == "real" else np.nan, np.exp(y[k]), np.exp(y[2+k]), X["se_L"][i, p, k], X["se_L"][i, p, 2+k], X["adc"][i, 0, p], int(X["nvox"][i, p]), X["edge"][i, p], X["snr"][i, p], X["fg"][i, p], X["fw"][i, p], X["fc"][i, p],
                    X["thick"][i, p], X["curv"][i, p], X["neg"][i, 13 if b == 5000 else 11, p], int(X["nneg_b0"][i, p]), bool(elig[p])))
pd.DataFrame(rows, columns="participant session part hemi parcel dk_label b_s_mm2 T T_se_direction_bootstrap T_interp_range T_halfA T_halfB T_pv_corrected T_anat_adjusted S19 S49 lnS19_se lnS49_se ADC19_um2_ms n_vox edge_frac snr_b0 gm_frac wm_frac csf_frac thickness_proxy_mm curvature_proxy neg_vox_frac_nearest_49ms_shell n_nonpos_b0_vox eligible".split()).to_csv(TAB/"parcel_session_T.csv", index=False)
sh = [(t[:7], t[8:], part, HEMI[p], NAME[p], LABELS[p], SHELLS[k][0], SHELLS[k][1], X["S"][i, 0, 0, p, k], X["se_shell"][i, p, k], X["S"][i, 3, 0, p, k], X["neg"][i, k, p]) for part, X in (("real", R), ("mag", M)) for i, t in enumerate(TT) for p in range(NP) for k in range(1, 17)]
pd.DataFrame(sh, columns="participant session part hemi parcel dk_label Delta_ms b_s_mm2 S_norm S_se S_norm_pv_corrected neg_vox_frac".split()).to_csv(TAB/"parcel_session_shells.csv", index=False)
gT, gP, gA, gB = [x.mean(0) for x in (T[BASE, 0], Tp[BASE, 0], adj[0][BASE], bey[BASE])]; sd = T[BASE, 0].std(0, ddof=1)
pd.DataFrame({"hemi": HEMI, "parcel": NAME, "dk_label": LABELS, "eligible": elig, **{f"{n}_{b}": x[:, k] for n, x in (("T", gT), ("T_sd", sd), ("T_pvc", gP), ("T_anat_adj", gA), ("T_beyond_ADC_S19", gB)) for k, b in enumerate((2500, 5000))},
   "ICC_individual_2500": ic[:, 0, 0], "ICC_individual_5000": ic[:, 1, 0], "ADC19": R["adc"][BASE, 0].mean(0), "S19_2500": np.exp(R["Y"][BASE, 0, 0, 0, :, 0]).mean(0), "S19_5000": np.exp(R["Y"][BASE, 0, 0, 0, :, 1]).mean(0),
   "thickness_proxy": R["thick"][BASE].mean(0), "curvature_proxy": R["curv"][BASE].mean(0), "gm_frac": R["fg"][BASE].mean(0), "wm_frac": R["fw"][BASE].mean(0), "csf_frac": R["fc"][BASE].mean(0), "snr_b0": R["snr"][BASE].mean(0), "n_vox_median": np.median(R["nvox"][BASE], 0),
   "sphere_x": cz[:, 0], "sphere_y": cz[:, 1], "sphere_z": cz[:, 2]}).to_csv(TAB/"parcel_group_map.csv", index=False)
(TAB/"results.json").write_text(json.dumps(RES, indent=1))
