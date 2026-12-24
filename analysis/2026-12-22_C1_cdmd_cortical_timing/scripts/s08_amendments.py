"""EXPLORATORY, written after outcomes were seen. Diagnoses of the frozen results; nothing here replaces them. Writes tables/amendments.json"""
import json, numpy as np, pandas as pd
from scipy.spatial import cKDTree
import s04_analysis as a4                      # re-runs the frozen analysis (deterministic) and exposes its arrays
from s04_analysis import *
from s03_parcels import fast_spline
A = {}
# A1 where the within-scan distance goes: same seven people, within vs across scans; and group-level distance cross-validated ACROSS PARTICIPANTS
def comp(X, Y_): m, v = cvD(X, Y_); return dict(M1S1=summ(m), V1S1=summ(v), D=summ(m-v))
A["A1_same7"] = dict(ses01_halves=comp(T[RE1, 1], T[RE1, 2]), ses02_halves=comp(T[RE2, 1], T[RE2, 2]), cross_session=comp(T[RE1, 0], T[RE2, 0]))
def grp(X, sc=s):
    """unbiased squared distance between population-mean profiles: products over different participants only"""
    o = {}
    for n, r in (("M1S1", M1), ("V1S1", V1)):
        d = np.stack([(X[:, i]-X[:, j])/sc for i, j in zip(r, S1)]); f = lambda q, d=d: np.mean([((x[q].sum(0)**2).sum()-(x[q]**2).sum())/(len(q)*(len(q)-1)) for x in d.transpose(0, 1, 2)]); o[n] = f
    n = len(X); D0 = o["M1S1"](np.arange(n))-o["V1S1"](np.arange(n)); jk = np.array([(lambda q: o["M1S1"](q)-o["V1S1"](q))(np.delete(np.arange(n), i)) for i in range(n)]); se = np.sqrt((n-1)/n*((jk-jk.mean())**2).sum())
    return dict(M1S1=float(o["M1S1"](np.arange(n))), V1S1=float(o["V1S1"](np.arange(n))), D=float(D0), D_jackknife_se=float(se), ci=[float(D0-2.16*se), float(D0+2.16*se)])
A["A1_group_level"] = {k: grp(X[BASE]) for k, X in (("prim", T[:, 0]), ("pvc", Tp[:, 0]), ("anat_adjusted", adj[0]))}
# rescan SD of each region's map-centred T vs all parcels
rs = np.sqrt((((cT[RE1]-cT[RE2])**2).mean(0))/2); q = pd.DataFrame(dict(hemi=HEMI, parcel=NAME, r2500=rs[:, 0], r5000=rs[:, 1], el=elig)); q = q[q.el]; q["rank5000"] = q.r5000.rank(ascending=False)
A["A1_rescan_sd_rank"] = {f"{h}_{n}": [float(z.r2500), float(z.r5000), int(z.rank5000)] for h, n in (("L", "pericalcarine"), ("R", "pericalcarine"), ("L", "postcentral"), ("R", "postcentral"), ("L", "precentral"), ("R", "precentral")) for z in [q[(q.hemi == h) & (q.parcel == n)].iloc[0]]}; A["A1_rescan_sd_median"] = q[["r2500", "r5000"]].median().tolist()

# A2 is the scan-specific part a smooth multiplicative timing-dependent gain? compare with white matter next to each parcel
TW = np.full((21, NP, 2), np.nan); nW = np.zeros((21, NP)); FL = np.zeros((21, 2)); TF = np.full((21, NP, 2), np.nan)
for i, (su, se_) in enumerate(SESSIONS):
    d = np.load(WORK/f"sig_{su}_{se_}_real.npz"); an_ = np.load(WORK/f"anat_{su}_{se_}.npz"); vox = d["vox"]; sh_ = tuple(an_["real_shape"]); n = d["n"]; F = (d["half"].astype(float)*n[:, :, None]).sum(0)/n.sum(0)[:, None]
    ijk = np.stack(np.unravel_index(vox, sh_), 1)*np.array([2., 2.037, 2.037]); w = np.flatnonzero(an_["real_fw"][vox] >= .95); g_ = np.flatnonzero(d["pm"] > 0); dist, j = cKDTree(ijk[g_]).query(ijk[w]); k = dist <= 10; own = d["pm"][g_][j]
    for p in range(NP):
        m = w[k & (own == p+1)]; nW[i, p] = len(m)
        if len(m) >= 30: z = F[:, m].mean(1); l = fast_spline((z/z[0])[None])[0]; TW[i, p] = l[2:]-l[:2]
    vent = d["ser"][:, NP]; sid = d["sid"]; c = np.nanmean([vent[sid == q_].mean() for q_ in (7, 8, 12, 13, 14)])          # ventricle plateau, raw units, b>=4250
    raw = np.stack([F[:, d["pm"] == p+1].mean(1) for p in range(NP)]); FL[i] = c/raw[:, 0].mean(), 0
    zz = (raw-c)/(raw[:, :1]-c); 
    from scipy.interpolate import CubicSpline as CS
    from interp import B49 as b49
    ly = np.log(np.where(zz > 0, zz, np.nan)); f_ = lambda b_, y_: CS(np.log1p(np.r_[0, b_]), np.c_[np.zeros(NP), y_], axis=1)(np.log1p(TARGETS)); TF[i] = f_(b49[:5], ly[:, 9:14])-f_(B19, ly[:, 1:9])
okw = elig & (nW.min(0) >= 30); W_ = np.flatnonzero(okw); dG = cT[RE2]-cT[RE1]; cW = TW-TW[:, W_].mean(1, keepdims=True); dW = cW[RE2]-cW[RE1]
A["A2_WM_neighbour"] = dict(n_parcels=len(W_), rescan_change_r_GM_vs_WM=[[float(np.corrcoef(dG[i, W_, k], dW[i, W_, k])[0, 1]) for i in range(7)] for k in range(2)], V1_change_GM_WM=[[float(np.corrcoef(dG[:, V1, k].mean(1), dW[:, V1, k].mean(1))[0, 1])] for k in range(2)])
bw = [float((dG[:, W_, k]*dW[:, W_, k]).sum()/(dW[:, W_, k]**2).sum()) for k in range(2)]; A["A2_WM_neighbour"]["slope_GM_on_WM"] = bw
TWc = T[:, 0]-TW                                     # parcel T relative to its neighbouring WM
def rb2(X, idx):
    o = []
    for k in range(2):
        c = X[..., k][:, idx]; c = c-c.mean(1, keepdims=True); r = [np.corrcoef(c[i], c[i+14])[0, 1] for i in range(7)]; L = [np.corrcoef(c[i], np.delete(c[:14], i, 0).mean(0))[0, 1] for i in range(14)]
        er = np.sqrt(((c[:7]-c[14:])**2).sum(1)/(len(idx)-1)/2).mean(); bt = np.sqrt(max((c[:7]*c[14:]).sum(1).mean()/(len(idx)-1), 0)); o.append(dict(rescan_r=float(np.mean(r)), lopo=float(np.mean(L)), between_sd=float(bt), rescan_sd=float(er)))
    return o
A["A2_reliability_same_parcels"] = dict(T=rb2(T[:, 0], W_), T_minus_WM=rb2(TWc, W_), WM_itself=rb2(TW, W_))
if all(okw[i] for r in (V1, S1, M1) for i in r): A["A2_WMref_cross_session_D"] = comp(TWc[RE1], TWc[RE2]); A["A2_WMref_group"] = grp(TWc[BASE])

# A3 direction sampling: pseudo-T and T after removing anisotropy up to l=4
from s02_extract import sh4
def half_sh(i, part="real"):
    su, se_ = SESSIONS[i]; d = np.load(WORK/f"sig_{su}_{se_}_{part}.npz"); sid, hv, ser, bv = d["sid"], d["hv"], d["ser"][:, :NP], d["bvec"]; o = np.zeros((2, NP, 17))
    for h in (0, 1):
        for k in range(17):
            q_ = np.flatnonzero((sid == k) & (hv == h))
            if k == 0: o[h, :, 0] = ser[q_].mean(0); continue
            u = bv[:, q_]/np.linalg.norm(bv[:, q_], axis=0); B_ = sh4(u)[:6 if len(q_) < 20 else 15]          # l<=2 for 16 directions, l<=4 for 32
            o[h, :, k] = np.linalg.lstsq(B_.T, ser[q_], rcond=None)[0][0]
        o[h] /= o[h, :, :1].copy()
    l = fast_spline(o); return l[0, :, :2]-l[1, :, :2]
pn = np.stack([half_sh(i) for i in range(21)]); Y4 = R["Y"][:, 0, VAR.index("sh0")]
A["A3_pseudoT_sh0"] = dict(lopo=[float(lopo(pn[BASE][..., k]).mean()) for k in range(2)], sd_ratio=[float(pn[BASE][:, E, k].std(1).mean()/s[k]) for k in range(2)], corr_groupmap_with_T=[float(np.corrcoef(cen(nullT[BASE]).mean(0)[E, k], gm[E, k])[0, 1]) for k in range(2)])
T4 = Y4[:, 0, :, 2:]-Y4[:, 0, :, :2]; A["A3_T_sh0_vs_T"] = dict(map_r=[float(np.corrcoef(cen(T4[BASE]).mean(0)[E, k], gm[E, k])[0, 1]) for k in range(2)], rel=rb2(T4, E))
# A4 smooth scanner-frame gradients: add x,y,z of the parcel centroid
X3 = np.repeat(cz[None], 21, 0); sx = {n: X_ for n, X_ in (("xyz", resid(T[:, 0], X3)), ("xyz_anat", resid(T[:, 0], np.concatenate([X3, AN], -1))), ("xyz_anat_ADC_S19", 0.5*(resid(T[:, 2], np.concatenate([X3, AN, Xh[1]], -1))+resid(T[:, 1], np.concatenate([X3, AN, Xh[2]], -1)))))}
A["A4_spatial_gradient"] = {}
for n, X_ in sx.items():
    m_ = X_[BASE].mean(0); A["A4_spatial_gradient"][n] = dict(rel=rb2(X_, E), var_left=[float(np.mean([X_[i, E, k].var()/T[i, 0][E, k].var() for i in BASE])) for k in range(2)], LR=[spin_r(m_[Lp, k], m_[Rp, k], spR) for k in range(2)], thick=[spin_r((m_[Lp, k]+m_[Rp, k])/2, (R["thick"][BASE].mean(0)[Lp]+R["thick"][BASE].mean(0)[Rp])/2, spL) for k in range(2)])
# A5 additive floor
A["A5_floor"] = dict(plateau_over_mean_GM_S0=FL[:, 0].round(5).tolist(), map_r_after_subtraction=[float(np.corrcoef(cen(TF[BASE]).mean(0)[E, k], gm[E, k])[0, 1]) for k in range(2)], rel=rb2(TF, E), thick_r=[spin_r((cen(TF[BASE]).mean(0)[Lp, k]+cen(TF[BASE]).mean(0)[Rp, k])/2, (R["thick"][BASE].mean(0)[Lp]+R["thick"][BASE].mean(0)[Rp])/2, spL) for k in range(2)], cross_session=comp(TF[RE1], TF[RE2]))
# A6 is the rescan error in the 19 ms or 49 ms data, or common?
L_ = cen(R["Y"][:, 0, 0, 0]); dL = L_[RE2]-L_[RE1]; A["A6_error_split"] = {b: dict(sd19=float(dL[:, E, k].std()/np.sqrt(2)), sd49=float(dL[:, E, 2+k].std()/np.sqrt(2)), corr=float(np.corrcoef(dL[:, E, k].ravel(), dL[:, E, 2+k].ravel())[0, 1])) for k, b in enumerate((2500, 5000))}
# A7 identification using 49 ms information, 1) trained on scan 1 of others, tested on rescans; 2) after removing anatomy and xyz from every feature
def ident2(F, tr, te):
    F = F[:, E]-F[:, E].mean(1, keepdims=True); acc = []
    for i, j in te: x = F[[t_ for t_ in tr if t_ != i]]; mu = x.mean(0); w = (x-mu).reshape(-1, F.shape[-1]); P_ = np.linalg.inv(w.T@w/(len(w)-len(E))); d = F[j][:, None]-mu[None]; acc.append((NAME[E][np.einsum("ijk,kl,ijl->ij", d, P_, d).argmin(1)] == NAME[E]).mean())
    return np.array(acc)
strip = lambda F: np.concatenate([resid(F[..., k:k+1], np.concatenate([X3, AN], -1)) for k in range(F.shape[-1])], -1); te = [(i, i+14) for i in range(7)]; te0 = [(i, i) for i in range(14)]
A["A7_identification"] = {n: {k: float(ident2(f_(F), range(14), t_).mean()) for k, F in (("base", F0), ("plus49", F49), ("plus19", F19))} for n, f_, t_ in (("rescans", lambda x: x, te), ("anat_xyz_removed", strip, te0))}
v_ = ident2(strip(F49), range(14), te0)-ident2(strip(F19), range(14), te0); A["A7_identification"]["anat_xyz_removed_49_minus_19"] = summ(v_)
(TAB/"amendments.json").write_text(json.dumps(A, indent=1))
np.savez(WORK/"amend_arrays.npz", TW=TW, TF=TF, TWc=TWc, W_=W_, dG=dG, dW=dW)
# A8 tissue class and masks: could white-matter leakage make thin cortex look less time-dependent?
from s03_parcels import tcurve
wmT = np.array([(lambda l: l[2:]-l[:2])(tcurve(R["ctl"][i, 1]/R["ctl"][i, 1, 0])) for i in BASE]); Ts = Tof(R, v="strict")[:, 0]; th_ = R["thick"][BASE].mean(0)
A["A8_tissue"] = dict(deepWM_T=wmT.mean(0).tolist(), deepWM_T_sd=wmT.std(0, ddof=1).tolist(), GM_T=T[BASE, 0][:, E].mean((0, 1)).tolist(), GM_T_sd_people=T[BASE, 0][:, E].mean(1).std(0, ddof=1).tolist(), neighbourWM_T=np.nanmean(TW[BASE][:, W_], (0, 1)).tolist(), neighbourWM_vs_thick_r=[float(np.corrcoef(cW[BASE].mean(0)[W_, k], th_[W_])[0, 1]) for k in range(2)], strict_vs_thick_r=[float(np.corrcoef(cen(Ts[BASE]).mean(0)[E, k], th_[E])[0, 1]) for k in range(2)], prim_vs_thick_r=[float(np.corrcoef(gm[E, k], th_[E])[0, 1]) for k in range(2)], TminusWM_vs_thick_r=[float(np.corrcoef(TWc[BASE].mean(0)[W_, k], th_[W_])[0, 1]) for k in range(2)],
   slope_per_mm=[float(np.polyfit(th_[E], gm[E, k], 1)[0]) for k in range(2)], T_vs_thick_across_people_within_parcel=[float(np.mean([np.corrcoef(cT[BASE, i, k], R["thick"][BASE, i])[0, 1] for i in E])) for k in range(2)])
o_ = np.argsort(gm[:, 1]); o_ = [i for i in o_ if elig[i]]; A["A8_extremes_T5000"] = dict(most_negative=[f"{HEMI[i]}_{NAME[i]} {gm[i,1]:.3f}" for i in o_[:10]], least_negative=[f"{HEMI[i]}_{NAME[i]} {gm[i,1]:.3f}" for i in o_[-10:]])
(TAB/"amendments.json").write_text(json.dumps(A, indent=1))
def show(o, p=""):
    for k, v in o.items():
        if k == "values": continue
        if isinstance(v, dict): show(v, p+str(k)+".")
        else: print(p+str(k), v)
show(A)
