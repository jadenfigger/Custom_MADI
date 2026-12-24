"""Separately written re-derivation of the Stage A headline numbers. Imports nothing from scripts/."""
import json, glob, os, sys, numpy as np, nibabel as nib
from pathlib import Path
from scipy.spatial.transform import Rotation as Ro
from scipy.special import lpmv
H = Path(__file__).resolve().parents[1]; R = H.parents[1]; C = R/"data/subjects/cdmd"; out = {}
# 1 isocentre from the front/back/side notches only: centre of symmetry of the run depth along z, no harmonic model
cz, hz = [], []
for f in sorted(glob.glob(str(H/"work/edges_*.npz"))):
    d = np.load(f); k0 = -d["aff"][2, 3]; best = []
    for q in ("r11", "r01", "r00"):
        a = d[q].astype(float); mid = a[a.shape[0]//2 - 35:a.shape[0]//2 + 36]; mid = np.where(mid <= 12, mid, np.nan); prof = np.nanmean(mid, 0); c_ = np.arange(k0 - 15, k0 + 15.01, .25); x = np.arange(5, 61); z = np.arange(len(prof)); cost = [np.nanmean((np.interp(c + x, z, prof) - np.interp(c - x, z, prof))**2) for c in c_]; best.append(c_[int(np.argmin(cost))])
    cz.append(np.median(best)); hz.append(k0)
cz, hz = np.array(cz), np.array(hz); out["symmetry_centre_minus_header_mm"] = dict(mean=float((cz - hz).mean()), max_abs=float(np.abs(cz - hz).max()), r=float(np.corrcoef(cz, hz)[0, 1]))
# 2 coil field with associated Legendre functions, fitted by linear least squares with centre at header zero
def sh(p, l, m, kind):
    x, y, z = p.T/100; r = np.sqrt(x*x + y*y + z*z) + 1e-12; ph = np.arctan2(y, x); return r**l*lpmv(m, l, z/r)*(np.cos(m*ph) if kind == "c" else np.sin(m*ph))
T = [[(l, m, "c") for l in (3, 5, 7) for m in (1, 3) if not (l == 7 and m == 3)], [(l, m, "s") for l in (3, 5, 7) for m in (1, 3) if not (l == 7 and m == 3)], [(l, 0, "c") for l in (3, 5, 7)]]
PT = {0: [], 1: [], 2: []}
for f in sorted(glob.glob(str(H/"work/edges_*.npz"))):
    d = np.load(f); a = d["aff"]; n = d["shape"]
    for ax in range(3):
        for sd in (0, 1):
            k = d[f"r{ax}{sd}"]; oth = [j for j in range(3) if j != ax]
            for i in range(20, n[oth[0]] - 20, 5):
                for j in range(20, n[oth[1]] - 20, 5):
                    if 1 <= k[i, j] <= 11 and np.abs(k[i-2:i+3, j-2:j+3] - float(k[i, j])).max() <= 1:
                        v = np.zeros(3); v[oth[0]], v[oth[1]] = i, j; v[ax] = k[i, j] - .5 if sd == 0 else n[ax] - .5 - k[i, j]; w = a[:3, :3] @ v + a[:3, 3]; s = np.sign(a[ax, ax])*(1 if sd else -1); PT[ax].append([*w, s, k[i, j] - .5])
CO = []
for ax in range(3):
    q = np.array(PT[ax]); A = np.column_stack([q[:, 3]*sh(q[:, :3], *t) for t in T[ax]] + [-np.ones(len(q))]); CO.append(np.linalg.lstsq(A, q[:, 4], rcond=None)[0][:-1])
def U(p): return np.column_stack([sum(c*sh(p, *t) for c, t in zip(CO[ax], T[ax])) for ax in range(3)])
def bs(p):
    J = np.stack([(U(p + d) - U(p - d)) for d in np.eye(3)*.5], 2) + np.eye(3); rng = np.random.default_rng(0); g = rng.normal(size=(4000, 3)); g /= np.linalg.norm(g, axis=1)[:, None]; return (np.einsum("nij,ki->nkj", J, g)**2).sum(2).mean(1)    # explicit average over random directions
ref = json.load(open(H/"results/expected_effect.json"))["bscale_on_axis"]; zz = np.array([30., 60., 80., 90.]); mine = bs(np.column_stack([zz*0 + 1e-3, zz*0, zz])); out["b_scale_on_axis"] = {int(z): [float(m), ref[str(int(z))]] for z, m in zip(zz, mine)}
# 3 head shift from cortical label centroids (Procrustes), no optimiser and no T1 intensity
rows = json.load(open(H/"results/shift_table.json"))["rows"]; sh_ = []
for i in range(1, 8):
    P = []
    for e in (1, 2):
        im = nib.load(str(C/f"derivatives/cdmd/sub-{i:03d}/ses-{e:02d}/dwi/sub-{i:03d}_ses-{e:02d}_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz")); L = np.asarray(im.dataobj).astype(int); ix = np.argwhere((L > 1000) & (L < 2036)); v = L[tuple(ix.T)]; w = nib.affines.apply_affine(im.affine, ix); P.append({l: w[v == l].mean(0) for l in np.unique(v) if (v == l).sum() > 60}); 
        if e == 1: top = np.sort(w[:, 2])[-250:]; tp = w[w[:, 2] >= top[0]].mean(0)
    k = sorted(set(P[0]) & set(P[1])); A, B = (np.array([p[l] for l in k]) for p in P); r, _ = Ro.align_vectors(B - B.mean(0), A - A.mean(0)); sh_.append((r.apply(tp - A.mean(0)) + B.mean(0) - tp)[2])
rr = np.array(rows); out["dz_procrustes_vs_registration"] = dict(mine=np.round(sh_, 2).tolist(), registration=rr[:, 3].round(2).tolist(), label_top=rr[:, 2].round(2).tolist(), max_diff=float(np.abs(np.array(sh_) - rr[:, 3]).max()))
# 4 pooled standard error, analytic (independent volumes, block covariance kept) instead of bootstrap
num, den, W = [], [], []
for i in range(1, 8):
    d = np.load(H/f"work/noise_sub-{i:03d}.npz"); k = np.isin(d["tissue"], ("ctx", "wm")); t = d["tissue"][k]; x = (d["lb1"] - d["lb0"])[k].copy()
    for q in np.unique(t): x[t == q] -= x[t == q].mean()
    b = np.array([0, .05, .35, .8]); wt = np.array([50, 32, 32, 32])*np.exp(-1.6*b); bb = (wt*b).sum()/wt.sum(); a = -wt*(b - bb)/(wt*(b - bb)**2).sum(); D0 = np.where(t == "ctx", .85, .75); var = 0
    for q in (0, 1):
        for aj, s in zip(a, ("0_0", "19_50", "19_350", "19_800")): e = d[f"res{q}_{s}"][:, k]; p = (e*aj/D0) @ x; var += (p - p.mean()).var()/len(p)
    W.append((x**2).sum()); num.append(var)
W = np.array(W); num = np.array(num); se = lambda m: float(np.sqrt(num[m].sum())/W[m].sum()); allm = np.ones(7, bool); no3 = allm.copy(); no3[2] = False; p = json.load(open(H/"results/precision.json"))["persons"]["ctx+wm 19ms"]
out["pooled_SE_within"] = dict(all=[se(allm), p["all seven"]["pooled_se_within"]], without_003=[se(no3), p["without sub-003"]["pooled_se_within"]])
# 5 can the deformation test detect a wrong centre? synthetic: move a real label cloud, displace with centre off by e, recover e by Gauss-Newton on points (0.2 mm noise)
rng = np.random.default_rng(1); rec = {}
for i, nm in ((3, "sub-003"), (2, "sub-002")):
    T_ = np.array(json.load(open(H/f"results/shift_{nm}.json"))["T1_ses1_to_ses2"]); q = np.array([[x, y, z] for x in range(-60, 61, 20) for y in range(-60, 71, 20) for z in range(-30, 81, 15)], float); 
    for et in (0., 5., 10.):
        ev = np.array([0, 0, et]); tru = q; rel1 = tru.copy(); r2 = tru @ T_[:3, :3].T + T_[:3, 3]; rel2 = r2.copy()
        for _ in range(8): rel1 = tru - (U(rel1) - U(rel1 - ev)); rel2 = r2 - (U(rel2) - U(rel2 - ev))
        rel1 = rel1 + rng.normal(0, .2, rel1.shape); est = []
        cand = np.arange(-4, 16.1, 1.)
        def cost(e_):
            v = np.array([0, 0, e_]); a = rel1 + U(rel1) - U(rel1 - v); b = rel2 + U(rel2) - U(rel2 - v); r, rs = Ro.align_vectors(b - b.mean(0), a - a.mean(0)); return rs**2
        rec[f"{nm} true {et}"] = float(cand[int(np.argmin([cost(c) for c in cand]))])
out["synthetic_wrong_centre_recovery_mm"] = rec
json.dump(out, open(H/"verification/verify_stageA.json", "w"), indent=1); print(json.dumps(out, indent=1))
