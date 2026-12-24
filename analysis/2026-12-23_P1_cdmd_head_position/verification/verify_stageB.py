"""Separately written re-derivation of Stage B from the raw images. Imports nothing from scripts/. Own coil field (associated Legendre fit), own block
building (dictionary of cubes), own MD fit (np.polyfit), own pooled interval (explicit CR2 matrices). usage: verify_stageB.py person i | merge"""
import sys, json, glob, numpy as np, nibabel as nib
from pathlib import Path
from scipy.special import lpmv
from scipy.stats import t as tdist
H = Path(__file__).resolve().parents[1]; R = H.parents[1]; C1 = R/"analysis/2026-12-22_C1_cdmd_cortical_timing/work"
def sh(p, l, m, k): x, y, z = p.T/100; r = np.sqrt(x*x + y*y + z*z) + 1e-12; ph = np.arctan2(y, x); return r**l*lpmv(m, l, z/r)*(np.cos(m*ph) if k == "c" else np.sin(m*ph))
T = [[(l, m, k) for l in (3, 5, 7) for m in (1, 3) if (l, m) != (7, 3)] for k in "cs"] + [[(l, 0, "c") for l in (3, 5, 7)]]
def coil():
    P = {0: [], 1: [], 2: []}
    for f in sorted(glob.glob(str(H/"work/edges_*.npz"))):
        d = np.load(f); a, n = d["aff"], d["shape"]
        for ax in range(3):
            o = [j for j in range(3) if j != ax]
            for sd in (0, 1):
                k = d[f"r{ax}{sd}"].astype(float)
                for i in range(20, n[o[0]] - 20, 5):
                    for j in range(20, n[o[1]] - 20, 5):
                        if 1 <= k[i, j] <= 11 and np.abs(k[i-2:i+3, j-2:j+3] - k[i, j]).max() <= 1: v = np.zeros(3); v[o[0]], v[o[1]] = i, j; v[ax] = k[i, j] - .5 if sd == 0 else n[ax] - .5 - k[i, j]; P[ax].append([*(a[:3, :3] @ v + a[:3, 3]), np.sign(a[ax, ax])*(1 if sd else -1), k[i, j] - .5])
    return [np.linalg.lstsq(np.column_stack([q[:, 3]*sh(q[:, :3], *t) for t in T[ax]] + [-np.ones(len(q))]), q[:, 4], rcond=None)[0][:-1] for ax in range(3) for q in [np.array(P[ax])]]
def person(i):
    CO = coil(); U = lambda p: np.column_stack([sum(c*sh(p, *t) for c, t in zip(CO[a], T[a])) for a in range(3)])
    def lnb(p): J = np.stack([U(p + d) - U(p - d) for d in np.eye(3)*.5], 2) + np.eye(3); return np.log((J**2).sum((1, 2))/3)
    s = f"sub-{i:03d}"; js = json.load(open(H/f"results/shift_{s}.json")); X = np.array(js["T1_ses1_to_ses2"]); A = [np.load(C1/f"anat_{s}_ses-0{e}.npz") for e in (1, 2)]; back = np.linalg.inv(np.linalg.inv(A[1]["real_M"]) @ X @ A[0]["real_M"]); S = []
    for q, a in enumerate(A):
        ni, nj, nk = a["real_shape"]; I, J, K = np.unravel_index(np.arange(ni*nj*nk), (ni, nj, nk)); w = nib.affines.apply_affine(a["real_aff"], np.column_stack([I, J, K])); home = w if q == 0 else nib.affines.apply_affine(back, w); inn = (I > 1) & (I < ni - 2) & (K > 1) & (K < nk - 2); D = {}
        for t, f, th, mn in (("ctx", "real_fg", .6, 25), ("wm", "real_fw", .9, 40), ("vent", "real_fv", .9, 15)):
            for v in np.flatnonzero(inn & (a[f] >= th)): D.setdefault((t, *(home[v]//16).astype(int).tolist()), []).append(v)
            D = {k: v for k, v in D.items() if k[0] != t or len(v) >= mn}
        p = R/f"data/subjects/cdmd/{s}/ses-0{q+1}/dwi/{s}_ses-0{q+1}_part-real_dwi"; b = np.loadtxt(f"{p}.bval").ravel(); dl = np.loadtxt(f"{p}.delta").ravel(); S.append((w, D, b, dl, nib.load(f"{p}.nii.gz").dataobj))
    keys = sorted(set(S[0][1]) & set(S[1][1])); lm = {19: [], 49: []}; lb = []; zz = []
    for w, D, b, dl, im in S:
        G = {}
        for sh_ in ((0, 0), (19, 50), (19, 350), (19, 800), (49, 200), (49, 950)):
            v = np.flatnonzero((b == sh_[1]) & ((dl == sh_[0]) | (b == 0))); assert (np.diff(v) == 1).all(); m = np.zeros(im.shape[:3])
            for c in range(v[0], v[-1] + 1, 16): m += np.asarray(im[..., c:min(c + 16, v[-1] + 1)], float).sum(3)
            G[sh_] = np.array([m.reshape(-1)[D[k]].mean() for k in keys])/len(v)
        for d, u in ((19, [(0, 0), (19, 50), (19, 350), (19, 800)]), (49, [(0, 0), (49, 200), (49, 950)])): x = np.array([q[1] for q in u])/1000; wt = np.where(x == 0, 50, 32)*np.exp(-1.6*x); lm[d].append(np.log(-np.polyfit(x, np.log([G[q] for q in u]), 1, w=np.sqrt(wt))[0]))
        lb.append([lnb(w[D[k]]).mean() for k in keys]); zz.append([w[D[k], 2].mean() for k in keys])
    tis = np.array([k[0] for k in keys]); x = np.subtract(lb[1], lb[0]); zz = np.array(zz); o = {}
    for d in (19, 49):
        y = lm[d][1] - lm[d][0]
        for nm, sel in (("primary", ("ctx", "wm")), ("ctx", ("ctx",)), ("wm", ("wm",))):
            u, v = [], []
            for t in sel: g = tis == t; u.append(x[g] - x[g].mean()); v.append(y[g] - y[g].mean())
            u, v = np.concatenate(u), np.concatenate(v); o[f"{nm}{d}"] = [float(u @ v/(u @ u)), float(u @ u)]
    y = lm[19][1] - lm[19][0]; n = (np.abs(zz) < 20).all(0) & (tis != "vent"); c = (tis == "ctx") & (zz[0] > js["top"]["DWIreal"][0] - 30); o["iso"] = 100*float(y[n].mean()); o["sup"] = [js["top"]["DWIreal"][1] - js["top"]["DWIreal"][0], 100*float(y[c].mean())]; json.dump(o, open(H/f"work/verB_{s}.json", "w")); print(s, len(keys), np.round(o["primary19"], 3), flush=True)
def interval(b, w):
    b, w = np.array(b), np.array(w)/np.sum(w); n = len(b); P = np.eye(n) - np.outer(np.ones(n), w); e = P @ b; adj = np.diag((1 - w)**-.5); L = np.diag(w) @ adj @ P; se = np.sqrt((w*(adj @ e)) @ (w*(adj @ e))); W1 = np.diag(1/w); Q = L.T @ L @ W1; df = np.trace(Q)**2/np.trace(Q @ Q); h = tdist.ppf(.975, df)*se; return [float(w @ b), float(w @ b - h), float(w @ b + h)]
if sys.argv[1] == "person": person(int(sys.argv[2]))
else:
    V = [json.load(open(H/f"work/verB_sub-{i:03d}.json")) for i in range(1, 8)]; O = json.load(open(H/"results/stageB_primary.json")); out = {}
    for mine, ref in (("primary19", O["primary"]), ("ctx19", O["tissue_ctx"]), ("wm19", O["tissue_wm"]), ("primary49", O["delta49"])): out[mine] = dict(mine=interval(*zip(*[v[mine] for v in V])), frozen=ref["pooled"][:3], person_mine=[round(v[mine][0], 3) for v in V], person_frozen=np.round(ref["person"], 3).tolist())
    iv = interval(*zip(*[v["primary19"] for j, v in enumerate(V) if j != 2])); out["without_003"] = dict(mine=iv, frozen=O["leave_one_out"]["sub-003"][:3]); iv = interval(*zip(*[v["primary19"] for j, v in enumerate(V) if j != 5])); out["without_006"] = dict(mine=iv, frozen=O["leave_one_out"]["sub-006"][:3])
    out["near_isocentre_pct"] = dict(mine=float(np.mean([v["iso"] for v in V])), frozen=O["check1_isocentre_mean_change_pct"]["mean"]); q = np.array([v["sup"] for v in V]); out["superior_slope_per_10mm"] = dict(mine=float(10*np.polyfit(q[:, 0], q[:, 1], 1)[0]), frozen=O["superior_cortex"]["slope_per_10mm_label"]); json.dump(out, open(H/"verification/verify_stageB.json", "w"), indent=1); [print(k, v) for k, v in out.items()]
