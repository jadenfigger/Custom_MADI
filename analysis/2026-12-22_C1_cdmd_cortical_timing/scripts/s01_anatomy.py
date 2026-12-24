"""Anatomy only (labels, no diffusion intensities): recover the rigid T1->DWI transform from the two released label volumes,
then tissue fractions of every DWI voxel, thickness and curvature proxies. usage: s01_anatomy.py k n"""
import sys, numpy as np, json
from scipy.optimize import minimize
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation as R
from c1common import *

def lut(vol, ijk):
    q = np.round(ijk).astype(int); ok = np.all((q >= 0) & (q < vol.shape), axis=1)
    out = np.zeros(len(q), vol.dtype); q = q[ok]; out[ok] = vol[q[:, 0], q[:, 1], q[:, 2]]; return out

def fit_rigid(A, Aa, D, Da, rng):
    labs = np.intersect1d(np.unique(A), np.unique(D)); labs = labs[labs > 0]
    sA = {l: [] for l in labs}
    def cents(V, aff):
        idx = np.argwhere(V > 0); v = V[V > 0]; n = np.bincount(v)
        c = np.stack([np.bincount(v, idx[:, k]) for k in range(3)], 1)[labs] / n[labs][:, None]
        return c @ aff[:3, :3].T + aff[:3, 3], n[labs]
    ca, na = cents(A, Aa); cd, nd = cents(D, Da); k = (na > 300) & (nd > 40)
    ca, cd, w = ca[k], cd[k], np.sqrt(nd[k])
    mc, md = np.average(ca, 0, w), np.average(cd, 0, w)
    r0, _ = R.align_vectors(ca - mc, cd - md, w)         # DWI mm -> T1 mm
    p0 = np.r_[r0.as_rotvec(), mc - r0.apply(md)]
    iAa = np.linalg.inv(Aa)
    ijk = np.argwhere(np.isin(D, LABELS)); ijk = ijk[rng.permutation(len(ijk))[:25000]]
    x = ijk @ Da[:3, :3].T + Da[:3, 3]; t = D[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    def cost(p, sc=np.r_[[.01]*3, [1.]*3]):
        q = p * sc; y = R.from_rotvec(q[:3]).apply(x) + q[3:]
        return -np.mean(lut(A, y @ iAa[:3, :3].T + iAa[:3, 3]) == t)
    s = np.r_[[.01]*3, [1.]*3]; best = None
    for step in (1., .3):
        st = (p0 if best is None else best.x * s) / s
        sim = np.vstack([st] + [st + step * np.eye(6)[i] for i in range(6)])
        best = minimize(cost, st, method="Nelder-Mead", options=dict(initial_simplex=sim, xatol=.005, fatol=1e-5, maxiter=600))
    q = best.x * s
    M = np.eye(4); M[:3, :3] = R.from_rotvec(q[:3]).as_matrix(); M[:3, 3] = q[3:]
    return M, -cost(p0 / s), -best.fun

def main(s, e):
    A, Aa = load_lab(seg_t1(s, e)); rng = np.random.default_rng(1); out = {}
    ctx = np.isin(A, LABELS); wm = np.isin(A, WM); oth = (A > 0) & ~ctx & ~wm
    # thickness proxy (1 mm labels): distance to WM + distance to non-tissue, sampled where both are defined
    dw = distance_transform_edt(~wm); dc = distance_transform_edt(~((A == 0) | np.isin(A, (24,))))
    th = dw + dc - 1.0
    phi = gaussian_filter((wm | oth).astype(np.float32), 1.5); g = np.gradient(phi); n = np.sqrt(sum(x*x for x in g)) + 1e-6
    H = -0.5 * sum(np.gradient(g[i] / n, axis=i) for i in range(3))       # >0 on gyral crowns (convex WM)
    lab = np.where(ctx, A, 0); mid = ctx & (np.abs(dw - dc) <= 1.0)
    edge = ctx & (dw <= 1.01)
    T, C, V, GY = [], [], [], []
    for l in LABELS:
        m = lab == l; V.append(m.sum()); mm = m & mid; ee = m & edge
        T.append(np.median(th[mm]) if mm.sum() > 20 else np.nan); C.append(H[ee].mean() if ee.sum() > 20 else np.nan)
        GY.append((H[ee] > 0).mean() if ee.sum() > 20 else np.nan)
    out.update(thick=np.array(T), curv=np.array(C), vol_mm3=np.array(V), gyral_frac=np.array(GY))
    wmsurf = ctx & edge; lab_index = np.zeros(A.max() + 1, np.int16); lab_index[LABELS] = np.arange(NP) + 1
    AI = np.zeros_like(A, np.uint8); AI[ctx] = lab_index[A[ctx]]; AI[wm] = 200; AI[oth] = 201; AI[np.isin(A, VENT)] = 202
    AI[A == 24] = 0; iAa = np.linalg.inv(Aa); qc = {}
    thf, Hf = th.astype(np.float32), H.astype(np.float32)
    for part in ("real", "mag"):
        D, Da = load_lab(seg_dwi(s, e, part)); M, m0, m1 = fit_rigid(A, Aa, D, Da, rng)
        G = iAa @ M @ Da; o = (np.arange(5) - 2) / 5.
        off = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
        base = np.stack(np.meshgrid(*[np.arange(k) for k in D.shape], indexing="ij"), -1).reshape(-1, 3)
        N = len(base); fw = np.zeros(N, np.float32); fc = fw.copy(); fo = fw.copy(); fg = fw.copy(); vals = np.zeros((125, N), np.uint8)
        for j, d in enumerate(off):
            vals[j] = lut(AI, (base + d) @ G[:3, :3].T + G[:3, 3])
        fw = (vals == 200).mean(0); fo = (vals == 201).mean(0) ; fv = (vals == 202).mean(0); fc = (vals == 0).mean(0)
        fg = ((vals > 0) & (vals <= NP)).mean(0)
        dl = D.reshape(-1); pi = np.where(np.isin(dl, LABELS), lab_index[np.clip(dl, 0, A.max())], 0).astype(np.uint8)
        # dominant cortical parcel by fraction, and its own fraction
        cand = np.flatnonzero(fg > 0); dom = np.zeros(N, np.uint8); fd = np.zeros(N, np.float32)
        sub = vals[:, cand]; cnt = np.zeros((NP + 1, len(cand)), np.uint8)
        for p in range(1, NP + 1): cnt[p] = (sub == p).sum(0)
        dom[cand] = cnt.argmax(0); fd[cand] = cnt.max(0) / 125.
        for k_, v_ in dict(fg=fg, fw=fw, fc=fc, fo=fo, fv=fv, fd=fd).items(): out[f"{part}_{k_}"] = v_.astype(np.float32)
        out[f"{part}_dom"], out[f"{part}_seg"], out[f"{part}_M"] = dom, pi, M
        out[f"{part}_shape"], out[f"{part}_aff"] = np.array(D.shape), Da
        x = np.broadcast_to(np.arange(D.shape[0])[:, None, None], D.shape).reshape(-1)
        qc[part] = dict(match_centroid=m0, match_final=m1, rot_deg=float(np.degrees(np.linalg.norm(R.from_matrix(M[:3, :3]).as_rotvec()))))
    np.savez_compressed(WORK / f"anat_{s}_{e}.npz", **out)
    (WORK / f"anat_{s}_{e}.json").write_text(json.dumps(qc)); print(s, e, qc, flush=True)

if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2])
    for s, e in SESSIONS[k::n]: main(s, e)
