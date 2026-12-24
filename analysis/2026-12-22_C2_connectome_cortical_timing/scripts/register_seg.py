"""Segmentation-driven rigid DWI->T1w registration: maximize eta^2 of ADC(b=1000, mean of 27/45 ms) and ln b0 over tissue class
(cortex, WM, deep GM, ventricle, outside), sampled at DWI voxels, with soft class fractions. No timing contrast is used.
Usage: python -W ignore -B register_seg.py <study> <sub> <ses> [write]   -> prints distance to the released transform when there is one"""
import sys, json, os, numpy as np, nibabel as nib
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts"); from common import *
st, s, e = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); FS = os.path.dirname(REGEN) + "/fs"
Z = np.load(f"{st}/work/{tag(s,e)}_stats.npz"); sh = tuple(Z["shape"]); sub = np.stack(np.unravel_index(Z["idx"], sh, order="F")).astype(float); K = [tuple(k) for k in Z["keys"]]; da = Z["affine"]
f = f"{FS}/{tag(s,e)}/mri/aparc.DKTatlas+aseg.deep.mgz"; Ti, T = load_int(f if os.path.exists(f) else label_path(s, e, "t1")[0]); iv = np.linalg.inv(Ti.affine)
s0 = Z["S0"].mean(0); m = (Z["mean"][K.index((27, 1000))] + Z["mean"][K.index((45, 1000))]) / 2; ok = (s0 > 0) & (m > 0)
cl = [(T >= 1000) & (T < 3000), np.isin(T, (2, 41)), np.isin(T, (10, 11, 12, 13, 49, 50, 51, 52)), np.isin(T, (4, 43))]; soft = [gaussian_filter(c.astype(np.float32), 1.0) for c in cl]
W0 = da[:3, :3] @ sub + da[:3, 3:]; ctr = np.asarray(nib.affines.apply_affine(Ti.affine, np.argwhere(T > 0)[::50].mean(0)))[:, None]
near = ok & (np.linalg.norm(W0 - ctr, axis=0) < 85); r = np.random.default_rng(0); pick = r.choice(np.flatnonzero(near), 60000, replace=False); W = W0[:, pick]
Y = np.stack([np.clip(-np.log(m[pick] / s0[pick]), 0, 3), np.clip(np.log(s0[pick]) - np.median(np.log(s0[pick])), -2, 2)], 1); Y = (Y - Y.mean(0)) / Y.std(0)
def mat(x):
    a, b, c = np.deg2rad(x[:3]); Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]); Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    R = Rx @ Ry @ Rz; X = np.eye(4); X[:3, :3] = R; X[:3, 3] = (ctr - R @ ctr)[:, 0] + x[3:6]; return X
def cost(x):
    X = iv @ mat(x); p = X[:3, :3] @ W + X[:3, 3:]; F = np.stack([map_coordinates(c, p, order=1, cval=0) for c in soft] + [np.ones(W.shape[1])], 1)
    b = np.linalg.lstsq(F, Y, rcond=None)[0]; return float(((Y - F @ b) ** 2).mean())
best = None
for t0 in ([0] * 6, [3, 0, 0, 0, 0, 0], [-3, 0, 0, 0, 0, 0]):
    o = minimize(cost, t0, method="Powell", options=dict(xtol=.02, ftol=1e-6, maxiter=8)); best = o if best is None or o.fun < best.fun else best
X = mat(best.x) @ da; r = dict(visit=tag(s, e), params=best.x.round(3).tolist(), cost=float(best.fun), cost_identity=cost([0] * 6))
if s > 1:
    Xr = vox2t1world(s, e, False)[0]; q = sub[:, near][:, ::50]; dd = (X - Xr)[:3, :3] @ q + (X - Xr)[:3, 3:]; n = np.linalg.norm(dd, axis=0); r["distance_to_released_mm"] = [round(float(n.mean()), 3), round(float(n.max()), 3)]
    rel = Xr @ np.linalg.inv(da); Fp = iv @ rel; p = Fp[:3, :3] @ W + Fp[:3, 3:]; F = np.stack([map_coordinates(c, p, order=1, cval=0) for c in soft] + [np.ones(W.shape[1])], 1); r["cost_released"] = float(((Y - F @ np.linalg.lstsq(F, Y, rcond=None)[0]) ** 2).mean())
if len(sys.argv) > 4: np.savetxt(f"{REGEN}/{tag(s,e)}_vox2t1world.txt", X)
r = json.loads(json.dumps(r, default=lambda o: np.asarray(o).tolist())); json.dump(r, open(f"{st}/work/{tag(s,e)}_reg.json", "w")); print(json.dumps(r))
