"""Which label placement fits the diffusion images best? Uses b0 and the 27/45-averaged b=1000 ADC only (no timing contrast).
Score: eta^2 of ADC and of ln S0 across tissue classes (cortex, WM, ventricle), on the same voxel shell for each placement.
Usage: python -B placement_check.py <study>"""
import sys, json, os, numpy as np
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts"); from common import *
st = sys.argv[1]; out = {}
def cls(l): o = np.zeros(l.shape, int); o[(l >= 1000) & (l < 3000)] = 1; o[np.isin(l, (2, 41))] = 2; o[np.isin(l, VENT)] = 3; return o
def eta(y, c): g = y.mean(); return sum((c == k).sum() * (y[c == k].mean() - g) ** 2 for k in np.unique(c)) / ((y - g) ** 2).sum()
for s, e in VISITS:
    p = f"{st}/work/{tag(s,e)}_stats.npz"
    if s < 3 or not os.path.exists(p): continue
    Z = np.load(p); sh = tuple(Z["shape"]); sub = np.stack(np.unravel_index(Z["idx"], sh, order="F")); keys = [tuple(k) for k in Z["keys"]]
    L = load_int(label_path(s, e, "dwi")[0])[1][tuple(sub)]; Ti, T1 = load_int(label_path(s, e, "t1")[0]); X = vox2t1world(s, e, False)[0]; Ti_ = np.linalg.inv(Ti.affine)
    s0 = Z["S0"].mean(0); m = (Z["mean"][keys.index((27, 1000))] + Z["mean"][keys.index((45, 1000))]) / 2; ok = (s0 > 0) & (m > 0)
    c0 = (X[:3, :3] @ sub[:, L > 0]).mean(1, keepdims=True)
    def carry(k): P = X[:3, :3] @ sub; return lookup(T1, Ti_, (P - c0) * k + c0 + X[:3, 3:])
    pl = {"released_dwi_labels": L, "rigid_transform": carry(1.0), "rigid_plus_1.2pct": carry(1.012)}
    q = ok & np.all([v > 0 for v in pl.values()], 0) ; adc = -np.log(m[q] / s0[q]); y0 = np.log(s0[q])
    keep = np.all([cls(v[q]) > 0 for v in pl.values()], 0)
    out[tag(s, e)] = {k: [round(float(eta(adc[keep], cls(v[q])[keep])), 4), round(float(eta(y0[keep], cls(v[q])[keep])), 4)] for k, v in pl.items()}; print(tag(s, e), out[tag(s, e)], flush=True)
json.dump({"columns": ["eta2_ADC1000", "eta2_lnS0"], "visits": out}, open(f"{st}/outputs/placement_check.json", "w"), indent=1)
