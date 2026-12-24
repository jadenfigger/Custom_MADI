"""Descriptive resolution check: sub-08 (1.6 mm, native and smoothed to ~2 mm) against the seven 2 mm participants.
Usage: python -W ignore -B resolution.py <study>"""
import sys, json, numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts"); from common import *
st = sys.argv[1]; P = len(CODES); Z = np.load(f"{st}/work/sub-08_ses-01_stats.npz"); K = {tuple(map(int, k)): i for i, k in enumerate(Z["keys"])}; sh = tuple(Z["shape"]); L = load_int(released(8, 1, "dwi"))[1]
def vol(x): v = np.zeros(int(np.prod(sh))); v[Z["idx"]] = x; return v.reshape(sh, order="F")
def contrasts(sm):
    g = (lambda v: gaussian_filter(v, np.sqrt(2 ** 2 - 1.6 ** 2) / 2.3548 / 1.6)) if sm else (lambda v: v); S0 = {D: g(vol(Z["S0"][Z["b0D"] == D].mean(0))) for D in (12, 27, 45)}; E = {k: np.log(np.clip(g(vol(Z["mean"][K[k]])), 1e-9, None) / np.clip(S0[k[0]], 1e-9, None)) for k in ((27, 1000), (45, 1000), (12, 2500), (45, 2500))}
    T, W = E[45, 1000] - E[27, 1000], E[45, 2500] - E[12, 2500]; f = lambda V: np.array([np.mean([np.median(V[L == h * 1000 + c]) for h in (1, 2)]) for c in CODES]); return f(T), f(W)
g7 = []
for s in range(1, 8):
    r = []
    for e in (1, 2):
        z = np.load(f"{st}/work/{tag(s,e)}_parcels.npz"); k = {tuple(map(int, q)): i for i, q in enumerate(z["keys"])}; h = lambda x: x.reshape(2, P).mean(0); r.append((h(z["T_base"][:, 0]), h(z["L"][:, k[45, 2500]] - z["L"][:, k[12, 2500]])))
    g7.append(np.mean(r, 0))
g7 = np.array(g7); nat, smo = contrasts(False), contrasts(True); out = {}
for i, n in enumerate(("T1000", "W2500_45minus12")):
    ref = g7[:, i].mean(0); q = lambda x: {"cortex_mean": float(x.mean()), **{r: float(x[NAMES.index(a)]) for r, a in (("V1", "pericalcarine"), ("S1", "postcentral"), ("M1", "precentral"))}}
    out[n] = {"r_sub08_native_vs_seven": float(np.corrcoef(nat[i], ref)[0, 1]), "r_sub08_smoothed_vs_seven": float(np.corrcoef(smo[i], ref)[0, 1]), "r_native_vs_smoothed": float(np.corrcoef(nat[i], smo[i])[0, 1]),
              "each_of_seven_vs_other_six_r": [round(float(np.corrcoef(g7[j, i], np.delete(g7[:, i], j, 0).mean(0))[0, 1]), 3) for j in range(7)], "seven": q(ref), "sub08_native": q(nat[i]), "sub08_smoothed": q(smo[i])}
json.dump(out, open(f"{st}/outputs/resolution_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
