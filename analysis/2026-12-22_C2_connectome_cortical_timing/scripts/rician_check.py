"""Floor sensitivity of T at parcel level (DEVIATIONS A1). Usage: python -W ignore -B rician_check.py <study>
E = S/S0 per parcel (median voxel). Rician mean m(A, s); invert m for A given s, then T' = ln A45 - ln A27.
Level s per parcel: 'vent' = ventricular mean / 1.2533 (uniform); 'local' = 0.98 x own E(12500, 45 ms) / 1.2533, i.e. nearly ALL signal at 12500 is floor."""
import sys, json, itertools, numpy as np
from scipy.special import ive
from scipy import stats
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts"); from common import *
st = sys.argv[1]; B = (2500, 5000, 7500); C0 = np.sqrt(np.pi / 2); P = len(CODES)
def mean(A, s): x = A * A / (2 * s * s); return s * C0 * ((1 + x) * ive(0, x / 2) + x * ive(1, x / 2))
g = np.linspace(0, 60, 60001); mg = mean(g, 1.0)
def inv(m, s): r = m / s; return np.where(r > C0 * 1.0001, np.interp(r, mg, g) * s, np.nan)
d = {k: np.full((7, 2, P, 3), np.nan) for k in ("raw", "vent", "vent_balanced", "local", "local_adverse", "false_only")}; ratio = np.zeros((7, 2)); lev = np.zeros((7, 2, P)); e5 = np.zeros((7, 2, P)); nsig = {}
for s, e in VISITS:
    Z = np.load(f"{st}/work/{tag(s,e)}_parcels.npz"); K = {tuple(map(int, k)): i for i, k in enumerate(Z["keys"])}; h = lambda x: x.reshape(2, P).mean(0)
    E = lambda D, b: np.exp(h(Z["L"][:, K[D, b]])); s0 = h(Z["s0"]); rel = {D: h(Z["b0rel"][:, [12, 15, 20, 27, 45].index(D)]) for D in (27, 45)}
    F = {D: np.mean([Z["floor"][K[D, b]] for b in (5000, 7500, 10000)]) for D in (27, 45)}; ratio[s - 1, e - 1] = F[45] / F[27] / np.median(rel[45] / rel[27])
    lc = .98 * E(45, 12500) / C0; lev[s - 1, e - 1] = lc * C0; e5[s - 1, e - 1] = E(27, 5000)
    for bi, b in enumerate(B):
        a, c = E(27, b), E(45, b); q = lambda s27, s45: np.log(inv(c, s45)) - np.log(inv(a, s27)); o = (s - 1, e - 1, slice(None), bi)
        d["raw"][o] = np.log(c / a); d["vent"][o] = q(F[27] / s0 / C0, F[45] / s0 / C0); d["vent_balanced"][o] = q((F[27] + F[45]) / 2 / s0 / C0, (F[27] + F[45]) / 2 / s0 / C0); d["local"][o] = q(lc, lc)
    if "x_sigma" in Z: nsig[tag(s, e)] = h(Z["x_sigma"] / Z["x_s0"]).tolist()
rm = float(np.abs(np.log(ratio)).max())   # largest visit-level 45/27 floor imbalance
for s, e in VISITS:
    Z = np.load(f"{st}/work/{tag(s,e)}_parcels.npz"); K = {tuple(map(int, k)): i for i, k in enumerate(Z["keys"])}; E = lambda D, b: np.exp(Z["L"][:, K[D, b]].reshape(2, P).mean(0)); lc = .98 * E(45, 12500) / C0
    for bi, b in enumerate(B):
        o = (s - 1, e - 1, slice(None), bi); up = min(np.exp(rm), 1 / .985)  # keep the 45 ms level below its own b=12500 signal
        d["local_adverse"][o] = np.log(inv(E(45, b), lc)) - np.log(inv(E(27, b), lc * np.exp(-rm)))
        A = inv(E(27, b), lc); d["false_only"][o] = np.log(mean(A, lc)) - np.log(mean(A, lc * np.exp(-rm)))  # true T = 0
v, s1, m1 = (NAMES.index(x) for x in ("pericalcarine", "postcentral", "precentral")); out = {"floor_ratio_45_over_27": ratio.round(4).tolist(), "max_abs_log_imbalance": rm, "sub03_sigma_over_S0": {k: {"V1": x[v], "S1": x[s1], "M1": x[m1]} for k, x in nsig.items()}}
out["local_floor_over_E27_b5000"] = {n: float((lev / e5)[..., i].mean()) for n, i in (("V1", v), ("S1", s1), ("M1", m1))}
base = d["raw"].mean((0, 1))
for k, x in d.items():
    m = x.mean(1); out[k] = {}
    for bi, b in enumerate(B):
        y = m[..., bi]; r = {"nan_cells": int(np.isnan(x[..., bi]).sum()), "V1": float(y[:, v].mean()), "S1": float(y[:, s1].mean()), "M1": float(y[:, m1].mean()), "cortex": float(np.nanmean(y))}
        for n, i, j in (("S1-V1", s1, v), ("S1-M1", s1, m1), ("V1-M1", v, m1)): q = y[:, i] - y[:, j]; h = stats.t.ppf(.9875, 6) * q.std(ddof=1) / 7 ** .5; r[n] = [float(q.mean()), float(q.mean() - h), float(q.mean() + h)]
        ok = np.isfinite(y).all(0); r["map_r_with_raw"] = float(np.corrcoef(y[:, ok].mean(0), base[ok, bi])[0, 1]); r["loso_r"] = float(np.tanh(np.mean([np.arctanh(np.corrcoef(y[i, ok], np.delete(y, i, 0)[:, ok].mean(0))[0, 1]) for i in range(7)]))); out[k][b] = r
        print(k, b, {a: (round(c, 4) if isinstance(c, float) else ([round(w, 4) for w in c] if isinstance(c, list) else c)) for a, c in r.items()})
print({k: out[k] for k in ("floor_ratio_45_over_27", "max_abs_log_imbalance", "sub03_sigma_over_S0", "local_floor_over_E27_b5000")}); json.dump(out, open(f"{st}/outputs/rician_check.json", "w"), indent=1)
