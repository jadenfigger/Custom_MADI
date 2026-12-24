"""Exploratory (DEVIATIONS A2). Usage: python -W ignore -B early_controls.py <study>"""
import sys, json, numpy as np
from scipy import stats
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts"); from common import *; from extract_visit import sh_basis
st = sys.argv[1]; P = len(CODES); names = ("sh", "rel1000", "pooled_b0", "pure", "floor", "base"); X = {n: np.zeros((7, 2, P)) for n in names}; ln = lambda x: np.log(np.where(x > 0, x, np.nan))
for s, e in VISITS:
    Z = np.load(f"{st}/work/{tag(s,e)}_stats.npz"); Q = np.load(f"{st}/work/{tag(s,e)}_parcels.npz"); K = {tuple(map(int, k)): i for i, k in enumerate(Z["keys"])}; sub = np.unravel_index(Z["idx"], tuple(Z["shape"]), order="F")
    lab = load_int(label_path(s, e, "dwi")[0])[1][sub]; sel = (lab >= 1000) & (lab < 3000); l = lab[sel]; m = Z["mean"][:, sel].astype(float); S0 = Z["S0"][:, sel].astype(float); b0 = Z["b0D"]; s0 = {D: S0[b0 == D].mean(0) for D in (12, 27)}
    Ti, T1 = load_int(label_path(s, e, "t1")[0]); V, _ = vox2t1world(s, e); iv = np.linalg.inv(Ti.affine); sv = np.stack(sub)[:, sel]; gm = np.zeros(sel.sum()); wm = gm.copy(); g = (np.arange(3) - 1) / 3
    for o in np.stack(np.meshgrid(g, g, g)).reshape(3, -1).T: v = lookup(T1, iv, V[:3, :3] @ (sv + o[:, None]) + V[:3, 3:]); gm += ((v >= 1000) & (v < 3000)) / 27; wm += np.isin(v, WM) / 27
    base = ln(m[K[27, 2500]]) - ln(m[K[12, 2500]]) - ln(s0[27]) + ln(s0[12]); h = ln(Z["sh"][K[27, 2500], 0][sel].astype(float)) - ln(Z["sh"][K[12, 2500], 0][sel].astype(float)) - ln(s0[27]) + ln(s0[12]); f = Q["floor"]
    val = {"base": base, "sh": h, "rel1000": base - (ln(m[K[27, 1000]]) - ln(m[K[12, 1000]]) - ln(s0[27]) + ln(s0[12])), "pooled_b0": ln(m[K[27, 2500]]) - ln(m[K[12, 2500]]), "pure": np.where((gm >= .7) & (wm <= .1), base, np.nan), "floor": ln(m[K[27, 2500]] - f[K[27, 2500]]) - ln(m[K[12, 2500]] - f[K[12, 2500]]) - ln(s0[27]) + ln(s0[12])}
    for n in names: X[n][s - 1, e - 1] = [np.mean([np.nanmedian(val[n][l == h_ * 1000 + c]) for h_ in (1, 2)]) for c in CODES]
v, s1, m1 = (NAMES.index(x) for x in ("pericalcarine", "postcentral", "precentral")); out = {}
for n in names:
    x = X[n]; M = x.mean(1); r = {"cortex": float(M.mean()), "visit_map_r": float(np.corrcoef(x.mean(0))[0, 1]), "loso_r": float(np.tanh(np.mean([np.arctanh(np.corrcoef(M[i], np.delete(M, i, 0).mean(0))[0, 1]) for i in range(7)]))), "map_r_with_base": float(np.corrcoef(M.mean(0), X["base"].mean((0, 1)))[0, 1])}
    for a, i, j in (("S1-V1", s1, v), ("S1-M1", s1, m1), ("V1-M1", v, m1)): q = M[:, i] - M[:, j]; h = stats.t.ppf(.9875, 6) * q.std(ddof=1) / 7 ** .5; r[a] = [round(float(z), 4) for z in (q.mean(), q.mean() - h, q.mean() + h)]
    out[n] = r; print(n, {k: (round(z, 3) if isinstance(z, float) else z) for k, z in r.items()})
# early versus late relation, and where the visit criterion fails
late = np.stack([[np.load(f"{st}/work/{tag(s,e)}_parcels.npz")["T_base"][:, 1].reshape(2, P).mean(0) for e in (1, 2)] for s in range(1, 8)]); out["early_vs_late_map_r_b2500"] = float(np.corrcoef(X["base"].mean((0, 1)), late.mean((0, 1)))[0, 1]); print("early vs late map r", out["early_vs_late_map_r_b2500"])
for bi, b in ((1, 2500), (2, 5000)):
    t = np.stack([[np.load(f"{st}/work/{tag(s,e)}_parcels.npz")["T_base"][:, bi].reshape(2, P).mean(0) for e in (1, 2)] for s in range(1, 8)]); g = t.mean(0); full = np.corrcoef(g)[0, 1]; d = {NAMES[i]: float(np.corrcoef(np.delete(g, i, 1))[0, 1]) for i in range(P)}; top = sorted(d.items(), key=lambda z: -z[1])[:4]
    dif = sorted(((NAMES[i], round(float(g[1, i] - g[0, i]), 4)) for i in range(P)), key=lambda z: -abs(z[1]))[:5]; out[f"visit_r_leave_one_parcel_out_{b}"] = {"all": float(full), "largest": top, "largest_visit_difference": dif}; print(b, "all", round(full, 3), top, dif)
p = dwi_base(3, 1); b, d, u = (np.loadtxt(p + x) for x in (".bval", ".delta", ".bvec")); i = np.arange(500); z = (i + .5) / 500; ph = np.pi * (1 + 5 ** .5) * i; N = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
f = lambda D: np.exp(-2.5 * (.72 + .28 * (N @ u[:, (b == 2500) & (d == D)]) ** 2)).mean(1); out["quadrature_rms_12_27_b2500_cortex_like"] = float(np.sqrt((np.log(f(27) / f(12)) ** 2).mean())); print("quadrature rms", out["quadrature_rms_12_27_b2500_cortex_like"])
json.dump(out, open(f"{st}/outputs/early_controls.json", "w"), indent=1)
