"""Registration-free, atlas-free, released-map-free check of the position effect: apparent D = -ln(S1200/S0)/1.2 from raw native images, median over
the slab 25-55 mm below the vertex (D 0.4-1.1), against vertex height in scanner coordinates. Also primary prediction adjusted for position."""
import sys, os, json, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import HERE, beh, data, nets, deltas, test
import glob
SH = os.path.abspath(HERE + "/../../data/external/griffa_zenodo_20527091/shells"); S = [os.path.basename(f)[:-4] for f in sorted(glob.glob(HERE + "/work/raw/*.npz"))]; V = np.load(HERE + "/work/position_cache.npz")["V"][..., 0]
D = np.full((len(S), 3), np.nan)
for i, s in enumerate(S):
    for k in (1, 2, 3):
        z = np.load(f"{SH}/{s}_ses-0{k}.npz"); a = z["affine"]; h = a[2, 2] * np.arange(z["S"].shape[3]) + a[2, 3]; q = (h < V[i, k-1] - 25) & (h > V[i, k-1] - 55); s0, s1 = z["S"][0][:, :, q], z["S"][3][:, :, q]
        m = s0 > .3 * np.percentile(s0, 98); d = -np.log(np.maximum(s1[m], 1e-3) / s0[m]) / 1.2; D[i, k-1] = np.median(d[(d > .4) & (d < 1.1)])
P = 100 * D / D[:, :1]; out = {}
for k, n in ((1, "30min"), (2, "24h")):
    x, y = V[:, k] - V[:, 0], P[:, k] - 100; r = stats.spearmanr(x, y); f = sm.OLS(y, sm.add_constant(x)).fit(); out["native slab " + n] = dict(n=len(S), rho=float(r[0]), p=float(r[1]), slope_pct_per_10mm=float(10 * f.params[1]), raw_mean_pct=float(y.mean()), at_zero_pct=float(f.params[0]), at_zero_ci=[float(q) for q in f.conf_int()[0]])
# within-person (all sessions, person fixed effects) relation to absolute height
x = (V - V.mean(1, keepdims=True)).ravel(); y = (P - P.mean(1, keepdims=True)).ravel(); out["within-person r, all sessions"] = float(np.corrcoef(x, y)[0, 1])
b = beh(); N = [s for s in S if s in b.index]; ix = [S.index(s) for s in N]; dz = (V[:, 1] - V[:, 0])[ix]; m, c = nets(deltas("FNEURITE")); xc = (m - c)[N].values; C, yb = data(b.loc[N])
out["primary, same people"] = test(C, xc, yb, 4000, 4000); out["primary adjusted for head displacement"] = test(np.column_stack([C, dz]), xc, yb, 4000, 4000)
m, c = nets(deltas("MD")); out["MD contrast adjusted for head displacement"] = test(np.column_stack([C, dz]), (m - c)[N].values, yb, 4000, 4000); out["head displacement alone"] = test(C, dz, yb, 4000, 4000)
json.dump(out, open(HERE + "/results/verify_position.json", "w"), indent=1, default=float); [print(k, {a: np.round(q, 3) for a, q in v.items() if a not in ("beta_ci95_t", "R2cv_M0", "R2cv_M1")} if isinstance(v, dict) else v) for k, v in out.items()]
