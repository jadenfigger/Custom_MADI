"""Exploratory E5: head repositioning (rigid session-to-session transform in scanner coordinates) versus MD change."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import HERE, nets, deltas
P = np.load(HERE + "/work/parcels.npz"); subs = list(P["subs"]); cen = pd.read_csv(HERE + "/../../data/external/griffa_zenodo_20527091/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv")[["R", "A", "S"]].values / 10
A = np.column_stack([np.ones(400), np.abs(cen[:, 0]), cen[:, 1:]]); F = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(HERE + "/work/raw/*.npz"))}; S = [s for s in subs if s in F]; ix = [subs.index(s) for s in S]
good = np.array([F[s]["r_rigid"].min() >= .85 for s in S]); X = P["MD"][ix]; out = {"n": len(S), "n_good_rigid": int(good.sum())}; rng = np.random.default_rng(9)
for k, nm in ((1, "30min"), (2, "24h")):
    D = 100 * (X[:, k] / X[:, 0] - 1); co = np.linalg.lstsq(A, D.T, rcond=None)[0].T; m, c = nets(deltas("MD", k + 1)); mc = 1000 * (m - c)[S].values
    rot = np.stack([F[s]["rot"][k] for s in S]); Y = {"MD slope inferior-superior": co[:, 3], "MD slope posterior-anterior": co[:, 2], "MD motor-control": mc, "MD brain mean": D.mean(1)}
    Q = {"pitch deg": rot[:, 0], "roll/yaw 1": rot[:, 1], "roll/yaw 2": rot[:, 2], "shift x mm": rot[:, 3], "shift y mm": rot[:, 4], "shift z mm": rot[:, 5]}
    out[nm + " mean displacement"] = {q: [float(v[good].mean()), float(v[good].std(ddof=1)), float(stats.ttest_1samp(v[good], 0).pvalue)] for q, v in Q.items()}
    rows = [(y, q, *stats.spearmanr(Y[y][good], Q[q][good])) for y in Y for q in Q]; T = pd.DataFrame(rows, columns="md_measure displacement rho p".split())
    # max-|rho| permutation over the 24 tests
    U = np.column_stack([stats.rankdata(v[good]) for v in Y.values()]); V = np.column_stack([stats.rankdata(v[good]) for v in Q.values()]); z = lambda a: (a - a.mean(0)) / a.std(0); U, V = z(U), z(V); n = len(U)
    nul = np.array([np.abs(U[rng.permutation(n)].T @ V / n).max() for _ in range(5000)]); T["p_fwe"] = [(1 + (nul >= abs(r) - 1e-9).sum()) / 5001 for r in T.rho]
    out[nm + " correlations"] = T.round(4).to_dict("records"); print(nm); print(T.round(3).to_string())
    # change expected at zero displacement
    G = np.column_stack([np.ones(good.sum()), Q["pitch deg"][good], Q["shift y mm"][good], Q["shift z mm"][good]]); W = np.linalg.inv(G.T @ G)
    for y in Y: b = W @ G.T @ Y[y][good]; e = Y[y][good] - G @ b; se = (e @ e / (n - 4) * W[0, 0]) ** .5; out[f"{nm} {y}: raw mean, mean at zero displacement, p"] = [float(Y[y][good].mean()), float(b[0]), float(2 * stats.t.sf(abs(b[0] / se), n - 4)), "R2", float(1 - e @ e / ((Y[y][good] - Y[y][good].mean()) ** 2).sum())]
json.dump(out, open(HERE + "/results/position.json", "w"), indent=1); [print(k, v) for k, v in out.items() if "corr" not in k]
