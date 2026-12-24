"""Frozen primary test + shared helpers. predict.py -> results/primary.json"""
import json, os, numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def loo_press(X, y):
    H = X @ np.linalg.pinv(X); r = y - H @ y
    return ((r / (1 - np.diag(H))) ** 2).sum()
def dR2(C, x, y):
    """C includes the intercept. OLS predictions are invariant to scaling, so in-fold z-scoring is implicit."""
    return 1 - loo_press(np.column_stack([C, x]), y) / loo_press(C, y)
def test(C, x, y, nperm=10000, nboot=10000, seed=20261222):
    rng = np.random.default_rng(seed); n = len(y); C = np.column_stack([np.ones(n), C]) if C is not None else np.ones((n, 1))
    x = (x - x.mean()) / x.std(ddof=1); P = C @ np.linalg.pinv(C)
    obs = dR2(C, x, y); rx, ry = x - P @ x, y - P @ y
    # permute residualised predictor (Freedman-Lane on x), keep nuisance fit
    null = np.array([dR2(C, P @ x + rx[rng.permutation(n)], y) for _ in range(nperm)])
    X = np.column_stack([C, x]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; df = n - X.shape[1]
    se = np.sqrt(e @ e / df * np.linalg.inv(X.T @ X)[-1, -1]); t = b[-1] / se
    bb = []
    for _ in range(nboot):
        i = rng.integers(0, n, n); bb.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0][-1])
    tss = ((y - y.mean()) * n / (n - 1)) @ ((y - y.mean()) * n / (n - 1))
    return dict(n=n, dR2_loo=obs, p_perm=(1 + (null >= obs - 1e-12).sum()) / (nperm + 1), beta_per_sd=b[-1], beta_ci95_boot=np.percentile(bb, [2.5, 97.5]).tolist(),
                beta_ci95_t=[b[-1] - stats.t.ppf(.975, df) * se, b[-1] + stats.t.ppf(.975, df) * se], p_t=2 * stats.t.sf(abs(t), df), partial_r=t / np.sqrt(t * t + df),
                R2cv_M0=1 - loo_press(C, y) / tss, R2cv_M1=1 - loo_press(X, y) / tss)
def beh():
    b = pd.read_csv(HERE + "/work/behavior_subject.csv").set_index("subject")
    return b.drop(index=["sub-015", "sub-036"])
def deltas(mp, k=2, col="median"):
    d = pd.read_csv(HERE + "/work/roi_long.csv"); d = d[d["map"] == mp].pivot(index="subject", columns=["mri_ses", "roi"], values=col)
    return d[k] - d[1]
def nets(D, hemi="LR"):
    f = lambda g: D[[c for c in D if c.startswith(g + ":") and c[-1] in hemi]].mean(axis=1)
    return f("motor"), f("control")
def data(b):
    return np.column_stack([np.log(b.iti_end), b.acc_end]), np.log(b.iti_ret).values
if __name__ == "__main__":
    b = beh(); m, c = nets(deltas("FNEURITE")); x = (m - c).loc[b.index].values; C, y = data(b)
    r = test(C, x, y); r["contrast_mean_sd"] = [x.mean(), x.std(ddof=1)]
    rng = np.random.default_rng(1); q = []
    for _ in range(500):
        f = rng.permutation(len(y)) % 5; e0 = e1 = 0
        for k in range(5):
            tr, te = f != k, f == k
            for flag in (0, 1):
                X = np.column_stack([np.ones(len(y)), C] + ([x] if flag else [])); w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; s = ((y[te] - X[te] @ w) ** 2).sum()
                if flag: e1 += s
                else: e0 += s
        q.append(1 - e1 / e0)
    r["dR2_5fold_median"] = float(np.median(q)); r["dR2_5fold_p5_p95"] = np.percentile(q, [5, 95]).tolist()
    df = len(y) - 4  # minimum detectable partial r, alpha .05 two-sided, 80% power (noncentral t)
    for rr in np.arange(.2, .9, .005):
        nc = rr / np.sqrt(1 - rr * rr) * np.sqrt(len(y)); tc = stats.t.ppf(.975, df)
        if stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc) >= .8: r["min_detectable_partial_r"] = float(rr); break
    r["supported"] = bool(r["dR2_loo"] > 0 and r["p_perm"] < .05)
    json.dump(r, open(HERE + "/results/primary.json", "w"), indent=1, default=float); print(json.dumps(r, indent=1, default=float))
