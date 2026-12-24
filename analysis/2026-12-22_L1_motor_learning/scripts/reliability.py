"""How much of the between-person variation in change could be session noise plus the shared baseline?
Post-hoc (added after the primary result). Model per measure: x_ij = person + session mean + e_ij; if all e are independent with equal
variance, Var(30-0)=Var(24-0)=Var(24-30)=2s^2 and corr(30-0, 24-0)=0.5. A stable person-specific post-learning change adds variance L to the first two only:
L = [Var(d30)+Var(d24)-2Var(d24-d30)]/2 ... (Var(d)=2s^2+L, Var(rec)=2s^2). Reliability of d30 = L/Var(d30)."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import HERE, nets
d = pd.read_csv(HERE + "/work/roi_long.csv"); rng = np.random.default_rng(5); out = []
def comp(X):
    a, c, e = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 2] - X[:, 1]; v = [q.var(ddof=1) for q in (a, c, e)]
    L = (v[0] + v[1]) / 2 - v[2]; return v[0] ** .5, v[1] ** .5, v[2] ** .5, L / ((v[0] + v[1]) / 2), np.corrcoef(a, c)[0, 1]
for mp in ("FNEURITE", "FSOMA", "MD"):
    p = d[d["map"] == mp].pivot(index="subject", columns=["mri_ses", "roi"], values="median") * (1000 if mp == "MD" else 1)
    for nm in ("motor-control", "motor", "control", "global"):
        X = []
        for k in (1, 2, 3):
            m, c = nets(p[k]); X.append({"motor-control": m - c, "motor": m, "control": c, "global": p[k]["global:GM:B"]}[nm])
        X = np.column_stack(X); r = comp(X); bs = np.array([comp(X[rng.integers(0, len(X), len(X))]) for _ in range(4000)])
        icc = np.corrcoef(X.T)[np.triu_indices(3, 1)].mean()
        out.append(dict(map=mp, measure=nm, sd_d30=r[0], sd_d24=r[1], sd_24_30=r[2], reliab_change=r[3], lo=np.percentile(bs[:, 3], 2.5), hi=np.percentile(bs[:, 3], 97.5), corr_d30_d24=r[4], mean_between_session_r=icc))
T = pd.DataFrame(out); T.to_csv(HERE + "/results/reliability.csv", index=False); print(T.round(4).to_string())
