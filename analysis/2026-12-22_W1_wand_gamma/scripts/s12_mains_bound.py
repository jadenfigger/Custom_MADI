"""Post hoc: how much could 50 Hz mains bias matter? Every peak within 45-55 Hz is redrawn at random inside that band (1000 times) and the primary partial correlation recomputed."""
import json, numpy as np
from w1 import *
import s05_link as L
from s04_meg_gate import load
R = L.regions(); D = load().drop(columns=['status', 'qmt_qc_pass']); T = L.table(D); A = T[(T.status == 'eligible') & (T['class'] == 'clear')].join(R['visual']); rng = np.random.default_rng(5); o = {}
for h in ('H', 'H_rc'):
    Q = A[np.isfinite(A[['pgf', h] + L.M3].astype(float)).all(axis=1)]; Z = np.c_[np.ones(len(Q)), L.z(Q[L.M3].astype(float))]; y = Q.pgf.to_numpy(float); m = (y >= 45) & (y <= 55); r = []
    for _ in range(1000): v = y.copy(); v[m] = rng.uniform(45, 55, m.sum()); r.append(L.partial(v, Q[h].to_numpy(float), Z))
    o[h] = dict(n_redrawn=int(m.sum()), n=len(Q), observed=L.partial(y, Q[h].to_numpy(float), Z), mean=float(np.mean(r)), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)), max_abs=float(np.abs(r).max()))
(STUDY / 'tables/mains_bound.json').write_text(json.dumps(o, indent=1)); print(o)
