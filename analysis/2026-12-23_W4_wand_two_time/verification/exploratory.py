"""EXPLORATORY, written after seeing Stage B results. (1) stability of the decision row, (2) region residuals with isocentre distance added, (3) size of a gradient-field b error needed to matter (C2 curves, no noise)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np, pandas as pd
from analyse import cohort, outcomes, tables, resid, ci, decide, VIS
from c2_effect import c2, curve, myelin, resid as r2
c = cohort(); ids = sorted(c.index[c.primary]); o, a, R = tables(outcomes('real', ids), ids); m = o['S_rc']; D, x = m['D'], m['x2200']; J = resid(D, [x, a['my']], VIS); S = resid(D, [x], VIS).mean(axis=1); M = resid(D, [a['my']], VIS).mean(axis=1); rng = np.random.default_rng(3); cnt = {}
for _ in range(2000):
    i = rng.integers(len(ids), size=len(ids)); q = J.iloc[i]; row, _k = decide({'start only': ci(S.iloc[i]), 'PRIMARY joint': ci(q.mean(axis=1)), 'myelin only': ci(M.iloc[i]), 'region lingual': ci(q['lingual']), 'region cuneus': ci(q['cuneus']), 'lingual minus cuneus': ci(q['lingual']-q['cuneus'])}); cnt[row] = cnt.get(row, 0)+1/2000
print('decision row over resampled people', cnt)
K = resid(D, [x, a['my'], a['iso']], VIS); print('with isocentre distance:', {v: '%+.4f [%+.4f, %+.4f]' % tuple(ci(K[v])[k] for k in ('mean', 'lo', 'hi')) for v in VIS}, 'lingual-cuneus', '%+.4f [%+.4f, %+.4f]' % tuple(ci(K['lingual']-K['cuneus'])[k] for k in ('mean', 'lo', 'hi')))
dist = a['iso'].mean(); print('mean distance from isocentre, mm: visual', dist[VIS].round(0).to_dict(), 'rest', round(dist.drop(VIS).mean()), 'range', dist.min().round(0), dist.max().round(0))
g = c2().reindex(R, level='parcel'); f = lambda v: np.asarray(v).reshape(7, 31); vis = np.isin(R, VIS); my = np.tile(myelin()[R].to_numpy(), (7, 1))
def seen(e):   # e: fractional b error per region; same position in both runs
    L = {k: np.stack([f(curve(g, T, b*(1+z)))[:, j] for j, z in enumerate(e)], 1) for k, (T, b) in dict(a=(18, 2200), b=(18, 4400), c=(30, 4000), d=(30, 8000)).items()}; y = .95*L['c']+.05*L['d']-(L['a']/11+L['b']*10/11); r = r2(y, [L['a'], my], vis)[1].mean(0); return r.mean(), dict(zip(np.array(R)[vis], r))
b0, r0 = seen(np.zeros(31)); print(f'C2 curves, no b error: joint {b0:+.4f}')
for z in (-.15, -.10, -.05, .05, .10, .15): v, _ = seen(np.where(vis, z, 0)); print(f'  b error {z:+.0%} in visual regions only: change {v-b0:+.4f}')
for z in (-.10, .10): v, r = seen(z*(dist.to_numpy()/100)**2); print(f'  b error {z:+.0%} at 100 mm growing with distance squared, all regions: change {v-b0:+.4f}; lingual-cuneus change {(r["lingual"]-r["cuneus"])-(r0["lingual"]-r0["cuneus"]):+.4f}')
