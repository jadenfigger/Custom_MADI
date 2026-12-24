"""Independent recomputation of the Stage B headline numbers. Imports nothing from scripts/. Own reading, cohort rule, projection-matrix regression, bootstrap interval, and a differently built spatial null."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[3]; W = R/'data/external/wand_w0_private/release'; V = ['cuneus', 'lateraloccipital', 'lingual', 'pericalcarine']; rng = np.random.default_rng(99)
a = pd.read_parquet(W/'axcaliber_long.parquet'); a = a[a.Delta_ms.isin([18, 30]) & a.run_qc_pass & a.person_qc_pass & (a.measurement == 'S_rc')]
t = a.set_index(['participant_id', 'parcel', 'hemisphere', 'b']).value.unstack('b'); t = t.dropna(); full = t.groupby('participant_id').size(); t = np.log(t[t.index.get_level_values(0).isin(full.index[full == 62])]).groupby(level=[0, 1]).mean()
y = (.95*t[4000]+.05*t[8000]-(t[2200]/11+t[4400]*10/11)).unstack(); s = t[2200].unstack(); reg = np.array(y.columns); vis = np.isin(reg, V)
c = pd.read_csv(R/'analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv'); my = c.groupby('region').t1wt2w.mean()[reg].to_numpy()
def exc(cols, tgt):
    o = np.zeros((len(y), tgt.sum()))
    for i, (yy, ss) in enumerate(zip(y.to_numpy(), s.to_numpy())):
        X = np.column_stack([np.ones(31)]+[dict(s=ss, m=my)[k] for k in cols]); o[i] = yy[tgt]-X[tgt] @ (np.linalg.pinv(X[~tgt]) @ yy[~tgt])
    return o
def show(n, v): b = np.array([v[rng.integers(len(v), size=len(v))].mean() for _ in range(5000)]); print(f'{n:22s} {v.mean():+.4f} bootstrap [{np.quantile(b, .025):+.4f}, {np.quantile(b, .975):+.4f}] n {len(v)}')
J = exc('sm', vis); show('joint', J.mean(1)); show('start only', exc('s', vis).mean(1)); show('myelin only', exc('m', vis).mean(1))
for k, r in enumerate(reg[vis]): show(r, J[:, k])
show('lingual - cuneus', J[:, 2]-J[:, 0])
# spatial null, second construction: seed region + its 3 nearest neighbours on the sphere (every region as seed, no rotations)
p = c[c.hemi == 'L'].set_index('region').loc[reg, ['sph_x', 'sph_y', 'sph_z']].to_numpy(); p /= np.linalg.norm(p, axis=1)[:, None]; sets = {tuple(sorted(np.argsort(-(p @ q))[:4])) for q in p}; st = {k: exc('sm', np.isin(np.arange(31), k)).mean() for k in sets}; o = J.mean(); print(f'compact groups: {len(sets)}; at least as high as visual: {sum(v >= o-1e-9 for v in st.values())}; largest', [(round(v, 3), list(reg[list(k)])) for k, v in sorted(st.items(), key=lambda z: -z[1])[:3]])
