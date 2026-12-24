"""EXPLORATORY arithmetic for the report's limits: reach of a kill verdict, and a b error that differs BETWEEN the two runs."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np, pandas as pd
from c2_effect import c2, curve, myelin, resid, VIS
L = Path(__file__).resolve().parents[3]/'data/external/wand_w4_private'; d = pd.concat([pd.read_csv(L/f'sim_{g}.csv') for g in ('main', 'noise')]); z = d[d.estimator == 'joint2200'].groupby(['scenario', 'signal'])['mean'].mean().unstack()
for s in ('', ' sigma_true=0.9', ' sigma_true=1.1'):
    t, n = z.loc['truth=c2'+s], z.loc['truth=null'+s]; k = (t.S_rc-n.S_rc)/(t.exact-n.exact); T = n.exact+(.010-n.S_rc)/k; print(f'noise case{s or " main"}: seen 0.010 = true {T:.4f} = {T/t.exact:.0%} of C2 effect {t.exact:.4f}, {T/.0264:.0%} of its lower limit 0.0264')
    print(f'   observed 0.0231 [0.0198, 0.0264] corrected for bias = {n.exact+(.0231-n.S_rc)/k:.4f} [{n.exact+(.0198-n.S_rc)/k:.4f}, {n.exact+(.0264-n.S_rc)/k:.4f}]')
g = c2(); R = g.index.get_level_values('parcel').unique(); vis = R.isin(VIS); f = lambda v: np.asarray(v).reshape(7, 31); my = np.tile(myelin()[R].to_numpy(), (7, 1)); a, b = f(curve(g, 18, 4200)), f(curve(g, 30, 4200)); s = f(curve(g, 18, 2200)); base = resid(b-a, [s, my], vis)[0].mean()
for e in (-.01, .01):
    q = f(curve(g, 30, 4200*(1+e))); m = b.copy(); m[:, vis] = q[:, vis]; print(f'run 2 b off by {e:+.0%}: visual only {resid(m-a, [s, my], vis)[0].mean()-base:+.4f}; whole brain alike {resid(q-a, [s, my], vis)[0].mean()-base:+.4f}')
