"""Separate recomputation of the headline numbers: own reading, region averaging, regression (normal equations), interval and shuffle draws (another seed, so p agrees only approximately).
Shares only the approval gate with closing_test.py.   usage: verify.py real | verify.py <synthetic long table .pkl>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student
ROOT = Path(__file__).resolve().parents[3]; W = ROOT/'data/external/wand_w0_private/release'; VIS = ['cuneus', 'lateraloccipital', 'lingual', 'pericalcarine']; OUT = 'entorhinal fusiform inferiortemporal lateralorbitofrontal medialorbitofrontal parahippocampal rostralanteriorcingulate'.split()
ids = set(pd.read_csv(ROOT/'data/external/wand_w4_closing_private/people.csv').participant_id)
if sys.argv[1] == 'real':
    import json, closing_test as ct; L = json.loads((ct.HERE/'PLAN_LOCK.json').read_text())['sha256']; assert all(ct.sha(ROOT/f) == h for f, h in L.items()), 'REFUSED: changed since lock'; assert (ct.PRIV/'results_real.json').exists(), 'REFUSED: run the approved analysis first'
    a = (ct.HERE/'APPROVAL.txt').read_text(); assert 'approved, run' in a and ct.sha(ct.HERE/'PLAN_LOCK.json') in a, 'REFUSED: not approved'; a = pd.read_parquet(W/'axcaliber_long.parquet'); a = a[a.Delta_ms.isin([18, 30]) & a.run_qc_pass & (a.qc == 'pass')]
else: a = pd.read_pickle(sys.argv[1])
a = a[a.participant_id.isin(ids) & ~a.parcel.isin(OUT)]
p = pd.read_csv(W/'predictors_wide_gm70.csv'); th = p[p.participant_id.isin(ids)].groupby(['participant_id', 'parcel']).thickness_label_mm.mean().unstack()
c = pd.read_csv(ROOT/'analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv'); g = c.groupby('region')[['t1wt2w', 'mid_y', 'mid_z']].mean()
L = c[c.hemi == 'L'].sort_values('region'); names = L.region.to_numpy(); xyz = L[['sph_x', 'sph_y', 'sph_z']].to_numpy(); xyz = xyz/np.sqrt((xyz**2).sum(1))[:, None]
rng = np.random.default_rng(77); draws = []
for _ in range(5000):
    q, r = np.linalg.qr(rng.standard_normal((3, 3))); q = q*np.sign(np.diag(r)); q[:, 0] *= np.linalg.det(q); m = xyz[np.isin(names, VIS)] @ q.T
    s = names[linear_sum_assignment(((m[:, None]-xyz[None])**2).sum(2))[1]]
    if not set(s) & set(OUT): draws.append(tuple(sorted(s)))
sets, cnt = np.unique(np.array(draws), axis=0, return_counts=True)
for sig in ('S_rc', 'S'):
    t = a[a.measurement == sig].set_index(['participant_id', 'parcel', 'hemisphere', 'b']).value.unstack('b'); t = np.log(t).groupby(level=[0, 1]).mean(); y = (.95*t[4000]+.05*t[8000]-t[2200]/11-t[4400]*10/11).unstack(); x = t[2200].unstack(); reg = np.array(y.columns); n = len(y); one = np.ones_like(y.to_numpy()); col = lambda k: one*g.loc[reg, k].to_numpy()
    base = [one, x.to_numpy(), col('t1wt2w')]; M = {'A': base+[th.loc[y.index, reg].to_numpy()], 'B': base+[(col('mid_z'))/50, col('mid_y')/50]}
    for nm, cols in M.items():
        Z = np.stack(cols, 2); Y = y.to_numpy()
        def excess(target):
            k = np.isin(reg, target); F = Z[:, ~k]; b = np.linalg.solve(np.einsum('npi,npj->nij', F, F), np.einsum('npi,np->ni', F, Y[:, ~k])[..., None])[..., 0]; return (Y[:, k]-np.einsum('npi,ni->np', Z[:, k], b)).mean(1)
        e = excess(VIS); h = student.ppf(.975, n-1)*e.std(ddof=1)/np.sqrt(n); nul = np.array([excess(s).mean() for s in sets]); print(f'{nm}|{sig:5s} {e.mean():+.4f} [{e.mean()-h:+.4f}, {e.mean()+h:+.4f}] n {n} shuffle p {(cnt[nul >= e.mean()-1e-12].sum()+1)/(cnt.sum()+1):.4f}')
