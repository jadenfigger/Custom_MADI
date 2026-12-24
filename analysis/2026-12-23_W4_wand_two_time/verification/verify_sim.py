"""Independent check of simulate.py. Shares no code with it: own curve interpolation, explicit complex noise on every volume, own regression (pandas/numpy polyfit-free normal equations).
usage: verify_sim.py c2|null"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import i0e, i1e
from scipy.interpolate import PchipInterpolator
R = Path(__file__).resolve().parents[3]; W = R/'data/external/wand_w0_private'; mode = sys.argv[1]; rng = np.random.default_rng(777 if mode == 'c2' else 778)
VIS = {'pericalcarine', 'cuneus', 'lingual', 'lateraloccipital'}
t = pd.read_csv(R/'analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv').query('subject<8'); t = t.pivot_table(index=['subject', 'parcel'], columns=['delta_ms', 'b'], values='lnE_median')
regions = sorted(t.index.unique('parcel')); isv = np.array([r in VIS for r in regions])
def at(row, D, b):                                    # log-Delta linear in time, monotone cubic in b
    pts = {1000: [(12, 1000), (27, 1000), (45, 1000)], 2500: [(12, 2500), (27, 2500), (45, 2500)], 5000: [(15, 5000), (27, 5000), (45, 5000)], 7500: [(27, 7500), (45, 7500)], 10000: [(27, 10000), (45, 10000)]}
    bs, ys = [0], [0.]
    for B, k in pts.items():
        if D < k[0][0]: continue
        bs.append(B); ys.append(np.interp(np.log(D), np.log([q[0] for q in k]), [row[q] for q in k]))
    return float(PchipInterpolator(bs, ys)(b))
KEYS = {'lo1': (18, 2200), 'hi1': (18, 4400), 'x1': (18, 4200), 'lo2': (30, 4000), 'hi2': (30, 8000), 'x2': (30, 4200), 'ch': (24, 2400)}
T = {k: np.array([[at(t.loc[(s, r)], *v) for r in regions] for s in range(1, 8)]) for k, v in KEYS.items()}
my = pd.read_csv(R/'analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv').groupby('region').t1wt2w.mean()[regions].to_numpy()
def excess(y, *X):
    A = np.column_stack([*X, np.ones(31)]); a = A[~isv]; beta = np.linalg.solve(a.T @ a, a.T @ y[~isv]); return (y-A @ beta)[isv]
if mode == 'null':
    for s in range(7):
        e = excess(T['x2'][s]-T['x1'][s], T['ch'][s], my)
        for k in ('lo2', 'hi2', 'x2'): T[k][s, isv] -= e
sg = pd.read_parquet(W/'release/axcaliber_long.parquet', filters=[('measurement', '==', 'sigma_rel')]); sg = sg[sg.person_qc_pass & sg.run_qc_pass]
ppl = sorted(set(sg.participant_id[sg.acquisition == 'AxCaliber1']) & set(sg.participant_id[sg.acquisition == 'AxCaliber2'])); S = sg.set_index(['participant_id', 'acquisition', 'hemisphere', 'parcel']).value.to_dict()
c = pd.read_csv(W/'release/predictors_wide_gm70.csv').set_index(['participant_id', 'hemisphere', 'parcel']).sigma_rel.to_dict()
ID = 'caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal supramarginal transversetemporal insula'.split()
tp = []
for f in sorted((R/'data/external/wand_w4_private/voxel_templates').glob('*.npy')):
    z = np.load(f); tp.append({(h, r): (lambda q: q[:, 2]*q[:, 1].sum()/(q[:, 1]*q[:, 2]).sum())(z[z[:, 0] == ID.index(r)+31*(h == 'R')]) for h in 'LR' for r in regions})
a_ = np.linspace(0, 60, 6001); f_ = np.sqrt(np.pi/2)*((1+a_**2/2)*i0e(a_**2/4)+a_**2/2*i1e(a_**2/4)); unbias = lambda M, s: s*np.where(M/s > f_[-1], M/s, np.interp(M/s, f_, a_))
NV = 100; out = {'S': [], 'S_rc': []}
def mag(A, s, n): z = np.zeros(A.shape); B = 6 if n > 30 else n; return np.mean([np.hypot(A+s*rng.standard_normal(A.shape), s*rng.standard_normal(A.shape)) for _ in range(n)], 0)
for i, p in enumerate(ppl):
    s = i % 7; q = tp[rng.integers(len(tp))]; rel = np.stack([[rng.choice(q[(h, r)], NV) for r in regions] for h in 'LR']); v = {}
    def sig(d, *k): return np.array([[d[(p, *k, h, r)] for r in regions] for h in 'LR'])[..., None]*rel
    for sm, n0, nd, ks in ((sig(S, 'AxCaliber1'), 6, 30, ('lo1', 'hi1')), (sig(S, 'AxCaliber2'), 6, 30, ('lo2', 'hi2')), (sig(c), 13, 61, ('ch',))):
        b0 = mag(np.ones_like(sm), sm, n0); b0c = unbias(b0, sm); good = b0c > 0
        for k in ks: m = mag(np.broadcast_to(np.exp(T[k][s])[None, :, None], sm.shape), sm, nd); v[k] = [np.log(np.where(good, x, 0).sum(-1)/good.sum(-1)).mean(0) for x in (m/b0, unbias(m, sm)/np.where(good, b0c, 1))]
    for j, nm in enumerate(('S', 'S_rc')): L = {k: x[j] for k, x in v.items()}; y = (L['lo2']+(L['hi2']-L['lo2'])*200/4000)-(L['lo1']+(L['hi1']-L['lo1'])*2000/2200); out[nm].append((y[isv].mean()-y[~isv].mean(), excess(y, L['ch']).mean(), excess(y, my).mean(), excess(y, L['ch'], my).mean(), excess(y, L['lo1'], my).mean()))
print(mode, len(ppl), 'people; columns gap, startCH, myelin, jointCH, joint2200')
for k, z in out.items(): z = np.array(z); print(k, z.mean(0).round(4), 'SE', (z.std(0, ddof=1)/np.sqrt(len(z))).round(4))
