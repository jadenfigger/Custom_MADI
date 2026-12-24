"""Gate 2b: noise simulation of the frozen W4 estimator at WAND's real shells. No W4 outcome is read (sigma_rel rows only, filtered at read time).
True regional curves: C2 people. Noise: each WAND person's own parcel sigma_rel for run 1 and run 2 and CHARMED; voxel spread from 12 CHARMED templates.
usage: simulate.py <scenario-group>"""
import sys, zlib, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.special import ive
from c2_effect import c2, curve, myelin, resid, VIS, ROOT
W0 = ROOT/'data/external/wand_w0_private'; OUT = ROOT/'data/external/wand_w4_private'
NAMES = 'caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal supramarginal transversetemporal insula'.split()
PAR = pd.Index(NAMES); vis = PAR.isin(VIS); THIN = 3      # keep 1 voxel in 3: interpolation makes neighbouring noise correlated
_t = np.r_[np.linspace(0, 10, 2001), np.linspace(10.1, 400, 3900)]; _z = _t**2/4
_m = np.sqrt(np.pi/2)*((1+_t**2/2)*ive(0, _z)+_t**2/2*ive(1, _z)); _s = np.sqrt(np.clip(2+_t**2-_m**2, 1e-9, None))
mu = lambda A, s: s*np.interp(A/s, _t, _m); sdv = lambda A, s: s*np.interp(A/s, _t, _s); inv = lambda M, s: s*np.interp(M/s, _m, _t)
P2 = np.polynomial.legendre.leggauss(8); P2x = (P2[0]+1)/2; P2w = P2[1]/2; ANI = (3*P2x**2-1)/2*np.sqrt(5)      # unit-SD angular pattern
def load():
    g = c2().reindex(PAR, level='parcel'); n = 7; assert (g.index.get_level_values('parcel')[:31] == PAR).all()
    ax = pd.read_parquet(W0/'release/axcaliber_long.parquet', filters=[('measurement', '==', 'sigma_rel'), ('acquisition', 'in', ['AxCaliber1', 'AxCaliber2']), ('run_qc_pass', '==', True), ('person_qc_pass', '==', True)], columns=['participant_id', 'hemisphere', 'parcel', 'acquisition', 'value'])
    a = ax.pivot_table(index='participant_id', columns=['acquisition', 'hemisphere', 'parcel'], values='value'); c = pd.read_csv(W0/'release/predictors_wide_gm70.csv', usecols=['participant_id', 'hemisphere', 'parcel', 'sigma_rel', 'BPF']); c = c.pivot_table(index='participant_id', columns=['hemisphere', 'parcel'], values='sigma_rel').reindex(a.index)
    f = lambda k: np.stack([a[k][h][NAMES].to_numpy() for h in 'LR'], 1); return g, f('AxCaliber1'), f('AxCaliber2'), np.stack([c[h][NAMES].to_numpy() for h in 'LR'], 1)
def truth(g, sc):
    d0 = sc.get('d0', 18); how = sc.get('how', 'log'); R = lambda v: np.asarray(v).reshape(7, 31); fl = sc.get('c2floor', 0.); G = np.log(np.maximum(np.exp(g)-fl, .004))-np.log(1-fl) if fl else g
    E = {k: R(curve(G, D, b, how)) for k, (D, b) in dict(a2200=(d0, 2200), a4200=(d0, 4200), a4400=(d0, 4400), b4000=(30, 4000), b4200=(30, 4200), b8000=(30, 8000), c2400=(24, 2400)).items()}
    m = np.tile(myelin().reindex(PAR).to_numpy(), (7, 1)); D = E['b4200']-E['a4200']; new = D.copy()
    if sc['truth'] == 'null': new[:, vis] -= resid(D, [E['c2400'], m], vis)[1]           # visual regions exactly on the joint trend
    if sc['truth'] == 'flat': new[:] = 0.
    if sc['truth'] == 'uniform': new[:] = D[:, ~vis].mean(1, keepdims=True)
    for k in ('b4000', 'b4200', 'b8000'): E[k] = E[k]+new-D
    if 'beps' in sc:   # gradient nonlinearity: true b in visual regions differs by this fraction, in every scan
        for k, (D_, b) in dict(a2200=(d0, 2200), a4400=(d0, 4400), b4000=(30, 4000), b8000=(30, 8000), c2400=(24, 2400)).items(): E[k][:, vis] += (R(curve(G, D_, b*(1+sc['beps']), how))-R(curve(G, D_, b, how)))[:, vis]
    return E, m
def person(E, j, s1, s2, sc_, tpl, rng, sc):
    """one simulated person -> bilateral lnE arrays: run1 2200/4400, run2 4000/8000, CHARMED 2400; raw and rc."""
    k = tpl[:, 0].astype(int); w = tpl[:, 1]; h = np.where((tpl[:, 4] > 0) & (tpl[:, 2] < .15), np.log(np.maximum(tpl[:, 4], 1e-3)), np.nan); W = np.bincount(k, w, 62); avg = lambda x, u: np.bincount(k[u], (w*x)[u], 62)/np.bincount(k[u], w[u], 62)
    ok = np.isfinite(h); mh = np.bincount(k[ok], (w*np.nan_to_num(h))[ok], 62)/np.bincount(k[ok], w[ok], 62); h = np.clip(np.where(ok, h-mh[k], 0), -1, 1)*sc.get('het', 1.); rel = tpl[:, 2]/avg(tpl[:, 2], np.ones(len(k), bool))[k]; fac = sc.get('sigma_true', 1.); out = {}
    if 'drop' in sc: bad = vis[k % 31] & (np.random.default_rng(1).random(len(k)) < sc['drop']); rel = np.where(bad, rel*10, rel)      # extra near-dropout voxels (about 0.3-0.5 noise/b0) in visual regions only
    def scan(sig, shells, nb0, ndir, ani):
        s = sig.reshape(62)[k]*rel; st = s*fac; S0 = np.abs(1+st[:, None]*(rng.standard_normal((len(k), nb0))+1j*rng.standard_normal((len(k), nb0)))).mean(1); b0t = inv(S0, s); X = {}
        for nm, b in shells.items():
            A = np.exp(E[nm][j][k % 31]+h*(b/2400)**.6); A *= (np.exp(E[nm][j])[np.arange(62) % 31]/avg(A, np.ones(len(k), bool)))[k]; q = np.clip(A[:, None]*(1+ani*ANI), 0, None); M = (mu(q, st[:, None])*P2w).sum(1); V = (sdv(q, st[:, None])**2*P2w).sum(1); m = M+np.sqrt(V/ndir)*rng.standard_normal(len(k)); X[nm] = (m/np.maximum(S0, 1e-3), np.where(b0t > 0, inv(np.maximum(m, 0), s)/np.maximum(b0t, 1e-3), np.nan))
        u = np.all([np.isfinite(x[1]) for x in X.values()], 0)
        for nm, x in X.items(): out[nm] = [np.log(np.maximum(avg(z, u), 1e-6).reshape(2, 31)).mean(0) for z in x]
    ani = sc.get('ani', .13); scan(s1, dict(a2200=2200, a4400=4400), 6, 30, ani); scan(s2, dict(b4000=4000, b8000=8000), 6, 30, ani); scan(sc_, dict(c2400=2400), 13, 61, ani); return out
ip = lambda lo, hi, b0, b1, b=4200.: lo+(hi-lo)*(b-b0)/(b1-b0)
def estimates(o, m):
    """o[name] (n,31): apply the frozen estimator with each predictor set."""
    D = ip(o['b4000'], o['b8000'], 4000, 8000)-ip(o['a2200'], o['a4400'], 2200, 4400); r = {'gap': D[:, vis].mean(1)-D[:, ~vis].mean(1)}
    for nm, X in dict(start2200=[o['a2200']], startCH=[o['c2400']], myelin=[m], joint2200=[o['a2200'], m], jointCH=[o['c2400'], m]).items(): r[nm] = resid(D, X, vis)[0]
    return r
def run(a):
    sc, rep, N = a; g, s1, s2, sc_ = load(); T = [np.load(f)[rep % THIN::THIN] for f in sorted((OUT/'voxel_templates').glob('*.npy'))]; E, m = truth(g, sc); rng = np.random.default_rng([rep, zlib.crc32(sc['name'].encode())]); n = len(s1); pj = (np.arange(n)+rep) % 7; ot = rng.integers(len(T), size=n)
    O = [person(E, pj[i], s1[i], s2[i], sc_[i], T[ot[i]], rng, sc) for i in range(n)]; my = m[pj]; res = []
    for v, tag in enumerate(('S', 'S_rc')):
        for q, x in estimates({k: np.stack([o[k][v] for o in O]) for k in O[0]}, my).items(): res.append((sc['name'], rep, tag, q, x.mean(), x.std(ddof=1), n))
    X = {k: E[k][pj] for k in E}
    for q, x in estimates(X, my).items(): res.append((sc['name'], rep, 'noise_free_shells', q, x.mean(), x.std(ddof=1), n))
    D = X['b4200']-X['a4200']; res += [(sc['name'], rep, 'exact', q, x.mean(), x.std(ddof=1), n) for q, x in dict(gap=D[:, vis].mean(1)-D[:, ~vis].mean(1), startCH=resid(D, [X['c2400']], vis)[0], start2200=resid(D, [X['a2200']], vis)[0], myelin=resid(D, [my], vis)[0], jointCH=resid(D, [X['c2400'], my], vis)[0], joint2200=resid(D, [X['a2200'], my], vis)[0]).items()]; return res
SC = dict(main=[dict(truth='c2'), dict(truth='null'), dict(truth='flat'), dict(truth='uniform')],
 noise=[dict(truth=t, sigma_true=f) for t in ('c2', 'null') for f in (.9, 1.1)], curves=[dict(truth=t, **k) for t in ('c2', 'null') for k in (dict(how='lin'), dict(d0=17.3), dict(c2floor=.02))],
 tissue=[dict(truth='null', **k) for k in (dict(ani=0.), dict(ani=.25), dict(het=0.), dict(beps=.05), dict(beps=-.05), dict(drop=.01), dict(drop=.03))])
if __name__ == '__main__':
    grp, reps = sys.argv[1], int(sys.argv[2]); S = SC[grp]
    for s in S: s['name'] = ' '.join(f'{k}={v}' for k, v in s.items())
    with ProcessPoolExecutor(4) as ex: r = sum(ex.map(run, [(s, i, 0) for s in S for i in range(reps)]), [])
    d = pd.DataFrame(r, columns='scenario rep signal estimator mean sd n'.split()); d.to_csv(OUT/f'sim_{grp}.csv', index=False); z = d.groupby(['scenario', 'signal', 'estimator'], sort=False)[['mean', 'sd']].mean().unstack('estimator'); pd.set_option('display.width', 220); print(z['mean'].round(4).to_string()); print('person SD\n', z['sd'].round(4).to_string()); print('SD over replicates of group mean', d[d.signal.isin(['S', 'S_rc'])].groupby(['signal', 'estimator'])['mean'].std().max().round(4))
