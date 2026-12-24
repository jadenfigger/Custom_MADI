"""Stage A only: chance of each decision on synthetic maps. Real predictors, invented D. Never opens S or S_rc from the multi-time table.
The starting signal is replaced by CHARMED b = 2400 (independent scan). Every estimate is linear in D, so each group's weights are computed once.
usage: pass_chance.py [n_sim]"""
import sys
import numpy as np, pandas as pd
from closing_test import ROOT, REL, PRIV, PARCELS, VIS, VULN, SIGNALS, TAU, ALPHA, predictors, spin_groups
from c2_effect import myelin
from scipy.stats import t as tdist
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000; ids = pd.read_csv(PRIV/'people.csv').participant_id.tolist(); n = len(ids)
w = pd.read_csv(REL/'predictors_wide_gm70.csv', usecols=['participant_id', 'hemisphere', 'parcel', 'S_2400', 'S_2400_rc']); w = w[w.participant_id.isin(ids)]; R31 = sorted(w.parcel.unique()); R = [r for r in R31 if r not in VULN]; vis = np.isin(R, VIS)
start = {s: np.log(w.assign(v=w[c]).pivot_table(index='participant_id', columns='parcel', values='v').loc[ids, R]).to_numpy() for s, c in (('S', 'S_2400'), ('S_rc', 'S_2400_rc'))}
P = {k: v.to_numpy() for k, v in predictors(ids, R).items()}; my = np.tile(myelin()[R].to_numpy(), (n, 1)); groups, k = spin_groups(R31); G = np.array([np.isin(R, g) for g in groups]); iv = [set(g) == set(VIS) for g in groups].index(True)
MOD = dict(W4=lambda x: [x, my], A=lambda x: [x, my, P['thick']], B=lambda x: [x, my, P['height'], P['frontback']])
def weights(X):
    """(group, person, region): group-mean residual of person i = sum_j W[g,i,j] D[i,j]"""
    A = np.stack([np.ones_like(my)]+X, 2); W = np.zeros((len(G), n, len(R)))
    for g, m in enumerate(G):
        pin = np.linalg.pinv(A[:, ~m]); W[g][:, m] = .25; W[g][:, ~m] = -np.einsum('ip,ipj->ij', A[:, m].mean(1), pin)
    return W
W = {(m, s): weights(f(start[s])) for m, f in MOD.items() for s in SIGNALS}; Wu = {c: v.sum(1)/n for c, v in W.items()}
ref = pd.read_csv(PARCELS); c3 = ref[ref.hemi == 'L'].set_index('region').loc[R, ['mid_x', 'mid_y', 'mid_z']].to_numpy(); dist = np.linalg.norm(c3[:, None]-c3[None], axis=2); tmpl = ref.groupby('region').thickness.mean().loc[R].to_numpy()
crit = tdist.ppf(.975, n-1); SE = dict(S_rc=.026, S=.0197)      # person-by-region noise: reproduces W4's published person SDs (0.0192, 0.0146)
OBS = dict(S_rc=.0224, S=.0177)      # W4 published excess (S_rc without sinus regions; S only published with them)
def simulate(rng, N, sig, L, rho=.8, ratio=.75, fixed=None, condition=False):
    """-> dict of arrays: excess, sd, p per (model, signal). fixed[s]: (24,) or (n,24) added to every map. condition: regional scatter forced to give W4's published excess."""
    C = np.linalg.cholesky(np.exp(-dist/L)+1e-9*np.eye(len(R))); z = rng.standard_normal((2, N, len(R))) @ C.T; u = dict(S_rc=sig*z[0], S=sig*ratio*(rho*z[0]+np.sqrt(1-rho**2)*z[1])); fixed = fixed or {}
    if condition:
        K = C @ C.T; a = [Wu['W4', s][iv] for s in SIGNALS]; sc = np.array([sig, sig*ratio]); cc = np.array([[1, rho], [rho, 1]])*np.outer(sc, sc); V = np.array([[cc[i, j]*a[i] @ K @ a[j] for j in (0, 1)] for i in (0, 1)])
        miss = np.stack([OBS[s]-u[s] @ a[i]-shift(fixed.get(s), 'W4', s) for i, s in enumerate(SIGNALS)], 1); lam = miss @ np.linalg.inv(V)
        for i, s in enumerate(SIGNALS): u[s] = u[s]+sum(lam[:, [j]]*cc[i, j]*(K @ a[j])[None] for j in (0, 1))
    out = {c: [np.empty(N), np.empty(N), np.empty(N)] for c in W}
    for q in range(0, N, 200):
        m = min(200, N-q); e1, e2 = rng.standard_normal((2, m, n, len(R))); E = dict(S_rc=e1*SE['S_rc'], S=(.9*e1+np.sqrt(1-.81)*e2)*SE['S'])
        for c in W:
            s = c[1]; st = u[s][q:q+m] @ Wu[c].T + E[s].reshape(m, -1) @ W[c].reshape(len(G), -1).T/n; f = fixed.get(s)
            if f is not None: st = st+(W[c]*f).sum((1, 2))/n
            D = E[s]+u[s][q:q+m, None]+(0 if f is None else f); sd = np.einsum('ij,mij->mi', W[c][iv], D).std(1, ddof=1); o = st[:, iv]
            out[c][0][q:q+m] = o; out[c][1][q:q+m] = sd; out[c][2][q:q+m] = (((st >= o[:, None]-1e-12)*k).sum(1)+1)/(k.sum()+1)
    return out
def shift(f, m, s): return 0. if f is None else float((W[m, s][iv]*f).sum()/n)
def verdicts(o):
    ok = {c: (x[0] >= TAU) & (x[0]-crit*x[1]/np.sqrt(n) > 0) & (x[2] < ALPHA) for c, x in o.items()}; ps = np.all([ok[m, s] for m in 'AB' for s in SIGNALS], 0)
    ex = np.any([np.all([o[m, s][0] < TAU for s in SIGNALS], 0) for m in 'AB'], 0); return ps, ex & ~ps, ok
def bump(a, b): return dict(S_rc=a*vis, S=b*vis)
def driver(v, frac=1.):
    """a nuisance pattern v scaled so that W4's own model would show W4's published excess although visual cortex has no effect of its own"""
    return {s: frac*OBS[s]/shift(v, 'W4', s)*v for s in SIGNALS}
def anchors():
    """what regional scatter do numbers already published by W4 and C2 imply? (W4 model only; models A and B are not fitted to any real map)"""
    from c2_effect import c2, curve
    v = np.array([.0290, .0098, .0236, .0298]); three = np.array([-.0078, -.0025, -.0109]); print(f'W4 report, S_rc: SD among the 4 visual excesses {v.std(ddof=1):.4f}; rms of touch, motor, auditory residuals {np.sqrt((three**2).mean()):.4f}')
    g = c2().reindex(R, level='parcel'); f = lambda D, b: np.asarray(curve(g, D, b)).reshape(7, len(R)).mean(0); D = f(30, 4200)-f(18, 4200); A = np.column_stack([np.ones(len(R)), f(18, 2200), my[0]])[~vis]; e = D[~vis]-A @ np.linalg.lstsq(A, D[~vis], rcond=None)[0]; print(f'C2 group map, 20 comparison regions, SD about the W4-model trend {np.sqrt((e**2).sum()/(len(e)-3)):.4f} (seven people, so includes their noise)')
    other = [R.index(r) for r in ('postcentral', 'precentral', 'transversetemporal')]; rng = np.random.default_rng(1); A = np.column_stack([np.ones(len(R)), start['S_rc'].mean(0), my[0]]); H = np.linalg.pinv(A[~vis])
    for L in (10, 25, 50):
        u = rng.standard_normal((4000, len(R))) @ np.linalg.cholesky(np.exp(-dist/L)+1e-9*np.eye(len(R))).T; r = u-(u[:, ~vis] @ H.T) @ A.T; print(f'  range {L} mm: scatter implied by the visual spread {v.std(ddof=1)/np.sqrt((r[:, vis].var(1, ddof=1)).mean()):.4f}, by touch/motor/auditory {np.sqrt((three**2).mean())/np.sqrt((r[:, other]**2).mean()):.4f}')
if __name__ == '__main__':
    rng = np.random.default_rng(424242); SIZE = {'no effect': None, 'W4-sized': bump(.023, .018), 'C2-sized': bump(.031, .024)}; SCAT = (.007, .010, .013, .016, .020); part = sys.argv[2] if len(sys.argv) > 2 else '1234'
    if '1' in part:
        print(f'{n} people, {len(R)} regions, {k.sum()} kept rotations, {len(groups)} groups, visual group itself drawn {k[iv]} times: smallest possible p {(k[iv]+1)/(k.sum()+1):.3f}; {N} maps per row\n')
        print('0. Anchors for the regional scatter'); anchors()
        print('\n1. Chance of each decision. scatter = SD of regional misfit in S_rc; range = distance over which it is shared\nscatter range  truth        PASS  EXPLAINED UNRESOLVED | pass A|S_rc A|S B|S_rc B|S')
        for sig in SCAT:
            for L in (10, 25, 50):
                for nm, f in SIZE.items(): ps, ex, ok = verdicts(simulate(rng, N, sig, L, fixed=f)); print(f'{sig:.3f}  {L:3d} mm  {nm:10s} {ps.mean():6.3f}  {ex.mean():6.3f}   {1-ps.mean()-ex.mean():6.3f}    | '+' '.join(f'{ok[m, s].mean():.2f}' for m in 'AB' for s in SIGNALS))
    if '2' in part:
        print('\n2. Sensitivity of PASS at scatter 0.013, range 25 mm')
        for lab, kw in {'S and S_rc misfit correlation 0.5': dict(rho=.5), 'correlation 0.95': dict(rho=.95), 'S misfit as large as S_rc': dict(ratio=1.), 'S misfit half of S_rc': dict(ratio=.5)}.items(): print(f'{lab:36s}', ' '.join(f'{nm} {verdicts(simulate(rng, N, .013, 25, fixed=f, **kw))[0].mean():.3f}' for nm, f in SIZE.items()))
    if '3' in part:
        print('\n3. An ordinary explanation is true; visual cortex has no effect of its own. Size set so W4 would have seen its published excess. Range 25 mm')
        th = P['thick']; gm = np.tile(th.mean(0), (n, 1)); t3 = np.tile(tmpl, (n, 1)); y, z = P['frontback'], P['height']; half = lambda a, b: {s: driver(a, .5)[s]+driver(b, .5)[s] for s in SIGNALS}
        for lab, f in {'thickness exactly as measured in each person': driver(th), 'group-average thickness (own values add noise)': driver(gm), 'C3 template thickness (own values are a proxy)': driver(t3), 'front-to-back position': driver(y), 'half thickness as measured, half front-to-back': half(th, y), 'half template thickness, half front-to-back': half(t3, y)}.items():
            for sig in (.007, .013):
                o = simulate(rng, N, sig, 25, fixed=f); ps, ex, _ = verdicts(o); c = simulate(rng, N, sig, 25, fixed=f, condition=True); g = (c['W4', 'S_rc'][2] < ALPHA) & (c['W4', 'S'][2] < ALPHA); pc, xc, _ = verdicts(c)
                print(f'{lab:48s} scatter {sig:.3f} PASS {ps.mean():.3f} EXPLAINED {ex.mean():.3f} | given W4: PASS {pc[g].mean():.3f} EXPLAINED {xc[g].mean():.3f} | mean excess '+' '.join(f"{m}|{s} {o[m, s][0].mean():+.4f}" for m in 'AB' for s in SIGNALS))
    if '4' in part:
        print("\n4. Given what W4 already showed: its excess on both signals, and its own model passing the sinus-free shuffle test on both")
        for sig in SCAT:
            for L in (10, 25, 50):
                row = []
                for nm, f in SIZE.items(): o = simulate(rng, N, sig, L, fixed=f, condition=True); ps, ex, _ = verdicts(o); g = (o['W4', 'S_rc'][2] < ALPHA) & (o['W4', 'S'][2] < ALPHA); row.append(f'{nm} PASS {ps[g].mean():.2f} EXPL {ex[g].mean():.2f}')
                print(f'scatter {sig:.3f} range {L:2d} mm | '+' | '.join(row))
