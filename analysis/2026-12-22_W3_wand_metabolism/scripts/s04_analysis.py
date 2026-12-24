"""Frozen W3 analysis. `selftest` runs on synthetic data; `run` uses derived/regional.csv."""
import itertools, sys
import statsmodels.api as sm
from scipy import stats
from common import *
from s03_extract import CONTROL
z = lambda x: (x - np.mean(x, 0))/np.std(x, 0, ddof=1)
def design(*c): return np.column_stack([np.ones(len(c[0])), *c])
def resid(y, X): return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
def model(y, x, C=(), nperm=20000, nboot=10000, seed=1):
    """y ~ C + x. Slope per SD of x, partial r, bootstrap CI, Freedman-Lane permutation p (statistic: |t|, equivalently |partial r|)."""
    y, x = np.asarray(y, float), np.asarray(x, float); C = [np.asarray(c, float) for c in C]; ok = np.isfinite(np.column_stack([y, x, *C])).all(1); y, x, C = y[ok], x[ok], [c[ok] for c in C]
    n = len(y); Z = design(*C, ) if C else np.ones((n, 1)); xs = z(x); X = np.column_stack([Z, xs]); b = np.linalg.lstsq(X, y, rcond=None)[0][-1]; ry, rx = resid(y, Z), resid(xs, Z); r = np.corrcoef(ry, rx)[0, 1]; df = n - X.shape[1]
    g = np.random.default_rng(seed); o = dict(n=n, slope_per_sd=b, partial_r=r, p_param=2*stats.t.sf(abs(r)*np.sqrt(df/(1-r*r)), df))
    if nperm:
        Q = np.linalg.qr(Z)[0]; rxn = rx/np.linalg.norm(rx); P = np.stack([ry[g.permutation(n)] for _ in range(nperm)], 1); P -= Q @ (Q.T @ P); pr = (rxn @ P)/np.linalg.norm(P, axis=0); o['p_perm'] = (1 + (abs(pr) >= abs(r) - 1e-12).sum())/(1 + nperm)
    if nboot:
        I = g.integers(0, n, (nboot, n)); B = np.full(nboot, np.nan); R = B.copy()
        for k, i in enumerate(I):
            if len(np.unique(i)) <= X.shape[1] + 1: continue
            Zi, a, c = Z[i], y[i], xs[i]; q, _ = np.linalg.qr(Zi); a = a - q @ (q.T @ a); c = c - q @ (q.T @ c); v = c @ c
            if v > 1e-9: B[k] = a @ c/v; R[k] = a @ c/np.sqrt(v*(a @ a))
        o.update(slope_lo=np.nanpercentile(B, 2.5), slope_hi=np.nanpercentile(B, 97.5), r_lo=np.nanpercentile(R, 2.5), r_hi=np.nanpercentile(R, 97.5))
    return o
def loo_r2(y, X0, X1):
    def pe(X): H = X @ np.linalg.pinv(X); return ((y - H @ y)/(1 - np.diag(H)))
    a, b = pe(X0), pe(X1); return 1 - (b @ b)/(a @ a)
def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.minimum.accumulate((p[o]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]; r = np.empty_like(p); r[o] = np.minimum(q, 1); return r
def person_table(D, W, ids):
    """One row per person: metabolic values for B regions in both conditions, predictors for visual / control / V1."""
    b = D[(D.hemisphere == 'B') & D.participant_id.isin(ids)].pivot(index='participant_id', columns=['region', 'cond']); T = pd.DataFrame(index=ids)
    for v in b.columns.levels[0]:
        if v in ('hemisphere',): continue
        for reg in ('VISUAL', 'V1', 'CONTROL', 'CORTEX', 'NONVISUAL'):
            for c in CONDS: T[f'{v}|{reg}|{c}'] = pd.to_numeric(b[(v, reg, c)])
    w = W[W.participant_id.isin(ids) & (W.parcel_qc == 'pass')]; P = ['H', 'H_b0w', 'H_rc', 'sigma_rel', 'MD', 'FA', 'MK', 'BPF', 'thickness_label_mm', 'csf_fraction', 'iso_dist_mm', 'H_dirhalf0', 'H_dirhalf1']
    for reg, m in (('VISUAL', w.in_visual), ('V1', w.in_V1_proxy), ('CONTROL', w.parcel.isin(CONTROL))):
        a = w[m].groupby('participant_id')[P].mean()
        for k in P: T[f'{k}|{reg}'] = a[k]
    return T
def primary(T, h='H', reg='VISUAL', out='CMRO2', extra=(), hreg=None, **k): return model(T[f'{out}|{reg}|vis'], T[f'{h}|{hreg or reg}'], [T[f'{out}|{reg}|rest'], *extra], **k)
def noise(D, ids, out='CMRO2', nset=2000, seed=3):
    """Run-to-run variance of control-parcel sets matched to the visual region's effective volume."""
    d = D[D.participant_id.isin(ids) & (D.hemisphere != 'B')]; k = d.region + d.hemisphere; g = d.assign(k=k, u=d.eff_vox*d.valid); V = g.pivot_table(index='participant_id', columns=['k', 'cond'], values=out); U = g.pivot_table(index='participant_id', columns=['k', 'cond'], values='u')
    c = [a + h for a in CONTROL for h in 'LR']; vis = [a + h for a in VISUAL for h in 'LR']; tgt = U[[(v, 'rest') for v in vis]].sum(axis=1).mean(); r = np.random.default_rng(seed); o = []
    m = {(a, q): U[(a, q)].fillna(0).to_numpy() for a in c for q in CONDS}; x = {(a, q): V[(a, q)].fillna(0).to_numpy() for a in c for q in CONDS}
    while len(o) < nset:
        s, t = [], 0
        for a in r.permutation(c):
            if t + m[a, 'rest'].mean() <= 1.1*tgt: s.append(a); t += m[a, 'rest'].mean()
            if t >= .9*tgt: break
        if t < .9*tgt: continue
        R, S = [sum(x[a, q]*m[a, q] for a in s)/sum(m[a, q] for a in s) for q in CONDS]; o.append((np.var(S - R, ddof=1), np.var(R, ddof=1), np.corrcoef(R, S)[0, 1], (S - R).mean(), np.var(100*(S/R-1), ddof=1)))
    return pd.DataFrame(o, columns=['var_delta', 'var_rest', 'r', 'mean_delta', 'var_pct']), tgt
def eiv(T, rel, h='H'):
    """Slope of H with the baseline's error variance removed from the normal equations (classical error, error independent of H)."""
    y, b, x = T['CMRO2|VISUAL|vis'].to_numpy(), T['CMRO2|VISUAL|rest'].to_numpy(), z(T[f'{h}|VISUAL'].to_numpy()); S = np.cov(np.stack([b, x])); c = np.array([np.cov(b, y)[0, 1], np.cov(x, y)[0, 1]]); S[0, 0] *= rel; return np.linalg.solve(S, c)[1]
def detectable(n, k, power=.8, a=.05):
    df = n - k; tc = stats.t.ppf(1 - a/2, df); f = lambda r: 1 - stats.nct.cdf(tc, df, r*np.sqrt(n)/np.sqrt(1-r*r)) + stats.nct.cdf(-tc, df, r*np.sqrt(n)/np.sqrt(1-r*r)); return next(r for r in np.arange(.05, .95, .001) if f(r) >= power)
def spins(ids, parcels, n=5000, seed=5):
    """Rotations of sphere-projected parcel centroids, one-to-one assignment per hemisphere (mirrored rotation right)."""
    from scipy.optimize import linear_sum_assignment
    C = np.zeros((len(ids), len(parcels), 3))
    for i, s in enumerate(ids):
        T, Ta = anat.labels(s); co = np.argwhere((T >= 1000) & (T < 3000)); v = T[tuple(co.T)]; mw = nib.affines.apply_affine(Ta, co)
        for hb in (1000, 2000): mm = (v >= hb) & (v < hb+1000); mw[mm] -= (mw[mm].max(0) + mw[mm].min(0))/2
        for j, (h, nme) in enumerate(parcels): l = next(x for a, kk, x in anat.PARCELS if a == h and anat.NAME[kk] == nme); C[i, j] = mw[v == l].mean(0)
    c = C.mean(0); c /= np.linalg.norm(c, axis=1, keepdims=True); hs = np.array([h for h, _ in parcels]); r = np.random.default_rng(seed); F = np.diag([-1, 1, 1]); out = np.zeros((n, len(parcels)), int)
    for k in range(n):
        Q, U = np.linalg.qr(r.normal(size=(3, 3))); Q *= np.sign(np.diag(U)); Q[:, 0] *= np.sign(np.linalg.det(Q))
        for h in 'LR': j = np.flatnonzero(hs == h); G = Q if h == 'L' else F @ Q @ F; a, b = linear_sum_assignment(-(c[j] @ (c[j] @ G.T).T)); out[k, j[a]] = j[b]
    return out
def selftest():
    r = np.random.default_rng(0); P = []; q = 0
    for i in range(400): b = r.normal(size=27); x = .5*b + r.normal(size=27); y = b + r.normal(size=27); P.append(model(y, x, [b], nperm=499, nboot=0, seed=i)['p_perm'])
    print('false positives at .05:', np.mean(np.array(P) <= .05)); b = r.normal(size=(300, 27)); hit = [model(b[i] + .7*(x := r.normal(size=27)) + r.normal(size=27), x, [b[i]], nperm=499, nboot=0)['p_perm'] <= .05 for i in range(300)]; print('power, slope 0.7:', np.mean(hit))
    x = r.normal(size=60); y = .5*x + r.normal(size=60); c = r.normal(size=60); m = sm.OLS(y, design(c, z(x))).fit(); o = model(y, x, [c]); print('OLS match', np.isclose(m.params[-1], o['slope_per_sd']), np.isclose(m.pvalues[-1], o['p_param']), 'perm', o['p_perm'], 'CI', o['slope_lo'], o['slope_hi'], m.conf_int()[-1]); print('detectable partial r n=27:', detectable(27, 3)); print(bh([.01, .02, .5, .03]))
    N = 200000; t = r.normal(size=N); x = .5*t + r.normal(size=N); e = r.normal(size=N)*.7; T = pd.DataFrame({'CMRO2|VISUAL|rest': t+e, 'CMRO2|VISUAL|vis': t+.3*x+r.normal(size=N), 'H|VISUAL': x}); print('EIV recovers', .3*x.std(), eiv(T, 1/(1+.49)), 'naive', eiv(T, 1.))
def cohort(D, ids):
    """Outcome exclusions fixed in the plan. Returns kept IDs and a reason table."""
    q = pd.read_csv(OUT/'registration_qc.csv').set_index('participant_id'); c = pd.read_csv(OUT/'correspondence.csv').groupby('participant_id')[['person_ok', 'cond_ok']].all(); v = D[(D.region == 'VISUAL')].groupby('participant_id')[['fov_coverage', 'valid']].min(); r = pd.DataFrame(index=ids)
    r['fov'] = v.fov_coverage; r['valid'] = v.valid; r['reg_r2'] = [min(q.at[i, f"{k}_r2_{int(q.at[i, k+'_target']):02d}"] for k in CONDS) for i in ids]
    r = r.join(c); r['keep'] = (r.fov >= .7) & (r.valid >= .7) & (r.reg_r2 >= .1) & r.person_ok & r.cond_ok; return [i for i in ids if r.keep[i]], r
if __name__ == '__main__' and sys.argv[1] == 'selftest': selftest()
