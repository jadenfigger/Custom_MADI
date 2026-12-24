"""Cross-modal models. usage: s05_link.py sim   (simulated outcomes; allowed before the freeze)
                              s05_link.py run   (refuses unless PLAN_FREEZE.json matches and the MEG gate file exists)"""
import hashlib, json, sys
import numpy as np, pandas as pd, statsmodels.api as sm
from w1 import *
M1 = ['age', 'male', 'sigma_rel', 'iso_dist_mm', 'qc_mot_rel', 'head_move_p95_mm', 'n_long']
M2 = M1 + ['MD', 'FA', 'MK', 'thickness_label_mm', 'volume_mm3', 'csf_fraction']
M3 = M2 + ['BPF', 'R1']
MRI = ['H', 'H_b0w', 'H_rc', 'H_rc_b0w', 'H_pvc', 'high_b_curvature', 'S_2400', 'S_6000', 'sigma_rel', 'iso_dist_mm', 'MD', 'FA', 'MK', 'thickness_label_mm', 'volume_mm3', 'csf_fraction', 'BPF', 'R1', 'b0_cv']
CTRL = {'motor': ['precentral'], 'somatosensory': ['postcentral'],
        'temporal': ['superiortemporal', 'middletemporal'], 'frontal': ['superiorfrontal', 'rostralmiddlefrontal'], 'parietal': ['supramarginal', 'inferiorparietal']}

def regions():
    w = pd.read_csv(REL / 'predictors_wide_gm70.csv'); w = w[w.parcel_qc == 'pass'].copy(); ok = pd.read_csv(REL / 'participants.csv').set_index('participant_id').qmt_qc_pass.fillna(False).astype(bool)
    w.loc[~w.participant_id.map(ok), ['BPF', 'R1']] = np.nan          # plan: models with myelin-sensitive terms use qMT-passed people only (missing in the frozen code)
    R = {'visual': VIS, 'V1_proxy': ['pericalcarine'], 'extrastriate': VIS[1:]} | CTRL
    R['nonvisual_all'] = sorted(set(w.parcel) - set(VIS)); out = {}
    for k, p in R.items():
        q = w[w.parcel.isin(p)]; m = q.groupby('participant_id')[MRI].mean(); nmiss = 2 * len(p) - q.groupby('participant_id').size(); m[nmiss.reindex(m.index) > (0 if len(p) < 5 else 4)] = np.nan; out[k] = m
    return out

def table(outcome):                                          # outcome: DataFrame indexed by participant with MEG columns
    d = pd.read_csv(W0 / 'official/root_participants.tsv', sep='\t').set_index('participant_id'); p = pd.read_csv(REL / 'participants.csv').set_index('participant_id')
    e = pd.read_csv(REL / 'W1_eligibility.csv').set_index('participant_id'); T = outcome.join(d[['age']]).join((d.sex == 'Male').astype(float).rename('male')).join(p[['qc_mot_rel']]).join(e[['status', 'qmt_qc_pass', 'dwi_flag']])
    return T[T.status.notna()]

def z(X): return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
def resid(y, Z): return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
def partial(y, x, Z):                                       # Z includes the intercept
    a, b = resid(y, Z), resid(x, Z); return float(a @ b / np.sqrt((a @ a) * (b @ b)))

def fit(D, y, x, cov, seed=1, nperm=10000, nboot=4000):
    Q = D[[y, x] + cov].astype(float); Q = Q[np.isfinite(Q).all(axis=1)]; n = len(Q); Y = Q[y].to_numpy(); X = z(Q[[x]]).to_numpy()[:, 0]; Z = np.c_[np.ones(n), z(Q[cov]).to_numpy()]
    m = sm.OLS(Y, np.c_[X, Z]).fit(); h = m.get_robustcov_results('HC3'); r = partial(Y, X, Z); rng = np.random.default_rng(seed)
    a, b = resid(Y, Z), resid(X, Z); fitted = Y - a; Hm = np.eye(n) - Z @ np.linalg.pinv(Z); P = np.array([rng.permutation(a) for _ in range(nperm)]) @ Hm    # Freedman-Lane
    rp = (P @ b) / np.sqrt((P**2).sum(1) * (b @ b)); p = float((1 + (np.abs(rp) >= abs(r) - 1e-12).sum()) / (nperm + 1))
    bs = []
    for _ in range(nboot): i = rng.integers(0, n, n); bs.append(partial(Y[i], X[i], Z[i]))
    jk = np.array([partial(np.delete(Y, i), np.delete(X, i), np.delete(Z, i, 0)) for i in range(n)]); inf = m.get_influence()
    vif = 1 / max(1 - sm.OLS(X, Z).fit().rsquared, 1e-9)
    return dict(n=n, beta_per_sd=float(m.params[0]), hc3_lo=float(h.conf_int()[0, 0]), hc3_hi=float(h.conf_int()[0, 1]), p_hc3=float(h.pvalues[0]), partial_r=r, r_lo=float(np.percentile(bs, 2.5)), r_hi=float(np.percentile(bs, 97.5)), p_perm=p, vif=float(vif), loo_min=float(jk.min()), loo_max=float(jk.max()), max_cooks=float(inf.cooks_distance[0].max()))

def cvr2(D, y, sets, seed=2, reps=200, k=10):               # same people and folds for every model
    allc = sorted({c for s in sets.values() for c in s}); Q = D[[y] + allc].astype(float); Q = Q[np.isfinite(Q).all(axis=1)]; Y = Q[y].to_numpy(); n = len(Q); rng = np.random.default_rng(seed)
    XX = {m: Q[s].to_numpy() for m, s in sets.items()}; E = {m: np.zeros((reps, n)) for m in sets}; E['null'] = np.zeros((reps, n))
    for r in range(reps):
        f = rng.permutation(n) % k
        for j in range(k):
            t, v = f != j, f == j; E['null'][r, v] = Y[v] - Y[t].mean()
            for m, X in XX.items():
                mu, sd = X[t].mean(0), X[t].std(0); A = np.c_[np.ones(t.sum()), (X[t] - mu) / sd]; b = np.linalg.lstsq(A, Y[t], rcond=None)[0]; E[m][r, v] = Y[v] - np.c_[np.ones(v.sum()), (X[v] - mu) / sd] @ b
    ss = {m: (e**2).sum(1) for m, e in E.items()}; out = {m: float(np.mean(1 - ss[m] / ss['null'])) for m in sets}; return out, {m: (e**2).mean(0) for m, e in E.items()}, n

def delta_ci(err, a, b, seed=3):                             # participant bootstrap of cross-validated improvement b over a
    d = err[a] - err[b]; n0 = err['null']; rng = np.random.default_rng(seed); s = [d[i].sum() / n0[i].sum() for i in rng.integers(0, len(d), (5000, len(d)))]; return float(d.sum() / n0.sum()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def primary(T, R, y='pgf', feat='H', region='visual', cov=M3, cv=True, **kw):
    D = T.join(R[region]); D = D[np.isfinite(D[[y, feat] + M3].astype(float)).all(axis=1)] if cov is M3 else D; r = dict(y=y, feature=feat, region=region) | fit(D, y, feat, cov, **kw)
    if cv: s, err, _ = cvr2(D, y, dict(M1=M1, M2=M2, M3=M3, M4=M3 + [feat])); r |= {f'cvR2_{k}': v for k, v in s.items()}; r['dcvR2'], r['dcv_lo'], r['dcv_hi'] = delta_ci(err, 'M3', 'M4')
    return r

def frozen():
    f = json.load(open(STUDY / 'PLAN_FREEZE.json')); assert hashlib.sha256((STUDY / 'ANALYSIS_PLAN.md').read_bytes()).hexdigest() == f['plan_sha256'], 'plan changed'
    g = json.load(open(STUDY / 'tables/meg_gate.json')); return f, g

def specificity(T, R, feat, y='pgf', seed=4, nboot=4000):   # each control region with its own covariates; difference of partial r on the same bootstrap people
    base = T.join(R['visual']); ids = base.index[np.isfinite(base[[y, feat] + M3].astype(float)).all(axis=1)]; rows = []; rng = np.random.default_rng(seed); C = {}
    for k in ['visual'] + list(CTRL) + ['nonvisual_all']:
        D = T.join(R[k]).loc[ids, [y, feat] + M3].astype(float); C[k] = D
    ids = [i for i in ids if all(np.isfinite(C[k].loc[i]).all() for k in C)]
    A = {k: (D.loc[ids, y].to_numpy(), D.loc[ids, feat].to_numpy(), np.c_[np.ones(len(ids)), z(D.loc[ids, M3]).to_numpy()]) for k, D in C.items()}; I = rng.integers(0, len(ids), (nboot, len(ids))); B = {k: np.array([partial(a[i], b[i], c[i]) for i in I]) for k, (a, b, c) in A.items()}
    for k in A:
        d = B['visual'] - B[k]; Zj = np.c_[A['visual'][2], z(A[k][1][:, None])] if k != 'visual' else A['visual'][2]
        rows.append(dict(feature=feat, region=k, n=len(ids), partial_r=partial(*A[k]), lo=float(np.percentile(B[k], 2.5)), hi=float(np.percentile(B[k], 97.5)), visual_minus=partial(*A['visual']) - partial(*A[k]), diff_lo=float(np.percentile(d, 2.5)), diff_hi=float(np.percentile(d, 97.5)), visual_r_given_control_feature=partial(A['visual'][0], A['visual'][1], Zj)))
    return rows

if __name__ == '__main__':
    R = regions()
    if sys.argv[1] == 'sim':
        rng = np.random.default_rng(0); e = pd.read_csv(REL / 'W1_eligibility.csv'); ids = e[(e.status == 'eligible') & e.qmt_qc_pass].participant_id; res = {}
        for eff in (0., .2, .3, .4):
            P = []
            for it in range(150):
                o = pd.DataFrame(dict(head_move_p95_mm=rng.gamma(4, 1, len(ids)), n_long=rng.integers(40, 95, len(ids)).astype(float)), index=ids); T = table(o).join(R['visual']); T = T.iloc[rng.permutation(len(T))[:100]]
                Z = np.c_[np.ones(len(T)), z(T[M3]).to_numpy().astype(float)]; h = resid(T.H.to_numpy(), Z); h /= h.std(); y = 55 - 2.5 * z(T.age).to_numpy() + 4 * (eff * h + np.sqrt(1 - eff**2) * rng.standard_normal(len(T))); T['pgf'] = y
                f = fit(T, 'pgf', 'H', M3, nperm=500, nboot=2, seed=it); P.append([f['p_perm'], f['partial_r']])
            P = np.array(P); res[eff] = dict(rejection=float((P[:, 0] < .05).mean()), mean_r=float(P[:, 1].mean()))
        print(json.dumps(res)); (STUDY / 'tables/power_simulation.json').write_text(json.dumps(res, indent=1))
    else:
        import s06_run; s06_run.main(R)
