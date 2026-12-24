"""Planned secondary analyses (spectroscopy, reduced-correction people, age control) and one post-hoc check (50 Hz mains bias, found in fig1 after the primary run)."""
import json, numpy as np, pandas as pd, statsmodels.api as sm
from w1 import *
import s05_link as L
from s04_meg_gate import load, rel
R = L.regions(); D = load(); D = D.drop(columns=['status', 'qmt_qc_pass']); D['log_amp'] = np.log(np.clip(D.amp_mean, 1, None))
for s in D.index:                                            # post hoc: bridge 47-53 Hz by a straight line, then take the maximum again
    z = np.load(PRIV / 'gamma' / f'{s}.npz'); F, y = z['F'], z['s'].copy(); g = (F > 47) & (F < 53); y[g] = np.interp(F[g], F[~g], y[~g]); k = (F >= 30) & (F <= 90); D.loc[s, 'pgf_bridge'] = F[k][y[k].argmax()]
T = L.table(D); E = T[T.status == 'eligible']; A = E[E['class'] == 'clear']; rows = []; out = {}
def add(tag, r): rows.append(dict(analysis=tag) | r); print(tag, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k in ('feature', 'y', 'n', 'beta_per_sd', 'partial_r', 'r_lo', 'r_hi', 'p_perm')}, flush=True)
kw = dict(nperm=5000, nboot=2000)
out['age_pgf'] = dict(n=len(A), r=float(np.corrcoef(A.age, A.pgf)[0, 1]), r_cog=float(np.corrcoef(A.age, A.cog)[0, 1]), hz_per_year=float(np.polyfit(A.age.astype(float), A.pgf.astype(float), 1)[0])); out['sex_mean_hz'] = {('male' if k else 'female'): float(v) for k, v in A.groupby('male').pgf.mean().items()}
for h in ('H', 'H_rc'):
    add('posthoc:50Hz_bridged', L.primary(A, R, y='pgf_bridge', feat=h, cv=False, **kw)); add('posthoc:peaks_45_55_removed', L.primary(A[(A.pgf < 45) | (A.pgf > 55)], R, feat=h, cv=False, **kw))
out['bridge_vs_pgf'] = dict(r=float(np.corrcoef(A.pgf, A.pgf_bridge)[0, 1]), moved_over_2Hz=int(((A.pgf - A.pgf_bridge).abs() > 2).sum()), in_50_52=int(A.pgf.between(50, 52).sum()), bridged_in_48_52=int(A.pgf_bridge.between(48, 52).sum()))
# reduced-correction people: predictors come from the reduced set and are never pooled
q = pd.read_parquet(REL / 'measurements_long.parquet'); out['sources'] = sorted(map(str, q.source.unique())); q = q[(q.source.astype(str).str.contains('reduced|motion', case=False)) & (q.gm_threshold == .7) & q.parcel.isin(VIS) & q.measurement.isin(['H', 'H_rc', 'H_b0w', 'sigma_rel', 'MD', 'FA'])]
r = q.groupby(['participant_id', 'measurement'], observed=True).value.mean().unstack(); C = T[(T.status == 'reduced_correction_sensitivity_only') & (T['class'] == 'clear')].join(r)
for h in ('H', 'H_rc', 'H_b0w'): add('reduced_correction_people', dict(feature=h, y='pgf') | L.fit(C, 'pgf', h, ['age', 'male', 'sigma_rel'], **kw))
# spectroscopy
M = pd.read_csv(PRIV / 'mrs_fits.csv').set_index('sub'); M['ok'] = (M.gaba_fiterr <= 15) & (M.cr_lw_hz <= 15); m = M[M.ok]; out['mrs'] = dict(n=len(M), n_pass=int(M.ok.sum()), median_fit_error=float(M.gaba_fiterr.median()), median_cr_width_hz=float(M.cr_lw_hz.median()), reliability={k: rel(m[f'odd_{k}'], m[f'even_{k}']) for k in ('gaba_cr', 'glx_cr', 'gaba_w', 'glx_w')})
out['mrs']['usable'] = {k: bool(M.ok.sum() >= 60 and v['spearman_brown'] >= .5) for k, v in out['mrs']['reliability'].items()}
G = A.join(m[['gaba_cr', 'glx_cr', 'gaba_w', 'glx_w']]); G2 = G.join(R['visual'][['H', 'H_rc']])
for k in ('gaba_cr', 'gaba_w', 'glx_cr', 'glx_w'):
    X = G.join(R['visual'][['sigma_rel', 'iso_dist_mm', 'csf_fraction']]); tag = 'mrs' if out['mrs']['usable'][k] else 'mrs_UNRELIABLE'; add(tag, dict(feature=k, y='pgf') | L.fit(X, 'pgf', k, L.M1, **kw)); add(tag, dict(feature=k, y='log_amp') | L.fit(X, 'log_amp', k, L.M1, **kw)); add(tag + ':no_covariates', dict(feature=k, y='pgf') | L.fit(X.assign(one=np.random.default_rng(0).normal(size=len(X))), 'pgf', k, ['one'], **kw))
for h in ('H', 'H_rc'):
    X = G.join(R['visual']); X = X[np.isfinite(X[['pgf', h, 'gaba_cr', 'gaba_w'] + L.M3].astype(float)).all(axis=1)]
    for t, c in (('without_gaba', L.M3), ('with_gaba_cr', L.M3 + ['gaba_cr']), ('with_gaba_w', L.M3 + ['gaba_w'])): add(f'H_{t}', dict(feature=h, y='pgf') | L.fit(X, 'pgf', h, c, **kw))
n = pd.read_csv(STUDY / 'tables/nested_models.csv').set_index('model'); out['bf01_bic_H'] = float(np.exp((n.BIC['M4'] - n.BIC['M3']) / 2)); out['bf01_bic_Hrc'] = float(np.exp((n.BIC['M4_rc'] - n.BIC['M3']) / 2))
pd.DataFrame(rows).to_csv(STUDY / 'tables/secondary.csv', index=False); (STUDY / 'tables/secondary.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
