"""All frozen cross-modal analyses. Called by s05_link.py run."""
import json, numpy as np, pandas as pd, statsmodels.api as sm
from w1 import *
import s05_link as L
from s04_meg_gate import load
def main(R):
    f, g = L.frozen(); D = load(); D = D.drop(columns=['status', 'qmt_qc_pass']); D['log_amp'] = np.log(np.clip(D.amp_mean, 1, None)); T0_ = L.table(D); main_ = T0_[T0_.status == 'eligible']; A = main_[main_['class'] == 'clear']; out = {'gate_pass': g['gate_pass'], 'plan_sha256': f['plan_sha256']}; rows = []
    def add(tag, r): rows.append(dict(analysis=tag) | r); print(tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items() if k in ('feature', 'region', 'n', 'beta_per_sd', 'partial_r', 'r_lo', 'r_hi', 'p_perm', 'dcvR2')}, flush=True)
    P = L.primary(A, R); add('PRIMARY', P)
    for h in ('H_b0w', 'H_rc', 'H_rc_b0w', 'H_pvc'): add('variant', L.primary(A, R, feat=h))
    # nested model table on the primary participants
    Q = A.join(R['visual']); Q = Q[np.isfinite(Q[['pgf', 'H'] + L.M3].astype(float)).all(axis=1)]; mods = {'M0_age_sex': ['age', 'male'], 'M1': L.M1, 'M2': L.M2, 'M3': L.M3, 'M4': L.M3 + ['H'], 'M4_rc': L.M3 + ['H_rc'], 'M4_b0w': L.M3 + ['H_b0w']}
    cv, err, n = L.cvr2(Q, 'pgf', mods); nt = []; prev = None
    for k, c in mods.items():
        m = sm.OLS(Q.pgf.astype(float), sm.add_constant(L.z(Q[c].astype(float)))).fit(); r = dict(model=k, n=n, k=len(c), R2=m.rsquared, adjR2=m.rsquared_adj, AIC=m.aic, BIC=m.bic, cvR2=cv[k]); 
        if k != 'M0_age_sex': b = 'M3' if k.startswith('M4') else prev; r |= dict(zip(('dcv', 'dcv_lo', 'dcv_hi'), L.delta_ci(err, b, k))); r['vs'] = b
        nt.append(r); prev = k if not k.startswith('M4') else prev
        if k in ('M3', 'M4'): h = m.get_robustcov_results('HC3'); pd.DataFrame(dict(term=['const'] + c, beta_per_sd=m.params.to_numpy(), lo=h.conf_int()[:, 0], hi=h.conf_int()[:, 1], p_hc3=h.pvalues)).to_csv(STUDY / f'tables/coefficients_{k}.csv', index=False)
    pd.DataFrame(nt).to_csv(STUDY / 'tables/nested_models.csv', index=False)
    # covariate choice, cohort and outcome-definition sensitivity
    for nm, cov in dict(age_sex=['age', 'male'], age_sex_sigma=['age', 'male', 'sigma_rel'], M1=L.M1, M2_all_people=L.M2, no_age=[c for c in L.M3 if c != 'age'], M3_without_sigma=[c for c in L.M3 if c != 'sigma_rel']).items():
        for h in ('H', 'H_rc', 'H_b0w'): add(f'covariates:{nm}', L.primary(A, R, feat=h, cov=cov, cv=False) | {'cov': nm})
    for h in ('H', 'H_rc'):
        for y in ('argmax', 'cog', 'pgf_fixedwin', 'cog_fixedwin', 'log_amp'): add(f'outcome:{y}', L.primary(A, R, y=y, feat=h, cv=False))
        add('cohort:any_detected', L.primary(main_[main_['class'].isin(['clear', 'multiple', 'ambiguous'])], R, feat=h, cv=False)); add('cohort:dwi_unflagged', L.primary(A[A.dwi_flag.isna()], R, feat=h, cv=False)); add('cohort:official_coreg_auto', L.primary(A[~A.index.isin(['sub-19003', 'sub-23322', 'sub-24613', 'sub-33639', 'sub-62533', 'sub-74516', 'sub-77660', 'sub-88686', 'sub-89440', 'sub-95985'])], R, feat=h, cv=False)); add('cohort:reliable_halves', L.primary(A[(A.odd_pgf - A.even_pgf).abs() <= 4], R, feat=h, cv=False)); add('cohort:amplitude_all_main:log_amp', L.primary(main_, R, y='log_amp', feat=h, cv=False))
        for reg in ('V1_proxy', 'extrastriate'): add(f'region:{reg}', L.primary(A, R, feat=h, region=reg, cv=False))
    for x in ('high_b_curvature', 'S_2400', 'S_6000'): add('other_diffusion', L.primary(A, R, feat=x, cv=False))
    for x in ('BPF', 'R1', 'MD', 'FA', 'MK', 'thickness_label_mm', 'volume_mm3', 'age', 'male'): add('covariate_terms_in_M3', dict(feature=x, region='visual') | L.fit(Q, 'pgf', x, [c for c in L.M3 if c != x]))
    # influence
    Z = np.c_[np.ones(len(Q)), L.z(Q[L.M3].astype(float)).to_numpy()]; X = np.c_[L.z(Q[['H']].astype(float)).to_numpy(), Z]; m = sm.OLS(Q.pgf.to_numpy(float), X).fit(); db = np.abs(m.get_influence().dfbetas[:, 0]); keep = db < 2 / np.sqrt(len(Q)); add('influence:drop_large_dfbeta', L.primary(Q.loc[keep, A.columns], R, cv=False) | {'dropped': int((~keep).sum())})
    rb = sm.RLM(Q.pgf.to_numpy(float), X).fit(); out['robust_huber'] = dict(beta=float(rb.params[0]), lo=float(rb.conf_int()[0, 0]), hi=float(rb.conf_int()[0, 1]), p=float(rb.pvalues[0]))
    pd.concat([pd.DataFrame(L.specificity(A, R, h)) for h in ('H', 'H_rc', 'H_b0w')]).to_csv(STUDY / 'tables/regional_specificity.csv', index=False)
    B = pd.DataFrame(rows); B.to_csv(STUDY / 'tables/associations.csv', index=False); v = B[(B.analysis == 'variant')].set_index('feature'); sp = pd.read_csv(STUDY / 'tables/regional_specificity.csv'); sp = sp[(sp.feature == 'H') & (sp.region != 'visual')]
    s = np.sign(P['partial_r']); d = dict(primary_p=P['p_perm'] < .05, cv_gain=P['dcvR2'] > 0, floor_free=bool(np.sign(v.partial_r['H_rc']) == s and v.p_perm['H_rc'] < .05), stable=bool(np.sign(v.partial_r['H_b0w']) == s), loo_sign=bool(np.sign(P['loo_min']) == np.sign(P['loo_max'])), split_reliable=g['gate_pass']); out['criteria'] = {k: bool(x) for k, x in d.items()}; out['hypothesis_supported'] = bool(all(d.values())); out['regionally_specific'] = bool(((sp.diff_lo > 0) | (sp.diff_hi < 0)).all()); out['primary'] = P
    (STUDY / 'tables/results.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps({k: out[k] for k in ('criteria', 'hypothesis_supported', 'regionally_specific', 'robust_huber')}))
