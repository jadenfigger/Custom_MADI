"""Runs every analysis named in the plan and writes tables/*.csv (group-level) and the private person table."""
from s04_analysis import *
import warnings; warnings.filterwarnings('ignore', category=RuntimeWarning)
FAKE = len(sys.argv) > 1 and sys.argv[1] == 'fake'          # end-to-end code test on simulated outcomes, before the freeze
TAB = OUT/'fake_tables' if FAKE else STUDY/'tables'; TAB.mkdir(exist_ok=True)
if FAKE:
    import s04_analysis, s03_extract; r = np.random.default_rng(0); rows = []
    for s in MAIN + REDUCED:
        a = r.normal(0, 15)
        for c in CONDS:
            for h, nme, m in s03_extract.UNITS: q = 140 + a + r.normal(0, 8) + (15 if c == 'vis' and nme in VISUAL + ['VISUAL', 'V1'] else 0); k = dict(CBF=q*.4, OEF=.37+r.normal(0, .03), CMRO2=q, CBF_CVR=1.3+r.normal(0, .1), BOLD_CVR=.02+r.normal(0, .003), M=.1+r.normal(0, .01), MTT=1+r.normal(0, .1), shift=r.normal(), CaO2_flux=7+r.normal()*.3, CMRO2_gm50=q, CMRO2_pvc=q); rows.append(dict(participant_id=s, cond=c, hemisphere=h, region=nme, fov_coverage=.95, eff_vox=30., valid=.95, gm=.5+r.normal(0, .03), wm=.3, csf=.2+r.normal(0, .02), **k))
    D = pd.DataFrame(rows); OUT_P = OUT/'fake_tables'; q0 = pd.DataFrame({'keep': True}, index=MAIN); s04 = s04_analysis; cohort = lambda D, ids: (list(ids), pd.DataFrame({'keep': True}, index=ids))
else: D = pd.read_csv(OUT/'regional.csv'); OUT_P = OUT
W = pd.read_csv(R0/'predictors_wide_gm70.csv')
ids, why = cohort(D, MAIN); T = person_table(D, W, ids); dem = pd.read_csv(W0/'official/root_participants.tsv', sep='\t').set_index('participant_id'); T['age'] = pd.to_numeric(dem.age, errors='coerce'); T['male'] = (dem.sex.str.lower().str[0] == 'm').astype(float)
a = pd.read_csv(R0/'participants.csv').set_index('participant_id'); T['flag'] = a.dwi_flag.reindex(ids).notna() | a.sigma_default.reindex(ids).fillna(False).astype(bool); T['qmt'] = a.qmt_qc_pass.reindex(ids).astype(bool); T.loc[~T.qmt, [c for c in T if c.startswith('BPF')]] = np.nan
T.to_csv(OUT_P/'person_table.csv'); why.to_csv(OUT_P/'exclusions.csv'); n = len(ids); out = lambda r, f: pd.DataFrame(r).to_csv(TAB/f, index=False)
v = lambda k, reg='VISUAL', c='rest': T[f'{k}|{reg}|{c}']; delta = lambda k, reg: v(k, reg, 'vis') - v(k, reg); pct = lambda k, reg: 100*(v(k, reg, 'vis')/v(k, reg) - 1)
# descriptive
R = []
for k in ('CBF', 'OEF', 'CMRO2', 'CBF_CVR', 'BOLD_CVR', 'M', 'MTT', 'shift', 'CaO2_flux'):
    for reg in ('VISUAL', 'V1', 'CONTROL'):
        d, p = delta(k, reg), pct(k, reg); R.append(dict(measure=k, region=reg, n=n, rest_mean=v(k, reg).mean(), rest_sd=v(k, reg).std(), vis_mean=v(k, reg, 'vis').mean(), delta=d.mean(), delta_sd=d.std(), pct=p.mean(), pct_sd=p.std(), t=stats.ttest_1samp(d, 0)[0], p=stats.ttest_1samp(d, 0)[1], r_rest_vis=np.corrcoef(v(k, reg), v(k, reg, 'vis'))[0, 1]))
out(R, 'descriptives.csv')
d = pct('CMRO2', 'VISUAL') - pct('CMRO2', 'CONTROL'); c = pct('CBF', 'VISUAL') - pct('CBF', 'CONTROL'); out([dict(measure='CMRO2 pct visual minus control', mean=d.mean(), sd=d.std(), lo=d.mean()-stats.t.ppf(.975, n-1)*d.std()/n**.5, hi=d.mean()+stats.t.ppf(.975, n-1)*d.std()/n**.5, p=stats.ttest_1samp(d, 0)[1]), dict(measure='CBF pct visual minus control', mean=c.mean(), sd=c.std(), lo=c.mean()-stats.t.ppf(.975, n-1)*c.std()/n**.5, hi=c.mean()+stats.t.ppf(.975, n-1)*c.std()/n**.5, p=stats.ttest_1samp(c, 0)[1])], 'response_specific.csv')
# primary + companions
P = [dict(analysis='PRIMARY H', **primary(T)), dict(analysis='companion H_b0w', **primary(T, 'H_b0w')), dict(analysis='companion H_rc', **primary(T, 'H_rc')), dict(analysis='companion H + sigma_rel', **primary(T, extra=[T['sigma_rel|VISUAL']])), dict(analysis='companion H_rc + sigma_rel', **primary(T, 'H_rc', extra=[T['sigma_rel|VISUAL']])), dict(analysis='companion H + control response', **primary(T, extra=[delta('CMRO2', 'CONTROL')])), dict(analysis='sigma_rel alone', **primary(T, 'sigma_rel'))]
P += [dict(analysis='V1 H', **primary(T, reg='V1')), dict(analysis='V1 H_rc', **primary(T, 'H_rc', reg='V1')), dict(analysis='outcome GM>=0.5', **model(v('CMRO2_gm50', c='vis'), T['H|VISUAL'], [v('CMRO2_gm50')])), dict(analysis='outcome pure-GM regression', **model(v('CMRO2_pvc', c='vis'), T['H|VISUAL'], [v('CMRO2_pvc')]))]
P += [dict(analysis='absolute change ~ H (unadjusted)', **model(delta('CMRO2', 'VISUAL'), T['H|VISUAL'])), dict(analysis='percent change ~ H (unadjusted)', **model(pct('CMRO2', 'VISUAL'), T['H|VISUAL'])), dict(analysis='log ratio ~ H + log baseline', **model(np.log(v('CMRO2', c='vis')/v('CMRO2')), T['H|VISUAL'], [np.log(v('CMRO2'))]))]
hmax = T['H|VISUAL'].idxmax(); S = lambda m: T[m]
for nm, m in (('excluding extreme H', T.index != hmax), ('excluding W0-flagged', ~T.flag)): P.append(dict(analysis=nm, **primary(S(m)))); P.append(dict(analysis=nm + ' (H_rc)', **primary(S(m), 'H_rc')))
rk = lambda x: stats.rankdata(x); P.append(dict(analysis='Spearman partial', **model(rk(v('CMRO2', c='vis')), rk(T['H|VISUAL']), [rk(v('CMRO2'))])))
hb = sm.RLM(v('CMRO2', c='vis').to_numpy(), design(v('CMRO2'), z(T['H|VISUAL'])), M=sm.robust.norms.HuberT()).fit(); P.append(dict(analysis='Huber', n=n, slope_per_sd=hb.params[-1], slope_lo=hb.conf_int()[-1][0], slope_hi=hb.conf_int()[-1][1], p_param=hb.pvalues[-1]))
Dz = D if FAKE else pd.read_csv(OUT/'regional_zshift.csv'); Tz = person_table(Dz, W, ids); P += [dict(analysis=f'maps shifted to best CBF alignment ({h})', **primary(Tz, h)) for h in ('H', 'H_rc')]
red = [i for i in cohort(D, REDUCED)[0]]; Wl = pd.read_parquet(R0/'measurements_long.parquet', filters=[('participant_id', 'in', red), ('gm_threshold', '==', .7), ('measurement', '==', 'H')]) if red else None
if red:
    Tr = person_table(D, W, red); h = Wl[Wl.parcel.isin(VISUAL) & ~Wl.source.str.contains('official')].groupby('participant_id').value.mean() - .028     # W0 measured bias of the reduced correction
    U = pd.concat([T[['CMRO2|VISUAL|rest', 'CMRO2|VISUAL|vis', 'H|VISUAL']], Tr[['CMRO2|VISUAL|rest', 'CMRO2|VISUAL|vis']].assign(**{'H|VISUAL': h})]); P.append(dict(analysis='adding reduced-correction people', **primary(U)))
out(P, 'primary_and_sensitivity.csv')
# influence
L = [dict(left_out=k, **primary(T.drop(i), nboot=0, nperm=2000), rc_p=primary(T.drop(i), 'H_rc', nboot=0, nperm=2000)['p_perm']) for k, i in enumerate(ids)]; m = sm.OLS(v('CMRO2', c='vis').to_numpy(), design(v('CMRO2'), z(T['H|VISUAL']))).fit(); ck = m.get_influence().cooks_distance[0]
for r, c in zip(L, ck): r['cooks'] = c
out(L, 'influence_loo.csv')
# measurement error and limits
N, tgt = noise(D, ids); q = N.median(); vd = delta('CMRO2', 'VISUAL').var(); vr = v('CMRO2').var(); rel_b = 1 - (q.var_delta/2)/vr; rel_d = 1 - q.var_delta/vd; resid_v = np.var(resid(v('CMRO2', c='vis').to_numpy(), design(v('CMRO2'))), ddof=2); lr = W[W.participant_id.isin(ids) & W.in_visual].groupby(['participant_id', 'hemisphere']).H.mean().unstack(); rh = lr.corr().iloc[0, 1]; relh = 2*rh/(1+rh); rm = detectable(n, 3)
out([dict(quantity='matched control volume (voxels)', value=tgt), dict(quantity='run-to-run SD of change, matched control sets', value=q.var_delta**.5), dict(quantity='same, sets 2.5%', value=N.var_delta.quantile(.025)**.5), dict(quantity='same, sets 97.5%', value=N.var_delta.quantile(.975)**.5), dict(quantity='SD of visual change', value=vd**.5), dict(quantity='reliability of baseline', value=rel_b), dict(quantity='reliability of visual change (1 - noise/total)', value=rel_d), dict(quantity='share of matched control sets with larger change variance than visual', value=(N.var_delta > vd).mean()), dict(quantity='left-right reliability of H (Spearman-Brown, includes shared noise)', value=relh), dict(quantity='residual SD of primary model without H', value=resid_v**.5), dict(quantity='detectable partial r, 80% power', value=rm), dict(quantity='detectable slope per SD H', value=rm*resid_v**.5), dict(quantity='detectable slope as % of baseline CMRO2', value=100*rm*resid_v**.5/v('CMRO2').mean()), *[dict(quantity=f'primary slope, baseline reliability {x:.2f}', value=eiv(T, x)) for x in sorted({1., .9, .8, .7, .6, round(float(rel_b), 2)})]], 'measurement_error.csv')
# secondary 3, 5, 6
R = []; X0 = design(v('CMRO2')); y = v('CMRO2', c='vis').to_numpy(); hz = z(T['H|VISUAL'].to_numpy()); R.append(dict(covariate='none', n=n, H_partial_r=primary(T, nperm=0, nboot=0)['partial_r'], H_p=primary(T, nboot=0)['p_perm'], loo_r2_adding_H=loo_r2(y, X0, design(v('CMRO2'), hz))))
for k in ('BPF', 'thickness_label_mm', 'MD', 'FA', 'MK', 'csf_fraction', 'iso_dist_mm', 'age', 'male'):
    x = T[k if k in T else k+'|VISUAL']; g = x.notna(); S1 = T[g]; o = model(S1['CMRO2|VISUAL|vis'], S1['H|VISUAL'], [S1['CMRO2|VISUAL|rest'], x[g]], nboot=0); e = model(S1['CMRO2|VISUAL|vis'], x[g], [S1['CMRO2|VISUAL|rest']], nboot=0); A = design(S1['CMRO2|VISUAL|rest'], x[g]); R.append(dict(covariate=k, n=o['n'], H_partial_r=o['partial_r'], H_p=o['p_perm'], covariate_alone_r=e['partial_r'], covariate_alone_p=e['p_perm'], loo_r2_adding_H=loo_r2(S1['CMRO2|VISUAL|vis'].to_numpy(), A, np.column_stack([A, z(S1['H|VISUAL'])])), loo_r2_adding_covariate=loo_r2(S1['CMRO2|VISUAL|vis'].to_numpy(), design(S1['CMRO2|VISUAL|rest']), A)))
R = pd.DataFrame(R); R['H_q'] = bh(R.H_p); m = R.covariate_alone_p.notna(); R.loc[m, 'covariate_alone_q'] = bh(R.covariate_alone_p[m]); out(R, 'incremental.csv')
R = [dict(family='CBF/OEF', test=f'visual {k} ~ rest {k} + H', **primary(T, out=k)) for k in ('CBF', 'OEF')] + [dict(family='CBF/OEF', test=f'visual {k} ~ rest {k} + H_rc', **primary(T, 'H_rc', out=k)) for k in ('CBF', 'OEF')]
R += [dict(family='specificity', test='control CMRO2 response ~ visual H', **primary(T, reg='CONTROL', hreg='VISUAL')), dict(family='specificity', test='visual CMRO2 response ~ control H', **primary(T, hreg='CONTROL')), dict(family='specificity', test='control CMRO2 response ~ control H', **primary(T, reg='CONTROL')), dict(family='specificity', test='visual CMRO2 response ~ visual H + control response', **primary(T, extra=[delta('CMRO2', 'CONTROL')]))]
for k in ('CBF', 'CBF_CVR', 'BOLD_CVR', 'M', 'MTT', 'shift', 'CaO2_flux'): R += [dict(family='vascular: added to primary', test=f'H given baseline {k}', **primary(T, extra=[v(k)])), dict(family='vascular: predicted by H', test=f'baseline {k} ~ H', **model(v(k), T['H|VISUAL'])), dict(family='vascular: predicts response', test=f'baseline {k} -> CMRO2 response', **model(v('CMRO2', c='vis'), v(k), [v('CMRO2')]))]
R += [dict(family='vascular: predicts response', test=f'change in {k} -> CMRO2 response', **model(v('CMRO2', c='vis'), delta(k, 'VISUAL'), [v('CMRO2')])) for k in ('CBF', 'OEF', 'CBF_CVR', 'BOLD_CVR', 'shift')]
R = pd.DataFrame(R); R['q'] = R.groupby('family').p_perm.transform(lambda p: bh(p.to_numpy())); out(R, 'secondary_people.csv')
# secondary 2: resting, across people within bilateral regions
dd = D[D.participant_id.isin(ids) & (D.hemisphere != 'B') & (D.cond == 'rest') & (D.fov_coverage >= .7) & (D.valid >= .7)]; w = W[W.participant_id.isin(ids) & (W.parcel_qc == 'pass')].rename(columns={'parcel': 'region'}); J = dd.merge(w, on=['participant_id', 'hemisphere', 'region']); R = []; B = J.groupby(['region', 'participant_id'])[['CMRO2', 'CBF', 'OEF', 'H', 'H_rc', 'H_b0w', 'sigma_rel', 'MD', 'gm']].mean()
for reg, g in B.groupby(level=0):
    if len(g) < 20: continue
    for o_ in ('CMRO2', 'CBF', 'OEF'):
        for h in ('H', 'H_rc', 'H_b0w'): R.append(dict(region=reg, outcome=o_, predictor=h, **model(g[o_], g[h], [g.gm], nperm=5000, nboot=0)))
R = pd.DataFrame(R); R['q'] = R.groupby(['outcome', 'predictor']).p_perm.transform(lambda p: bh(p.to_numpy())); out(R, 'rest_within_region.csv')
o = []; 
for reg in ('VISUAL', 'CONTROL'):
    for h in ('H', 'H_rc', 'MD', 'BPF'): o += [dict(region=reg, outcome=k, predictor=h, **model(v(k, reg), T[f'{h}|{reg}'], [v('gm', reg)])) for k in ('CMRO2', 'CBF', 'OEF')]
o = pd.DataFrame(o); o['q'] = bh(o.p_perm); out(o, 'rest_people_composites.csv')
# secondary 1: resting, across regions
J['key'] = J.hemisphere + '_' + J.region; cnt = J.key.value_counts(); keys = sorted(cnt[cnt >= .8*n].index); J = J[J.key.isin(keys)]; preds = ['H', 'H_rc', 'H_b0w', 'MD', 'FA', 'MK', 'BPF', 'sigma_rel', 'thickness_label_mm']; cov = ['gm', 'csf', 'thickness_label_mm', 'BPF', 'sigma_rel', 'iso_dist_mm']; GM = J.groupby('key')[list(dict.fromkeys(['CMRO2', 'CBF', 'OEF', *preds, *cov]))].mean().loc[keys]; sp = spins(ids, [tuple(k.split('_', 1)) for k in keys]); np.savez(OUT_P/'spins.npz', sp=sp, keys=keys); R = []
for o_ in ('CMRO2', 'CBF', 'OEF'):
    for x in preds:
        for adj in (False, True):
            C = [c for c in cov if c != x] if adj else []; f = []
            for i, g in J.groupby('participant_id'):
                g = g.dropna(subset=[o_, x, *C]); 
                if len(g) < 30: continue
                A = design(*[g[c] for c in C]) if C else np.ones((len(g), 1)); f.append(np.arctanh(np.corrcoef(resid(g[o_].to_numpy(), A), resid(g[x].to_numpy(), A))[0, 1]))
            f = np.array(f); A = design(*[z(GM[c]) for c in C]) if C else np.ones((len(GM), 1)); yy, xx = resid(GM[o_].to_numpy(), A), resid(GM[x].to_numpy(), A); r0 = np.corrcoef(yy, xx)[0, 1]; nul = np.array([np.corrcoef(resid(GM[o_].to_numpy()[s], A), xx)[0, 1] for s in sp]); se = f.std(ddof=1)/len(f)**.5; tc = stats.t.ppf(.975, len(f)-1)
            R.append(dict(outcome=o_, predictor=x, adjusted=adj, n_people=len(f), n_regions=len(keys), mean_r=np.tanh(f.mean()), lo=np.tanh(f.mean()-tc*se), hi=np.tanh(f.mean()+tc*se), p_people=stats.ttest_1samp(f, 0)[1], group_map_r=r0, p_spin=(1 + (abs(nul) >= abs(r0)).sum())/(1+len(nul))))
R = pd.DataFrame(R); g = R.groupby(['outcome', 'adjusted']); R['q_people'] = g.p_people.transform(lambda p: bh(p.to_numpy())); R['q_spin'] = g.p_spin.transform(lambda p: bh(p.to_numpy())); out(R, 'rest_across_regions.csv'); GM.to_csv(TAB/'group_region_means.csv')
# across-region response: is the evoked change larger where H differs? (specificity map)
E = D[D.participant_id.isin(ids) & (D.hemisphere != 'B')].pivot_table(index=['hemisphere', 'region', 'participant_id'], columns='cond', values=['CMRO2', 'CBF', 'OEF']); M = pd.DataFrame({k: (100*(E[(k, 'vis')]/E[(k, 'rest')] - 1)) for k in ('CMRO2', 'CBF', 'OEF')}).replace([np.inf, -np.inf], np.nan).groupby(level=[0, 1]).agg(['mean', 'std', 'count']); M.columns = ['_'.join(c) for c in M]; M.to_csv(TAB/'response_by_region.csv')
print(why[~why.keep]); print('n', n)
