"""Frozen control analyses. usage: s06_controls.py versions|covariates|cohorts|parcellation|exceptions|physiology"""
import sys, time
from s05_analysis import *
KEY = ['H', 'H_b0w', 'H_rc', 'MD', 'BPF']
def both(D, sp, tag, yv=Y0, extra=(), w=None, Dq=None, np_=2000, keys=KEY):
    rows = []; t = gmap(D.X[yv])
    for c in keys:
        d = Dq if (c == 'BPF' and Dq is not None) else D
        if c not in d.X or np.isfinite(d.X[c]).mean() < .5: continue
        if sp is not None: a = sp.test(t, gmap(d.X[c])[:, None], None); A_ = dict(A_r=float(a['r'][0]), A_p_spin=float(a['p_spin'][0]), A_p_moran=float(a['p_moran'][0]))
        else: A_ = dict(A_r=float(np.corrcoef(rk(t), rk(gmap(d.X[c])))[0, 1]))
        b, _ = idio(d.X[yv], d.X[c], [d.X[k] for k in NUI if k in d.X and k != c]+[d.X[k] for k in extra], n_perm=np_, n_boot=500, w=None if w is None else w(d)); u, x, s_ = (additive(d.X[k])[0] for k in (yv, c, 'sigma_rel')); p, _ = person(u, x, d.pc('age', 'male', 'fd_mean')+[s_], n_perm=2000, n_boot=200); rows.append(dict(check=tag, predictor=c, n=len(d.ids), n_parcels=len(t), **A_, B_r=b['r'], B_lo=b['lo'], B_hi=b['hi'], B_p=b['p'], P_r=p['r'], P_p=p['p']))
    return rows
def sub(D, ids, **k): return Data(ids=set(ids), **k)
SP = lambda D, n=2000: Spatial(D.sph, D.mid, D.hemi, D.lobe, n=n)
def versions():
    D, Dq = Data(), Data(qmt=True); sp = SP(D); R = []
    for v in ('cbf_pvc', 'cbf_raw50', 'cbf_raw30', 'cbf_raw70', 'cbf_gtm', 'cbf_m0glob', 'cbf_raw50_header'): R += both(D, sp, v, v, Dq=Dq)
    return R
def covariates():
    D, Dq = Data(), Data(qmt=True); sp = SP(D); R = []; T = {'ATT: spatial CoV': ('scov',), 'ATT: negative share': ('neg_frac',), 'slice delay': ('pld_mean',), 'M0 level (dropout)': ('m0_rel',), 'distortion': ('shift_abs',), 'ASL standard error': ('lnse',), 'MD+FA+MK': tuple(CONV), 'all quality': ('scov', 'neg_frac', 'pld_mean', 'm0_rel', 'shift_abs', 'lnse')}
    for d in (D, Dq): d.X['lnse'] = np.log(d.X['se_pvc']/np.exp(d.X[Y0]))
    t = gmap(D.X[Y0])
    for nm, ex in T.items():
        r = both(D, None, nm, extra=ex, Dq=Dq); Z = np.column_stack([gmap(D.X[k]) for k in ex])
        for q in r: a = sp.test(t, gmap((Dq if q['predictor'] == 'BPF' else D).X[q['predictor']])[:, None], Z) if q['predictor'] not in ex else None; q.update(A_r=float(a['r'][0]), A_p_spin=float(a['p_spin'][0]), A_p_moran=float(a['p_moran'][0])) if a else q.update(A_r=np.nan)
        R += [q for q in r if q['predictor'] not in ex]
    R += both(D, None, 'inverse-variance weights', w=lambda d: np.clip(np.exp(-2*np.nan_to_num(d.X['lnse'], nan=5)), 0, np.nanpercentile(np.exp(-2*d.X['lnse']), 95)), Dq=Dq)
    sc = gmap(D.X['lnse']); good = np.flatnonzero(sc <= np.quantile(sc, .75)); DD = Data()
    for a in ('keys', 'hemi', 'mid', 'lobe', 'sph'): setattr(DD, a, getattr(DD, a)[good])
    DD.X = {k: v[:, good] for k, v in DD.X.items()}; R += both(DD, SP(DD), 'best 75% parcels by ASL quality', keys=KEY[:4]); return R
def cohorts():
    D = Data(); q, ids = D.q, np.array(D.ids); R = []
    ad = pd.read_csv(REL/'participants.csv').set_index('participant_id').reindex(ids); C_ = {'low-motion half': ids[q.fd_mean <= q.fd_mean.median()], 'W0 strict QC': ids[(ad.dwi_qc_pass_original_rule == True)&ad.dwi_flag.isna()], 'alignment shift <= 3 mm': ids[q.align_shift_mm <= 3], 'male': ids[D.demo.male == 1], 'female': ids[D.demo.male == 0]}
    for k, i in C_.items(): d = sub(D, i); R += both(d, SP(d, 1000), k, Dq=sub(D, i, qmt=True), np_=2000)
    D.X = {k: np.where(np.abs(np.nan_to_num(D.X['H_unstable_shift'])) > .02, np.nan, v) for k, v in D.X.items()}; R += both(D, SP(D, 1000), 'unstable H cells removed', keys=KEY[:4])
    d = Data(status='reduced_correction_sensitivity_only'); R += both(d, SP(d, 1000), 'SEPARATE SAMPLE: reduced correction'); return R
def parcellation():
    R = []; d = Data(parc='DKT_LR'); R += both(d, None, 'DKT left-right mean', Dq=Data(parc='DKT_LR', qmt=True)); s = Data(parc='SCH'); sq = Data(parc='SCH', qmt=True); u = s.mid.copy(); v = u.copy(); v[s.hemi == 'R', 0] *= -1; c = np.array([v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()]); w = v-c+np.array([-0., 0, 0]); w[s.hemi == 'R', 0] *= -1; s.sph = w; s.lobe = np.repeat('all', len(s.keys)); from c3lib import spin_perms as spn
    class P(Spatial):
        def test(z_, t, X, Z=None): o, p, pf = null_test(rk(t), np.column_stack([rk(x) for x in X.T]), None, z_.perms); _, q, qf = null_test(rk(t), np.column_stack([rk(x) for x in X.T]), None, z_.perms, z_.V, 1); return dict(r=o, p_spin=p, p_moran=q)
    sp = P(s.sph, s.mid, s.hemi, s.lobe, n=1000); m = lambda D: [D.X.setdefault('thickness_label_mm', D.X['csf_fraction'])]; m(s); m(sq); R += both(s, sp, 'Schaefer-200', keys=['H', 'H_b0w', 'MD']); R += both(sq, None, 'Schaefer-200', keys=['BPF']); R += both(s, sp, 'Schaefer-200 raw50', 'cbf_raw50', keys=['H', 'H_b0w', 'MD']); return R
def exceptions():
    D = Data(); t0 = gmap(D.X[Y0]); rng = np.random.default_rng(4); n = len(D.ids); B = rng.integers(0, n, (1000, n)); f = lambda y, x: y-np.polyval(np.polyfit(x, y, 1), x); Z = lambda r: (r-np.median(r))/(1.4826*np.median(np.abs(r-np.median(r)))); out = {'parcel': D.keys, 'lobe': D.lobe, 'rel_cbf_pct': 100*(np.exp(t0-t0.mean())-1)}; A3 = np.column_stack([np.ones(len(t0)), *[gmap(D.X[c]) for c in ('H', 'thickness_label_mm', 'asl_gm', 'MD')]])
    for c in ('H', 'H_rc'):
        x = gmap(D.X[c]); r = f(t0, x); out[f'resid_{c}'] = r; out[f'z_{c}'] = Z(r); bs = np.array([f(np.nanmean(D.X[Y0][b]-np.nanmean(D.X[Y0][b], 1, keepdims=True), 0), np.nanmean(D.X[c][b]-np.nanmean(D.X[c][b], 1, keepdims=True), 0)) for b in B]); out[f'sign_stable_{c}'] = (np.sign(bs) == np.sign(r)).mean(0)
        for v in ('cbf_raw50', 'cbf_gtm'): out[f'z_{c}_{v}'] = Z(f(gmap(D.X[v]), x))
    out['z_multi'] = Z(t0-A3@np.linalg.lstsq(A3, t0, rcond=None)[0]); d = pd.DataFrame(out)
    for k in ('asl_csf', 'asl_gm', 'scov', 'm0_rel', 'shift_abs', 'neg_frac'): d[k] = gmap(D.X[k])
    d['exception'] = (d.z_H.abs() > 2)&(d.sign_stable_H >= .95)&(np.sign(d.z_H) == np.sign(d.z_H_cbf_raw50))&(np.sign(d.z_H) == np.sign(d.z_H_cbf_gtm)); d.sort_values('z_H').to_csv(TAB/'exceptions.csv', index=False); return None
def physiology():
    D = Data(); y = D.q.gm_cbf_raw50; y = np.log(y.to_numpy(float)); hp = {c: additive(D.X[c])[0] for c in HV+['MD', 'sigma_rel', 'thickness_label_mm', 'asl_gm']}; u = additive(D.X[Y0])[0]; L = D.phys; R = []; av = {'age': D.demo.age, 'male': D.demo.male, 'bmi': D.demo.bmi, 'map': D.demo['map'], 'hour': D.q.hour, 'hct': L.hct, 'T1b': L.T1b, 'Yv': L.Yv, 'Yv_h42': L.Yv_h42, 'scov_gm': D.q.scov_gm, 'fd_mean': D.q.fd_mean, 'smoking': D.demo.smoking}
    for k, v in av.items(): v = v.to_numpy(float); g = np.isfinite(v); cv_ = [] if k in ('age', 'male') else [D.demo.age.to_numpy()[g], D.demo.male.to_numpy()[g]]; r, _ = person(u[g], v[g], cv_, n_boot=500); R.append(dict(check='global CBF ~ '+k+('' if not cv_ else ' | age, sex'), **r))
    t1 = np.where(np.isfinite(L.T1b), L.T1b, np.nanmedian(L.T1b)); pm = D.q.slice_time_max.to_numpy()/2+PLD0; k = lambda T: np.exp(pm/T)/(T*(1-np.exp(-LD/T))); u1 = u+np.log(k(t1)/k(T1B)); base = D.pc('age', 'male', 'fd_mean')
    for c in HV+['MD']:
        for nm, uu, ex in (('individual blood T1', u1, [hp['sigma_rel']]), ('+ MAP, BMI, hour, hct', u, [hp['sigma_rel'], *D.pc('map', 'bmi', 'hour', 'hct')]), ('+ tissue', u, [hp['sigma_rel'], hp['thickness_label_mm'], hp['asl_gm']])): r, _ = person(uu, hp[c], base+ex, n_boot=500); R.append(dict(check=f'person-wide {c}: {nm}', **r))
    pd.DataFrame(R).to_csv(TAB/'physiology.csv', index=False); return None
if __name__ == '__main__':
    t = time.time(); k = sys.argv[1]; R = globals()[k]()
    if R is not None: pd.DataFrame(R).to_csv(TAB/f'control_{k}.csv', index=False)
    print(k, 'done', round(time.time()-t), 's')
