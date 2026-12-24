"""Frozen primary analyses A, B, C. usage: s05_analysis.py A|B|C|S  (parts can run in parallel). S = scale comparison."""
import sys, json, time
from w2data import *
NUI = ['sigma_rel', 'thickness_label_mm', 'asl_gm', 'asl_csf', 'iso_dist_mm']; HV = ['H', 'H_b0w', 'H_rc']; CONV = ['MD', 'FA', 'MK']; SEC = ['high_b_curvature', 'S_2400', 'S_6000']; OTH = ['BPF', 'R1', 'thickness_label_mm', 'curvature_label', 'sigma_rel', 'asl_gm', 'csf_fraction']; ARCH = ['t1wt2w', 'bb_L4_frac', 'bb_stain_mean_raw', 'fc_g1', 'thickness', 'curv']
Y0 = 'cbf_pvc'
def nui(D, x, extra=()): return [D.X[c] for c in [*NUI, *extra] if c != x]
def gmap(M): return additive(M)[1]
def part_A():
    D = Data(); Dq = Data(qmt=True); sp = Spatial(D.sph, D.mid, D.hemi, D.lobe); t = gmap(D.X[Y0]); G = {c: gmap((Dq if c in ('BPF', 'R1') else D).X[c]) for c in dict.fromkeys(HV+CONV+SEC+OTH+['asl_csf', 'iso_dist_mm'])}; assert (D.keys == Dq.keys).all(); G.update({'arch_'+c: D.ref[c].to_numpy() for c in ARCH}); rows = []
    adj = {'none': None, 'geom': ['thickness_label_mm', 'curvature_label'], 'geom+gm': ['thickness_label_mm', 'curvature_label', 'asl_gm', 'asl_csf'], 'geom+gm+conv+myelin': ['thickness_label_mm', 'curvature_label', 'asl_gm', 'asl_csf', 'MD', 'FA', 'MK', 'BPF'], 'sigma': ['sigma_rel', 'iso_dist_mm']}
    rng = np.random.default_rng(1); B = rng.integers(0, len(D.ids), (1000, len(D.ids))); bt = [np.nanmean(D.X[Y0][b]-np.nanmean(D.X[Y0][b], 1, keepdims=True), 0) for b in B]
    for a, z in adj.items():
        for fam, cols in (('primary', ['H']), ('robust', HV[1:]), ('secondary', [c for c in CONV+SEC+OTH+['arch_'+k for k in ARCH] if z is None or c not in z])):
            Z = None if z is None else np.column_stack([G[c] for c in z]); r = sp.test(t, np.column_stack([G[c] for c in cols]), Z)
            for i, c in enumerate(cols):
                ci = [np.nan]*2
                if not c.startswith('arch_') and c not in ('BPF', 'R1'): V = D.X[c]; bx = [np.nanmean(V[b]-np.nanmean(V[b], 1, keepdims=True), 0) for b in B]; bs = [pcorr(rk(u), rk(v), None if Z is None else np.column_stack([rk(q) for q in Z.T]))[0] for u, v in zip(bt, bx)]; ci = np.percentile(bs, [2.5, 97.5])
                rows.append(dict(adjust=a, family=fam, predictor=c, n_people=len(D.ids), n_parcels=len(t), ci_lo=ci[0], ci_hi=ci[1], **{k: float(v[i]) for k, v in r.items()}))
    R = pd.DataFrame(rows); R['support_p01_both'] = (R[['p_spin', 'p_moran']].max(1) < .01); R.to_csv(TAB/'A_regional.csv', index=False); m = pd.DataFrame(dict(parcel=D.keys, lobe=D.lobe, rel_ln_cbf=t-t.mean(), cbf_geomean=np.exp(t), sem_people=np.nanstd(D.X[Y0]-additive(D.X[Y0])[0][:, None], 0)/np.sqrt(len(D.ids)), **G)); m.to_csv(TAB/'A_group_maps.csv', index=False)
def part_B():
    D = Data(); Dq = Data(qmt=True); rows = []
    for c in HV+CONV+SEC+['BPF', 'R1', 'thickness_label_mm', 'curvature_label', 'sigma_rel', 'asl_gm', 'csf_fraction']:
        d = Dq if c in ('BPF', 'R1') else D; Y = d.X[Y0]
        for nm, cv_ in (('unadjusted', []), ('adjusted', nui(d, c))): r, _ = idio(Y, d.X[c], cv_); rows.append(dict(level='idiosyncratic', model=nm, predictor=c, **r))
        u, x = additive(Y)[0], additive(d.X[c])[0]; s_ = additive(d.X['sigma_rel'])[0]; pc = d.pc('age', 'male', 'fd_mean')
        for nm, cv_ in (('unadjusted', []), ('age_sex', pc[:2]), ('adjusted', pc+([s_] if c != 'sigma_rel' else []))): r, _ = person(u, x, cv_); rows.append(dict(level='person', model=nm, predictor=c, **r))
    pd.DataFrame(rows).to_csv(TAB/'B_individual.csv', index=False); out = []
    for c in HV+CONV+['BPF']:
        d = Dq if c == 'BPF' else D; Y = d.X[Y0]; u = additive(Y)[0]; pc = d.pc('age', 'male')
        for nm, C_ in (('no_global', pc), ('global', pc+[u])): r, p, pf = parcelwise(Y, d.X[c], C_, [d.X[k] for k in ('sigma_rel', 'thickness_label_mm', 'asl_gm') if k != c]); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]; out.append(pd.DataFrame(dict(predictor=c, model=nm, parcel=d.keys, r=r, p=p, p_fwe=pf, q_fdr=q)))
    pd.concat(out).to_csv(TAB/'B_parcelwise.csv', index=False)
    Yi = D.X; h = lambda a, b: float(np.corrcoef(zc(additive(Yi[a])[2]).ravel(), zc(additive(Yi[b])[2]).ravel())[0, 1]); r12 = h('cbf_pvc_half1', 'cbf_pvc_half2'); LR = [(np.flatnonzero(D.keys == 'L_'+k[2:])[0], np.flatnonzero(D.keys == k)[0]) for k in D.keys if k[0] == 'R' and 'L_'+k[2:] in D.keys]; e = {c: additive(Yi[c])[2] for c in ('cbf_pvc', 'H', 'H_b0w', 'H_rc', 'MD', 'thickness_label_mm')}
    v = Yi[Y0]; u, a, ee = additive(v); json.dump(dict(split_half_idio=r12, spearman_brown=2*r12/(1+r12), odd_even_idio=h('cbf_pvc_odd', 'cbf_pvc_even'), person_half=float(np.corrcoef(additive(Yi['cbf_pvc_half1'])[0], additive(Yi['cbf_pvc_half2'])[0])[0, 1]), homologue_r={c: float(np.median([np.corrcoef(x[:, i], x[:, j])[0, 1] for i, j in LR])) for c, x in e.items()}, variance_share=dict(person=float(u.var()/(u.var()+a.var()+ee.var())), region=float(a.var()/(u.var()+a.var()+ee.var())), idiosyncratic=float(ee.var()/(u.var()+a.var()+ee.var()))), sd_person_ln=float(u.std()), sd_region_ln=float(a.std()), sd_idio_ln=float(ee.std()), valid_frac=D.valid_frac, dropped=D.dropped, n=len(D.ids)), open(TAB/'B_variance_reliability.json', 'w'), indent=1)
def part_S():
    D = Data(qmt=True); n = len(D.ids); rng = np.random.default_rng(3); B = rng.integers(0, n, (1000, n)); rows = []
    for c in HV+CONV+SEC+['BPF', 'R1', 'thickness_label_mm', 'sigma_rel']:
        def three(b): Y, V = D.X[Y0][b], D.X[c][b]; (u, a, e), (p, q, f) = additive(Y, 15), additive(V, 15); return np.corrcoef(rk(a), rk(q))[0, 1], np.corrcoef(u, p)[0, 1], np.corrcoef(zc(e).ravel(), zc(f).ravel())[0, 1]
        o = three(np.arange(n)); bs = np.array([three(b) for b in B]); rows.append(dict(predictor=c, **{f'{k}{s}': v for k, i in (('regional', 0), ('person', 1), ('idio', 2)) for s, v in (('', o[i]), ('_lo', np.percentile(bs[:, i], 2.5)), ('_hi', np.percentile(bs[:, i], 97.5)))}, diff_reg_idio_lo=np.percentile(bs[:, 0]-bs[:, 2], 2.5), diff_reg_idio_hi=np.percentile(bs[:, 0]-bs[:, 2], 97.5)))
    pd.DataFrame(rows).to_csv(TAB/'S_scale_comparison.csv', index=False)
BASE = CONV+['asl_gm', 'asl_csf', 'csf_fraction', 'thickness_label_mm', 'BPF', 'sigma_rel', 'iso_dist_mm']
def part_C(which=None):
    D = Data(qmt=True); Y = D.X[Y0]; AS = np.stack(D.pc('age', 'male'), 1); EP = np.stack(D.pc('fd_mean'), 1); base = [D.X[c] for c in BASE]; rows = []
    if which in (None, 'steps'):
        o = {'M0 age+sex': ([], None), 'M0+conv': (CONV, None), 'M0+conv+tissue': (CONV+BASE[3:7], None), 'M0+conv+tissue+myelin': (BASE[:8], None), 'M1': (BASE, EP), 'M1+H': (BASE+['H'], EP)}; L = []
        for k, (f, e) in o.items(): O = np.mean([cv(Y, [D.X[c] for c in f], AS, folds(len(Y), r), e) for r in range(20)], 0); L.append(dict(model=k, **r2(O)))
        pd.DataFrame(L).to_csv(TAB/'C_model_steps.csv', index=False)
    for c in ([which] if which not in (None, 'steps') else []): rows.append(dict(predictor=c, **incremental(Y, base, D.X[c], AS, EP)))
    if rows: pd.DataFrame(rows).to_csv(P2/f'C_{which}.csv', index=False)
if __name__ == '__main__':
    t = time.time(); a = sys.argv[1]; {'A': part_A, 'B': part_B, 'S': part_S}.get(a, lambda: part_C(sys.argv[2]))(); print(a, sys.argv[2:], 'done', round(time.time()-t), 's')
