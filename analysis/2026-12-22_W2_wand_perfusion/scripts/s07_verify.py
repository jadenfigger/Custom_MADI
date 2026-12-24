"""Independent checks. usage: s07_verify.py phantom|cbf|stats|freeze
phantom: known gray-matter perfusion on real tissue fractions -> recovery by each partial-volume version. cbf: parcel values recomputed from raw images with
separate, simpler code. stats: A, B, C recomputed with scipy / statsmodels / scikit-learn. freeze: code hashes against PLAN_FREEZE.json."""
import sys, json, hashlib, time
from w2data import *
import anat
def phantom():
    import s01_perfusion as s1
    ids = [i for i in Data().ids][::20][:6]; rows = []; rng = np.random.default_rng(0)
    for s in ids:
        T, Ta = anat.labels(s); d = OUT/s; i = nib.load(d/'cbf.nii.gz'); shp = i.shape; M = np.loadtxt(d/'asl_to_ses02T1.txt'); fr, par = s1.fractions(T, Ta, M, shp, i.affine); m0 = nib.load(d/'m0.nii.gz').get_fdata().ravel(); ok = np.isfinite(nib.load(d/'cbf.nii.gz').get_fdata().ravel()); se = np.nan_to_num(nib.load(d/'cbf_se.nii.gz').get_fdata().ravel()); truth = 60*np.exp(.12*rng.normal(size=62)); g = fr['gm']+fr['deep']; w = fr['wm']+fr['other']
        sig = (par*truth[:, None]).sum(0)+fr['deep']*50+w*20; Fm = np.stack([g, w, fr['csf']], 1); den = g+w+fr['csf']; valid = ok&(g+w > .1)   # M0: equal proton density, so ratio = tissue-weighted signal
        y = sig+rng.normal(size=len(sig))*np.minimum(se, 30); tg, idx, W, _ = s1.lr_weights(Fm[:, :2], valid, shp); est = np.full(len(sig), np.nan); est[tg] = np.einsum('nk,nk->n', W[:, 0], y[idx]); u = np.flatnonzero(valid); X = np.column_stack([par[:, u].T, fr['deep'][u], w[u]]); gt = np.linalg.lstsq(X, y[u], rcond=None)[0]
        for k in range(62): f = par[k]; v = (f > .1)&np.isfinite(est); r = ok&(fr['gm'] >= .5)&(f > 0); rows.append((s, k, np.log(truth[k]), np.log(np.average(est[v], weights=f[v])), np.log(max(gt[k], 1)), np.log(np.average(y[r], weights=f[r])) if r.any() else np.nan, np.average(fr['gm'][v], weights=f[v])))
    D = pd.DataFrame(rows, columns='s k truth pvc gtm raw50 gmfrac'.split()); o = {}
    for v in ('pvc', 'gtm', 'raw50'): e = D[v]-D.truth; o[v] = dict(r_with_truth=float(D[v].corr(D.truth)), mean_bias_pct=float(100*(np.exp(e.mean())-1)), sd_error=float(e.std()), error_vs_gm_fraction_r=float(e.corr(D.gmfrac)))
    json.dump(o, open(TAB/'verify_phantom.json', 'w'), indent=1); print(json.dumps(o, indent=1))
def cbf():
    """raw series -> nearest-neighbour rigid-free estimate: no motion or distortion correction, SimpleITK-free, plain loops over parcels; agreement, not identity, is expected. Then exact re-derivation from saved maps."""
    ids = Data().ids[5::21]; R = []
    for s in ids:
        x, aff = load(DL/s/f'ses-03/perf/{s}_ses-03_acq-PCASL_cbf.nii.gz'); m, _ = load(DL/s/f'ses-03/perf/{s}_ses-03_dir-AP_m0scan.nii.gz'); m = m.mean(-1); st = np.array(json.load(open(DL/s/f'ses-03/perf/{s}_ses-03_acq-PCASL_cbf.json'))['SliceTiming']); dm = np.median(x[..., 1::2]-x[..., 0::2], -1); c = np.zeros(m.shape)
        for z in range(22): c[..., z] = 6000*.9*dm[..., z]*np.exp((2.0+st[z])/1.65)/(2*.767125*1.65*np.maximum(m[..., z], 1)/(1-np.exp(-6/1.33))*(1-np.exp(-1.8/1.65)))
        P = pd.read_csv(OUT/s/'parcels_dkt.csv'); T, Ta = anat.labels(s); M = np.loadtxt(OUT/s/'asl_to_ses02T1.txt'); vox = np.argwhere((T >= 1000)&(T < 3000)); q = np.rint(apply(np.linalg.inv(aff)@np.linalg.inv(M), apply(Ta, vox))).astype(int); ins = np.all((q >= 0)&(q < m.shape), 1); lab = T[tuple(vox.T)][ins]; q = q[ins]; val = c[tuple(q.T)]; sm = nib.load(OUT/s/'cbf.nii.gz').get_fdata()[tuple(q.T)]; g = nib.load(OUT/s/'frac_gm.nii.gz').get_fdata()[tuple(q.T)] >= .5; good = m[tuple(q.T)] > .25*np.median(m[tuple(q.T)])
        for (h, k, l), v0 in zip(anat.PARCELS, P.cbf_raw50): z = (lab == l)&g&good; R.append((s, anat.NAME[k], v0, val[z].mean() if z.any() else np.nan, np.nanmean(sm[z]) if z.any() else np.nan))
    D = pd.DataFrame(R, columns='s parcel pipeline from_raw from_map'.split()); o = dict(people=len(ids), r_from_raw=float(np.log(D.pipeline).corr(np.log(D.from_raw.clip(1)))), r_from_map=float(np.log(D.pipeline).corr(np.log(D.from_map.clip(1)))), median_ratio_raw=float((D.from_raw/D.pipeline).median()), median_ratio_map=float((D.from_map/D.pipeline).median()), within_person_r_raw=float(D.groupby('s')[['pipeline', 'from_raw']].corr().iloc[0::2, 1].median())); json.dump(o, open(TAB/'verify_cbf.json', 'w'), indent=1); print(json.dumps(o, indent=1))
def stats():
    import statsmodels.api as sm; from scipy.stats import spearmanr; from sklearn.linear_model import RidgeCV; from sklearn.model_selection import GroupKFold
    D = Data(); A = pd.read_csv(TAB/'A_regional.csv'); B = pd.read_csv(TAB/'B_individual.csv'); o = {}; rows = []
    for c in ('H', 'H_b0w', 'H_rc', 'MD'):
        L = pd.DataFrame({'y': D.X['cbf_pvc'].ravel(), 'x': D.X[c].ravel(), 'p': np.repeat(D.ids, len(D.keys)), 'j': np.tile(D.keys, len(D.ids)), **{k: D.X[k].ravel() for k in ('sigma_rel', 'thickness_label_mm', 'asl_gm', 'asl_csf', 'iso_dist_mm')}}).dropna(); my = (L.y-L.groupby('p').y.transform('mean')).groupby(L.j).mean(); mx = (L.x-L.groupby('p').x.transform('mean')).groupby(L.j).mean(); ra = float(spearmanr(my, mx)[0])
        def dc(v): 
            v = v.copy()
            for _ in range(30): v = v-v.groupby(L.p).transform('mean'); v = v-v.groupby(L.j).transform('mean')
            return v/v.groupby(L.j).transform('std')
        Z = sm.add_constant(np.column_stack([dc(L[c2]) for c2 in ('sigma_rel', 'thickness_label_mm', 'asl_gm', 'asl_csf', 'iso_dist_mm')])); ry, rx = sm.OLS(dc(L.y), Z).fit().resid, sm.OLS(dc(L.x), Z).fit().resid; rb = float(np.corrcoef(ry, rx)[0, 1]); f = sm.OLS(dc(L.y), np.column_stack([dc(L.x), Z])).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(L.p)[0]}); rows.append(dict(predictor=c, A_r_table=float(A[(A['adjust'] == 'none')&(A.predictor == c)].r.iloc[0]), A_r_check=ra, B2_r_table=float(B[(B.level == 'idiosyncratic')&(B.model == 'adjusted')&(B.predictor == c)].r.iloc[0]), B2_r_check=rb, B2_cluster_p=float(f.pvalues.iloc[0] if hasattr(f.pvalues, 'iloc') else f.pvalues[0]), B2_p_table=float(B[(B.level == 'idiosyncratic')&(B.model == 'adjusted')&(B.predictor == c)].p.iloc[0])))
    pd.DataFrame(rows).to_csv(TAB/'verify_stats.csv', index=False); print(pd.DataFrame(rows).round(4).to_string())
    from s05_analysis import BASE; Q = Data(qmt=True); n, p = Q.X['H'].shape; G = np.repeat(np.arange(n), p); out = []
    for add in ([], ['H']):
        F = [np.where(np.isfinite(Q.X[c]), Q.X[c], np.nanmean(Q.X[c], 0)) for c in BASE+add]; Y = np.where(np.isfinite(Q.X['cbf_pvc']), Q.X['cbf_pvc'], np.nan); sse = np.zeros(2); sst = np.zeros(2)
        for tr, te in GroupKFold(10, shuffle=True, random_state=0).split(np.zeros(n), groups=np.arange(n)):
            y = Y-np.nanmean(Y[tr], 0); y = np.where(np.isfinite(y), y, 0); tp = y.mean(1); X = np.stack([f-f[tr].mean(0) for f in F], -1); xp = np.column_stack([X.mean(1), *Q.pc('age', 'male', 'fd_mean')]); xi = X-X.mean(1, keepdims=True); mu, sd = xp[tr].mean(0), xp[tr].std(0); r = RidgeCV(np.logspace(-2, 4, 13)).fit((xp[tr]-mu)/sd, tp[tr]); sse[0] += p*((tp[te]-r.predict((xp[te]-mu)/sd))**2).sum(); sst[0] += p*(tp[te]**2).sum(); e = y-tp[:, None]; s_ = xi[tr].std((0, 1)); r = RidgeCV(np.logspace(-2, 5, 15), fit_intercept=False).fit((xi[tr]/s_).reshape(-1, X.shape[-1]), e[tr].ravel()); sse[1] += ((e[te].ravel()-r.predict((xi[te]/s_).reshape(-1, X.shape[-1])))**2).sum(); sst[1] += (e[te]**2).sum()
        out.append([1-sse.sum()/sst.sum(), *(1-sse/sst)])
    o = dict(C_sklearn_base=out[0], C_sklearn_plusH=out[1], C_dR2=[b-a for a, b in zip(*out)], order=['total', 'person', 'idiosyncratic']); json.dump(o, open(TAB/'verify_C.json', 'w'), indent=1); print(json.dumps(o))
def freeze():
    z = json.load(open(STUDY/'PLAN_FREEZE.json'))['sha256']; bad = [f for f, h in z.items() if hashlib.sha256(((STUDY if f.endswith('.md') else STUDY/'scripts')/f).read_bytes()).hexdigest() != h]; print('changed since freeze:', bad)
if __name__ == '__main__': t = time.time(); globals()[sys.argv[1]](); print(round(time.time()-t), 's')
