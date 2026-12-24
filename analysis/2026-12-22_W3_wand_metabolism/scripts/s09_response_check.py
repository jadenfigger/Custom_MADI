"""Amendment 2 (after outcomes): positive control and exploratory primary model in the PUBLISHED activation region (group CBF response, TFCE p<0.05), per person in native space."""
from s04_analysis import *
from s03_extract import MAPS, names, hemi
D = pd.read_csv(OUT/'regional.csv'); W = pd.read_csv(R0/'predictors_wide_gm70.csv'); q = pd.read_csv(OUT/'registration_qc.csv').set_index('participant_id'); rows = []; ov = []
for s in RELEASE_IDS:
    r = dict(participant_id=s)
    for c in CONDS:
        d = SHARE/s/c; X = {k: nib.load(d/f'{MAPS[k]}.nii.gz').get_fdata() for k in ('CBF', 'OEF', 'CMRO2', 'CBF_CVR')}; ref = nib.load(d/'cbf0_est.nii.gz'); a = np.nan_to_num(nib.load(d/'cbf0_estspace_anyvis.nii.gz').get_fdata()) > .95
        ok = (X['CBF'] > 0) & (X['OEF'] > .0411) & (X['OEF'] < .999) & (X['CBF_CVR'] > .5) & (X['CBF_CVR'] < 3); r[f'n_{c}'] = int(a.sum()); r[f'valid_{c}'] = ok[a].mean()
        for k in ('CBF', 'OEF', 'CMRO2'): r[f'{k}_{c}'] = X[k][a & ok].mean(); r[f'{k}all_{c}'] = np.nan_to_num(X[k])[a].mean()
        if s in q.index and c == 'rest':
            T, Ta = anat.labels(s); f, par = anat.fractions(T, Ta, np.loadtxt(OUT/f"xfm/{s}_{c}_via{int(q.at[s, c+'_target']):02d}.txt"), ref.shape, ref.affine, 3); v = a.ravel(); tot = par[:, v].sum(); ov.append({n: par[names == n][:, v].sum()/tot for n in np.unique(names)}); vis = par[np.isin(names, VISUAL)]; r['share_of_visual_region_inside'] = vis[:, v].sum()/vis.sum(); r['gm_in_roi'] = f['gm'][v].mean()
    rows.append(r)
R = pd.DataFrame(rows).set_index('participant_id'); R.to_csv(OUT/'published_roi.csv'); o = []
kept, _ = cohort(D, MAIN)
for lab, ids in (('all 33', RELEASE_IDS), ('analysed', kept), ('27 before exclusions', MAIN)):
    for k in ('CBF', 'CMRO2', 'OEF', 'CBFall', 'CMRO2all', 'OEFall'): p = 100*(R.loc[ids, f'{k}_vis']/R.loc[ids, f'{k}_rest'] - 1); o.append(dict(group=lab, measure=k, n=len(ids), pct=p.mean(), sem=p.std()/len(p)**.5, sd=p.std()))
pd.DataFrame(o).to_csv(STUDY/'tables/published_roi_response.csv', index=False); print(pd.DataFrame(o).round(2).to_string()); print(pd.DataFrame(ov).mean().sort_values(ascending=False).head(8).round(3)); print(R[['n_rest', 'valid_rest', 'valid_vis', 'share_of_visual_region_inside', 'gm_in_roi']].describe().round(3))
o = []
for lab, ids in (('published activation region, n=25', kept), ('published activation region, 27 before exclusions', MAIN)):
    T = person_table(D, W, ids)
    for h in ('H', 'H_rc', 'H_b0w', 'sigma_rel'): o.append(dict(analysis=lab, predictor=h, **model(R.loc[ids, 'CMRO2_vis'], T[f'{h}|VISUAL'], [R.loc[ids, 'CMRO2_rest']])))
T = person_table(D, W, MAIN)
for h in ('H', 'H_rc'): o.append(dict(analysis='anatomical visual region, 27 before exclusions', predictor=h, **primary(T, h)))
T = person_table(D, W, kept)
for h in ('H', 'H_rc'): o.append(dict(analysis='anatomical visual region, failed voxels counted as zero', predictor=h, **model(T['CMRO2|VISUAL|vis']*T['valid|VISUAL|vis'], T[f'{h}|VISUAL'], [T['CMRO2|VISUAL|rest']*T['valid|VISUAL|rest']])))
a, b_ = T['CMRO2|VISUAL|vis']*T['valid|VISUAL|vis'], T['CMRO2|VISUAL|rest']*T['valid|VISUAL|rest']; print('zero-filled visual change %', (100*(a/b_-1)).agg(['mean', 'std']).to_dict(), 'valid fraction rest, vis', T['valid|VISUAL|rest'].mean(), T['valid|VISUAL|vis'].mean())
pd.DataFrame(o).to_csv(STUDY/'tables/exploratory_published_roi.csv', index=False); print(pd.DataFrame(o).round(3).to_string())
d = (R.CMRO2_vis - R.CMRO2_rest)[kept]; dd = D[D.participant_id.isin(kept)]; import s04_analysis as A
class _: pass
u = R.loc[kept, 'n_rest'].mean(); E = dd.copy(); E['eff_vox'] = E.eff_vox; N, t = noise(dd, kept); 
g = dd[dd.hemisphere != 'B']; tgt = (R.loc[kept, 'n_rest']*R.loc[kept, 'gm_in_roi']).mean(); r = np.random.default_rng(3); k = g.region + g.hemisphere; V = g.assign(k=k).pivot_table(index='participant_id', columns=['k', 'cond'], values='CMRO2'); U = g.assign(k=k, u=g.eff_vox*g.valid).pivot_table(index='participant_id', columns=['k', 'cond'], values='u'); cs = [a+h for a in CONTROL for h in 'LR']; vv = []
for i in range(4000):
    s, t = [], 0
    for a in r.permutation(cs):
        w = U[a, 'rest'].mean()
        if t + w <= 1.2*tgt: s.append(a); t += w
        if t >= .8*tgt: break
    if t < .8*tgt: continue
    m = [sum(V[a, c]*U[a, c] for a in s)/sum(U[a, c] for a in s) for c in CONDS]; vv.append(np.var(m[1]-m[0], ddof=1))
print('ROI size (GM voxels)', tgt, 'SD change in ROI', d.std(), 'matched control SD median, 2.5, 97.5:', np.sqrt(np.percentile(vv, [50, 2.5, 97.5])), 'reliability', 1-np.median(vv)/d.var())
pd.DataFrame([dict(roi_gm_voxels=tgt, sd_change=d.std(), control_sd=np.median(vv)**.5, control_lo=np.percentile(vv, 2.5)**.5, control_hi=np.percentile(vv, 97.5)**.5, reliability=1-np.median(vv)/d.var())]).to_csv(STUDY/'tables/exploratory_published_roi_noise.csv', index=False)
