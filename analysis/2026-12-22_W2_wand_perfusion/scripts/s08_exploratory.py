"""Exploratory (AMENDMENTS.md, E1)."""
import sys
from s06_controls import *
D = Data(); Dq = Data(qmt=True); sp = SP(D); R = []
for v in ('cbf_pvc', 'cbf_raw50', 'cbf_raw30', 'cbf_gtm', 'cbf_m0glob'): R += both(D, sp, v, v, keys=['thickness_label_mm', 'csf_fraction'])
R = pd.DataFrame(R); R.to_csv(TAB/'E1a_thickness_versions.csv', index=False); print(R.drop(columns=['n', 'n_parcels']).round(3).to_string())
# (a2) constant true perfusion, true cortex = segmented occupancy scaled per parcel by an unmodelled segmentation error correlated with thickness
import s01_perfusion as s1, anat
th = gmap(D.X['thickness_label_mm']); zt = (th-th.mean())/th.std(); full = pd.read_csv(C3/'derived/parcels_DKT.csv'); order = {k: i for i, k in enumerate((full.hemi+'_'+full.region))}; out = {b: [] for b in (0., .05, .10)}
for s in D.ids[::28][:4]:
    T, Ta = anat.labels(s); i = nib.load(OUT/s/'cbf.nii.gz'); shp = i.shape; fr, par = s1.fractions(T, Ta, np.loadtxt(OUT/s/'asl_to_ses02T1.txt'), shp, i.affine, n=(3, 3, 4)); ok = np.isfinite(np.asarray(i.dataobj).ravel()); g = fr['gm']+fr['deep']; w = fr['wm']+fr['other']; valid = ok&(g+w > .1); tg, idx, W, _ = s1.lr_weights(np.stack([g, w], 1), valid, shp)
    zz = np.array([zt[order[f'{h}_{anat.NAME[k]}']] for h, k, l in anat.PARCELS])
    for b in out:   # segmentation makes thin parcels too thin: true occupancy = segmented x (1 - b*z), taken from white matter
        true = (par*(1-b*zz)[:, None]).sum(0); y = 60*(true+fr['deep'])+20*np.clip(w-(true-fr['gm']), 0, None); e = np.full(len(y), np.nan); e[tg] = np.einsum('nk,nk->n', W[:, 0], y[idx]); est = np.array([np.average(e[(f > .1)&np.isfinite(e)], weights=f[(f > .1)&np.isfinite(e)]) for f in par]); out[b].append(np.polyfit(zz, np.log(est), 1)[0])
obs = float(np.polyfit(zt, gmap(D.X[Y0]), 1)[0]); j = dict(observed_lnCBF_change_per_SD_thickness=obs, simulated={str(k): float(np.mean(v)) for k, v in out.items()}, note='simulated: true perfusion identical everywhere; key = fractional segmentation error per SD of regional thickness', thickness_mean_sd_mm=[float(th.mean()), float(th.std())])
# (b) replication of maps
d2 = Data(status='reduced_correction_sensitivity_only'); m = {}
for c in (Y0, 'H', 'H_b0w', 'H_rc', 'MD', 'FA', 'MK', 'BPF', 'thickness_label_mm'):
    if c in d2.X: k = [list(d2.keys).index(q) for q in D.keys if q in d2.keys]; k1 = [i for i, q in enumerate(D.keys) if q in d2.keys]; m[c] = dict(map_r=float(pcorr(rk(gmap(D.X[c])[k1]), rk(gmap(d2.X[c])[k]))[0]), regional_r_main=float(pcorr(rk(gmap(D.X[Y0])), rk(gmap(D.X[c])))[0]), regional_r_separate=float(pcorr(rk(gmap(d2.X[Y0])), rk(gmap(d2.X[c])))[0]))
j['replication_n'] = len(d2.ids); j['replication'] = m
# (c) blood
L = D.phys; g = np.isfinite(L.T1b.to_numpy(float)); u = additive(D.X[Y0])[0]; pm = PLD0+D.q.slice_time_max.to_numpy(float)/2; k = lambda T: np.exp(pm/T)/(T*(1-np.exp(-LD/T))); u1 = u+np.log(k(np.where(g, L.T1b, T1B))/k(T1B)); C_ = [D.demo.age.to_numpy()[g], D.demo.male.to_numpy()[g]]; j['hct_constant_T1b'] = person(u[g], L.hct.to_numpy()[g], C_)[0]; j['hct_individual_T1b'] = person(u1[g], L.hct.to_numpy()[g], C_)[0]; g2 = g&np.isfinite(L.Yv_h42.to_numpy(float)); j['Yv_individual_T1b'] = person(u1[g2], L.Yv_h42.to_numpy()[g2], [D.demo.age.to_numpy()[g2], D.demo.male.to_numpy()[g2]])[0]
json.dump(j, open(TAB/'E1_exploratory.json', 'w'), indent=1); print(json.dumps(j, indent=1))
