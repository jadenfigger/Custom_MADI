"""Independent functional parcellation: Schaefer-200 carried from MNI152NLin6Asym to each ses-02 T1w (ANTs affine + SyN on 2 mm brains), restricted to the subject's own
cortical ribbon, then fractional occupancy on the ASL, CHARMED and qMT grids. One CSV per person with perfusion AND predictors (never correlated here)."""
import sys, os, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
from scipy.spatial import cKDTree
from w2common import *
import anat
AT = P2/'atlas'; (P2/'schaefer').mkdir(exist_ok=True)
def occ(L, La, M, shape, aff, n, fill=1.):
    G = np.linalg.inv(La)@M@aff; N = int(np.prod(shape)); base = np.stack(np.unravel_index(np.arange(N), shape), 1); o = [(np.arange(k)+.5)/k-.5 for k in n]; o[2] = o[2]*fill; out = np.zeros((201, N), np.uint8)
    for d in np.stack(np.meshgrid(*o, indexing='ij'), -1).reshape(-1, 3):
        q = np.rint((base+d)@G[:3,:3].T+G[:3,3]).astype(int); ok = np.all((q >= 0)&(q < L.shape), 1); v = np.zeros(N, int); v[ok] = L[tuple(q[ok].T)]; z = np.flatnonzero(v); out[v[z], z] += 1
    return out[1:].astype(np.float32)/np.float32(np.prod(n))
def main(s):
    import ants
    t0 = time.time(); T, Ta = anat.labels(s); o = nib.load(P0/f'fastsurfer/{s}/mri/orig.mgz'); br = np.asarray(nib.load(P0/f'fastsurfer/{s}/mri/mask.mgz').dataobj) > 0; tmp = P2/'scratch'/f'{s}_syn'; f = str(tmp)+'.nii.gz'
    x = np.where(br, np.asarray(o.dataobj, np.float32), 0)[::2, ::2, ::2]; nib.save(nib.Nifti1Image(x, o.affine@np.diag([2, 2, 2, 1.])), f); fix = ants.image_read(str(AT/'tpl-MNI152NLin6Asym_res-02_desc-brain_T1w.nii.gz')); mov = ants.image_read(f); tx = ants.registration(fix, mov, type_of_transform='SyN', reg_iterations=(40, 20, 10), random_seed=1, outprefix=str(tmp))
    ctx = np.argwhere((T >= 1000)&(T < 3000)); w = apply(Ta, ctx); pts = pd.DataFrame(w*[-1, -1, 1], columns=['x', 'y', 'z'])   # RAS->LPS. Points map moving->fixed with the INVERSE transform list
    q = ants.apply_transforms_to_points(3, pts, tx['invtransforms'], whichtoinvert=[True, False])[['x', 'y', 'z']].to_numpy()*[-1, -1, 1]
    A = nib.load(AT/'Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz'); L = np.asarray(A.dataobj).astype(int); av = np.argwhere(L > 0); al = L[tuple(av.T)]; aw = apply(A.affine, av); left = T[tuple(ctx.T)] < 2000; lab = np.zeros(len(ctx), int); dist = np.zeros(len(ctx))
    for h, g in ((left, al <= 100), (~left, al > 100)): d, i = cKDTree(aw[g]).query(q[h]); lab[h] = al[g][i]; dist[h] = d
    lab[dist > 8] = 0; V = np.zeros(T.shape, np.int16); V[tuple(ctx.T)] = lab; qc = dict(participant_id=s, unassigned=float((lab == 0).mean()), median_dist_mm=float(np.median(dist)), n_labels=int(len(np.unique(lab[lab > 0]))), corr_mni=float(np.corrcoef(tx['warpedmovout'].numpy()[fix.numpy() > 0], fix.numpy()[fix.numpy() > 0])[0, 1]))
    for k in set(tx['fwdtransforms']+tx['invtransforms']+[f]):
        if os.path.exists(k): os.remove(k)
    R = pd.DataFrame(dict(participant_id=s, parcel=np.arange(1, 201))); cen = np.array([w[lab == k].mean(0) if (lab == k).any() else [np.nan]*3 for k in range(1, 201)]); d = OUT/s; I = {k: nib.load(d/f'{k}.nii.gz') for k in ('cbf', 'm0', 'm0_gm', 'dm_scaled', 'frac_gm', 'frac_csf')}; aff = I['cbf'].affine; sh = I['cbf'].shape; g = {k: np.asarray(v.dataobj).ravel() for k, v in I.items()}; M = np.loadtxt(d/'asl_to_ses02T1.txt'); P = occ(V, Ta, M, sh, aff, (5, 5, 6), 5/6); z = np.load(d/'series.npz'); pos = np.full(P.shape[1], -1); pos[z['tgt']] = np.arange(len(z['tgt'])); dg = z['dgp'].mean(1); ok = np.isfinite(g['cbf']); m0g = g['m0_gm']; thr = .3*np.nanmedian(m0g)
    for k in range(200):
        f_ = P[k]; v = np.flatnonzero(ok&(f_ > .1)&(pos >= 0)&(m0g > thr)); u = np.flatnonzero(ok&(g['frac_gm'] >= .5)&(f_ > 0)); R.loc[k, ['cbf_pvc', 'neff_pvc']] = [LAM_GM*(f_[v]@dg[pos[v]])/(f_[v]@m0g[v]) if f_[v].sum() > 0 else np.nan, f_[v].sum()]; R.loc[k, 'cbf_raw50'] = LAM*(f_[u]@g['dm_scaled'][u])/(f_[u]@g['m0'][u]) if f_[u].sum() > 0 else np.nan; R.loc[k, 'coverage'] = f_[ok].sum()/max(f_.sum(), 1e-6)
        for c in ('frac_gm', 'frac_csf'): R.loc[k, 'asl_'+c[5:]] = np.average(g[c][v], weights=f_[v]) if f_[v].sum() > 0 else np.nan
    md = P0/'maps'/s
    if (md/'S_6000.nii.gz').exists():
        r = nib.load(md/'S_6000.nii.gz'); D = {k: np.asarray(nib.load(md/f'{k}.nii.gz').dataobj, np.float32).ravel() for k in ('S_2400', 'S_6000', 'b0_mean', 'MD', 'FA', 'MK', 'sigma_rel', 'frac_gm', 'frac_csf')}; Md = np.loadtxt(P0/f'transforms/{s}_from-CHARMED_to-ses02T1w_world-RAS.txt'); Q = occ(V, Ta, Md, r.shape, r.affine, (4, 4, 4)); iso = np.linalg.norm(apply(r.affine, np.stack(np.unravel_index(np.arange(Q.shape[1]), r.shape), 1)), axis=1); sg = D['sigma_rel']; ok2 = np.isfinite(D['S_6000'])&np.isfinite(D['S_2400'])&(D['S_6000'] > 0)&(D['S_2400'] > 0)&(D['frac_gm'] >= .7)
        for k in range(200):
            f_ = Q[k]; v = np.flatnonzero(ok2&(f_ > 0)); n = f_[v].sum(); R.loc[k, 'n_dwi'] = n
            if n < 1: continue
            a = f_[v]; b = a*D['b0_mean'][v]; R.loc[k, 'H'] = np.log((a@D['S_6000'][v])/(a@D['S_2400'][v])); R.loc[k, 'H_b0w'] = np.log((b@D['S_6000'][v])/(b@D['S_2400'][v]))
            for c in ('MD', 'FA', 'MK', 'frac_csf'): x_ = D[c][v]; e = np.isfinite(x_); R.loc[k, 'dwi_csf' if c == 'frac_csf' else c] = np.average(x_[e], weights=a[e]) if e.any() else np.nan
            x_ = sg[v]; e = np.isfinite(x_); R.loc[k, 'sigma_rel'] = np.average(x_[e], weights=a[e]) if e.any() else np.nan; R.loc[k, 'iso_dist_mm'] = np.average(iso[v], weights=a)
    qm = P0/'qmt_maps'/s/'BPF.nii.gz'
    if qm.exists():
        r = nib.load(qm); B = np.asarray(r.dataobj, np.float32).ravel(); Q = occ(V, Ta, np.loadtxt(P0/f'transforms/{s}_from-qMT_to-ses02T1w_world-RAS.txt'), r.shape[:3], r.affine, (4, 4, 4))
        for k in range(200): f_ = Q[k]; v = np.flatnonzero(np.isfinite(B)&(f_ >= .7)); R.loc[k, 'BPF'] = np.average(B[v], weights=f_[v]) if len(v) else np.nan
    R[['cx', 'cy', 'cz']] = cen; R.to_csv(P2/'schaefer'/f'{s}.csv', index=False); qc['seconds'] = round(time.time()-t0); json.dump(qc, open(P2/'schaefer'/f'{s}.json', 'w')); return qc
if __name__ == '__main__':
    for s in sys.argv[1:]:
        if (P2/'schaefer'/f'{s}.json').exists(): continue
        try: print(main(s), flush=True)
        except Exception as e: import traceback; traceback.print_exc(); print(s, 'FAILED', repr(e), flush=True)
