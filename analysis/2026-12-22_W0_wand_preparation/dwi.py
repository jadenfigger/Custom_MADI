"""Per-participant CHARMED measurements from the OFFICIAL topup+eddy corrected series.  usage: dwi.py sub-XXXXX [keep]
Outputs (private): maps/<sub>/*.nii.gz, dwi_parcels/<sub>.csv, dwi_qc/<sub>.json. The 0.7 GB corrected image is deleted after a verified run
(re-fetchable by checksum) unless 'keep'."""
import json, sys, time, warnings
import numpy as np, pandas as pd, nibabel as nib
warnings.filterwarnings('ignore')
import retrieve, anat
from account import PRIVATE
from diffusion import CHARMED, maps, shell_indices, gradients
from fastfit import tensors, raw_sigma, rician_invert
THR = (.5, .7, .8); MAPS = ['b0_mean', 'b0_cv', *[f'S_{b}' for b in CHARMED], 'MD', 'FA', 'MK', 'MK_implausible']

def sh_basis(g, lmax):
    from dipy.reconst.shm import real_sh_descoteaux
    from dipy.core.geometry import cart2sphere
    _, t, p = cart2sphere(*g.T); return real_sh_descoteaux(lmax, t, p, legacy=False)[0]

def main(s, keep=False, light=False):
    """light=True: raw CHARMED with the reduced correction (light.py); outputs go to separate *_light folders."""
    t0 = time.time(); tab = retrieve.table(); base = f'derivatives/eddy_qc/preprocessed/{s}/{s}'; raw = f'{s}/ses-02/dwi/{s}_ses-02_acq-CHARMED_dir-AP_part-mag_dwi'
    sfx = '_light' if light else ''; want = dict(dwi=base+'_eddy_corrected_data.nii.gz', bvec=base+'_eddy_corrected_data.eddy_rotated_bvecs', mask=base+'_b0_brain_mask.nii.gz', bval=raw+'.bval', raw=raw+'.nii.gz', rawvec=raw+'.bvec')
    if light: want['dwi'] = base+'_fieldmap.nii.gz'; want['bvec'] = want['rawvec']
    p = {k: retrieve.fetch(v, tab) for k, v in want.items()}
    img = nib.load(p['raw'] if light else p['dwi']); b, g = gradients(p['bval'], p['bvec'], img.shape[3]); C = np.asarray(img.dataobj).astype(np.float32); mask = np.asarray(nib.load(p['mask']).dataobj) > 0; mot = None
    if light:
        import light as L_; v, g, mot = L_.correct(C, b, g, img.affine, nib.load(p['dwi']).get_fdata(), mask, PRIVATE / 'scratch' / f'{s}_lt'); C = np.zeros_like(C); C[mask] = v; del v
    t1 = time.time()
    m, idx = maps(C, b, CHARMED); assert [len(idx[k]) for k in [0]+CHARMED] == [13, 20, 20, 30, 61, 61, 61]
    m.update(tensors(C, b, g, mask, idx))
    RW = np.asarray(nib.load(p['raw']).dataobj)[mask][:, idx[6000]].astype(np.float32); g0 = gradients(p['bval'], p['rawvec'], img.shape[3])[1]; sig0 = raw_sigma(RW, sh_basis(g0[idx[6000]], 6), mask)
    rawm6 = np.full(mask.shape, np.nan, np.float32); rawm6[mask] = RW.mean(1); del RW; t2 = time.time()
    n6 = {k: idx[k] for k in CHARMED}
    for k in (2400, 6000):
        for h in (0, 1): m[f'S_{k}_half{h}'] = C[..., n6[k][h::2]].mean(-1) / m['b0_mean']
    T, Ta = anat.labels(s); ok = mask & (m['b0_mean'] > 0) & (m['S_1200'] > 0); ijk = np.argwhere(ok)
    o = nib.load(anat.FS / s / 'mri/orig.mgz'); br = np.asarray(nib.load(anat.FS / s / 'mri/mask.mgz').dataobj) > 0; s12 = np.where(mask, m['S_1200']*m['b0_mean'], 0); tmp = PRIVATE / 'scratch' / f'{s}_reg{sfx}'
    M0 = anat.ants_rigid(np.where(br, o.get_fdata(), 0), o.affine, np.nan_to_num(np.clip(s12, 0, None)), img.affine, tmp)
    lb = np.log(m['b0_mean'][ok]); y = np.stack([np.clip(-np.log(m['S_1200'][ok]) / 1.2, 0, 3), np.clip(lb - np.median(lb), -2, 2)], 1)
    M, reg = anat.tissue_affine(T, Ta, y, ijk, img.affine, M0); fr, par = anat.fractions(T, Ta, M, mask.shape, img.affine); t3 = time.time()
    flat = {k: np.asarray(v, np.float32).ravel() for k, v in m.items()}; mk = mask.ravel(); common = mk & np.all([np.isfinite(flat[f'S_{q}']) & (flat[f'S_{q}'] > 0) for q in CHARMED], 0)
    xyz = nib.affines.apply_affine(img.affine, np.stack(np.unravel_index(np.arange(mk.size), mask.shape), 1)); iso = np.linalg.norm(xyz, axis=1).astype(np.float32)
    vent = np.zeros(mk.size, bool); V = np.isin(T, anat.VENT); q = np.rint(nib.affines.apply_affine(np.linalg.inv(Ta) @ M, xyz)).astype(int).clip(0, np.array(T.shape)-1)
    from scipy.ndimage import binary_erosion
    vent = binary_erosion(V, iterations=2)[q[:, 0], q[:, 1], q[:, 2]] & common; rows = []
    # sigma map scaled so its pure-noise prediction equals the measured ventricular floor (free water has no signal at b=6000)
    pred = np.sqrt(np.pi/2)*np.median(sig0.ravel()[vent]) if vent.sum() >= 50 else np.nan; floor = np.median(rawm6.ravel()[vent]) if vent.sum() >= 50 else np.nan
    cal = float(floor/pred) if np.isfinite(floor/pred) and .7 < floor/pred < 1.3 else 1.; sig = sig0*cal; m['sigma_rel'] = sig/m['b0_mean']; flat['sigma_rel'] = m['sigma_rel'].ravel()
    b0t = rician_invert(np.nan_to_num(m['b0_mean']), np.nan_to_num(sig, nan=1.))
    for k in CHARMED: m[f'Src_{k}'] = np.where(mask & (b0t > 0), rician_invert(np.nan_to_num(m[f'S_{k}']*m['b0_mean']), np.nan_to_num(sig, nan=1.))/np.maximum(b0t, 1e-6), np.nan).astype(np.float32); flat[f'Src_{k}'] = m[f'Src_{k}'].ravel()
    for q, fac in (('lo', .9), ('hi', 1.1)):   # effect of +-10% error in sigma
        z = np.nan_to_num(sig, nan=1.)*fac; bz = rician_invert(np.nan_to_num(m['b0_mean']), z)
        for k in (2400, 6000): flat[f'Src_{k}_{q}'] = np.where(mask & (bz > 0), rician_invert(np.nan_to_num(m[f'S_{k}']*m['b0_mean']), z)/np.maximum(bz, 1e-6), np.nan).astype(np.float32).ravel()
    flat['at_floor'] = (flat['Src_6000'] <= 0).astype(np.float32)
    def rec(h, name, thr, k, v, n, cov, qc): rows.append((s, h, name, thr, k, v, n, cov, qc))
    for i, (h, kk, lab) in enumerate(anat.PARCELS):
        f = par[i]
        for thr in THR:
            u = common & (fr['gm'] >= thr) & (f > 0); w = f[u]; n = float(w.sum()); cov = n / float(f.sum()) if f.sum() else 0; qc = 'pass' if n >= 10 and cov >= .1 else 'insufficient_support'
            if n == 0: rec(h, anat.NAME[kk], thr, 'H', np.nan, 0, 0, qc); continue
            def av(x):
                z = x[u]; gd = np.isfinite(z); return float((z[gd]*w[gd]).sum()/w[gd].sum()) if gd.any() else np.nan
            v = {k: av(flat[k]) for k in MAPS}; S = {q: v[f'S_{q}'] for q in CHARMED}; v['H'] = np.log(S[6000]/S[2400]); v['H_voxel_mean'] = av(flat['H'])
            v['high_b_slope'] = -v['H']/3600; v['high_b_curvature'] = np.log(S[6000]/S[4000])/2000 - np.log(S[4000]/S[2400])/1600
            v.update({f'S_{q}_rc': av(flat[f'Src_{q}']) for q in CHARMED}); v['H_rc'] = np.log(v['S_6000_rc']/v['S_2400_rc']) if v['S_6000_rc'] > 0 else np.nan; v.update({f'H_rc_sigma{n_}': (np.log(av(flat[f'Src_6000_{q}'])/av(flat[f'Src_2400_{q}'])) if av(flat[f'Src_6000_{q}']) > 0 else np.nan) for q, n_ in (('lo', '90'), ('hi', '110'))}); v['frac_at_floor'] = av(flat['at_floor']); v['H_dirhalf0'] = np.log(av(flat['S_6000_half0'])/av(flat['S_2400_half0'])); v['H_dirhalf1'] = np.log(av(flat['S_6000_half1'])/av(flat['S_2400_half1']))
            v['sigma_rel'] = av(flat['sigma_rel']); v['SNR_b0'] = 1/v['sigma_rel']; v['snr_b6000_dir'] = S[6000]/v['sigma_rel']; v['floor_ratio_b6000'] = 1.2533*v['sigma_rel']/S[6000]; v['H_se_noise'] = float(np.sqrt((v['sigma_rel']/S[6000])**2 + (v['sigma_rel']/S[2400])**2)/np.sqrt(61*n)); v['iso_dist_mm'] = av(iso)
            for q in ('gm', 'wm', 'csf', 'other'): v[f'{q}_fraction'] = av(fr[q])
            for k, x in v.items(): rec(h, anat.NAME[kk], thr, k, x, n, cov, qc)
        # partial-volume regression: voxels touching the parcel, S = gm*Sg + wm*Sw + csf*Sc (no other tissue)
        u = common & (f > 0) & (f >= .9*fr['gm']) & (fr['other'] < .05); X = np.stack([fr['gm'][u], fr['wm'][u], fr['csf'][u]], 1); w = flat['b0_mean'][u][:, None]
        if u.sum() >= 40:
            Y = np.stack([flat['b0_mean'][u]] + [flat[f'{pre}_{q}'][u]*flat['b0_mean'][u] for pre in ('S', 'Src') for q in CHARMED], 1); B = np.linalg.lstsq(X, Y, rcond=None)[0][0]; good = (B[:7] > 0).all(); g2 = B[0] > 0 and B[10] > 0 and B[12] > 0
            rec(h, anat.NAME[kk], 0., 'H_rc_pvc', np.log(B[12]/B[10]) if g2 else np.nan, float(f[u].sum()), 1., 'pass' if g2 else 'pvc_failed')
            for q, x in zip(CHARMED, B[1:7]/B[0]): rec(h, anat.NAME[kk], 0., f'S_{q}_pvc', x if good else np.nan, float(f[u].sum()), 1., 'pass' if good else 'pvc_failed')
            rec(h, anat.NAME[kk], 0., 'H_pvc', np.log(B[6]/B[4]) if good else np.nan, float(f[u].sum()), 1., 'pass' if good else 'pvc_failed')
    for d in ('maps', 'dwi_parcels', 'dwi_qc', 'transforms'): (PRIVATE / (d+sfx)).mkdir(exist_ok=True)
    out = PRIVATE / ('maps'+sfx) / s; out.mkdir(exist_ok=True)
    for k in [*MAPS, 'H', 'sigma_rel']: nib.save(nib.Nifti1Image(np.where(mask, m[k], np.nan).astype(np.float32), img.affine), out / f'{k}.nii.gz')
    for k in fr: nib.save(nib.Nifti1Image(fr[k].reshape(mask.shape), img.affine), out / f'frac_{k}.nii.gz')
    np.savetxt(PRIVATE / ('transforms'+sfx) / f'{s}_from-CHARMED_to-ses02T1w_world-RAS.txt', M, fmt='%.9f')
    pd.DataFrame(rows, columns='participant_id hemisphere parcel gm_threshold measurement value n_eff_voxels coverage qc'.split()).to_csv(PRIVATE / ('dwi_parcels'+sfx) / f'{s}.csv', index=False)
    gu = common & (fr['gm'] >= .7); L = {k: np.isfinite(flat[k]) for k in ('H',)}
    def med(x): return float(np.nanmedian(x))
    qc = dict(participant_id=s, reg=reg, correction='reduced: official field + b0-tracked rigid motion' if light else 'official topup+eddy', b0_motion_max_mm=None if mot is None else float(np.linalg.norm(mot[:, 3:], axis=1).max()), b0_motion_mean_mm=None if mot is None else float(np.linalg.norm(mot[:, 3:], axis=1).mean()), mask_vox=int(mk.sum()), cortex_vox70=int(gu.sum()), cortex_mask_coverage=float((par.sum(0)[mk]).sum()/par.sum()), nonpos_frac_cortex=float(1-common[mk & (fr['gm'] >= .7)].mean()), sigma_calibration=cal, sigma_abs_cortex=med(sig.ravel()[gu]), vent_floor_abs=float(floor), csf_S2400=med(flat['S_2400'][vent]), csf_S6000=med(flat['S_6000'][vent]), vent_vox=int(vent.sum()),
        cortex_S6000=med(flat['S_6000'][gu]), wm_S6000=med(flat['S_6000'][common & (fr['wm'] > .9)]), cortex_MD=med(flat['MD'][gu]), wm_FA=med(flat['FA'][common & (fr['wm'] > .9)]), cortex_FA=med(flat['FA'][gu]), sigma_rel_cortex=med(flat['sigma_rel'][gu]), input_md5={k: tab.at[str(v.relative_to(retrieve.DL)).replace('\\', '/'), 'md5'] for k, v in p.items()}, revision=retrieve.REV, seconds=[round(x) for x in (t1-t0, t2-t1, t3-t2, time.time()-t3)])
    json.dump(qc, open(PRIVATE / ('dwi_qc'+sfx) / f'{s}.json', 'w'), indent=1)
    del C, img
    if not keep:
        for k in (('raw',) if light else ('dwi', 'raw')): p[k].unlink()
    return qc

if __name__ == '__main__': print(json.dumps(main(sys.argv[1], 'keep' in sys.argv)))
