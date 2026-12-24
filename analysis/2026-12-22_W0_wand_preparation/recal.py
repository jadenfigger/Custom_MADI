"""Noise calibration for people whose ventricles were too small (< 50 voxels) to measure it: use the median of the calibrated cohort.
Only sigma-dependent quantities change (sigma_rel, *_rc, floor/SNR columns); H, S_b, MD, FA, MK are untouched.
usage: recal.py check sub-XXXXX   (recompute with factor 1, must reproduce the table)  |  recal.py apply   (after all diffusion runs)
Originals are kept in dwi_parcels*_before_recal/."""
import json, shutil, sys, numpy as np, pandas as pd, nibabel as nib
import anat
from account import PRIVATE
from diffusion import CHARMED
from fastfit import rician_invert
KEY = ['hemisphere', 'parcel', 'gm_threshold', 'measurement']

def recompute(s, sfx, factor):
    D = PRIVATE / ('maps'+sfx) / s; im = nib.load(D / 'b0_mean.nii.gz'); L = lambda k: np.asarray(nib.load(D / f'{k}.nii.gz').dataobj).astype(np.float32); b0 = L('b0_mean'); mask = np.isfinite(b0)
    S = {b: L(f'S_{b}') for b in CHARMED}; sig = L('sigma_rel')*b0*factor; fr = {k: L(f'frac_{k}').ravel() for k in ('gm', 'wm', 'csf', 'other')}
    T, Ta = anat.labels(s); M = np.loadtxt(PRIVATE / ('transforms'+sfx) / f'{s}_from-CHARMED_to-ses02T1w_world-RAS.txt'); par = anat.fractions(T, Ta, M, mask.shape, im.affine)[1]
    def inv(fac, shells):
        z = np.nan_to_num(sig, nan=1.)*fac; bz = rician_invert(np.nan_to_num(b0), z); return {b: np.where(mask & (bz > 0), rician_invert(np.nan_to_num(S[b]*b0), z)/np.maximum(bz, 1e-6), np.nan).astype(np.float32).ravel() for b in shells}
    rc, lo, hi = inv(1, CHARMED), inv(.9, (2400, 6000)), inv(1.1, (2400, 6000)); common = mask.ravel() & np.all([np.isfinite(S[b]).ravel() & (np.nan_to_num(S[b]).ravel() > 0) for b in CHARMED], 0); srel = (sig/b0).ravel(); B0 = b0.ravel(); out = {}
    for i, (h, kk, _) in enumerate(anat.PARCELS):
        f = par[i]; n = anat.NAME[kk]
        for thr in (.5, .7, .8):
            u = common & (fr['gm'] >= thr) & (f > 0); w = f[u]
            if not w.sum(): continue
            def av(x):
                z = x[u]; g = np.isfinite(z); return float((z[g]*w[g]).sum()/w[g].sum()) if g.any() else np.nan
            v = {f'S_{b}_rc': av(rc[b]) for b in CHARMED}; lr = lambda a, b: np.log(a/b) if a > 0 else np.nan; v['H_rc'] = lr(v['S_6000_rc'], v['S_2400_rc']); v['H_rc_sigma90'] = lr(av(lo[6000]), av(lo[2400])); v['H_rc_sigma110'] = lr(av(hi[6000]), av(hi[2400])); v['frac_at_floor'] = av((rc[6000] <= 0).astype(np.float32)); s6, s24 = av(S[6000].ravel()), av(S[2400].ravel()); r = av(srel)
            v.update(sigma_rel=r, SNR_b0=1/r, snr_b6000_dir=s6/r, floor_ratio_b6000=1.2533*r/s6, H_se_noise=float(np.sqrt((r/s6)**2+(r/s24)**2)/np.sqrt(61*w.sum()))); out.update({(h, n, thr, k): x for k, x in v.items()})
        u = common & (f > 0) & (f >= .9*fr['gm']) & (fr['other'] < .05)
        if u.sum() >= 40:
            B = np.linalg.lstsq(np.stack([fr['gm'][u], fr['wm'][u], fr['csf'][u]], 1), np.stack([B0[u], rc[2400][u]*B0[u], rc[6000][u]*B0[u]], 1), rcond=None)[0][0]; out[(h, n, 0., 'H_rc_pvc')] = np.log(B[2]/B[1]) if (B > 0).all() else np.nan
    return pd.Series(out)

if __name__ == '__main__':
    if sys.argv[1] == 'check':
        d = pd.read_csv(PRIVATE / 'dwi_parcels' / f'{sys.argv[2]}.csv').set_index(KEY).value; r = recompute(sys.argv[2], '', 1.); r.index.names = KEY; e = (r-d.reindex(r.index)).abs(); print('n', len(r), 'unmatched', int(d.reindex(r.index).isna().sum()-r.isna().sum())); print(e.groupby(level=3).max().to_string())
    else:
        Q = {(x, f.stem): json.load(open(f)) for x in ('', '_light') for f in sorted((PRIVATE / ('dwi_qc'+x)).glob('sub-*.json'))}; cal = [q['sigma_calibration'] for (x, _), q in Q.items() if x == '' and q['sigma_calibration'] != 1 and q.get('sigma_calibration_source') != 'cohort_median']; med = float(np.median(cal)); print('median of', len(cal), round(med, 4))
        for (x, s), q in Q.items():
            if q['sigma_calibration'] != 1 or q.get('sigma_calibration_source') == 'cohort_median': continue
            f = PRIVATE / ('dwi_parcels'+x) / f'{s}.csv'; bak = PRIVATE / f'dwi_parcels{x}_before_recal'; bak.mkdir(exist_ok=True); shutil.copy2(f, bak / f.name); r = recompute(s, x, med); r.index.names = KEY; d = pd.read_csv(f).set_index(KEY); d.loc[r.index, 'value'] = r; d.reset_index()[['participant_id', *KEY, 'value', 'n_eff_voxels', 'coverage', 'qc']].to_csv(f, index=False)
            q.update(sigma_calibration=med, sigma_calibration_source='cohort_median', sigma_abs_cortex=q['sigma_abs_cortex']*med, sigma_rel_cortex=q['sigma_rel_cortex']*med); json.dump(q, open(PRIVATE / ('dwi_qc'+x) / f'{s}.json', 'w'), indent=1); print(x or 'main', s)
