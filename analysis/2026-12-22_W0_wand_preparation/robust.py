"""Amendment D: parcel signals normalised AFTER averaging (sum of S*b0 / sum of b0), which one near-zero-b0 voxel cannot dominate, plus an instability flag for the
voxel-normalised primary H. Adds rows only; the primary H is untouched.  usage: robust.py   (all people, skips finished ones)"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, nibabel as nib
import anat
from account import PRIVATE
from diffusion import CHARMED
from fastfit import rician_invert
BAD = 1.2   # normalised b=200 signal above this is physically impossible beyond noise: b0 has dropped out

def one(a):
    x, s = a; D = PRIVATE / ('maps'+x) / s; out = PRIVATE / ('dwi_parcels_robust'+x) / f'{s}.csv'
    if out.exists(): return s
    im = nib.load(D / 'b0_mean.nii.gz'); L = lambda k: np.asarray(nib.load(D / f'{k}.nii.gz').dataobj).astype(np.float64).ravel(); b0 = L('b0_mean'); S = {b: L(f'S_{b}') for b in CHARMED}; gm = L('frac_gm'); q = json.load(open(PRIVATE / ('dwi_qc'+x) / f'{s}.json'))
    sig = L('sigma_rel')*b0*(q['sigma_calibration'] if q.get('sigma_calibration_source') == 'cohort_median' else 1)   # recal.py rescaled the tables, not the maps
    T, Ta = anat.labels(s); par = anat.fractions(T, Ta, np.loadtxt(PRIVATE / ('transforms'+x) / f'{s}_from-CHARMED_to-ses02T1w_world-RAS.txt'), im.shape, im.affine)[1]
    ok = np.isfinite(b0) & (b0 > 0) & np.all([np.isfinite(S[b]) & (S[b] > 0) for b in CHARMED], 0); R = {b: rician_invert(np.nan_to_num(S[b]*b0), np.nan_to_num(sig, nan=1.)) for b in (2400, 6000)}; rows = []
    for i, (h, k, _) in enumerate(anat.PARCELS):
        for t in (.5, .7, .8):
            u = ok & (gm >= t) & (par[i] > 0); w = par[i][u]; n = float(w.sum()); cov = n/float(par[i].sum()) if par[i].sum() else 0; qc = 'pass' if n >= 10 and cov >= .1 else 'insufficient_support'
            if n == 0: continue
            B = (w*b0[u]).sum(); v = {f'S_{b}_b0w': (w*b0[u]*S[b][u]).sum()/B for b in CHARMED}; v['H_b0w'] = np.log(v['S_6000_b0w']/v['S_2400_b0w']); r6, r2 = (w*R[6000][u]).sum(), (w*R[2400][u]).sum(); v['H_rc_b0w'] = np.log(r6/r2) if r6 > 0 else np.nan
            H = lambda m: np.log((w[m]*S[6000][u][m]).sum()/(w[m]*S[2400][u][m]).sum()); g = S[200][u] <= BAD; v['n_unstable_voxels'] = int((~g).sum()); v['H_unstable_shift'] = H(np.ones(len(w), bool)) - H(g) if g.any() else np.nan; z = w*S[6000][u]; v['top_voxel_share_S6000'] = z.max()/z.sum()
            rows += [(s, h, anat.NAME[k], t, m, float(y), n, cov, qc) for m, y in v.items()]
    out.parent.mkdir(exist_ok=True); pd.DataFrame(rows, columns='participant_id hemisphere parcel gm_threshold measurement value n_eff_voxels coverage qc'.split()).to_csv(out, index=False); return s

if __name__ == '__main__':
    J = [(x, f.stem) for x in ('', '_light') for f in sorted((PRIVATE / ('dwi_parcels'+x)).glob('*.csv'))]
    with ProcessPoolExecutor(5) as ex: print(len(list(ex.map(one, J))), 'done')
