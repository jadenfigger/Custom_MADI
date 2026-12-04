"""Exploratory 15-point interpolation sensitivity for L2s, sampled P1.1 cohort.

The inserted b-values are interpolated between four measured shells and treated as
independent likelihood terms. This is intentionally a sensitivity check, not a
primary estimator, because interpolated observations are correlated.
"""
from pathlib import Path
import json
import gzip
import sys
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.interpolate import interp1d
from scipy.special import logsumexp

ROOT = Path.cwd()
OUT = ROOT / 'analysis/priority1_audits/p1_4_springer_reconciliation'
sys.path.insert(0, str(ROOT / 'analysis/cdmd_cohort/scripts'))
import common as C
LIB = np.load(ROOT / 'analysis/cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb.npz')
keep = (LIB['vis'] >= .4) & (LIB['vis'] <= .99) & (~LIB['is_free_water'].astype(bool))
ix = np.flatnonzero(keep)
par = np.column_stack((LIB['kios'][ix], LIB['rhos'][ix] / 1e6, LIB['Vs'][ix]))
logw = np.log(LIB['weights'][ix])
bv = LIB['b_values']; nb = len(bv)
four_b = np.array([200., 950., 2300., 4250.])
target_b = np.linspace(333., 5000., 15)
L4 = np.column_stack([LIB['vectors'][ix, nb + np.flatnonzero(bv == b)[0]] for b in four_b])
L15 = interp1d(four_b, L4, axis=1, fill_value='extrapolate')(target_b)

def fit(M, L):
    out = []
    l2 = np.sum(L * L, axis=1)
    for start in range(0, len(M), 80):
        x = np.ascontiguousarray(M[start:start+80], dtype=np.float32)
        sse = np.maximum(np.sum(x*x, axis=1)[:, None] + l2[None, :] - 2*x @ L.T, 0)
        wlog = logw[None, :] - sse.astype(np.float64) / (2 * .010934**2)
        w = np.exp(wlog - logsumexp(wlog, axis=1)[:, None])
        out.append((par[np.argmin(sse, axis=1)], w @ par))
    return np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out])

rows = []
for s in range(1, 15):
    sub = f'sub-{s:03d}'
    sample = np.load(ROOT / 'analysis/priority1_audits/p1_1_discrepancy_and_transfer' / f'{sub}_roi_a8.npz')
    ras, region, names = sample['ras'], sample['region'], sample['region_names']
    lowb_path = ROOT / f'data/subjects/cdmd/derivatives/madi-prep-lowb/{sub}/ses-01/dwi/{sub}_ses-01_part-real_acq-delta49_desc-shellavg_dwi.nii.gz'
    if lowb_path.exists():
        img = nib.as_closest_canonical(nib.load(str(lowb_path)))
        vol = np.asarray(img.dataobj, dtype=np.float32).reshape(-1, img.shape[-1])
        bvals = np.loadtxt(str(lowb_path).replace('.nii.gz', '.bval')).ravel()
        ii = [np.flatnonzero(bvals == x)[0] for x in four_b]
        M4 = vol[ras][:, ii] / vol[ras, 0, None]
    else:
        # Recreate the exact direction-averaged low-b shells from the raw part-real acquisition.
        geom = C.get_geom(sub, 'ses-01', 'real')
        xyz = np.array(np.unravel_index(ras, geom.shape)).T
        base = ROOT / f'data/subjects/cdmd/{sub}/ses-01/dwi/{sub}_ses-01_part-real_dwi'
        raw = nib.load(str(base) + '.nii.gz')
        orient = nib.orientations.ornt_transform(nib.orientations.io_orientation(raw.affine), nib.orientations.axcodes2ornt(('R', 'A', 'S')))
        native = nib.affines.apply_affine(nib.orientations.inv_ornt_aff(orient, raw.shape[:3]), xyz).round().astype(int)
        flat = np.ravel_multi_index(native.T, raw.shape[:3], order='F')
        r_b = np.loadtxt(str(base) + '.bval'); r_d = np.loadtxt(str(base) + '.delta')
        selection = {(49, int(b)): np.flatnonzero((r_b == b) & (r_d == 49)) for b in four_b[:2]}
        lookup = {int(v): key for key, volumes in selection.items() for v in volumes}
        sums = {key: np.zeros(len(ras), dtype=np.float64) for key in selection}
        nbytes = int(np.prod(raw.shape[:3]) * np.dtype(raw.get_data_dtype()).itemsize)
        with gzip.open(str(base) + '.nii.gz', 'rb') as stream:
            stream.read(raw.dataobj.offset)
            for vol_idx in range(max(lookup) + 1):
                block = stream.read(nbytes)
                if vol_idx in lookup:
                    sums[lookup[vol_idx]] += np.frombuffer(block, dtype=raw.get_data_dtype())[flat]
        b0 = geom.b0.ravel()[ras]
        low = {b: sums[(49, b)] / 32 / b0 for b in (200, 950)}
        hi_path = C.prep_file(sub, 'ses-01', 'real', 49)
        hi_img = nib.as_closest_canonical(nib.load(str(hi_path)))
        hi_data = np.asarray(hi_img.dataobj, dtype=np.float32).reshape(-1, hi_img.shape[-1])
        hi_b = np.loadtxt(C.prep_file(sub, 'ses-01', 'real', 49, 'bval')).ravel()
        signals = {200: low[200], 950: low[950]}
        for j, b in enumerate(hi_b[1:], 1):
            signals[int(b)] = hi_data[ras, j] / b0
        M4 = np.column_stack([signals[int(b)] for b in four_b])
    M15 = interp1d(four_b, M4, axis=1, fill_value='extrapolate')(target_b)
    for arm, M, L in [('four_measured', M4, L4), ('15_interpolated', M15, L15)]:
        a, z = fit(M, L)
        for method, pred in [('MAP', a), ('Bayes', z)]:
            for j, name in enumerate(names):
                q = pred[region == j]
                rows.append(dict(subject=sub, arm=arm, method=method, region=str(name), n=len(q),
                    kio_median=float(np.median(q[:, 0])), rho_1e6_median=float(np.median(q[:, 1])),
                    V_median_pL=float(np.median(q[:, 2])), frac_V_ge3=float(np.mean(q[:, 2] >= 3)),
                    frac_V_2to4=float(np.mean((q[:, 2] >= 2) & (q[:, 2] < 4)))))
    print(sub, 'done', flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / 'cohort_weight15_exploratory.csv', index=False)
summary = {'subjects': 14, 'sample': 'P1.1 stored 100 voxels per ROI per subject',
    'four_shell_b_s_per_mm2': four_b.tolist(), 'interpolated_b_s_per_mm2': target_b.tolist(),
    'interpretation': 'Exploratory only: interpolated correlated signals are counted as independent likelihood terms; not manuscript-primary.'}
(OUT / 'cohort_weight15_exploratory.json').write_text(json.dumps(summary, indent=2))
