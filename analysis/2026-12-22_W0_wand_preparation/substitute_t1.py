"""Two official ses-02 T1w files are truncated (sub-14445: 100 of 192 sagittal slices; sub-77660: 59). Use the complete ses-03 T1w, rigidly
moved into the ses-02 scanner frame by editing its header only (no resampling), so every downstream transform keeps its meaning."""
import json, sys, numpy as np, nibabel as nib, SimpleITK as sitk
from scipy.ndimage import map_coordinates
import anat, retrieve
from account import PRIVATE
for s in ('sub-14445', 'sub-77660'):
    tab = retrieve.table(); a = nib.load(retrieve.fetch(f'{s}/ses-02/anat/{s}_ses-02_T1w.nii.gz', tab)); b = nib.load(retrieve.fetch(f'{s}/ses-03/anat/{s}_ses-03_T1w.nii.gz', tab)); A, B = a.get_fdata(), b.get_fdata()
    hdr = anat.ants_rigid(A, a.affine, B, b.affine, PRIVATE / 'scratch' / f'{s}_sub', header_init=True); com = anat.ants_rigid(A, a.affine, B, b.affine, PRIVATE / 'scratch' / f'{s}_sub', header_init=False)
    def score(X):
        q = np.argwhere(A > np.percentile(A, 60))[::97]; w = nib.affines.apply_affine(np.linalg.inv(b.affine) @ np.linalg.inv(X) @ a.affine, q).T; return float(np.corrcoef(A[tuple(q.T)], map_coordinates(B, w, order=1))[0, 1])
    X = max((hdr, com), key=score); print(s, 'overlap correlation header-start %.3f, mass-centre start %.3f' % (score(hdr), score(com)))
    d = PRIVATE / 'n4' / s; d.mkdir(exist_ok=True); t = d / 'raw_moved.nii.gz'; nib.save(nib.Nifti1Image(B.astype(np.float32), X @ b.affine), t); i = sitk.ReadImage(str(t), sitk.sitkFloat32); m = sitk.OtsuThreshold(i, 0, 1, 200); f = sitk.N4BiasFieldCorrectionImageFilter(); f.SetNumberOfThreads(3)
    f.Execute(sitk.Shrink(i, [4]*3), sitk.Shrink(m, [4]*3)); sitk.WriteImage(i/sitk.Exp(f.GetLogBiasFieldAsImage(i)), str(d / 'T1.nii.gz')); t.unlink(); np.savetxt(PRIVATE / 'transforms' / f'{s}_from-ses03T1w_to-ses02T1w_world-RAS.txt', X, fmt='%.9f')
