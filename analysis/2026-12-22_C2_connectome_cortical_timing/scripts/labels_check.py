"""Validate released labels and the released dwi->T1w transform (labels and headers only).
Transform convention: FSL-style millimetres (voxel index x voxel size; x index reversed if the affine determinant is positive),
source = DWI grid, target = RAW T1w grid (not the conformed label grid).
Usage: python -I -B labels_check.py <dataset> <out_json>"""
import json, os, sys
import numpy as np, nibabel as nib
from scipy.ndimage import map_coordinates
def fslmat(img):
    z = np.diag([*map(float, img.header.get_zooms()[:3]), 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        f = np.eye(4); f[0, 0] = -1; f[0, 3] = img.shape[0] - 1; z = z @ f
    return z
def dwi_vox_to_world_t1(D, R, M):
    return R.affine @ np.linalg.inv(fslmat(R)) @ M @ fslmat(D)
ctx = lambda a: (a >= 1000) & (a < 3000)
if __name__ == "__main__":
    root, out = sys.argv[1:3]; res = {}
    for s in range(3, 9):
        for ses in (1, 2):
            t = f"sub-{s:02d}_ses-{ses:02d}"; b = f"{root}/derivatives/preproc/sub-{s:02d}/ses-{ses:02d}/"
            if not os.path.exists(b): continue
            D = nib.load(b + f"dwi/{t}_space-dwi_desc-dktaparcaseg_dseg.nii.gz"); A = nib.load(b + f"anat/{t}_space-T1w_desc-dktaparcaseg_dseg.nii.gz")
            W = nib.load(b + f"dwi/{t}_desc-preproc_dwi.nii.gz"); R = nib.load(f"{root}/sub-{s:02d}/ses-{ses:02d}/anat/{t}_T1w.nii.gz")
            d = np.asarray(D.dataobj).astype(int); a = np.asarray(A.dataobj).astype(int)
            M = np.loadtxt(b + f"dwi/{t}_from-dwi_to-T1w_mode-image_xfm.mat").reshape(-1, 4)[:3]; M = np.vstack([M, [0, 0, 0, 1]])
            ijk = np.stack(np.meshgrid(*map(np.arange, d.shape), indexing="ij"), 0).reshape(3, -1); r = {}
            for name, X in (("transform", dwi_vox_to_world_t1(D, R, M)), ("identity", D.affine)):
                p = (np.linalg.inv(A.affine) @ X @ np.vstack([ijk, np.ones(ijk.shape[1])]))[:3]
                m = map_coordinates(a, p, order=0, cval=0).reshape(d.shape)
                r["dice_" + name] = round(float(2 * (ctx(m) & ctx(d)).sum() / (ctx(m).sum() + ctx(d).sum())), 3)
                r["label_agreement_" + name] = round(float((m == d)[ctx(d)].mean()), 3)
            r.update(grid_ok=D.shape == W.shape[:3], affine_maxdiff=float(np.abs(D.affine - W.affine).max()), n_ctx=int(ctx(np.unique(d)).sum()),
                     nonctx=[int(x) for x in np.unique(a) if not ctx(x)])
            res[t] = r; print(t, {k: v for k, v in r.items() if k != "nonctx"})
    json.dump(res, open(out, "w"), indent=1)
