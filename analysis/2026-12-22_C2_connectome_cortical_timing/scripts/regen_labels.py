"""Regenerated labels (DEVIATIONS D1/D3) for visits whose released files are blocked, and validation where released files exist.
Needs: N4 + FastSurfer output, and register_seg.py output for sub-01. Usage: python -W ignore -B regen_labels.py <study>"""
import sys, json, os
import numpy as np, nibabel as nib
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
from common import *
study = sys.argv[1]; FS = os.path.dirname(REGEN) + "/fs"; ctx = lambda a: (a >= 1000) & (a < 3000); res = {}
for s, e in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (5, 2), (7, 1)]:
    t = tag(s, e); D = nib.load(dwi_base(s, e) + ".nii.gz"); Ti, T1 = load_int(f"{FS}/{t}/mri/aparc.DKTatlas+aseg.deep.mgz"); r = {}
    X, src = vox2t1world(s, e, False); r["transform_used"] = src
    ijk = np.stack(np.meshgrid(*map(np.arange, D.shape[:3]), indexing="ij")).reshape(3, -1)
    mk = lambda k: (lambda U: lookup(T1, np.linalg.inv(Ti.affine), U[:3, :3] @ ijk + U[:3, 3:]).reshape(D.shape[:3]))(with_scale(X, Ti, k)); d = mk(1.0)
    if s <= 2:
        nib.save(nib.Nifti1Image(T1.astype(np.int16), Ti.affine), f"{REGEN}/{t}_t1.nii.gz"); nib.save(nib.Nifti1Image(d.astype(np.int16), D.affine), f"{REGEN}/{t}_dwi.nii.gz")
    r["n_ctx_labels"] = int(ctx(np.unique(d)).sum()); sc = lambda a, b: [round(float(2 * (ctx(a) & ctx(b)).sum() / (ctx(a).sum() + ctx(b).sum())), 4), round(float((a == b)[ctx(b)].mean()), 4)]
    if os.path.exists(released(s, e, "dwi")): Q = load_int(released(s, e, "dwi"))[1]; r["dwi_dice_and_agreement"] = sc(d, Q); r["dwi_dice_and_agreement_with_1.012_scale"] = sc(mk(1.012), Q)
    if os.path.exists(released(s, e, "t1")):
        Ri, Ra = load_int(released(s, e, "t1")); P = np.argwhere(np.ones(Ra.shape, bool)).T; m = lookup(T1, np.linalg.inv(Ti.affine), Ri.affine[:3, :3] @ P + Ri.affine[:3, 3:]).reshape(Ra.shape); r["t1_dice_and_agreement"] = sc(m, Ra)
        U = with_scale(X, Ri); o = lookup(Ra, np.linalg.inv(Ri.affine), U[:3, :3] @ ijk + U[:3, 3:]).reshape(D.shape[:3]); r["reference_released_t1_labels_carried_the_same_way"] = sc(o, Q)
    res[t] = r; print(t, r, flush=True)
json.dump(res, open(f"{study}/outputs/regenerated_label_validation.json", "w"), indent=1)
