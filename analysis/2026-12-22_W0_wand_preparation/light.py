"""Reduced correction for raw EPI without FSL: official topup field (Hz) + rigid motion tracked on interleaved b0 images.
NOT corrected: eddy-current distortion, slice-wise motion, outlier slices. Used for AxCaliber and as a sensitivity path for CHARMED without official eddy output."""
import numpy as np, nibabel as nib
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as Ro
import anat
READOUT, VOXSIGN = .08509, -1   # value and AP sign used in the official topup acqpar.txt; Hz -> voxels along j (sign verified on the pilot)

def motion(V, b, aff, mask, tmp):
    """World rigid volume->first b0 for every volume: ANTs on b0s, linear interpolation (rotation vector, translation) in between."""
    ib = np.flatnonzero(b < 50); P = [np.zeros(6)]; c = nib.affines.apply_affine(aff, np.argwhere(mask).mean(0)); f = V[..., ib[0]]
    for i in ib[1:]:
        X = anat.ants_rigid(f, aff, V[..., i], aff, tmp, header_init=True); P.append(np.r_[Ro.from_matrix(X[:3, :3]).as_rotvec(), X[:3, :3] @ c + X[:3, 3] - c])
    P = np.stack(P); Q = np.stack([np.interp(np.arange(V.shape[3]), ib, P[:, k]) for k in range(6)], 1); out = []
    for q in Q: R = Ro.from_rotvec(q[:3]).as_matrix(); X = np.eye(4); X[:3, :3] = R; X[:3, 3] = c + q[3:] - R @ c; out.append(X)
    return out, Q

def correct(V, b, g, aff, field, mask, tmp, pre=np.eye(4), sign=VOXSIGN, ref_aff=None):
    """V raw (x,y,z,n) -> corrected values at mask voxels (nvox, n), rotated gradients. field: Hz on the corrected CHARMED grid (same affine).
    pre: world rigid first-b0-of-this-run -> CHARMED raw b0 frame. ref_aff: affine of field/mask when the run was prescribed on a different grid (Amendment C)."""
    ref_aff = aff if ref_aff is None else ref_aff
    M, Q = motion(V, b, aff, mask, tmp); ijk = np.argwhere(mask).astype(float); ijk[:, 1] += sign*READOUT*field[mask]; iv = np.linalg.inv(aff); out = np.empty((len(ijk), V.shape[3]), np.float32); gr = g.copy(); S = np.diag([np.sign(np.linalg.det(aff[:3, :3]))*-1, 1, 1])
    A = aff[:3, :3]/np.linalg.norm(aff[:3, :3], axis=0)
    for k in range(V.shape[3]):
        X = iv @ np.linalg.inv(pre @ M[k]) @ ref_aff; out[:, k] = map_coordinates(V[..., k], nib.affines.apply_affine(X, ijk).T, order=1, cval=0)
        R = (pre @ M[k])[:3, :3]; gr[k] = S @ A.T @ R @ A @ S @ g[k]                                   # FSL gradient convention
    return out, gr, Q
