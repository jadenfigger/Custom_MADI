"""Cortical surface rendering from the DWI-space aparc+aseg (no FreeSurfer surfaces are shipped with the CDMD).

Per hemisphere: the cerebral voxels of that hemisphere (cortex, cerebral WM, deep GM, ventricles; no cerebellum or
brainstem) are filled, Gaussian-smoothed and turned into a smooth outer surface by marching cubes, then lightly
inflated (Laplacian smoothing) so that the gyral pattern reads like an inflated FreeSurfer surface. Vertex values
are Gaussian-weighted averages (sigma 2.5 mm, radius 6 mm) of the cortical-GM voxels of that hemisphere inside the
cohort inclusion mask; vertices with no such voxel nearby (medial wall, callosal cut) are drawn dark grey.
Rendering is matplotlib Poly3DCollection with Lambert shading and an orthographic camera.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib import colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

LEFT = {2, 4, 5, 10, 11, 12, 13, 17, 18, 26, 28, 30, 31} | set(range(1000, 1036))
RIGHT = {41, 43, 44, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63} | set(range(2000, 2036))
SHARED = {77, 251, 252, 253, 254, 255, 14}        # split by the midline x
CTX = {"lh": set(range(1000, 1036)), "rh": set(range(2000, 2036))}
MEDIAL_GREY = np.array([0.22, 0.22, 0.24])

# colour map in the spirit of the NEXI/SMEX cortical figures: dark plum -> lavender -> green -> yellow -> red
CORTEX_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "cortex", ["#2a0f24", "#5b4a78", "#9a98c4", "#22b14c", "#c8e021", "#ffd400", "#ff8c00", "#ff2a12"])


@lru_cache(maxsize=4)
def hemi_mesh(sub: str, hemi: str, ses: str = "ses-01", part: str = "real"):
    """Smoothed, lightly inflated outer surface of one cerebral hemisphere: (verts_mm, faces, gm_xyz, gm_flat_idx)."""
    g = C.get_geom(sub, ses, part)
    seg = g.seg
    shape = seg.shape
    ii, jj, kk = np.indices(shape)
    xyz = np.c_[ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)] @ g.affine.T
    x_world = xyz[:, 0].reshape(shape)
    own = LEFT if hemi == "lh" else RIGHT
    m = np.isin(seg, list(own))
    mid = np.isin(seg, list(SHARED)) & ((x_world < 0) if hemi == "lh" else (x_world >= 0))
    m = m | mid
    m = ndimage.binary_closing(m, iterations=1)
    m = ndimage.binary_fill_holes(m)
    pad = 4
    mp = np.pad(m.astype(float), pad)
    sm = ndimage.gaussian_filter(mp, sigma=0.9)
    verts, faces, _n, _v = measure.marching_cubes(sm, level=0.5)
    verts = verts - pad
    verts_mm = np.c_[verts, np.ones(len(verts))] @ g.affine.T
    verts_mm = verts_mm[:, :3]
    raw = verts_mm.copy()
    verts_mm = inflate(verts_mm, faces, iterations=8, lam=0.5)
    # FreeSurfer-like 'sulc': how far each raw vertex sits inside a heavily smoothed copy of the surface
    smooth = inflate(raw, faces, iterations=60, lam=0.6)
    nrm = vertex_normals(smooth, faces)
    sulc = ((raw - smooth) * nrm).sum(1)
    # cortical-GM voxels of this hemisphere inside the inclusion mask (sampling targets)
    gm = np.isin(seg, list(CTX[hemi])) & g.keep
    gm_flat = np.flatnonzero(gm.ravel())
    return verts_mm, faces, xyz[gm_flat, :3], gm_flat, raw, sulc


def vertex_normals(v, faces):
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def neighbours(faces, n):
    import scipy.sparse as sp
    i = np.r_[faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    j = np.r_[faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return A, deg


def inflate(v, faces, iterations=10, lam=0.5):
    A, deg = neighbours(faces, len(v))
    deg = np.maximum(deg, 1)
    for _ in range(iterations):
        v = (1 - lam) * v + lam * (A @ v) / deg[:, None]
    return v


def sample(sub: str, hemi: str, vol_ras: np.ndarray, sigma=2.5, radius=6.0, smooth_iter=3,
           ses: str = "ses-01", part: str = "real"):
    """Vertex values from a canonical-RAS volume: Gaussian-weighted mean of nearby cortical-GM voxels (NaN if none)."""
    verts_mm, faces, gm_xyz, gm_flat, orig, _sulc = hemi_mesh(sub, hemi, ses, part)
    vals = vol_ras.ravel()[gm_flat].astype(float)
    ok = np.isfinite(vals)
    tree = cKDTree(gm_xyz[ok])
    v_ok = vals[ok]
    out = np.full(len(orig), np.nan)
    for n, nb in enumerate(tree.query_ball_point(orig, radius)):
        if nb:
            d2 = ((gm_xyz[ok][nb] - orig[n]) ** 2).sum(1)
            w = np.exp(-0.5 * d2 / sigma ** 2)
            out[n] = (w * v_ok[nb]).sum() / w.sum()
    A, deg = neighbours(faces, len(out))
    for _ in range(smooth_iter):
        f = np.isfinite(out)
        s = A @ np.where(f, out, 0.0)
        c = A @ f.astype(float)
        out = np.where(f, (out + s) / (1 + c), np.nan)
    return out


def sample_nearest(sub: str, hemi: str, vol_ras: np.ndarray, radius=4.0, ses: str = "ses-01", part: str = "real"):
    """Unsmoothed vertex values: the nearest cortical-GM voxel of the inclusion mask within `radius` mm (NaN if none),
    no Gaussian weighting and no mesh smoothing."""
    _verts, _faces, gm_xyz, gm_flat, orig, _sulc = hemi_mesh(sub, hemi, ses, part)
    vals = vol_ras.ravel()[gm_flat].astype(float)
    ok = np.isfinite(vals)
    d, i = cKDTree(gm_xyz[ok]).query(orig, k=1, distance_upper_bound=radius)
    out = np.full(len(orig), np.nan)
    hit = np.isfinite(d)
    out[hit] = vals[ok][i[hit]]
    return out


def render(ax, sub, hemi, vals, cmap, norm, view="lateral", ses="ses-01", part="real"):
    """Draw one hemisphere view on a 3D axis (orthographic, Lambert-shaded)."""
    verts, faces, _g, _f, _raw, sulc = hemi_mesh(sub, hemi, ses, part)
    tri = verts[faces]
    with np.errstate(invalid="ignore"):
        fv = np.nanmean(vals[faces], axis=1) if np.isfinite(vals).any() else np.full(len(faces), np.nan)
    rgb = np.where(np.isfinite(fv)[:, None], cmap(norm(np.nan_to_num(fv)))[:, :3], MEDIAL_GREY)
    lateral = view == "lateral"
    cam = np.array([-1.0, 0.0, 0.0]) if (hemi == "lh") == lateral else np.array([1.0, 0.0, 0.0])
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = cam + np.array([0.0, 0.35, 0.55])
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.clip(np.abs(nrm @ light), 0, 1)
    fs = sulc[faces].mean(1)
    shade *= 1.0 - 0.22 * np.clip(-fs / (np.percentile(np.abs(fs), 90) + 1e-9), 0, 1)   # sulci darker
    fc = np.clip(rgb * shade[:, None], 0, 1)
    coll = Poly3DCollection(tri, facecolors=fc, edgecolors=fc, linewidths=0.25, antialiased=False)
    ax.add_collection3d(coll)
    c = verts.mean(0)
    r = (verts.max(0) - verts.min(0)).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_proj_type("ortho")
    ax.view_init(elev=0, azim=180 if cam[0] < 0 else 0)
    ax.set_axis_off()
    ax.set_facecolor("black")
    ax.margins(0)
