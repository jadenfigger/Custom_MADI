"""Shared anatomy helpers: DKT labels, tissue classes, tissue-contrast DWI->T1 alignment, tissue fractions in a target grid."""
import os
import numpy as np, nibabel as nib
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from account import PRIVATE
DKT = [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35]
NAME = dict(zip(DKT, 'caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal supramarginal transversetemporal insula'.split()))
PARCELS = [(h, k, off + k) for h, off in (('L', 1000), ('R', 2000)) for k in DKT]
# bilateral regions defined from anatomy only
REGIONS = {'V1_proxy': [21], 'visual': [21, 5, 13, 11], 'M1_proxy': [24], 'S1_proxy': [22], 'paracentral': [17]}
WM = [2, 41, 77, 251, 252, 253, 254, 255]; VENT = [4, 43]; DEEP = [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]
FS = PRIVATE / 'fastsurfer'

def labels(s):
    i = nib.load(FS / s / 'mri/aparc.DKTatlas+aseg.deep.mgz'); return np.asarray(i.dataobj).astype(np.int32), i.affine

def ants_rigid(fix, fix_aff, mov, mov_aff, tmp, header_init=False):
    """World (RAS) 4x4 mapping moving->fixed, ANTs rigid Mattes MI."""
    import ants
    f, m = str(tmp) + '_f.nii.gz', str(tmp) + '_m.nii.gz'; nib.save(nib.Nifti1Image(fix.astype(np.float32), fix_aff), f); nib.save(nib.Nifti1Image(mov.astype(np.float32), mov_aff), m)
    init = None
    if header_init:   # same session: start from shared scanner coordinates, not centres of mass (which fail when fields of view differ)
        init = str(tmp) + '_id.mat'; ants.write_transform(ants.create_ants_transform(transform_type='Euler3DTransform', dimension=3), init)
    tx = ants.registration(ants.image_read(f), ants.image_read(m), type_of_transform='Rigid', aff_metric='mattes', random_seed=1, initial_transform=init); t = ants.read_transform(tx['fwdtransforms'][0]); p, c = t.parameters, t.fixed_parameters
    R = p[:9].reshape(3, 3); L = np.diag([-1, -1, 1.]); X = np.eye(4); X[:3, :3] = L @ R @ L; X[:3, 3] = L @ (p[9:] + c - R @ c)
    for q in [f, m, init or f, *tx['fwdtransforms']]:
        if os.path.exists(q): os.remove(q)
    return np.linalg.inv(X)

def tissue_affine(T, Ta, y, ijk, aff, M0, n=25000, seed=0):
    """Refine moving->T1 (12 parameters: rigid + symmetric stretch) by maximising variance of y (n, k) explained by smoothed tissue classes.
    y must NOT contain the high-b outcome. Returns matrix, parameters (deg, mm, % stretch), unexplained variance: start, rigid, affine; cortical shift mm."""
    cl = [(T >= 1000) & (T < 3000), np.isin(T, WM), np.isin(T, DEEP), np.isin(T, VENT)]; soft = [gaussian_filter(c.astype(np.float32), .8) for c in cl]; iv = np.linalg.inv(Ta)
    r = np.random.default_rng(seed); pk = r.permutation(len(ijk))[:n]; w = nib.affines.apply_affine(aff, ijk[pk]); y = y[pk]; y = (y - y.mean(0)) / y.std(0)
    cT = nib.affines.apply_affine(Ta, np.argwhere(T > 0)[::50]).mean(0); c0 = nib.affines.apply_affine(np.linalg.inv(M0), cT)
    def mat(x):
        G = np.zeros((4, 4)); a = np.deg2rad(x[:3]); G[:3, :3] = [[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]
        if len(x) > 6: d = x[6:] / 100; G[:3, :3] += [[d[0], d[3], d[4]], [d[3], d[1], d[5]], [d[4], d[5], d[2]]]
        X = expm(G); X[:3, 3] = x[3:6] + c0 - X[:3, :3] @ c0; return M0 @ X
    def cost(x):
        q = nib.affines.apply_affine(iv @ mat(x), w).T; f = np.stack([map_coordinates(s, q, order=1) for s in soft] + [np.ones(len(w))], 1); b = np.linalg.lstsq(f, y, rcond=None)[0]; return float(((y - f @ b)**2).mean())
    x0 = np.zeros(6)
    o = dict(xtol=.02, ftol=1e-6); a = minimize(cost, x0, method='Powell', options=dict(o, maxiter=5)); b = minimize(cost, np.r_[a.x, np.zeros(6)], method='Powell', options=dict(o, maxiter=4)); M = mat(b.x)
    k = np.argwhere((T >= 1000) & (T < 3000))[::40]; q = nib.affines.apply_affine(np.linalg.inv(M0), nib.affines.apply_affine(Ta, k)); d = np.linalg.norm(nib.affines.apply_affine(M, q) - nib.affines.apply_affine(M0, q), axis=1)
    return M, dict(params=b.x.round(4).tolist(), unexplained=[cost(np.zeros(6)), a.fun, b.fun], cortical_shift_mm=[float(np.median(d)), float(d.max())])

def fractions(T, Ta, M, shape, aff, n=5):
    """Supersampled (n^3) occupancy of every target voxel. Returns gm, wm, csf(+outside), other tissue, and parcel occupancy (62, nvox) sparse as dict."""
    G = np.linalg.inv(Ta) @ M @ aff; N = int(np.prod(shape)); base = np.stack(np.unravel_index(np.arange(N), shape), 1); o = (np.arange(n) + .5) / n - .5
    code = np.zeros(int(T.max()) + 1, np.uint8); code[1:] = 201; code[WM] = 200; code[[c for c in (24, 4, 5, 14, 15, 43, 44) if c < len(code)]] = 0
    for i, (_, _, l) in enumerate(PARCELS): code[l] = i + 1
    C = code[T]; cnt = {k: np.zeros(N, np.uint8) for k in (0, 200, 201)}; par = np.zeros((len(PARCELS) + 1, N), np.uint8)
    for d in np.stack(np.meshgrid(o, o, o, indexing='ij'), -1).reshape(-1, 3):
        q = np.rint((base + d) @ G[:3, :3].T + G[:3, 3]).astype(int); ok = np.all((q >= 0) & (q < T.shape), 1); v = np.zeros(N, np.uint8); q = q[ok]; v[ok] = C[q[:, 0], q[:, 1], q[:, 2]]
        for k in cnt: cnt[k] += v == k
        z = np.flatnonzero((v > 0) & (v < 200)); par[v[z], z] += 1
    par = par[1:]; f = n**3; return dict(gm=par.sum(0, dtype=np.float32)/f, wm=cnt[200].astype(np.float32)/f, csf=cnt[0].astype(np.float32)/f, other=cnt[201].astype(np.float32)/f), par.astype(np.float32)/f
