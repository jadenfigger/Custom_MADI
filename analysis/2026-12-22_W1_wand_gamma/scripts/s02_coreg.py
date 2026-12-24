"""W0 labels (ses-02 T1w) -> official MEG co-registered ses-03 brain (CTF head axes). Run with the W0 environment (ANTs), read-only on W0.
usage: s02_coreg.py k n   (shard k of n).  Output PRIV/coreg/<sub>.npz: label points (CTF mm), single-shell surface, QC numbers."""
import sys, uuid, numpy as np, nibabel as nib, pandas as pd, ants
from scipy import ndimage as ndi
from w1 import *
CODES = {'pericalcarine': 21, 'cuneus': 5, 'lingual': 13, 'lateraloccipital': 11, 'precentral': 24, 'postcentral': 22}
P = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])      # CTF (x ant, y left, z up) -> RAS-like axes

def to_ants(d, aff):
    f = PRIV / 'tmp' / f'{uuid.uuid4().hex}.nii.gz'; f.parent.mkdir(exist_ok=True); nib.save(nib.Nifti1Image(d.astype('f4'), aff), f); im = ants.image_read(str(f)); f.unlink(); return im

def icosphere(n=4):
    t = (1 + 5**.5) / 2; v = np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]], float)
    f = np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True); v = list(map(tuple, v))
    for _ in range(n):
        c, g = {}, []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in c: m = np.add(v[a], v[b]); v.append(tuple(m / np.linalg.norm(m))); c[k] = len(v) - 1
            return c[k]
        for a, b, d in f: x, y, z = mid(a, b), mid(b, d), mid(d, a); g += [[a,x,z],[b,y,x],[d,z,y],[x,y,z]]
        f = np.array(g)
    return np.array(v), f

def one(sub):
    c = nib.load(COREG / f'{sub}_ses-03_T1w_coregCTF_brainonly.nii'); a = c.affine.copy(); vox = np.linalg.norm(a[:3, :3], axis=0)
    scale = 10. if vox.max() < 0.5 else 1.; a[:3] *= scale                       # files are in cm although the header says mm
    ref = np.nan_to_num(np.asarray(c.dataobj, 'f4')); bm = ref > 0
    fi = pd.read_csv(REL / 'file_index.csv').set_index('participant_id').loc[sub]; lab = nib.load(W0 / fi['labels']); L = np.asarray(lab.dataobj).astype(int)
    orig = nib.load(W0 / 'fastsurfer' / sub / 'mri/orig.mgz'); mov = np.asarray(orig.dataobj, 'f4') * (L > 0)
    # the CTF frame is pitched ~40 deg from the scanner axes: register on the (scanner-aligned) voxel grid, then use the official affine
    zs = np.linalg.norm(a[:3, :3], axis=0); D = (P @ a)[:3, :3] / zs; ax = np.deg2rad(40); U = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]]) @ D
    sp = np.zeros((3, 3))
    for j in range(3): sp[np.abs(U[:, j]).argmax(), j] = np.sign(U[np.abs(U[:, j]).argmax(), j])
    assert abs(np.linalg.det(sp)) == 1; g = np.eye(4); g[:3, :3] = sp * zs
    g[:3, 3] = nib.affines.apply_affine(orig.affine, np.argwhere(mov > 0)[::50]).mean(0) - nib.affines.apply_affine(g, np.argwhere(bm)[::50]).mean(0)
    F, M = to_ants(ref, g), to_ants(mov, orig.affine); back = a @ np.linalg.inv(g)      # grid frame -> CTF mm
    F2, M2 = ants.resample_image(F, (2, 2, 2)), ants.resample_image(M, (2, 2, 2))
    def cc(r): w = r['warpedmovout'].numpy(); q = F2.numpy(); k = (q > 0) & (w > 0); return np.corrcoef(q[k], w[k])[0, 1]
    r = ants.registration(F2, M2, 'Affine', aff_metric='mattes', random_seed=1)
    if cc(r) < .75:                                                              # one retry: contrast-normalised images, rigid stage first
        n = lambda im: ants.iMath(ants.n4_bias_field_correction(im, mask=ants.get_mask(im)), 'Normalize'); a2, b2 = n(F2), n(M2); q = ants.registration(a2, b2, 'Rigid', aff_metric='mattes', random_seed=1)
        q = ants.registration(a2, b2, 'Affine', initial_transform=q['fwdtransforms'][0], aff_metric='mattes', random_seed=1); q['warpedmovout'] = ants.apply_transforms(F2, M2, q['fwdtransforms']); r = q if cc(q) > cc(r) else r
    pts = {}                                                                     # moving points -> fixed: apply the inverse of the image transform
    def tofix(x):                                                                # x in RAS mm; ANTs points are LPS
        q = pd.DataFrame(x * [-1, -1, 1], columns=list('xyz')); o = ants.apply_transforms_to_points(3, q, r['fwdtransforms'], whichtoinvert=[True])
        return o[list('xyz')].to_numpy() * [-1, -1, 1]
    X, N = [], []
    for n, k in CODES.items():
        for h, b in ((0, 1000), (1, 2000)):
            i = np.argwhere(L == b + k); X.append(nib.affines.apply_affine(lab.affine, i)); N += [(n, h)] * len(i)
    X = tofix(np.vstack(X)); ctf = nib.affines.apply_affine(back, X)
    allp = tofix(nib.affines.apply_affine(lab.affine, np.argwhere(L > 0)[::50])); iv = np.rint(nib.affines.apply_affine(np.linalg.inv(g), allp)).astype(int)
    ok = ((iv >= 0) & (iv < bm.shape)).all(1); inside = np.zeros(len(iv), bool); inside[ok] = ndi.binary_closing(bm, iterations=2)[tuple(iv[ok].T)]
    wm = r['warpedmovout'].numpy(); fm = F2.numpy(); m = (fm > 0) & (wm > 0); corr = np.corrcoef(fm[m], wm[m])[0, 1]
    # single shell: outermost brain radius along 2562 directions, smoothed over neighbours, +2 mm
    B = nib.affines.apply_affine(a, np.argwhere(bm & ~ndi.binary_erosion(bm))); cen = nib.affines.apply_affine(a, np.argwhere(bm)[::20]).mean(0)
    v, f = icosphere(4); d = B - cen; rad = np.linalg.norm(d, axis=1); u = d / rad[:, None]; R = np.zeros(len(v))
    for i in range(0, len(v), 200): R[i:i+200] = np.where(v[i:i+200] @ u.T > np.cos(np.deg2rad(5)), rad, 0).max(1)
    from scipy.sparse import coo_matrix
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),)*2).tocsr(); A = ((A + A.T) > 0).astype(float); A = A.multiply(1 / A.sum(1))
    for _ in range(5): R = .5 * R + .5 * (A @ R)
    hs = [l.split() for l in open(PRIV / 'raw' / sub / 'ses-01/meg' / f'{sub}_ses-01_headshape.pos').read().splitlines()[1:]]
    hp = np.array([[float(z) for z in l[1:4]] for l in hs if l and l[0] == 'EXTRA' and len(l) >= 4]) * 10 if (PRIV / 'raw' / sub).exists() else np.zeros((0, 3))
    gap = np.nan
    if len(hp):                                                                  # scalp points above the ears: distance outside the shell
        if np.linalg.norm(hp, axis=1).max() < 80: hp = hp * 2.54                     # a few official headshapes are stored in inches
        q = hp - cen; q = q[hp[:, 2] > 40]; w = np.linalg.norm(q, axis=1); gap = np.median(w - R[np.argmax((q / w[:, None]) @ v.T, 1)]); sd = np.std(w - R[np.argmax((q / w[:, None]) @ v.T, 1)])
    else: sd = np.nan
    np.savez(REG / f'{sub}.npz', pts=ctf.astype('f4'), name=np.array([n for n, _ in N]), hemi=np.array([h for _, h in N], 'i1'), verts=cen + v * (R + 2)[:, None], tris=f, corr=corr, inside=inside.mean(), scale=scale, gap=gap, gap_sd=sd, nhp=len(hp))
    return f'{sub} corr {corr:.3f} inside {inside.mean():.3f} scalp gap {gap:.1f} sd {sd:.1f} mm n{len(hp)} stretch {np.round(np.linalg.svd(ants.read_transform(r["fwdtransforms"][0]).parameters[:9].reshape(3,3))[1],3)}'

if __name__ == '__main__':
    REG.mkdir(parents=True, exist_ok=True); k, n = int(sys.argv[1]), int(sys.argv[2])
    e = pd.read_csv(REL / 'W1_eligibility.csv'); subs = sys.argv[3:] or list(e[e.status.isin(['eligible', 'eligible_no_demographics', 'reduced_correction_sensitivity_only'])].participant_id)[k::n]
    for s in subs:
        if (REG / f'{s}.npz').exists() and not sys.argv[3:]: continue
        try: print(one(s), flush=True)
        except Exception as x: print(s, 'FAILED', type(x).__name__, x, flush=True)
