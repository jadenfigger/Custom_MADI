"""C3 shared code: resampling, parcellation, spatial nulls, regression helpers. No participant data."""
from pathlib import Path
import numpy as np, nibabel as nib
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]; STUDY = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external" / "c3_reference_maps"; NM = EXT / "neuromaps"; BB = EXT / "bigbrain"
FS = {"L": "lh", "R": "rh"}
EXCLUDE = {"unknown", "corpuscallosum", "medialwall"}
LOBE = {**dict.fromkeys("superiorfrontal rostralmiddlefrontal caudalmiddlefrontal parsopercularis parstriangularis parsorbitalis "
        "lateralorbitofrontal medialorbitofrontal precentral frontalpole".split(), "frontal"),
        **dict.fromkeys("postcentral paracentral superiorparietal inferiorparietal supramarginal precuneus".split(), "parietal"),
        **dict.fromkeys("superiortemporal middletemporal inferiortemporal bankssts fusiform transversetemporal entorhinal "
        "temporalpole parahippocampal".split(), "temporal"),
        **dict.fromkeys("lateraloccipital lingual cuneus pericalcarine".split(), "occipital"),
        **dict.fromkeys("rostralanteriorcingulate caudalanteriorcingulate posteriorcingulate isthmuscingulate insula".split(), "cingulo-insular")}

def gii(p): return [d.data for d in nib.load(p).darrays]

def bary_weights(src, tri, tgt, k=24):
    """Barycentric (vertex index, weight) of each target point in the spherical source mesh."""
    src = src / np.linalg.norm(src, axis=1, keepdims=True); tgt = tgt / np.linalg.norm(tgt, axis=1, keepdims=True)
    P = src[tri]; c = P.mean(1); tree = cKDTree(c / np.linalg.norm(c, axis=1, keepdims=True))
    _, cand = tree.query(tgt, k=k, workers=-1)
    idx = np.zeros((len(tgt), 3), int); w = np.zeros((len(tgt), 3)); best = np.full(len(tgt), -np.inf)
    for j in range(k):
        todo = np.flatnonzero(best < -1e-6)
        if not len(todo): break
        t = cand[todo, j]; a, b, d = P[t, 0], P[t, 1], P[t, 2]; q = tgt[todo]
        # ray/triangle-plane solution: q ~ wa*a + wb*b + wd*d, normalised to sum 1
        W = np.stack([np.einsum("ij,ij->i", q, np.cross(b, d)), np.einsum("ij,ij->i", q, np.cross(d, a)),
                      np.einsum("ij,ij->i", q, np.cross(a, b))], 1)
        det = np.einsum("ij,ij->i", a, np.cross(b, d)); W = W / np.where(det == 0, np.nan, det)[:, None]
        W = W / W.sum(1, keepdims=True); m = np.nan_to_num(W.min(1), nan=-np.inf)
        up = m > best[todo]; best[todo[up]] = m[up]; idx[todo[up]] = tri[t[up]]; w[todo[up]] = W[up]
    w = np.clip(w, 0, None); return idx, w / w.sum(1, keepdims=True), best

def resample(x, bw, valid=None):
    """Barycentric resampling; targets touching any invalid source vertex (weight>0) become NaN."""
    idx, w, _ = bw; y = (np.where(np.isfinite(x), x, 0)[idx] * w).sum(1)
    if valid is not None: y[((~valid)[idx] & (w > 0)).any(1)] = np.nan
    return y

def read_annot(p):
    lab, _, names = nib.freesurfer.read_annot(p); names = np.array([n.decode() for n in names] + ["unknown"])
    return names[lab]  # -1 -> appended "unknown"

def load_parc(name, hemi):
    """Region name per fsaverage-164k vertex. DKT exists publicly only at fsaverage5: nearest-vertex upsampling."""
    h = FS[hemi]
    if name == "DK": return read_annot(EXT / f"parc/fsaverage.{h}.aparc.annot")
    f = {"DKT": "aparc.DKTatlas", "DK_from5": "aparc"}[name]; low = read_annot(EXT / f"parc/fsaverage5.{h}.{f}.annot")
    s = gii(NM / f"atlases/fsaverage/tpl-fsaverage_den-164k_hemi-{hemi}_sphere.surf.gii")[0]
    return low[cKDTree(s[:10242]).query(s, workers=-1)[1]]

def parcel_mean(x, lab, area, names):
    out, cov = [], []
    for n in names:
        m = lab == n; g = m & np.isfinite(x); cov.append(area[g].sum() / area[m].sum()); out.append(np.average(x[g], weights=area[g]) if g.any() else np.nan)
    return np.array(out), np.array(cov)

# ---------- spatial nulls ----------
def rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3))); q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0: q[:, 0] *= -1
    return q

def spin_perms(xyz, hemi, n, seed):
    """Parcel spins: centroid rotation (right mirrors left), one-to-one Hungarian reassignment within hemisphere."""
    rng = np.random.default_rng(seed); F = np.diag([-1., 1, 1]); out = np.empty((n, len(xyz)), int)
    u = xyz / np.linalg.norm(xyz, axis=1, keepdims=True); I = {h: np.flatnonzero(hemi == h) for h in "LR"}
    for k in range(n):
        R = rot(rng)
        for h, Q in (("L", R), ("R", F @ R @ F)):
            i = I[h]
            if len(i):
                r, c = linear_sum_assignment(-(u[i] @ (u[i] @ Q.T).T)); out[k, i[r]] = i[c]
    return out

def moran_basis(xyz_mid, hemi):
    """Moran eigenvectors of inverse-distance weights (cross-hemisphere distances via mirrored coordinates)."""
    p = xyz_mid.copy(); p[hemi == "R", 0] *= -1; d = np.linalg.norm(p[:, None] - p[None], axis=2)
    W = 1 / np.maximum(d, 5.0); np.fill_diagonal(W, 0); n = len(W); H = np.eye(n) - 1 / n
    lam, V = np.linalg.eigh(H @ W @ H); keep = np.abs(V.mean(0)) < 1e-8
    return V[:, keep]

def moran_null(x, V, n, rng):
    """Moran spectral randomisation (singleton): random signs on the spatial-eigenvector spectrum of x."""
    c = V.T @ (x - x.mean()); return x.mean() + (rng.choice([-1., 1.], size=(n, len(c))) * c) @ V.T

# ---------- regression ----------
def z(x, axis=0): return (x - x.mean(axis, keepdims=True)) / x.std(axis, keepdims=True)
def rk(x): return z(rankdata(x).astype(float))

def resid(Y, Z):
    """Residuals of columns/rows Y (..., n) on [1, Z]."""
    X = np.column_stack([np.ones(Y.shape[-1])] + ([Z] if Z is not None and np.size(Z) else [])); Q, _ = np.linalg.qr(X)
    return Y - (Y @ Q) @ Q.T

def pcorr(T, x, Z=None):
    a = resid(np.atleast_2d(T), Z); b = resid(np.atleast_2d(x), Z)[0]
    return (a @ b) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum())

def null_test(T, X, Z, perms, V=None, seed=0):
    """Freedman-Lane partial correlations of T with each column of X given Z.
    Residuals of T|Z are spun (or Moran-randomised if V given), added back to the fit, and re-tested.
    Returns observed r, uncorrected p and max|r| family-wise p."""
    e = resid(T[None], Z)[0]; fit = T - e
    E = e[perms] if V is None else moran_null(e, V, len(perms), np.random.default_rng(seed))
    obs = np.array([pcorr(T, x, Z)[0] for x in X.T]); N = np.stack([pcorr(fit + E, x, Z) for x in X.T], 1)
    p = (1 + (np.abs(N) >= np.abs(obs) - 1e-12).sum(0)) / (1 + len(N))
    pf = (1 + (np.abs(N).max(1)[:, None] >= np.abs(obs) - 1e-12).sum(0)) / (1 + len(N))
    return obs, p, pf

def lobe_cv(T, X, groups):
    """Leave-one-lobe-out predictive R2 (both hemispheres of a lobe held out) relative to training mean."""
    pred = np.empty_like(T); base = np.empty_like(T)
    for g in np.unique(groups):
        te = groups == g; tr = ~te; A = np.column_stack([np.ones(len(T)), X]) if np.size(X) else np.ones((len(T), 1))
        pred[te] = A[te] @ np.linalg.lstsq(A[tr], T[tr], rcond=None)[0]; base[te] = T[tr].mean()
    return 1 - ((T - pred) ** 2).sum() / ((T - base) ** 2).sum()
