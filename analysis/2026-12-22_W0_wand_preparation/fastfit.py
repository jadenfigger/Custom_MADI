"""Batched WLS DTI / DKI (same estimator as DIPY 'WLS': weights from the OLS prediction) and the raw-data Rician noise map."""
import numpy as np
from scipy.special import ive
from scipy.ndimage import gaussian_filter

def _wls(D, X, chunk=20000):
    out = np.empty((len(X), D.shape[1])); P = np.linalg.pinv(D)
    for i in range(0, len(X), chunk):
        Y = np.log(X[i:i+chunk].astype(np.float64)); w = np.exp(2*(Y @ P.T @ D.T)); w /= w.max(1, keepdims=True)
        A = np.einsum('vk,kp->vp', w, np.einsum('ki,kj->kij', D, D).reshape(len(D), -1)).reshape(-1, D.shape[1], D.shape[1])
        out[i:i+chunk] = np.linalg.solve(A, ((w*Y) @ D)[..., None])[..., 0]
    return out

def tensors(data, b, g, mask, si):
    """MD, FA (b 0/500/1200) and MK (b 0/500/1200/2400; unclipped). b=200 excluded to limit perfusion."""
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import design_matrix as dd, eig_from_lo_tri, fractional_anisotropy
    from dipy.reconst.dki import design_matrix as dk, mean_kurtosis
    out = {}
    for typ, sh, des in (('DTI', (0, 500, 1200), dd), ('DKI', (0, 500, 1200, 2400), dk)):
        ix = np.sort(np.concatenate([si[s] for s in sh])); X = data[mask][:, ix]; ok = (X > 0).all(1) & np.isfinite(X).all(1); gt = gradient_table(b[ix], bvecs=g[ix], b0_threshold=49); D = des(gt); assert np.linalg.matrix_rank(D) == D.shape[1]
        p = _wls(D, X[ok]); e = eig_from_lo_tri(p[:, :6]); md = e[:, :3].mean(1)
        def vol(v): z = np.full(mask.shape, np.nan, np.float32); q = np.full(len(ok), np.nan, np.float32); q[ok] = v; z[mask] = q; return z
        if typ == 'DTI': out.update(MD=vol(md), FA=vol(fractional_anisotropy(np.clip(e[:, :3], 0, None))))
        else:
            mk = mean_kurtosis(np.concatenate([e, p[:, 6:21]/md[:, None]**2], 1), min_kurtosis=-np.inf, max_kurtosis=np.inf); out['MK'] = vol(mk); out['MK_implausible'] = vol((~np.isfinite(mk) | (mk < 0) | (mk > 3)).astype(np.float32))
    return out

_t = np.r_[np.linspace(0, 8, 801), np.linspace(8.1, 200, 1920)]
_mean = np.sqrt(np.pi/2)*(ive(0, _t**2/4)*(1+_t**2/2) + _t**2/2*ive(1, _t**2/4)); _sd = np.sqrt(np.clip(2+_t**2-_mean**2, 1e-9, None))

def raw_sigma(R, B, mask):
    """Rician sigma from raw (uninterpolated) magnitudes of one shell. R (nvox, ndir), B spherical-harmonic basis. Koay inversion of mean/SD; smoothed (2 voxel SD)."""
    H = B @ np.linalg.pinv(B); Z = R - R @ H.T; sd = np.sqrt((Z**2).sum(1)/(len(B)-B.shape[1])); v = np.zeros(mask.shape, np.float32); v[mask] = sd/np.interp(R.mean(1)/np.maximum(sd, 1e-6), _mean/_sd, _sd)
    w = gaussian_filter(mask.astype(np.float32), 2); return np.where(mask, gaussian_filter(v, 2)/np.maximum(w, 1e-3), np.nan).astype(np.float32)

def rician_invert(M, sigma):
    """True amplitude whose Rician mean magnitude is M (0 when M is at or below the floor)."""
    return sigma*np.interp(M/sigma, _mean, _t)
