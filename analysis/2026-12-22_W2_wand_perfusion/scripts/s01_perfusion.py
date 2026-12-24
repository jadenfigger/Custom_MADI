"""Per-participant pCASL processing. usage: s01_perfusion.py sub-XXXXX [...]
tag/control order check -> rigid LSQ realignment (tag/control zig-zag removed) -> GRE-fieldmap distortion correction checked on the
AP/PA M0 pair -> one interpolation -> pairwise difference with outlier-pair rejection -> CBF (slice-specific PLD) -> alignment to ses-02 T1w via the same-session T1w
plus a small penalised rigid correction (perfusion vs tissue class only) -> tissue fractions -> partial-volume correction -> parcel values. No diffusion data are read."""
import json, sys, time, warnings, os
import numpy as np, pandas as pd, nibabel as nib
warnings.filterwarnings('ignore')
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from scipy.optimize import minimize
from skimage.restoration import unwrap_phase
from w2common import *
import anat

def rigid(x, c):
    a = np.deg2rad(x[:3]); G = np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); M = np.eye(4); M[:3,:3] = expm(G); M[:3,3] = x[3:6]+c-M[:3,:3]@c; return M

def realign(X, aff, mask, n_pass=2, iters=6):
    """Gauss-Newton rigid least squares with a free intensity scale (as in SPM realign), on 5 mm-smoothed images. params: world deg/mm mapping reference->volume."""
    vs = np.linalg.norm(aff[:3,:3], axis=0); fw = 5/2.355/vs; Xs = np.stack([gaussian_filter(X[...,t], fw) for t in range(X.shape[3])], -1)
    ijk = np.argwhere(mask); w = apply(aff, ijk); c = w.mean(0); iv = np.linalg.inv(aff); P = np.zeros((X.shape[3], 6)); ref = Xs[..., 1:11].mean(-1)
    def samp(V, x): return map_coordinates(V, apply(iv@rigid(x, c), w).T, order=1, mode='nearest')
    for ps in range(n_pass):
        J = []
        for k, e in enumerate([.2]*3+[.3]*3):
            d = np.zeros(6); d[k] = e; J.append((samp(ref, d)-samp(ref, -d))/(2*e))
        r0 = samp(ref, np.zeros(6)); A = np.stack(J+[r0], 1); pA = np.linalg.pinv(A)
        for t in range(X.shape[3]):
            for _ in range(iters):
                # reference sampled with inverse update: volume at x ~ s*ref -> linear step
                v = samp(Xs[..., t], P[t]); b = pA@(v/ (v@r0/(r0@r0)) - r0); step = -b[:6]; P[t] += step
                if np.abs(step).max() < .003: break
        acc = [map_coordinates(Xs[..., t], apply(iv@rigid(P[t], c)@aff, np.indices(mask.shape).reshape(3,-1).T).T, order=1, mode='nearest') for t in range(X.shape[3])]
        ref = np.mean(acc, 0).reshape(mask.shape).astype(np.float32)
    return P, c

def field_hz(s, tmpdir):
    f = DL/s/'ses-03/fmap'; ph, aff = load(f/f'{s}_ses-03_phasediff.nii.gz'); mg, _ = load(f/f'{s}_ses-03_magnitude1.nii.gz'); j = json.load(open(f/f'{s}_ses-03_phasediff.json'))
    dte = j['EchoTime2']-j['EchoTime1']; ph = ph.squeeze(); mg = mg.squeeze(); mg = mg if mg.ndim == 3 else mg[..., 0]
    m = mg > .12*np.percentile(mg, 98); rad = (ph/4096*np.pi) if np.abs(ph).max() > 10 else ph
    u = unwrap_phase(np.ma.array(rad, mask=~m), rng=0); u = np.where(m, u.filled(0), 0); u -= 2*np.pi*np.round(np.median(u[m])/(2*np.pi)); hz = u/(2*np.pi*dte)
    vs = np.linalg.norm(aff[:3,:3], axis=0); sg = 3/vs; W = gaussian_filter(m.astype(np.float32), sg); wide = gaussian_filter(m.astype(np.float32), sg*3)
    a = gaussian_filter(np.where(m, hz, 0).astype(np.float32), sg)/np.maximum(W, 1e-3); b = gaussian_filter(np.where(m, hz, 0).astype(np.float32), sg*3)/np.maximum(wide, 1e-3)
    return np.where(W > .3, a, np.where(wide > .02, b, 0)).astype(np.float32), aff, mg

def perf_rigid(T, Ta, pwi, ijk, aff, M0, sd=2.):
    """Small rigid correction around the shared scanner coordinates of the session: maximise the variance of the perfusion-weighted ratio explained by
    tissue-class occupancy (GM incl. deep, WM, ventricle), with a Gaussian prior of sd 2 mm / 2 deg. Uses tissue class only: no parcel identity, no diffusion.
    Static-contrast costs were rejected on 4 pilot people outside the cohort (logs/registration_pilot.txt)."""
    vs = np.linalg.norm(Ta[:3,:3], axis=0); soft = [gaussian_filter(c.astype(np.float32), 1.6/vs) for c in (((T >= 1000)&(T < 3000))|np.isin(T, anat.DEEP), np.isin(T, anat.WM), np.isin(T, anat.VENT))]
    iv = np.linalg.inv(Ta); w = apply(aff, ijk); y = np.clip(pwi, *np.percentile(pwi, [2, 98])); y = (y-y.mean())/y.std(); c0 = w.mean(0); n = len(y)
    def ev(x):
        q = apply(iv@M0@rigid(x, c0), w).T; f = np.stack([map_coordinates(s, q, order=1) for s in soft]+[np.ones(n)], 1); b = np.linalg.lstsq(f, y, rcond=None)[0]; return float(((y-f@b)**2).mean())
    cost = lambda x: ev(x)+.02*(x**2).sum()/(2*sd**2); r = min((minimize(cost, np.array(x0, float), method='Powell', options=dict(xtol=.03, ftol=1e-5, maxiter=5)) for x0 in ([0.]*6, [0,0,0,0,0,2.])), key=lambda r: r.fun)
    return M0@rigid(r.x, c0), dict(params=r.x.round(3).tolist(), unexplained=[ev(np.zeros(6)), ev(r.x)])

def fractions(T, Ta, M, shape, aff, n=(5,5,6), fill=5/6):
    """Supersampled occupancy; the 5 mm excited slab fills only 5/6 of the 6 mm slice spacing. par[i]: occupancy of anat.PARCELS[i]."""
    G = np.linalg.inv(Ta)@M@aff; N = int(np.prod(shape)); base = np.stack(np.unravel_index(np.arange(N), shape), 1); o = [(np.arange(k)+.5)/k-.5 for k in n]; o[2] = o[2]*fill
    code = np.zeros(int(T.max())+1, np.uint8); code[1:] = 201; code[anat.WM] = 200; code[[c for c in (24,4,5,14,15,43,44) if c < len(code)]] = 0; code[[c for c in anat.DEEP if c < len(code)]] = 202
    for i, (_, _, l) in enumerate(anat.PARCELS): code[l] = i+1
    C = code[T]; cnt = np.zeros((4, N), np.float32); par = np.zeros((63, N), np.uint8)
    for d in np.stack(np.meshgrid(*o, indexing='ij'), -1).reshape(-1, 3):
        q = np.rint((base+d)@G[:3,:3].T+G[:3,3]).astype(int); ok = np.all((q >= 0)&(q < T.shape), 1); v = np.zeros(N, np.uint8); q = q[ok]; v[ok] = C[q[:,0],q[:,1],q[:,2]]
        for a, k in enumerate((0, 200, 201, 202)): cnt[a] += v == k
        z = np.flatnonzero((v > 0)&(v < 200)); par[v[z], z] += 1
    f = np.prod(n); return dict(gm=par[1:].sum(0, dtype=np.float32)/f, csf=cnt[0]/f, wm=cnt[1]/f, other=cnt[2]/f, deep=cnt[3]/f), par[1:].astype(np.float32)/f

def lr_weights(F, valid, shape, k=2):
    """In-plane (2k+1)^2 linear-regression partial-volume kernel (Asllani 2008). Returns per-voxel neighbour index and GM / WM / CSF solution weights."""
    N = F.shape[0]; ijk = np.stack(np.unravel_index(np.arange(N), shape), 1); tgt = np.flatnonzero(valid & (F[:,0] > .1)); off = [(i, j) for i in range(-k, k+1) for j in range(-k, k+1)]
    idx = np.zeros((len(tgt), len(off)), int); use = np.zeros((len(tgt), len(off)), bool)
    for a, (i, j) in enumerate(off):
        q = ijk[tgt]+[i, j, 0]; ok = np.all((q >= 0)&(q < shape), 1); r = np.ravel_multi_index(q.clip(0, np.array(shape)-1).T, shape); idx[:, a] = r; use[:, a] = ok & valid[r]
    A = F[idx]*use[..., None]; AtA = np.einsum('nki,nkj->nij', A, A)+np.eye(F.shape[1])*1e-3; W = np.einsum('nij,nkj->nik', np.linalg.inv(AtA), A)   # n x tissue x neighbours
    return tgt, idx, W, use.sum(1)

def main(s, pre=None, field_moved=False):
    pre = np.eye(4) if pre is None else pre; t0 = time.time(); d = DL/s/'ses-03'; (OUT/s).mkdir(parents=True, exist_ok=True); tmp = P2/'scratch'; tmp.mkdir(exist_ok=True); tmp = tmp/s
    X, aff = load(d/f'perf/{s}_ses-03_acq-PCASL_cbf.nii.gz'); js = json.load(open(d/f'perf/{s}_ses-03_acq-PCASL_cbf.json')); A, affA = load(d/f'perf/{s}_ses-03_dir-AP_m0scan.nii.gz'); B, affB = load(d/f'fmap/{s}_ses-03_dir-PA_m0scan.nii.gz')
    jm = json.load(open(d/f'perf/{s}_ses-03_dir-AP_m0scan.json')); shp = X.shape[:3]; nv = X.shape[3]; assert shp == (64,64,22), shp
    qc = dict(repositioned=bool(np.abs(pre-np.eye(4)).max() > 0), field_moved=field_moved, participant_id=s, n_vol=nv, series=js['SeriesDescription'], TR=js['RepetitionTime'], TE=js['EchoTime'], TR_M0=jm['RepetitionTime'], norm='NORM' in js['ImageType'], norm_m0='NORM' in jm['ImageType'], time=js['AcquisitionTime'], pe=js['PhaseEncodingDirection'], n_m0=A.shape[3] if A.ndim == 4 else 1)
    A = A if A.ndim == 4 else A[..., None]; B = B if B.ndim == 4 else B[..., None]; a, b = A.mean(-1), B.mean(-1); qc['m0_vol1_over_rest'] = float(np.median((A[..., 0]/np.maximum(A[..., 1:].mean(-1), 1))[a > .5*np.percentile(a, 98)])) if A.shape[3] > 1 else np.nan
    st = np.array(js.get('SliceTiming', np.linspace(0, .7275, 22))); qc['slice_time_max'] = float(st.max()); qc['slices_ascending'] = bool((np.diff(st) > 0).all()); pld = PLD0+st
    mk = a > .3*np.percentile(a, 98); g = X[mk].mean(0); raw = g[1::2]-g[0::2]; qc['tag_first_sign_consistency'] = float((raw > 0).mean())
    L = np.zeros(shp, bool); L[:32] = True; Ant = np.zeros(shp, bool); Ant[:, 32:] = True
    qc['sign_consistency_quadrants'] = [float(((X[mk&h&v].mean(0)[1::2]-X[mk&h&v].mean(0)[0::2]) > 0).mean()) for h in (L, ~L) for v in (Ant, ~Ant)]   # vessel-encoded cycles would flip these
    P, c = realign(X, aff, mk); alt = np.where(np.arange(nv)%2, 1., -1.); alt -= alt.mean(); D = np.stack([np.ones(nv), np.linspace(-1, 1, nv), alt], 1); zz = np.linalg.lstsq(D, P, rcond=None)[0][2]; P = P-np.outer(alt, zz)
    qc['zigzag_mm_deg'] = zz.round(4).tolist(); r = 50; dP = np.diff(P, axis=0); fd = np.abs(dP[:, 3:]).sum(1)+np.deg2rad(np.abs(dP[:, :3])).sum(1)*r; qc.update(fd_mean=float(fd.mean()), fd_max=float(fd.max()), motion_abs_max_mm=float(np.linalg.norm(P[:, 3:], axis=1).max()), motion_rms=float(np.sqrt((P[:, 3:]**2).sum(1).mean())))
    # distortion field sampled on the ASL grid; displacement along world y (axial slices, phase encoding = image j)
    hz, fa, mg = field_hz(s, tmp); tr = js['TotalReadoutTime']; ngrid = np.indices(shp).reshape(3, -1).T; wA = apply(aff, ngrid)
    F = map_coordinates(hz, apply(np.linalg.inv(fa)@(pre if field_moved else np.eye(4)), wA).T, order=1, mode='nearest').reshape(shp); pax, pam = ('ij'.index(k['PhaseEncodingDirection'][0]) for k in (js, jm));  med = float(np.median(F[mk])); shift = (F-med)*tr*js['ReconMatrixPE']/(js['ReconMatrixPE']-1)  # voxels along j = Hz x total readout
    def warp(V, sg, Aff, M=np.eye(4), order=1):
        q = np.indices(shp).reshape(3, -1).astype(float).copy(); q[pam] += sg*shift.ravel(); return map_coordinates(V, apply(np.linalg.inv(Aff)@M@aff, q.T).T, order=order, mode='nearest').reshape(shp)
    cc = lambda u, v: float(np.corrcoef(u[mk], v[mk])[0, 1]); nz = lambda u: u/np.median(u[mk])
    qc['ap_pa_corr'] = dict(none=cc(a, b), plus=cc(warp(a, 1, affA), warp(b, -1, affB)), minus=cc(warp(a, -1, affA), warp(b, 1, affB))); qc['shift_vox_p95'] = float(np.percentile(np.abs(shift[mk]), 95))
    SG = SIGN; m0 = warp(a, SG, affA, order=1)
    # one-step resampling: distortion (reference space) then motion
    Y = np.empty_like(X); iv = np.linalg.inv(aff); q = np.indices(shp).reshape(3, -1).astype(float); q[pax] += SG*shift.ravel(); wq = apply(aff, q.T)
    for t in range(nv): Y[..., t] = map_coordinates(spline_filter(X[..., t], order=3, output=np.float32), apply(iv@rigid(P[t], c), wq).T, order=3, prefilter=False, mode='nearest').reshape(shp)
    # M0 -> ASL series alignment (seconds apart, different contrast): Mattes MI from scanner coordinates
    ctl = Y[..., 1::2].mean(-1)   # M0 (acquired seconds earlier) is used in scanner coordinates: contrast-based M0-to-series alignment is misled by background suppression
    # anatomy: ses-03 T1w -> ses-02 T1w (rigid), then ASL -> T1w refinement
    T, Ta = anat.labels(s); o = nib.load(P0/f'fastsurfer/{s}/mri/orig.mgz'); br = np.asarray(nib.load(P0/f'fastsurfer/{s}/mri/mask.mgz').dataobj) > 0; t3, a3 = load(d/f'anat/{s}_ses-03_T1w.nii.gz'); of = np.asarray(o.dataobj, np.float32)
    dec = lambda V, Af: (V[::2, ::2, ::2], Af@np.diag([2, 2, 2, 1.])); M31 = anat.ants_rigid(*dec(of, o.affine), *dec(gaussian_filter(t3, .7), a3), str(tmp)+'_t1')
    q_ = np.argwhere(br)[::4001]; wT = apply(o.affine, q_); bb = np.percentile(np.argwhere(br), [0, 100], axis=0); v3 = map_coordinates(t3, apply(np.linalg.inv(a3)@np.linalg.inv(M31), apply(o.affine, np.argwhere(br)[::97])).T, order=1); qc['t1_t1_corr'] = float(np.corrcoef(v3, of[br][::97])[0, 1])
    q = np.rint(apply(np.linalg.inv(o.affine)@M31@pre, wA)).astype(int); ins = np.all((q >= 0)&(q < br.shape), 1); inb = np.zeros(len(q), bool); inb[ins] = br[tuple(q[ins].T)]; inb = inb.reshape(shp) & (m0 > .1*np.median(m0[mk]))
    dr = (Y[..., 1::2]-Y[..., 0::2])*np.exp(pld/T1B)[None, None, :, None]; pw = lambda sel: (np.median(dr[..., sel], -1)/np.maximum(m0, 1))[inb]; ii = np.argwhere(inb); npr = dr.shape[3]
    M31s = M31; M31 = M31@pre; M, reg = perf_rigid(T, Ta, pw(slice(None)), ii, aff, M31); wb = wA[inb.ravel()][::20]; dist = lambda U, V: float(np.linalg.norm(apply(U, wb)-apply(V, wb), axis=1).mean()); reg['shift_from_header_mm'] = dist(M, M31)
    Ma, Mb = (perf_rigid(T, Ta, pw(h), ii, aff, M31)[0] for h in (slice(0, npr//2), slice(npr//2, None))); reg['half_disagreement_mm'] = dist(Ma, Mb); qc['reg'] = reg
    frh, parh = fractions(T, Ta, M31, shp, aff, n=(3,3,4))
    fr, par = fractions(T, Ta, M, shp, aff); qc['cortex_coverage'] = float(par[:, (m0 > .1*np.median(m0[mk])).ravel()].sum()/((T >= 1000)&(T < 3000)).sum()*np.abs(np.linalg.det(aff[:3,:3]))/np.abs(np.linalg.det(Ta[:3,:3])))
    # difference series, outlier pairs, CBF scaling
    dM = Y[..., 1::2]-Y[..., 0::2]; dM = dM.reshape(-1, dM.shape[3]); gm5 = (fr['gm'] > .4)&(m0.ravel() > .2*np.median(m0[mk])); gd = dM[gm5].mean(0); mad = 1.4826*np.median(np.abs(gd-np.median(gd))); sdv = dM[gm5].std(0); mads = 1.4826*np.median(np.abs(sdv-np.median(sdv)))
    keep = (np.abs(gd-np.median(gd)) < 3*mad)&(sdv < np.median(sdv)+5*mads)&(fd[0::2] < 1.); qc.update(n_pairs=len(gd), n_pairs_kept=int(keep.sum()), max_pair_fd=float(fd[0::2].max())); D_ = dM[:, keep]
    K = 6000*np.exp(pld/T1B)/(2*ALPHA*T1B*(1-np.exp(-LD/T1B))); Kv = np.broadcast_to(K, shp).ravel().astype(np.float32); m0c = m0.ravel()/(1-np.exp(-TR_M0/T1GM)); N = m0c.size
    ok = (m0c > .2*np.median(m0c[mk.ravel()])); dK = D_*Kv[:, None]; dbar = dK.mean(1); cbf = np.where(ok, LAM*dbar/np.maximum(m0c, 1), np.nan); se = LAM*dK.std(1, ddof=1)/np.sqrt(D_.shape[1])/np.maximum(m0c, 1)
    # partial-volume correction kernel
    Fm = np.stack([fr['gm']+fr['deep'], fr['wm']+fr['other'], fr['csf']], 1); valid = ok & (Fm[:, 0]+Fm[:, 1] > .1); tg, idx, W, nn = lr_weights(Fm, valid, shp)
    tg2, idx2, W2, _ = lr_weights(Fm[:, :2], valid, shp); pv = np.full(N, np.nan); m0g = np.full(N, np.nan); dg = np.einsum('nk,nk->n', W2[:, 0], dbar[idx2]); m0gm = np.einsum('nk,nk->n', W[:, 0], m0c[idx]); m0g[tg] = m0gm; pv[tg] = LAM_GM*dg/np.maximum(m0gm, 1)
    rows = []; nk = D_.shape[1]; halves = {'half1': np.arange(nk) < nk//2, 'half2': np.arange(nk) >= nk//2, 'odd': np.arange(nk)%2 == 0, 'even': np.arange(nk)%2 == 1}
    dgp = np.einsum('nk,nkp->np', W2[:, 0], dK[idx2]).astype(np.float32); pos = np.full(N, -1); pos[tg] = np.arange(len(tg)); wm_cbf = float(np.nanmedian(cbf[fr['wm'] > .95])); G = np.flatnonzero(ok & (fr['gm'] > .05))
    # GTM-style joint regression over all parcels + deep GM + WM (per hemisphere) + CSF
    hemi = (wA[:, 0] > np.median(wA[(fr['gm'] > .2), 0])); u = np.flatnonzero(valid); nuis = np.stack([fr['deep'], (fr['wm']+fr['other'])*hemi, (fr['wm']+fr['other'])*~hemi], 1); XX = np.column_stack([par[:, u].T, nuis[u]]); bD = np.linalg.lstsq(XX, dbar[u], rcond=None)[0]; bM = np.linalg.lstsq(np.column_stack([XX, fr['csf'][u]]), m0c[u], rcond=None)[0]
    for i, (h, kk, l) in enumerate(anat.PARCELS):
        f = par[i]; base = dict(participant_id=s, hemisphere=h, parcel=anat.NAME[kk], vol_vox=float(f.sum()), coverage=float(f[ok].sum()/max(f.sum(), 1e-6)))
        def put(ver, v, w, ser): base.update({f'cbf_{ver}': v, f'neff_{ver}': float(w.sum())}); base.update({f'se_{ver}': float(ser.std(ddof=1)/np.sqrt(nk)), **{f'cbf_{ver}_{k}': float(ser[m].mean()) for k, m in halves.items()}} if ser is not None else {})
        for ver, thr in (('raw50', .5), ('raw30', .3), ('raw70', .7)):
            v = np.flatnonzero(ok & (fr['gm'] >= thr) & (f > 0)); w = f[v]
            if w.sum() > 0: ser = LAM*(w@dK[v])/(w@m0c[v]); put(ver, float(ser.mean()), w, ser)
        v = np.flatnonzero(ok & (f > .1) & (pos >= 0) & (m0g > .3*np.nanmedian(m0g))); w = f[v]
        if w.sum() > 0:
            ser = LAM_GM*(w@dgp[pos[v]])/(w@m0g[v]); put('pvc', float(ser.mean()), w, ser)
            base['cbf_m0glob'] = float(LAM_GM*(w@dgp[pos[v]]).mean()/w.sum()/np.median(m0gm[fr['gm'][tg] > .3]))
            cv = pv[v]; base.update(scov=float(np.sqrt(np.average((cv-np.average(cv, weights=w))**2, weights=w))/max(np.average(cv, weights=w), 1)), neg_frac=float(np.average(cbf[v] < 0, weights=w)), pld_mean=float(np.average(np.broadcast_to(pld, shp).ravel()[v], weights=w)), m0_rel=float(np.average(m0c[v], weights=w)/np.median(m0c[ok])), shift_abs=float(np.average(np.abs(shift.ravel()[v]), weights=w)),
                asl_gm=float(np.average(fr['gm'][v], weights=w)), asl_wm=float(np.average(fr['wm'][v], weights=w)), asl_csf=float(np.average(fr['csf'][v], weights=w)), iso_z=float(np.average(wA[v, 2], weights=w)))
        fh = parh[i]; v = np.flatnonzero(ok & (frh['gm'] >= .5) & (fh > 0)); base['cbf_raw50_header'] = float(LAM*(fh[v]@dbar[v])/(fh[v]@m0c[v])) if fh[v].sum() > 0 else np.nan
        base['cbf_gtm'] = float(LAM_GM*bD[i]/bM[i]) if bM[i] > 0 else np.nan; rows.append(base)
    df = pd.DataFrame(rows); df.to_csv(OUT/s/'parcels_dkt.csv', index=False)
    w = fr['gm']*ok; g_ = w > .5; w_ = w[g_]; c_ = cbf[g_]; mu = np.average(c_, weights=w_); qc.update(gm_cbf_raw50=float(mu), wm_cbf=wm_cbf, gm_wm_ratio=float(mu/wm_cbf), gm_cbf_pvc=float(np.average(df.cbf_pvc, weights=df.vol_vox)), scov_gm=float(np.sqrt(np.average((c_-mu)**2, weights=w_))/mu), neg_gm_frac=float((c_ < 0).mean()), tsnr_pair=float(np.median(np.abs(D_[g_].mean(1))/D_[g_].std(1))), se_gm_voxel=float(np.median(se[g_])), distortion_median_hz=med)
    b_ = ok&(fr['gm']+fr['wm']+fr['deep'] > .8); qc['perf_gm_corr'] = float(np.corrcoef(np.clip(cbf[b_], *np.percentile(cbf[b_], [2, 98])), (fr['gm']+fr['deep'])[b_])[0, 1])
    img = lambda v, n: nib.save(nib.Nifti1Image(np.asarray(v, np.float32).reshape(shp), aff), OUT/s/f'{n}.nii.gz')
    for n, v in dict(cbf=cbf, cbf_se=se, cbf_pvc=pv, m0=m0c, m0_gm=m0g, ctl=ctl, dm_scaled=dbar, frac_gm=fr['gm'], frac_wm=fr['wm'], frac_csf=fr['csf'], frac_other=fr['other'], frac_deep=fr['deep'], shift_vox=shift).items(): img(v, n)
    np.savez_compressed(OUT/s/'series.npz', dgp=dgp.astype(np.float32), tgt=tg, keep=keep, motion=P); np.savetxt(OUT/s/'asl_to_ses02T1.txt', M, fmt='%.9f'); np.savetxt(OUT/s/'ses03T1_to_ses02T1.txt', M31s, fmt='%.9f')
    qc['seconds'] = round(time.time()-t0, 1); json.dump(qc, open(OUT/s/'qc.json', 'w'), indent=1); return qc
SIGN = -1  # fixed from AP/PA agreement in the 4 pilot people (all outside the main cohort)
if __name__ == '__main__':
    for s in sys.argv[1:]:
        if (OUT/s/'qc.json').exists() and 'force' not in sys.argv: continue
        if s == 'force': continue
        try: q = main(s); print(s, 'ok', q['seconds'], flush=True)
        except Exception as e: import traceback; traceback.print_exc(); print(s, 'FAILED', repr(e), flush=True)
