"""Per-participant qMT + T1 + B1 in native 1.72 mm space, and parcel means.  usage: run_qmt.py sub-XXXXX | run_qmt.py all [k n]"""
import glob, json, re, sys, time, traceback, warnings
import numpy as np, pandas as pd, nibabel as nib
warnings.filterwarnings('ignore')
import os; os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', '4')
import qmt, anat, retrieve
from account import PRIVATE
from scipy.ndimage import gaussian_filter, map_coordinates
EXPECT = sorted([(628, 47180), (332, 56360), (628, 12060), (332, 1000), (333, 1000), (628, 2750), (628, 2770), (628, 2790), (628, 2890), (628, 1000), (628, 1000)])

def resample(v, va, X, shape, aff, order=1):
    """Sample volume v (affine va) on grid (shape, aff); X maps grid world -> v world."""
    g = np.stack(np.unravel_index(np.arange(np.prod(shape)), shape), 1); q = nib.affines.apply_affine(np.linalg.inv(va) @ X @ aff, g).T; return map_coordinates(v, q, order=order, cval=0).reshape(shape)

def main(s):
    t0 = time.time(); D = retrieve.DL / s / 'ses-02/anat'; mt, off = [], None
    fs = {}
    for f in D.glob('*part-mag*QMT.nii.gz'): j = json.load(open(str(f)[:-7]+'.json')); fs.setdefault(j['SeriesDescription'], []).append((j['SeriesNumber'], str(f), f, j))
    dup = [k for k, v in fs.items() if len(v) > 1]   # repeated series: keep the last acquired
    for _, _, f, j in (max(v) for v in fs.values()):
        name = j.get('SeriesDescription', ''); k = re.search(r'_(\d+)deg_(\d+)Hz', name)
        if 'NOMT' in name: off = f
        elif k: mt.append((float(k[1]), float(k[2]), f, j['RepetitionTime']))
    mt.sort(key=lambda x: (x[0], x[1], str(x[2])))
    got = sorted((int(a), int(b)) for a, b, *_ in mt); prob = ([] if got == EXPECT else [f'contrasts {len(got)}/11']) + [f'repeated series {d}' for d in dup]
    if off is None or len(mt) < 9 or any(not .05 < x[3] < .08 for x in mt): raise ValueError(f'unusable qMT: off={off is not None} {got} TR={sorted({x[3] for x in mt})}')
    sp = sorted(D.glob('*acq-spgr_part-mag_VFA.nii.gz')); ir = sorted(D.glob('*acq-spgrIR_part-mag_VFA.nii.gz')); 
    if not sp or not ir: raise ValueError('SPGR or SPGR-IR missing')
    O = nib.load(off); R = O.get_fdata(dtype=np.float32); A = O.affine; sh = R.shape; T, Ta = anat.labels(s); o = nib.load(anat.FS / s / 'mri/orig.mgz'); br = np.asarray(nib.load(anat.FS / s / 'mri/mask.mgz').dataobj) > 0
    tmp = PRIVATE / 'scratch' / f'{s}_q'; b = np.where(br, o.get_fdata(), 0)
    # native -> T1w: head-to-head rigid on the unmasked SPGR (18 deg, T1 weighted), then MT-off <- SPGR, each MT volume -> MT-off
    SP = nib.load(sp[0]); V = SP.get_fdata(dtype=np.float32); assert V.shape[3] == 8, V.shape
    from scipy.ndimage import binary_dilation
    m1 = binary_dilation(resample(br.astype(np.float32), o.affine, np.eye(4), V.shape[:3], SP.affine) > .5, iterations=2)
    XT = anat.ants_rigid(b, o.affine, np.where(m1, V[..., 7], 0), SP.affine, tmp, header_init=True)
    XO = anat.ants_rigid(V[..., 0], SP.affine, R, A, tmp, header_init=True); X = XT @ XO                                                     # MT-off -> SPGR -> T1w
    mask = resample(br.astype(np.float32), o.affine, X, sh, A) > .5; mot = []; Y = []
    for a, d, f, _ in mt:
        q = nib.load(f); x = q.get_fdata(dtype=np.float32); Z = anat.ants_rigid(R, A, x, q.affine, tmp, header_init=True); c = np.array(nib.affines.apply_affine(A, np.argwhere(mask)[::500])); mot.append(float(np.linalg.norm(nib.affines.apply_affine(Z, c)-c, axis=1).mean())); Y.append(resample(x, q.affine, np.linalg.inv(Z), sh, A)[mask])
    Y = np.stack(Y, 1); off_ = [i for i, x in enumerate(mt) if x[1] > 4e4]; use = [i for i, x in enumerate(mt) if x[1] < 4e4]
    grp = [0 if x[0] < 400 else 1 for x in mt]; TRS = np.array([x[3] for x in mt]); refs = {}   # each flip-angle group has its own far-off-resonance reference at its own TR
    for q in (0, 1):
        z = [i for i in off_ if grp[i] == q]
        if not z: raise ValueError('no far-off-resonance reference for a flip-angle group')
        refs[q] = Y[:, z].mean(1); lev = float(np.median(refs[q]/np.maximum(R[mask], 1e-3)))
        if .235 < lev < .265: refs[q] = refs[q]*4; Y[:, z] *= 4; prob.append(f'far-off reference group {q} stored 4x too small (ratio to MT-off {lev:.4f}); multiplied by 4')   # Amendment C
        use = [i for i in use if grp[i] != q or abs(TRS[i]-TRS[z[0]]) < 6e-4]
    ref = refs[1]; offgap = float(np.median(ref/np.maximum(R[mask], 1e-3))); Y = Y/np.maximum(np.stack([refs[q] for q in grp], 1), 1e-3); t1 = time.time()
    S = np.stack([resample(V[..., k], SP.affine, XO, sh, A)[mask] for k in range(8)], 1); IR = nib.load(ir[0]); si = np.squeeze(IR.get_fdata(dtype=np.float32)); si = resample(si, IR.affine, XO, sh, A)[mask]
    good = (S > 0).all(1) & (si > 0) & np.isfinite(Y).all(1); R1, B1, _ = (np.full(len(S), np.nan) for _ in range(3)); sub = good & (np.random.default_rng(0).random(len(S)) < .25); b1 = qmt.hifi(S[sub], si[sub])[1]   # B1 is smooth: estimate on 25% of voxels
    z = np.zeros(len(S)); wt = np.zeros(len(S)); inside = (b1 > .51) & (b1 < 1.49); z[sub] = b1*inside; wt[sub] = inside; w = np.zeros(sh, np.float32); v = w.copy(); w[mask] = wt; v[mask] = z; B = gaussian_filter(v, 4)/np.maximum(gaussian_filter(w, 4), 1e-3); B1 = B[mask]
    R1[good] = qmt.despot1(S[good], B1[good])[0]; ok = good & (R1 > .15) & (R1 < 3); FA = np.array([x[0] for x in mt]); DF = np.array([x[1] for x in mt]); F, T2f, rm = (np.full(len(S), np.nan) for _ in range(3))
    F[ok], T2f[ok], rm[ok] = qmt.fit(Y[ok][:, use], R1[ok], B1[ok], FA[use], DF[use], tr=TRS[use]); t2 = time.time(); k47 = int(np.argmin(np.abs(DF-2750)+1e6*(FA != 628))); M = dict(BPF=F/(1+F), R1=R1, B1=B1, qMT_rmse=rm, MTR_628_2750=1-Y[:, k47]); bad = (F <= 1.05e-3) | (F >= .45)
    for n in ('BPF',): M[n] = np.where(bad, np.nan, M[n])
    vol = {n: np.full(sh, np.nan, np.float32) for n in M}
    for n in M: vol[n][mask] = M[n]
    yy = np.stack([vol['R1'], vol['MTR_628_2750']], -1); gd = np.isfinite(yy).all(-1); X, reg = anat.tissue_affine(T, Ta, np.clip(yy[gd], [.2, 0], [2, .6]), np.argwhere(gd), A, X)
    if max(map(abs, reg['params'][6:9])) > 4 or reg['cortical_shift_mm'][0] > 5 or reg['unexplained'][2] > .6: prob.append('alignment outside limits')
    fr, par = anat.fractions(T, Ta, X, sh, A); out = PRIVATE / 'qmt_maps' / s; out.mkdir(parents=True, exist_ok=True); [nib.save(nib.Nifti1Image(x, A), out / f'{n}.nii.gz') for n, x in vol.items()]
    rows = []; flat = {n: x.ravel() for n, x in vol.items()}; U = np.isfinite(flat['BPF']) & np.isfinite(flat['R1'])
    for i, (h, kk, _) in enumerate(anat.PARCELS):
        for thr in (.5, .7, .8):
            u = U & (fr['gm'] >= thr) & (par[i] > 0); w = par[i][u]; n = float(w.sum()); cov = n/float(par[i].sum()) if par[i].sum() else 0
            for k, x in flat.items(): rows.append((s, h, anat.NAME[kk], thr, k, float((x[u]*w).sum()/n) if n else np.nan, n, cov, 'pass' if n >= 10 and cov >= .1 else 'insufficient_support'))
    for d in ('qmt_parcels', 'qmt_qc'): (PRIVATE / d).mkdir(exist_ok=True)
    pd.DataFrame(rows, columns='participant_id hemisphere parcel gm_threshold measurement value n_eff_voxels coverage qc'.split()).to_csv(PRIVATE / 'qmt_parcels' / f'{s}.csv', index=False); np.savetxt(PRIVATE / 'transforms' / f'{s}_from-qMT_to-ses02T1w_world-RAS.txt', X, fmt='%.9f')
    g, wh = U & (fr['gm'] > .8), U & (fr['wm'] > .95); med = lambda n, q: float(np.nanmedian(flat[n][q]))
    qc = dict(participant_id=s, problems=prob, reg=reg, TR_ms=sorted({round(1e3*x, 1) for x in TRS}), n_used=len(use), far_off_over_MToff=offgap, MTR_wm=med('MTR_628_2750', wh), n_contrasts=len(mt), motion_mean_mm=mot, BPF_gm=med('BPF', g), BPF_wm=med('BPF', wh), T1_gm_s=1/med('R1', g), T1_wm_s=1/med('R1', wh), B1_p5_p50_p95=np.percentile(B1[ok], [5, 50, 95]).tolist(), rmse_wm=med('qMT_rmse', wh), fail_frac_gm=float(1-np.isfinite(flat['BPF'])[(fr['gm'] > .8) & mask.ravel()].mean()), seconds=[round(x) for x in (t1-t0, t2-t1, time.time()-t2)])
    json.dump(qc, open(PRIVATE / 'qmt_qc' / f'{s}.json', 'w'), indent=1); return qc

if __name__ == '__main__':
    if sys.argv[1] != 'all': print(json.dumps(main(sys.argv[1]))); sys.exit()
    subs = sorted({p.parts[-4] for p in retrieve.DL.glob('sub-*/ses-02/anat/*QMT.nii.gz')}); k, n = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1); log = open(PRIVATE / f'run_qmt_{k}.log', 'a'); 
    for s in subs[k::n]:
        if (PRIVATE / 'qmt_qc' / f'{s}.json').exists(): continue
        f = anat.FS / s / 'mri/mask.mgz'; t = time.time()
        while not (f.exists() and time.time()-f.stat().st_mtime > 20) and time.time()-t < 6*3600: time.sleep(15)
        try: r = main(s); print('ok', s, {q: r[q] for q in ('BPF_gm', 'BPF_wm', 'T1_gm_s', 'T1_wm_s', 'seconds')}, file=log, flush=True)
        except Exception as e: print('FAIL', s, repr(e), file=log, flush=True); traceback.print_exc(file=log)
    print('finished', file=log, flush=True)
