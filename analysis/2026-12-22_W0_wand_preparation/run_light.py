"""Secondary branches (after run_dwi.py). usage: run_light.py charmed | ax
charmed: reduced-correction CHARMED for everyone WITHOUT an official corrected image + every 7th person WITH one (19 people; agreement check).
ax: AxCaliber 1-4 (Delta 18/30/42/55 ms, TE 80 ms, different b per Delta) parcel shell means on the CHARMED grid; official CHARMED field (identical readout)."""
import json, sys, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, nibabel as nib
warnings.filterwarnings('ignore')
import retrieve, dwi, anat, light
from account import PRIVATE
from diffusion import AX, shell_indices, gradients
from fastfit import raw_sigma, rician_invert
from scipy.ndimage import map_coordinates, distance_transform_edt

def ax(s, tab):
    base = f'derivatives/eddy_qc/preprocessed/{s}/{s}'; F = nib.load(retrieve.fetch(base+'_fieldmap.nii.gz', tab)); field = F.get_fdata(); mask = np.asarray(nib.load(retrieve.fetch(base+'_b0_brain_mask.nii.gz', tab)).dataobj) > 0; sfx = '' if (PRIVATE / f'maps/{s}/b0_mean.nii.gz').exists() else '_light'
    qcc = json.load(open(PRIVATE / f'dwi_qc{sfx}/{s}.json')); M = np.loadtxt(PRIVATE / f'transforms{sfx}/{s}_from-CHARMED_to-ses02T1w_world-RAS.txt'); T, Ta = anat.labels(s); fr, par = anat.fractions(T, Ta, M, mask.shape, F.affine); gm = fr['gm'][mask.ravel()]; par = par[:, mask.ravel()]; B0 = np.nan_to_num(nib.load(PRIVATE / f'maps{sfx}/{s}/b0_mean.nii.gz').get_fdata()); rows, qc = [], dict(participant_id=s, charmed_reference=sfx or 'official', runs={})
    # undo the susceptibility shift on the reference so raw AxCaliber b0 and CHARMED share the distorted geometry
    raw0 = nib.load(retrieve.fetch(base+'_b0_AP.nii.gz', tab)); R0 = np.squeeze(raw0.get_fdata())
    for i, (delta, nom) in AX.items():
        c = [p for p in tab.index if p.startswith(f'{s}/ses-02/dwi/') and f'AxCaliber{i}_' in p and p.endswith('.nii.gz')]
        if len(c) > 1:   # repeated run: last acquired COMPLETE one (66 volumes)
            z = [(nib.load(retrieve.fetch(p, tab)).shape[3] == 66, json.load(open(retrieve.fetch(p[:-7]+'.json', tab)))['AcquisitionTime'].zfill(15), p) for p in c]; c = [max(z)[2]] if max(z)[0] else []; reps = len(z)
        else: reps = len(c)
        if len(c) != 1: qc['runs'][i] = f'{len(c)} files'; continue
        f = retrieve.fetch(c[0], tab); st = str(f)[:-7]; j = json.load(open(retrieve.fetch(c[0][:-7]+'.json', tab))); [retrieve.fetch(c[0][:-7]+e, tab) for e in ('.bval', '.bvec')]; im = nib.load(f); b, g = gradients(st+'.bval', st+'.bvec', im.shape[3]); V = np.asarray(im.dataobj).astype(np.float32); ix = shell_indices(b, nom)
        if abs(float(j['t_bdel'])-delta) > .01 or abs(j['EchoTime']-.08) > 1e-6 or any(len(ix[q]) < 20 for q in nom): qc['runs'][i] = f"unexpected: {j['t_bdel']} {j['EchoTime']} {[len(v) for v in ix.values()]}"; f.unlink(); continue
        pre = anat.ants_rigid(R0, raw0.affine, V[..., ix[0][0]], im.affine, PRIVATE / 'scratch' / f'{s}_ax', header_init=True); moved = not np.allclose(im.affine, F.affine, atol=.05)
        if moved:   # field of view re-prescribed: brain mask on this run's own grid, noise map sampled back at the CHARMED voxels
            own = map_coordinates(mask.astype(np.float32), nib.affines.apply_affine(np.linalg.inv(F.affine) @ pre @ im.affine, np.stack(np.unravel_index(np.arange(mask.size), V.shape[:3]), 1)).T, order=0).reshape(V.shape[:3]) > .5
        else: own = mask
        sg = raw_sigma(V[own][:, ix[nom[1]]], dwi.sh_basis(g[ix[nom[1]]], 4), own)
        if moved: near = distance_transform_edt(~own, return_distances=False, return_indices=True); sg = sg[tuple(near)]; sg = map_coordinates(sg, nib.affines.apply_affine(np.linalg.inv(im.affine) @ np.linalg.inv(pre) @ F.affine, np.argwhere(mask)).T, order=1, mode='nearest')
        else: sg = sg[mask]
        sg = sg*qcc['sigma_calibration']
        C, _, Q = light.correct(V, b, g, im.affine, field, mask, PRIVATE / 'scratch' / f'{s}_axm', pre=pre, ref_aff=F.affine); S0 = C[:, ix[0]].mean(1); ok = S0 > 0; b0t = rician_invert(np.maximum(S0, 0), sg); X = {}
        for q in nom: m = C[:, ix[q]].mean(1); X[f'{q}'] = m/np.maximum(S0, 1e-3); X[f'{q}_rc'] = np.where(b0t > 0, rician_invert(np.maximum(m, 0), sg)/np.maximum(b0t, 1e-3), np.nan)
        X['sigma_rel'] = sg/np.maximum(S0, 1e-3)
        for k, (h, kk, _) in enumerate(anat.PARCELS):
            u = ok & (gm >= .7) & (par[k] > 0) & np.isfinite(X[f'{nom[0]}_rc']) & np.isfinite(X[f'{nom[1]}_rc']); w = par[k][u]; n = float(w.sum()); cov = n/max(float(par[k].sum()), 1e-6)
            av = {q: float((x[u]*w).sum()/n) if n else np.nan for q, x in X.items()}
            for q in nom:
                for e in ('', '_rc'): rows.append((s, h, anat.NAME[kk], f'AxCaliber{i}', delta, q, .7, 'S'+e, av[f'{q}{e}'], n, cov, 'pass' if n >= 10 and cov >= .1 else 'insufficient_support'))
            rows.append((s, h, anat.NAME[kk], f'AxCaliber{i}', delta, 0, .7, 'sigma_rel', av['sigma_rel'], n, cov, 'pass' if n >= 10 and cov >= .1 else 'insufficient_support'))
        k = mask & (B0 > 0); qc['runs'][i] = dict(r_b0_with_charmed=float(np.corrcoef(S0, B0[mask])[0, 1]), motion_max_mm=float(np.linalg.norm(Q[:, 3:], axis=1).max()), n_vol=len(b), file=c[0].split('/')[-1], n_repeats=reps, fov_moved=moved, small_delta_ms='7 (protocol; not in sidecar)'); f.unlink()
    for d in ('ax_parcels', 'ax_qc'): (PRIVATE / d).mkdir(exist_ok=True)
    if rows: pd.DataFrame(rows, columns='participant_id hemisphere parcel acquisition Delta_ms b gm_threshold measurement value n_eff_voxels coverage qc'.split()).to_csv(PRIVATE / 'ax_parcels' / f'{s}.csv', index=False)
    json.dump(qc, open(PRIVATE / 'ax_qc' / f'{s}.json', 'w'), indent=1); return qc['runs']

def main(mode):
    tab = retrieve.table(); P = '\n'.join(tab.index); import re; ok = sorted(set(re.findall(r'(sub-\d+)_eddy_corrected_data.nii', P))); fm = sorted(set(re.findall(r'(sub-\d+)_fieldmap.nii', P))); log = open(PRIVATE / f'run_light_{mode}.log', 'a')
    if mode == 'charmed': subs = [s for s in fm if s not in ok] + ok[3::7][:20]; done = 'dwi_qc_light'; pre = lambda s: [p for p in tab.index if p == f'{s}/ses-02/dwi/{s}_ses-02_acq-CHARMED_dir-AP_part-mag_dwi.nii.gz']
    else: subs = fm; done = 'ax_qc'; pre = lambda s: [p for p in tab.index if p.startswith(f'{s}/ses-02/dwi/') and re.search(r'AxCaliber[1-4]_.*nii.gz$', p)]
    subs = [s for s in subs if not (PRIVATE / done / f'{s}.json').exists()]; print(time.strftime('%X'), 'start', len(subs), file=log, flush=True); get = lambda s: [retrieve.fetch(p, tab) for p in pre(s)]
    with ThreadPoolExecutor(3) as ex:
        q = {}
        for i, s in enumerate(subs):
            for z in subs[i:i+4]: q.setdefault(z, ex.submit(get, z))
            try:
                q.pop(s).result(); f = anat.FS / s / 'mri/mask.mgz'; t = time.time()
                while not (f.exists() and time.time()-f.stat().st_mtime > 20) and time.time()-t < 6*3600: time.sleep(10)
                r = dwi.main(s, light=True) if mode == 'charmed' else ax(s, tab); print(time.strftime('%X'), 'ok', s, r.get('b0_motion_max_mm') if mode == 'charmed' else r, file=log, flush=True)
            except Exception as e: print(time.strftime('%X'), 'FAIL', s, repr(e), file=log, flush=True); traceback.print_exc(file=log)
    print('finished', file=log, flush=True)
if __name__ == '__main__': main(sys.argv[1])
