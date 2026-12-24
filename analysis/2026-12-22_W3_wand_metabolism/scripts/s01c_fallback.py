"""sub-42565: the T1w used by the authors is not public. Resting CBF is registered directly to ses-02 T1w; the published rest-to-visual step is kept
(the unknown target cancels in inv(W_rest) @ W_vis). Decided and run before any outcome was opened."""
from common import *
s = 'sub-42565'; q = pd.read_csv(OUT/'registration_qc.csv').set_index('participant_id'); T, Ta = anat.labels(s); t2 = nib.load(t1(s, '02')); W = {}
im = {c: nib.load(SHARE/s/c/'cbf0_est.nii.gz') for c in CONDS}; ref = nib.load(t1(s, '04'))
for c in CONDS: W[c] = flirt_world(SHARE/s/c/'cbf0_est_to_MPRAGEspace.mat', im[c], ref)
gm = ((T >= 1000) & (T < 3000)).astype(np.float32) + .3*np.isin(T, anat.WM); m0 = sorted((RAW/s/'ses-07/perf').glob('*dir-AP*m0scan.nii.gz')); cand = {}
cand['CBF to tissue image'] = anat.ants_rigid(gm, Ta, np.clip(im['rest'].get_fdata(), 0, 150).astype(np.float32), im['rest'].affine, OUT/'tmp_fb1')
for p in m0:
    i = nib.load(p); x = i.get_fdata(dtype=np.float32); x = x[..., 0] if x.ndim > 3 else x; cand[p.name] = anat.ants_rigid(t2.get_fdata(dtype=np.float32), t2.affine, x, i.affine, OUT/'tmp_fb2') 
r = {k: tissue_r2(im['rest'], M, T, Ta) for k, M in cand.items()}; print(r); k = max(r, key=r.get); M = {'rest': cand[k]}; M['vis'] = M['rest'] @ np.linalg.inv(W['rest']) @ W['vis']
for c in CONDS: np.savetxt(OUT/f'xfm/{s}_{c}_via99.txt', M[c]); q.loc[s, f'{c}_target'] = 99; q.loc[s, f'{c}_r2_99'] = tissue_r2(im[c], M[c], T, Ta)
print(k, q.loc[s, ['rest_r2_99', 'vis_r2_99']].to_dict()); q.to_csv(OUT/'registration_qc.csv')
zf = OUT/'zshift.csv'; d = pd.read_csv(zf).set_index('participant_id'); d.loc[s] = [0., r[k], r[k]]; d.to_csv(zf)     # already aligned to CBF directly
