"""Independent check of the W0 release. Shares no code with build_release.py, anat.py or dwi.py. usage: verify_release.py  (exit 1 on any failure)"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
ROOT = Path(__file__).resolve().parents[2]; P = ROOT / 'data/external/wand_w0_private'; R = P / 'release'; HERE = Path(__file__).resolve().parent; bad = []
def check(name, ok, info=''):
    print('PASS' if ok else 'FAIL', name, info, flush=True)
    if not ok: bad.append(name)
st = json.loads((R / 'release_status.json').read_text()); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
check('status', st['status'] == 'RELEASED', st['status']); check('file hashes', all(sha(R / k) == v for k, v in st['sha256'].items()), len(st['sha256'])); late = [k for k, v in st['code_sha256'].items() if sha(HERE / k) != v]; check('code hashes', not late, late)
a = pd.read_csv(R / 'participants.csv').set_index('participant_id'); L = pd.read_parquet(R / 'measurements_long.parquet'); X = pd.read_parquet(R / 'axcaliber_long.parquet'); w = pd.read_csv(R / 'predictors_wide_gm70.csv'); K = ['participant_id', 'hemisphere', 'parcel']
check('unique people', a.index.is_unique, len(a)); check('unique rows (long)', not L.duplicated(K + ['source', 'gm_threshold', 'measurement']).any(), len(L)); check('unique rows (AxCaliber)', not X.duplicated(K + ['acquisition', 'b', 'measurement']).any(), len(X)); check('unique rows (wide)', not w.duplicated(K).any(), len(w))
n = L.groupby(['source', 'participant_id'], observed=True)[['hemisphere', 'parcel']].apply(lambda q: len(q.drop_duplicates())); check('62 parcels everywhere', (n == 62).all(), n.groupby('source').size().to_dict())
# H from the stored shell means
for src in ('CHARMED official topup+eddy', 'CHARMED reduced correction'):
    q = L[(L.source == src) & (L.gm_threshold > 0) & L.measurement.isin(['S_2400', 'S_6000', 'H'])].pivot_table(index=K + ['gm_threshold'], columns='measurement', values='value', observed=True); d = (np.log(q.S_6000/q.S_2400) - q.H).abs().max(); check(f'H = ln S6000 - ln S2400 [{src}]', d < 1e-6, f'max diff {d:.1e}, n {len(q)}')
# parcel values from the maps, labels and transforms, with random (not grid) sub-voxel sampling
rng = np.random.default_rng(5); ps = a.index[a.dwi_qc_pass]; D = []
prim = L[(L.source == 'CHARMED official topup+eddy') & (L.gm_threshold == .7)]; ORDER = list(dict.fromkeys(prim.parcel.astype(str)))
LUT = dict(zip([2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35], ORDER)); LUT |= {21: 'pericalcarine', 24: 'precentral', 22: 'postcentral', 5: 'cuneus', 13: 'lingual', 11: 'lateraloccipital'}
for s in rng.choice(ps, 8, replace=False):
    m = {k: nib.load(P / f'maps/{s}/{k}.nii.gz') for k in ('S_200', 'S_500', 'S_1200', 'S_2400', 'S_4000', 'S_6000', 'MD', 'sigma_rel', 'b0_mean')}; A = m['MD'].affine; v = {k: i.get_fdata() for k, i in m.items()}; good = np.all([np.isfinite(v[k]) & (v[k] > 0) for k in v if k.startswith('S_')], 0); ijk = np.argwhere(good)
    lab = nib.load(P / f'fastsurfer/{s}/mri/aparc.DKTatlas+aseg.deep.mgz'); T = np.asarray(lab.dataobj).astype(int); M = np.loadtxt(P / f'transforms/{s}_from-CHARMED_to-ses02T1w_world-RAS.txt'); G = np.linalg.inv(lab.affine) @ M @ A; N = 150; gm = np.zeros(len(ijk)); par = {(h, k): np.zeros(len(ijk)) for h in 'LR' for k in (21, 24, 22, 5, 13, 11)}
    for _ in range(N):
        q = np.rint((ijk + rng.uniform(-.5, .5, ijk.shape)) @ G[:3, :3].T + G[:3, 3]).astype(int); ok = ((q >= 0) & (q < T.shape)).all(1); t = np.zeros(len(ijk), int); t[ok] = T[tuple(q[ok].T)]; gm += (t >= 1000) & (t < 3000)
        for (h, k), z in par.items(): z += t == (1000 if h == 'L' else 2000) + k
    gm /= N; f = {k: x[good] for k, x in v.items()}; tab = prim[prim.participant_id == s].set_index(['hemisphere', 'parcel', 'measurement']).value
    for (h, k), z in par.items():
        u = (gm >= .7) & (z > 0); av = lambda x: np.nansum(x[u]*z[u])/z[u].sum(); D.append((s, h, LUT[k], np.log(av(f['S_6000'])/av(f['S_2400'])) - tab[h, LUT[k], 'H'], np.log(av(f['S_6000']*f['b0_mean'])/av(f['S_2400']*f['b0_mean'])) - tab[h, LUT[k], 'H_b0w'], av(f['MD'])/tab[h, LUT[k], 'MD'] - 1, av(f['sigma_rel'])/tab[h, LUT[k], 'sigma_rel'] - 1))
D = pd.DataFrame(D, columns='s h p dH dHw dMD dsig'.split()); check('parcel H from maps, 8 random people x 12 parcels', D.dHw.abs().max() < .02 and D.dH.abs().median() < .003, f'H_b0w max diff {D.dHw.abs().max():.4f}; H median {D.dH.abs().median():.4f}, max {D.dH.abs().max():.4f} (single-voxel sensitivity, Amendment D); MD {100*D.dMD.abs().max():.2f}%, sigma {100*D.dsig.abs().max():.2f}%')
# eligibility from the supplied inventory (not the official manifest used by the build)
d = pd.read_csv(ROOT / 'data/subjects/wand/wand_participants_scans-v4.csv').set_index('participant_id'); e = lambda *c: d[list(c)].fillna(False).astype(bool).all(axis=1); base = e('in_participants_tsv', 'has_imaging_folder', 'ses02_3t_anat_t1w_mprage', 'ses02_3t_dwi_charmed_multishell_ap'); m0 = lambda k: (d.ses07_3t_perf_m0scan_ap_n_runs >= k) & (d.ses07_3t_fmap_m0scan_pa_n_runs >= k); rest = e('ses07_3t_perf_dexi_pcasl_rest_cbf', 'ses07_3t_perf_dexi_pcasl_breathhold_cbf', 'ses07_3t_perf_trust_venous_o2_cbf', 'ses07_3t_perf_invrec_haemoglobin_cbf') & m0(2); m3 = e('ses03_3t_perf_pcasl_cbf', 'ses03_3t_perf_m0scan_ap', 'ses03_3t_fmap_m0scan_pa')
req = {'W1': e('ses01_meg_visual_gamma_ds', 'ses01_meg_headshape_pos'), 'W2': m3 & e('ses03_3t_anat_t1w_mprage'), 'W3_rest': rest, 'W3_visual': rest & m0(3) & e('ses07_3t_perf_dexi_pcasl_breathholdchecker_cbf'), 'W3_global_ses03': m3 & e('ses03_3t_perf_trust_venous_o2_cbf', 'ses03_3t_perf_invrec_haemoglobin_cbf')}
rows = [json.loads(p.read_text()) for p in (P / 'dwi_qc').glob('*.json')]; q = {r['participant_id']: r for r in rows}; seg = pd.read_csv(P / 'anat_qc.csv').set_index('participant_id'); md = pd.read_csv(P / 'metadata_audit.csv').set_index('participant_id'); vis = pd.read_csv(P / 'visual_review.csv').set_index('participant_id').verdict
ok = {s for s, r in q.items() if md.qc_mot_abs[s] <= 3 and md.qc_mot_rel[s] <= 1 and md.qc_outliers_pct[s] <= 5 and max(map(abs, r['reg']['params'][6:9])) <= 4 and r['reg']['unexplained'][2] <= .9 and r['cortex_mask_coverage'] >= .9 and seg.n_missing_parcels[s] == 0 and abs(seg.cortex_asym[s]) <= .1 and vis[s] == 'pass'}
check('diffusion pass set recomputed', ok == set(ps), f'{len(ok)} vs {len(ps)}; excluded {sorted(set(q)-ok)}')
KNOWN = {'W1': {'sub-14445'}, 'W3_rest': {'sub-06400'}, 'W3_visual': {'sub-06400', 'sub-85522'}, 'W3_global_ses03': {'sub-01187', 'sub-89440'}}   # faulty official files, documented in REPORT.md
for k, r in req.items():
    mine = {s for s in d.index[base & r] if s in ok}; z = pd.read_csv(R / f'{k}_eligibility.csv'); rel = set(z.participant_id[z.status == 'eligible']); diff = mine ^ rel; check(f'eligibility {k}', diff == KNOWN.get(k, set()), f'released {len(rel)}, inventory-based {len(mine)}, differences {sorted(diff)}')
    u = w[w.participant_id.isin(rel) & w.in_visual]; g = u[u.parcel_qc == 'pass']; check(f'  {k}: every eligible person has H in visual parcels', set(g.participant_id) == rel and g.H.notna().all(), f'{len(g)}/{len(u)} parcels pass')
fi = pd.read_csv(R / 'file_index.csv').set_index('participant_id'); miss = [f'{s}:{c}' for s in ps for c in ('maps_dir', 'charmed_to_t1', 't1w', 'labels') if not (P / str(fi.at[s, c])).exists()]; check('indexed files exist for all accepted people', not miss, miss[:5])
new = [str(p) for p in (ROOT / 'data/subjects/wand').rglob('*') if p.is_file() and p.name != 'wand_participants_scans-v4.csv' and p.stat().st_mtime > 1797897600]; check('source acquisitions unmodified (no file newer than 2026-12-22)', not new, new[:3])
print('\nFAILED: ' + ', '.join(bad) if bad else '\nALL CHECKS PASSED'); sys.exit(bool(bad))
