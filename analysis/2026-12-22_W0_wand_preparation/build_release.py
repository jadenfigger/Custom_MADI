"""Assemble tables, QC, accounting and frozen eligibility lists. usage: build_release.py [final]   ('final' requires finished branches + visual review and marks RELEASED)"""
import glob, hashlib, json, re, sys, time
import numpy as np, pandas as pd
from account import PRIVATE, INVENTORY
import anat, retrieve
R = PRIVATE / 'release'; R.mkdir(exist_ok=True)
UNITS = {'MD': 'mm2/s', 'high_b_slope': 'mm2/s', 'high_b_curvature': 'mm2/s', 'b0_mean': 'scanner units', 'iso_dist_mm': 'mm', 'R1': '1/s'}
DEFS = {
 'S_{b}': 'arithmetic mean over directions of the corrected magnitude at shell b, divided by the mean of 13 b0, averaged over the parcel (weights = parcel occupancy)',
 'H': 'log(S_6000) - log(S_2400) from the two parcel means above. PRIMARY as specified by the PI. Contains the Rician noise floor',
 'S_{b}_rc / H_rc': 'as above after voxelwise inversion of the Rician mean with the raw-data sigma map; H_rc_sigma90/110: same with sigma x0.9 / x1.1',
 'H_voxel_mean': 'parcel mean of voxelwise H', 'H_dirhalf0/1': 'H from even / odd directions (within-scan agreement; not test-retest)', 'H_se_noise': 'standard error of H from thermal noise only',
 'S_{b}_pvc / H_pvc / H_rc_pvc': 'pure-cortex estimate from regression of voxel signals on GM, WM, CSF fractions inside the parcel (gm_threshold = 0)',
 'S_{b}_b0w / H_b0w / H_rc_b0w': 'signal normalised after parcel averaging: sum(w*b0*S_b)/sum(w*b0), then the same log difference. Not dominated by voxels with near-zero b0 (Amendment D)', 'n_unstable_voxels': 'voxels with S_200 > 1.2 (b0 dropout)', 'H_unstable_shift': 'H minus H without those voxels', 'H_unstable': 'wide table only: |H_unstable_shift| > 0.02', 'top_voxel_share_S6000': 'largest share of the parcel S_6000 mean carried by one voxel',
 'high_b_slope': '-H/3600', 'high_b_curvature': '(lnS6000-lnS4000)/2000 - (lnS4000-lnS2400)/1600: change of log-slope',
 'MD, FA': 'WLS tensor on b 0/500/1200', 'MK': 'WLS kurtosis on b 0/500/1200/2400, unclipped mean kurtosis', 'MK_implausible': 'fraction of voxels with MK < 0 or > 3',
 'sigma_rel': 'noise SD / b0', 'SNR_b0': '1 / sigma_rel', 'floor_ratio_b6000': 'pure-noise mean magnitude / observed S_6000 (1 = all noise)', 'frac_at_floor': 'fraction of voxels whose b=6000 mean is at or below the floor', 'snr_b6000_dir': 'S_6000 / sigma_rel', 'b0_cv': 'SD over 13 b0 / mean (motion + physiology + noise)',
 'gm/wm/csf/other_fraction': 'mean tissue fractions of the voxels used', 'iso_dist_mm': 'mean distance from the magnet isocentre (gradient-nonlinearity proxy)',
 'BPF': 'bound pool fraction F/(1+F), Ramani model with fixed kr and T2r. Myelin-sensitive RELATIVE index', 'R1': 'DESPOT1-HIFI longitudinal relaxation rate', 'B1': 'relative transmit field (nuisance)', 'MTR_628_2750': '1 - S(628 deg, 2750 Hz)/S(far off resonance)', 'qMT_rmse': 'rms residual of the qMT fit',
 'thickness_label_mm / curvature_label / gyral_fraction': 'label-based proxies as in C1; not surface measurements', 'volume_mm3': 'parcel volume in T1w', 'gmwm_interface_vox': 'GM voxels touching WM'}

def load(folder):
    f = sorted((PRIVATE / folder).glob('*.csv')); return pd.concat(map(pd.read_csv, f), ignore_index=True) if f else pd.DataFrame()
def qcs(folder): return pd.DataFrame([json.load(open(f)) for f in sorted((PRIVATE / folder).glob('*.json'))])

def acquisitions(man):
    """Per-person file presence for each downstream experiment, from the official tree (not the inventory)."""
    P = man.path[~man.path.str.startswith('derivatives')]; ids = sorted(set(P.str.extract(r'^(sub-\d+)/')[0].dropna())); has = lambda pat: set(P[P.str.contains(pat)].str.extract(r'^(sub-\d+)/')[0]); d = pd.DataFrame(index=ids)
    c = dict(charmed_ap=r'ses-02/dwi/.*CHARMED_dir-AP.*nii', charmed_pa=r'ses-02/dwi/.*CHARMED_dir-PA.*nii', t1w_ses02=r'ses-02/anat/.*ses-02_T1w\.nii', t1w_ses03=r'ses-03/anat/.*T1w\.nii', meg_visual=r'ses-01/meg/.*task-visual\.ds/.*\.meg4', meg_headshape=r'ses-01/meg/.*headshape\.pos', pcasl_ses03=r'ses-03/perf/.*acq-PCASL_cbf\.nii', m0_ap_ses03=r'ses-03/.*dir-AP_m0scan\.nii', m0_pa_ses03=r'ses-03/.*dir-PA_m0scan\.nii', trust_ses03=r'ses-03/perf/.*TRUST.*nii', invrec_ses03=r'ses-03/perf/.*InvRec.*nii',
             dexi_rest=r'ses-07/perf/.*task-rest_cbf\.nii', dexi_bh=r'ses-07/perf/.*task-breathhold_cbf\.nii', dexi_bhvis=r'ses-07/perf/.*breathholdchecker_cbf\.nii', trust_ses07=r'ses-07/perf/.*TRUST.*nii', invrec_ses07=r'ses-07/perf/.*InvRec.*nii', **{f'm0_{a}_run{r}_ses07': rf'ses-07/.*dir-{a.upper()}_run-0{r}_m0scan\.nii' for a in ('ap', 'pa') for r in (1, 2, 3)})
    for k, pat in c.items():   # a file counts only if it is at least 70% of the cohort median size (truncated scans exist in the official release)
        z = man[man.path.isin(P) & man.path.str.contains(pat)]
        if k == 'meg_visual': z = z[~z.path.str.contains('hz.ds')]
        big = z if k == 'meg_headshape' else z[z.bytes >= .7*z.bytes.median()]; s = set(big.path.str.extract(r'^(sub-\d+)/')[0]); d[k] = [i in s for i in ids]
        d.attrs.setdefault('truncated', []).extend(z.path[~z.index.isin(big.index)])
    q = P[P.str.contains(r'part-mag.*QMT\.nii')].str.extract(r'^(sub-\d+)/')[0].value_counts(); d['n_qmt_mag'] = q.reindex(ids).fillna(0).astype(int); return d

def main(final):
    man = pd.read_csv(retrieve.MAN); inv = pd.read_csv(INVENTORY).set_index('participant_id'); tsv = pd.read_csv(PRIVATE / 'official/root_participants.tsv', sep='\t').set_index('participant_id'); A = acquisitions(man); allid = sorted(set(inv.index) | set(A.index) | set(tsv.index)); a = pd.DataFrame(index=pd.Index(allid, name='participant_id')); a['registered'] = [i in tsv.index for i in allid]; a['imaging_folder'] = [i in A.index for i in allid]; a = a.join(A)
    for c in A: a[c] = a[c].fillna(0 if c == 'n_qmt_mag' else False).infer_objects()
    alias = {'sub-25086': 'sub-75086', 'sub-64812': 'sub-68412', 'sub-77780': 'sub-77708'}; note = {i: f'holds only sessions missing from {j}; no official correspondence documented; NOT merged' for i, j in alias.items()}; note |= {j: f'some sessions may be stored under {i}; NOT merged' for i, j in alias.items()}; note |= {i: 'complete, consistent ID in all official processing lists but absent from participants.tsv: no age/sex' for i in ('sub-23634', 'sub-49618')}
    a['identity_note'] = [note.get(i, '') for i in allid]; a['identity'] = np.where(a.registered & a.imaging_folder, 'registered', np.where(a.registered, 'registered_no_imaging', np.where(a.index.isin(['sub-23634', 'sub-49618']), 'unregistered_consistent_id', 'unregistered_unresolved')))
    off = set(man.path[man.path.str.contains('eddy_corrected_data.nii')].str.extract(r'(sub-\d+)')[0]); tried = set(man.path[man.path.str.contains('eddy_command_txt')].str.extract(r'(sub-\d+)')[0]); a['official_eddy'] = ['corrected' if i in off else 'aborted_no_image' if i in tried else 'not_run' for i in allid]
    scf4 = set((PRIVATE / 'official/cardiff_docs/code/eddy_qc/SCFs/scf4_subs.txt').read_text().split()); a['pa_scale_factor4'] = a.index.isin(scf4)
    # --- QC
    q = qcs('dwi_qc').set_index('participant_id'); md = pd.read_csv(PRIVATE / 'metadata_audit.csv').set_index('participant_id'); sg = pd.read_csv(PRIVATE / 'anat_qc.csv').set_index('participant_id'); a = a.join(md[['qc_mot_abs', 'qc_mot_rel', 'qc_outliers_pct', 'qc_outliers_b2400', 'qc_outliers_b6000', 'n_outlier_slices']])
    q['sigma_default'] = q.sigma_calibration.eq(1) | (q.sigma_calibration_source.eq('cohort_median') if 'sigma_calibration_source' in q else False); q['stretch_max_pct'] = q.reg.map(lambda r: max(map(abs, r['params'][6:9]))); q['stretch_x_pct'] = q.reg.map(lambda r: r['params'][6]); q['fit_unexplained'] = q.reg.map(lambda r: r['unexplained'][2]); keep = ['stretch_x_pct', 'stretch_max_pct', 'fit_unexplained', 'cortex_mask_coverage', 'sigma_calibration', 'sigma_default', 'sigma_abs_cortex', 'sigma_rel_cortex', 'csf_S6000', 'cortex_S6000', 'cortex_MD', 'wm_FA', 'vent_vox']
    a = a.join(q[keep]).join(sg.rename(columns=lambda c: 'seg_'+c)); vis = PRIVATE / 'visual_review.csv'; v = pd.read_csv(vis).set_index('participant_id').verdict if vis.exists() else pd.Series(dtype=str); a['sigma_default'] = a.sigma_default.eq(True); a['dwi_visual'] = v.reindex(a.index).fillna('not_reviewed')
    rules = {'official_corrected': a.official_eddy.eq('corrected'), 'measured': a.index.isin(q.index), 'abs_motion<=3': a.qc_mot_abs <= 3, 'rel_motion<=1': a.qc_mot_rel <= 1, 'outliers<=5%': a.qc_outliers_pct <= 5, 'stretch<=4%': a.stretch_max_pct <= 4, 'fit_unexplained<=0.90': a.fit_unexplained <= .90, 'coverage>=0.90': a.cortex_mask_coverage >= .90, 'segmentation': (a.seg_n_missing_parcels == 0) & (a.seg_cortex_asym.abs() <= .1), 'visual': a.dwi_visual.eq('pass')}
    a['dwi_qc_fail_reasons'] = [';'.join(k for k, s in rules.items() if not bool(pd.Series(s, index=a.index)[i])) for i in a.index]; a['dwi_qc_pass'] = a.dwi_qc_fail_reasons.eq(''); a['dwi_qc_pass_original_rule'] = a.dwi_qc_pass & ~a.sigma_default; a['dwi_flag'] = [';'.join(n for n, c in (('rel_motion>0.5', a.qc_mot_rel[i] > .5), ('highb_outliers>1%', max(a.qc_outliers_b2400[i], a.qc_outliers_b6000[i]) > 1), ('pa_scale4', a.pa_scale_factor4[i]), ('sigma_default', a.sigma_default[i])) if c) for i in a.index]
    m = qcs('qmt_qc')
    if len(m):
        m = m.set_index('participant_id'); m['ok'] = (m.n_contrasts >= 9) & ~m.problems.map(lambda p: any('alignment' in x for x in p)) & (m.rmse_wm <= .02) & (m.fail_frac_gm < .05); a = a.join(m[['BPF_gm', 'BPF_wm', 'T1_gm_s', 'T1_wm_s', 'n_contrasts']].add_prefix('qmt_').rename(columns=lambda c: c.replace('qmt_BPF', 'BPF').replace('qmt_T1', 'T1')))
        a['qmt_qc_pass'] = [bool(m.ok.get(i, False)) for i in a.index]
    L = qcs('dwi_qc_light'); a['reduced_correction_available'] = a.index.isin(L.participant_id if len(L) else []); X = qcs('ax_qc'); a['axcaliber_runs_ok'] = [sum(isinstance(r, dict) and r['r_b0_with_charmed'] >= .85 and r['motion_max_mm'] <= 5 for r in dict(X.set_index('participant_id').runs).get(i, {}).values()) if len(X) else 0 for i in a.index]
    # --- eligibility: one list per experiment, independent of the others
    m0 = lambda n: a[[f'm0_{x}_run{r}_ses07' for x in ('ap', 'pa') for r in range(1, n+1)]].all(axis=1); req = {'W1': ['meg_visual', 'meg_headshape'], 'W2': ['pcasl_ses03', 't1w_ses03', 'm0_ap_ses03', 'm0_pa_ses03'], 'W3_rest': ['dexi_rest', 'dexi_bh', 'trust_ses07', 'invrec_ses07'], 'W3_visual': ['dexi_rest', 'dexi_bh', 'dexi_bhvis', 'trust_ses07', 'invrec_ses07'], 'W3_global_ses03': ['pcasl_ses03', 'm0_ap_ses03', 'm0_pa_ses03', 'trust_ses03', 'invrec_ses03']}; summ = {}
    for w, c in req.items():
        acq = a[c].all(axis=1) & (m0(2) if w == 'W3_rest' else m0(3) if w == 'W3_visual' else True); st = np.where(~a.imaging_folder, 'no_imaging', np.where(~acq, 'outcome_acquisition_missing', np.where(~a.charmed_ap | ~(a.t1w_ses02 | a.index.isin(['sub-14445', 'sub-77660'])), 'no_diffusion_or_T1w', np.where(a.identity.eq('unregistered_unresolved'), 'identity_unresolved', np.where(~a.dwi_qc_pass, np.where(a.official_eddy.eq('corrected'), 'dwi_qc_fail', np.where(a.reduced_correction_available, 'reduced_correction_sensitivity_only', 'no_corrected_dwi')), np.where(a.identity.eq('registered'), 'eligible', 'eligible_no_demographics'))))))
        a[f'{w}_status'] = st; e = a[a[f'{w}_status'].isin(['eligible', 'eligible_no_demographics', 'reduced_correction_sensitivity_only'])].reset_index()[['participant_id', f'{w}_status', 'dwi_flag', 'dwi_qc_pass_original_rule'] + (['qmt_qc_pass'] if 'qmt_qc_pass' in a else [])].rename(columns={f'{w}_status': 'status'}); e.to_csv(R / f'{w}_eligibility.csv', index=False); summ[w] = a[f'{w}_status'].value_counts().to_dict() | {'eligible_with_qmt': int((a[f'{w}_status'].eq('eligible') & a.get('qmt_qc_pass', False)).sum())}
    pd.Series(A.attrs['truncated'], name='path').to_csv(R / 'incomplete_official_files.csv', index=False)
    a['t1w_source'] = np.where(a.index.isin(['sub-14445', 'sub-77660']), 'ses-03 (ses-02 file truncated)', 'ses-02')
    a.reset_index().to_csv(R / 'participants.csv', index=False)
    # --- measurements
    long = []; unit = lambda k: UNITS.get(k, '1')
    for f, src in (('dwi_parcels', 'CHARMED official topup+eddy'), ('dwi_parcels_light', 'CHARMED reduced correction'), ('dwi_parcels_robust', 'CHARMED official topup+eddy'), ('dwi_parcels_robust_light', 'CHARMED reduced correction'), ('qmt_parcels', 'qMT/SPGR native 1.72 mm')):
        d = load(f)
        if len(d): d['source'] = src; d['units'] = d.measurement.map(unit); long.append(d)
    d = load('anat_parcels'); d['source'] = 'T1w ses-02 FastSurfer DKT'; d['gm_threshold'] = np.nan; long.append(d); long = pd.concat(long, ignore_index=True); long['person_qc_pass'] = np.where(long.source.str.startswith('qMT'), long.participant_id.map(a.get('qmt_qc_pass', pd.Series(dtype=bool))), np.where(long.source.str.startswith('T1w'), long.participant_id.map((a.seg_n_missing_parcels == 0) & (a.seg_cortex_asym.abs() <= .1)), long.participant_id.map(a.dwi_qc_pass))).astype(bool)
    for c in ('participant_id', 'hemisphere', 'parcel', 'measurement', 'qc', 'source', 'units'): long[c] = long[c].astype('category')
    long.to_parquet(R / 'measurements_long.parquet', index=False); ax = load('ax_parcels'); 
    if len(ax):   # run-level acceptance (Amendment C)
        bad = {(x['participant_id'], f'AxCaliber{k}') for x in X.to_dict('records') for k, v in x['runs'].items() if not isinstance(v, dict) or v['r_b0_with_charmed'] < .85 or v['motion_max_mm'] > 5}; ax['run_qc_pass'] = [z not in bad for z in zip(ax.participant_id, ax.acquisition)]; ax['person_qc_pass'] = ax.participant_id.map(a.dwi_qc_pass).astype(bool)
        ax.to_parquet(R / 'axcaliber_long.parquet', index=False)
    z = long[(long.gm_threshold.isin([.7, 0]) | long.gm_threshold.isna()) & long.source.isin(['CHARMED official topup+eddy', 'qMT/SPGR native 1.72 mm', 'T1w ses-02 FastSurfer DKT'])]; k = ['participant_id', 'hemisphere', 'parcel']; w = z.pivot_table(index=k, columns='measurement', values='value', observed=True).reset_index(); w.columns.name = None
    w = w[w.participant_id.isin(a.index[a.dwi_qc_pass])]; pq = z[(z.measurement == 'H') & (z.source == 'CHARMED official topup+eddy')].set_index(k)[['qc', 'n_eff_voxels', 'coverage']].rename(columns={'qc': 'parcel_qc'}); w = w.merge(pq, left_on=k, right_index=True, how='left')
    inv_name = {v: kk for kk, v in anat.NAME.items()}
    w['H_unstable'] = w.H_unstable_shift.abs() > .02
    for r_, ks in anat.REGIONS.items(): w['in_'+r_] = w.parcel.map(lambda p: inv_name[p] in ks)
    w.to_csv(R / 'predictors_wide_gm70.csv', index=False)
    files = [dict(participant_id=i, corrected_dwi_official_path=f'derivatives/eddy_qc/preprocessed/{i}/{i}_eddy_corrected_data.nii.gz' if a.official_eddy[i] == 'corrected' else '', maps_dir=f'maps/{i}' if (PRIVATE / 'maps' / i).exists() else (f'maps_light/{i}' if (PRIVATE / 'maps_light' / i).exists() else ''), charmed_to_t1=next((str(p.relative_to(PRIVATE)).replace('\\', '/') for x in ('transforms', 'transforms_light') for p in [PRIVATE / x / f'{i}_from-CHARMED_to-ses02T1w_world-RAS.txt'] if p.exists()), ''), qmt_to_t1=f'transforms/{i}_from-qMT_to-ses02T1w_world-RAS.txt' if (PRIVATE / f'transforms/{i}_from-qMT_to-ses02T1w_world-RAS.txt').exists() else '', t1w=f'downloads/{i}/ses-02/anat/{i}_ses-02_T1w.nii.gz', labels=f'fastsurfer/{i}/mri/aparc.DKTatlas+aseg.deep.mgz', meg_coregistered_t1='https://git.cardiff.ac.uk/cubric/wand/-/raw/main/ancillary_files/meg/Coregistered_MRI_scans/'+f'{i}_ses-03_T1w_coregCTF_brainonly.nii') for i in a.index[a.imaging_folder]]
    pd.DataFrame(files).to_csv(R / 'file_index.csv', index=False)
    json.dump(dict(definitions=DEFS, units={**UNITS, 'all others': 'dimensionless unless the name ends in _mm, _mm3 or _vox'}, regions={k: [anat.NAME[x] for x in v] for k, v in anat.REGIONS.items()}, primary=dict(measurement='H', gm_threshold=.7, source='CHARMED official topup+eddy'), acquisition=dict(TE_ms=59, TR_ms=3000, Delta_ms='24 (published; not in sidecar)', small_delta_ms='7 (protocol file)', b=[200, 500, 1200, 2400, 4000, 6000], directions=[20, 20, 30, 61, 61, 61], n_b0=13, voxel_mm=2), revision=retrieve.REV), open(R / 'data_dictionary.json', 'w'), indent=1)
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(R.iterdir()) if p.name != 'release_status.json'}; code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((anat.PRIVATE.parents[2] / 'analysis/2026-12-22_W0_wand_preparation').glob('*.py'))}
    json.dump(dict(status='RELEASED' if final else 'DRAFT', created=time.strftime('%Y-%m-%d %H:%M'), revision=retrieve.REV, n_dwi_measured=len(q), n_dwi_pass=int(a.dwi_qc_pass.sum()), eligibility=summ, sha256=sha, code_sha256=code), open(R / 'release_status.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1)); print('dwi pass', int(a.dwi_qc_pass.sum()), 'of', len(q)); return a, w

if __name__ == '__main__':
    final = 'final' in sys.argv
    if final: assert (PRIVATE / 'visual_review.csv').exists(), 'visual review missing'
    main(final)
