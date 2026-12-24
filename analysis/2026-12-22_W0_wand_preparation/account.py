"""Inventory-only cohort accounting. No outcome reads; all row-level files local."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'data/subjects/wand'
PRIVATE = ROOT / 'data/external/wand_w0_private'
INVENTORY = SOURCE / 'wand_participants_scans-v4.csv'


def main():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    release = PRIVATE/'release_status.json'
    if release.exists() and json.loads(release.read_text())['status']!='BLOCKED_NOT_RELEASED':
        raise RuntimeError('Refusing to overwrite a released cohort')
    d = pd.read_csv(INVENTORY)
    assert d.participant_id.is_unique and d.participant_id.str.fullmatch(r'sub-\d{5}').all()
    def all_of(*cols):
        assert all(d[c].dtype == bool for c in cols), cols
        return d[list(cols)].all(axis=1)
    registered = d.in_participants_tsv & d.has_imaging_folder
    core = all_of('ses02_3t_anat_t1w_mprage', 'ses02_3t_dwi_charmed_multishell_ap', 'ses02_3t_dwi_charmed_multishell_pa')
    ax = all_of(*(f'ses02_3t_dwi_axcaliber{i}_ap' for i in range(1,5)), 'ses02_3t_dwi_axcaliber_ref_pa')
    qmt = d.ses02_3t_anat_qmt_n_unique_vols.eq(24)
    w1 = all_of('ses01_meg_visual_gamma_ds','ses01_meg_headshape_pos')
    w2 = all_of('ses03_3t_perf_pcasl_cbf','ses03_3t_anat_t1w_mprage','ses03_3t_perf_m0scan_ap','ses03_3t_fmap_m0scan_pa')
    w3rest = all_of('ses07_3t_perf_dexi_pcasl_rest_cbf','ses07_3t_perf_dexi_pcasl_breathhold_cbf','ses07_3t_perf_trust_venous_o2_cbf','ses07_3t_perf_invrec_haemoglobin_cbf','ses03_3t_anat_t1w_mprage') & d.ses07_3t_perf_m0scan_ap_n_runs.ge(2) & d.ses07_3t_fmap_m0scan_pa_n_runs.ge(2)
    w3visual = w3rest & all_of('ses07_3t_perf_dexi_pcasl_breathholdchecker_cbf') & d.ses07_3t_perf_m0scan_ap_n_runs.ge(3) & d.ses07_3t_fmap_m0scan_pa_n_runs.ge(3)
    global3 = w2 & all_of('ses03_3t_perf_trust_venous_o2_cbf','ses03_3t_perf_invrec_haemoglobin_cbf')
    a = d[['participant_id','in_participants_tsv','has_imaging_folder','repo_status_flag','scan_quirks_or_anomalies','deriv_eddy_qc_status','deriv_hdbet_sessions','deriv_mriqc_n_reports']].copy()
    a['identity_status'] = 'registered_folder_exact_id'
    a.loc[~d.in_participants_tsv,'identity_status'] = 'unregistered_folder_unresolved'
    a.loc[~d.has_imaging_folder,'identity_status'] = 'registered_no_folder'
    a['charmed_anatomy_inventory'] = core
    a['axcaliber_inventory'] = ax
    a['qmt_expected_count_inventory'] = qmt
    a['qmt_n_unique_inventory'] = d.ses02_3t_anat_qmt_n_unique_vols
    a['eddy_report_exists'] = d.deriv_eddy_qc_status.ne('none')
    a['eddy_qc_accepted'] = 'not_reviewed'
    a['corrected_charmed_processed'] = False
    a['structural_processed'] = False
    a['qmt_processed'] = False
    a['local_raw_ax_runs'] = [len(list((SOURCE/s/'ses-02/dwi').glob('*AxCaliber[1-4]*nii.gz'))) for s in d.participant_id]
    summary = {'inventory_sha256': hashlib.sha256(INVENTORY.read_bytes()).hexdigest(), 'rows': len(d), 'registered': int(d.in_participants_tsv.sum()), 'folders': int(d.has_imaging_folder.sum()), 'registered_and_folder': int(registered.sum()), 'eddy_status': d.deriv_eddy_qc_status.value_counts().to_dict(), 'session_folder_counts': {f'ses{i:02}': int(d.sessions_present.fillna('').str.split(';').apply(lambda x:f'ses-{i:02}' in x).sum()) for i in range(1,9)}, 'requirements': {}, 'modalities': {c:int(d[c].sum()) for c in d if c.startswith('ses') and d[c].dtype == bool}}
    candidates = {}
    for name, outcome in [('W1',w1),('W2',w2),('W3_rest',w3rest),('W3_visual',w3visual),('W3_global_ses03_secondary',global3)]:
        candidate = registered & core & outcome
        candidates[name] = candidate
        a[f'{name}_inventory_candidate'] = candidate
        a[f'{name}_eligibility'] = 'not_candidate_inventory'
        a.loc[core & outcome & ~registered,f'{name}_eligibility'] = 'identity_unresolved'
        a.loc[candidate,f'{name}_eligibility'] = 'pending_preprocessing_and_qc'
        summary['requirements'][name] = {'outcome_bundle_all_ids':int(outcome.sum()),'with_common_all_ids':int((core&outcome).sum()),'registered_candidate':int(candidate.sum()),'candidate_with_qmt_24':int((candidate&qmt).sum()),'candidate_eddy_report_complete':int((candidate & d.deriv_eddy_qc_status.eq('complete')).sum()),'candidate_eddy_report_failed':int((candidate & d.deriv_eddy_qc_status.eq('failed_all_shell_outliers')).sum()),'eligible_released':0}
        a.loc[candidate,['participant_id',f'{name}_eligibility']].to_csv(PRIVATE/f'{name}_candidates.csv',index=False)
        # Empty release is deliberate; downstream must not use candidates as eligibility.
        pd.DataFrame(columns=['participant_id','eligibility','release_id']).to_csv(PRIVATE/f'{name}_eligible.csv',index=False)
    summary['overlap_registered_candidates'] = {f'{x} & {y}':int((u&v).sum()) for x,u in candidates.items() for y,v in candidates.items() if x<=y}
    summary['common'] = {'charmed_anatomy':int(core.sum()),'axcaliber':int(ax.sum()),'qmt_24':int(qmt.sum()),'registered_charmed_anatomy':int((registered&core).sum())}
    a.to_csv(PRIVATE/'participant_accounting.csv',index=False)
    a.loc[~registered | a.repo_status_flag.ne('ok'),['participant_id','identity_status','repo_status_flag']].to_csv(PRIVATE/'identity_review.csv',index=False)
    (HERE/'inventory_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (PRIVATE/'release_status.json').write_text(json.dumps({'status':'BLOCKED_NOT_RELEASED','reason':'No corrected CHARMED, verified anatomy, or downstream outcome QC; candidate tables only.'},indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='modalities'},indent=2))

if __name__ == '__main__':
    main()
