"""Compact descriptive summaries for the P1.4 sampled cohort outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

out = Path('analysis/priority1_audits/p1_4_springer_reconciliation')
hist = pd.read_csv(out / 'cohort_2000_cortex_V.csv')
summary = []
peak_sensitivity=[]
rare_tail=[]
for (arm, method), group in hist.groupby(['arm', 'method']):
    v = group.V.to_numpy()
    counts, edges = np.histogram(v, bins=np.arange(0, 12.25, .25))
    peaks, _ = find_peaks(counts, distance=3, prominence=max(5, .01 * counts.max()))
    summary.append({
        'arm': arm, 'method': method, 'n': int(len(v)),
        'median_V_pL': float(np.median(v)), 'frac_V_ge3': float(np.mean(v >= 3)),
        'frac_V_ge4': float(np.mean(v >= 4)), 'frac_V_2to4': float(np.mean((v >= 2) & (v < 4))),
        'histogram_peaks_bin025_pL': [{'center': float((edges[i] + edges[i+1])/2), 'count': int(counts[i])} for i in peaks if edges[i] >= 1.5],
        'top_bins_bin025_pL': [{'center': float((edges[i] + edges[i+1])/2), 'count': int(counts[i])} for i in np.argsort(counts)[-4:][::-1]],
        'scope': 'pooled cortical sample; peaks are descriptive histogram modes, not latent-component inference'
    })
    # Compare peak locations across ordinary V bins, logarithmic bins, and KDEs.
    rng = np.random.default_rng(602)
    sample = v if len(v) <= 5000 else v[rng.choice(len(v), 5000, replace=False)]
    vg = np.linspace(max(.05, float(np.min(sample))), min(20., float(np.max(sample))), 500)
    lin_kde = gaussian_kde(sample)(vg)
    lin_peaks, _ = find_peaks(lin_kde, prominence=.015 * lin_kde.max())
    log_sample = np.log(sample[sample > 0])
    lg = np.linspace(max(np.log(.05), float(log_sample.min())), min(np.log(20.), float(log_sample.max())), 500)
    log_kde = gaussian_kde(log_sample)(lg)
    log_peaks, _ = find_peaks(log_kde, prominence=.015 * log_kde.max())
    log_bins = np.geomspace(max(.05, float(np.min(v))), max(.051, float(np.max(v))), 45)
    log_count, log_edges = np.histogram(v, bins=log_bins)
    log_density = log_count / np.diff(np.log(log_edges))
    log_hist_peaks, _ = find_peaks(log_density, prominence=max(3, .01 * log_density.max()))
    high = sample[sample >= 3]
    high_linear_mode = high_log_mode = None
    if len(high) >= 20:
        high_grid = np.linspace(3, min(20., float(np.max(high))), 300)
        high_density = gaussian_kde(high)(high_grid)
        high_linear_mode = float(high_grid[np.argmax(high_density)])
        high_log = np.log(high)
        high_log_grid = np.linspace(np.log(3), min(np.log(20.), float(high_log.max())), 300)
        high_log_density = gaussian_kde(high_log)(high_log_grid)
        high_log_mode = float(np.exp(high_log_grid[np.argmax(high_log_density)]))
    peak_sensitivity.append({
        'arm':arm,'method':method,'n':int(len(v)),
        'linear_025pL_histogram_modes': [float((edges[i]+edges[i+1])/2) for i in peaks],
        'log_histogram_modes_V_per_log_unit': [float(np.sqrt(log_edges[i]*log_edges[i+1])) for i in log_hist_peaks],
        'linear_KDE_modes_pL': [float(vg[i]) for i in lin_peaks],
        'logV_KDE_modes_pL': [float(np.exp(lg[i])) for i in log_peaks],
        'high_branch_KDE_mode_linear_measure_pL': high_linear_mode,
        'high_branch_KDE_mode_log_measure_pL': high_log_mode,
        'KDE_note':'Scott-bandwidth KDE on deterministic 5000-voxel subsample; logV modes describe density per logV, linear modes density per pL.'
    })
    rare_tail.append({'arm':arm,'method':method,'n_total':int(len(v)),
        **{f'V_ge_{cut:g}_count':int(np.sum(v>=cut)) for cut in (3,5,10)},
        **{f'V_ge_{cut:g}_fraction':float(np.mean(v>=cut)) for cut in (3,5,10)}})
(out / 'histogram_mode_tail_summary.json').write_text(json.dumps(summary, indent=2))
pd.DataFrame(summary).drop(columns=['histogram_peaks_bin025_pL','top_bins_bin025_pL']).to_csv(out / 'histogram_mode_tail_summary.csv', index=False)
(out / 'peak_sensitivity_linear_log_kde.json').write_text(json.dumps(peak_sensitivity,indent=2))
pd.DataFrame(peak_sensitivity).drop(columns=['linear_025pL_histogram_modes','log_histogram_modes_V_per_log_unit','linear_KDE_modes_pL','logV_KDE_modes_pL']).to_csv(out/'peak_sensitivity_linear_log_kde.csv',index=False)
pd.DataFrame(rare_tail).to_csv(out/'rare_tail_pooled_counts.csv',index=False)

cohort_by_region = pd.read_csv(out / 'cohort_2000.csv')
kio = []
for (arm,method), g in cohort_by_region.groupby(['arm','method']):
    gm=g[g.region=='cortical_GM'][['subject','kio']].rename(columns={'kio':'kio_GM'})
    wm=g[g.region=='cerebral_WM'][['subject','kio']].rename(columns={'kio':'kio_WM'})
    pairs=gm.merge(wm,on='subject',validate='one_to_one')
    kio.append({'arm':arm,'method':method,'n_subjects':int(len(pairs)),
        'n_kio_GM_lt_WM':int(np.sum(pairs.kio_GM<pairs.kio_WM)),
        'subjects_kio_GM_lt_WM':';'.join(pairs.loc[pairs.kio_GM<pairs.kio_WM,'subject'].astype(str)),
        'n_kio_GM_ge_WM':int(np.sum(pairs.kio_GM>=pairs.kio_WM)),
        'interpretation':'Comparisons use each subject regional median; exploratory sampled cohort.'})
pd.DataFrame(kio).to_csv(out/'kio_GM_lt_WM_counts.csv',index=False)

cohort = pd.read_csv(out / 'cohort_2000.csv')
cohort_stats = []
for (arm, method, region), g in cohort.groupby(['arm', 'method', 'region']):
    cohort_stats.append({
        'arm': arm, 'method': method, 'region': region, 'subjects': int(g.subject.nunique()),
        'median_of_subject_median_kio': float(g.kio.median()),
        'median_of_subject_median_rho_1e6': float(g.rho_1e6.median()),
        'median_of_subject_median_V_pL': float(g.V.median()),
        'median_subject_frac_V_ge3': float(g.frac_V_ge3.median()),
        'median_subject_frac_V_2to4': float(g.frac_V_2to4.median()),
        'interpretation': 'Each subject contributes one regional summary; not voxel-pooled inferential statistics.'
    })
pd.DataFrame(cohort_stats).to_csv(out / 'cohort_subject_median_summary.csv', index=False)

weight_path = out / 'cohort_weight15_paired_2000.csv'
if not weight_path.exists():
    weight_path = out / 'cohort_weight15_exploratory.csv'
weight = pd.read_csv(weight_path)
weight_stats = []
for (arm, method, region), g in weight.groupby(['arm', 'method', 'region']):
    weight_stats.append({
        'arm': arm, 'method': method, 'region': region, 'subjects': int(g.subject.nunique()),
        'median_subject_median_V_pL': float(g.V.median() if 'V' in g else g.V_median_pL.median()),
        'median_subject_frac_V_ge3': float(g.frac_V_ge3.median()),
        'median_subject_frac_V_2to4': float(g.frac_V_2to4.median()),
        'interpretation': 'Exploratory; 15 correlated interpolated signal samples are treated as independent.'
    })
pd.DataFrame(weight_stats).to_csv(out / 'weight15_subject_summary.csv', index=False)

paired_check = {'baseline_match_verified': False, 'n_rows_compared': 0, 'max_abs_parameter_or_tail_fraction_delta': None}
if weight_path.name == 'cohort_weight15_paired_2000.csv':
    main_l2 = cohort.query("arm == 'L2s'").sort_values(['subject','method','region']).reset_index(drop=True)
    paired_l2 = weight.query("arm == 'four_measured_baseline'").sort_values(['subject','method','region']).reset_index(drop=True)
    cols = ['kio','rho_1e6','V','frac_V_2to4','frac_V_ge3']
    if len(main_l2) == len(paired_l2) and main_l2[['subject','method','region']].equals(paired_l2[['subject','method','region']]):
        delta = np.abs(main_l2[cols].to_numpy() - paired_l2[cols].to_numpy())
        paired_check = {'baseline_match_verified': bool(np.array_equal(delta, np.zeros_like(delta))),
            'n_rows_compared': int(len(main_l2)), 'max_abs_parameter_or_tail_fraction_delta': float(np.max(delta)),
            'comparison':'same subject, ROI voxel draw, and four measured b values from the single paired cohort run'}

metrics = {
    'cohort_fit': {
        'subjects': 14, 'voxels_per_roi': 2000,
        'raw_low_b_shells': '32 directions each at delta=49 ms, b=200 and 950; b0 denominator is prepared common mean of 50 raw b0s.',
        'sub001_raw_extraction_validation_max_normalized_abs_error': [5.8871768349177955e-08, 3.8859247930567165e-08],
        'model_noise_sigma_m': 0.010934, 'models': ['L2s (four measured D49 shells)', 'A2 (three D49 shells)', 'L8 (14 multi-delta shells)', 'A8 (nine multi-delta shells)'],
        'subject_summary_csv': 'cohort_subject_median_summary.csv'
    },
    'cortical_histogram_mode_and_tail': summary,
    'weighting_15_point': {
        'scope': '14 subjects; up to 2,000 sampled voxels/ROI; same voxel sample for four-shell baseline and all weighting variants.',
        'four-shell versus 15-point summary': 'weight15_subject_summary.csv',
        'variants': ['four_measured_baseline','15_linear_extrapolated','15_anchor_6750','15_flat_after_4250'],
        'status': 'Exploratory only. Interpolated channels are correlated; treating them as independent artificially changes likelihood weight and is not a primary fit.'
    },
    'paired_baseline_equivalence': paired_check,
    'rare_tail_pooled_counts':'rare_tail_pooled_counts.csv; exact sampled voxel counts for V>=3,5,10 pL.',
    'kio_ordering':'kio_GM_lt_WM_counts.csv; subject-level regional median counts for kio(GM)<kio(WM).',
    'peak_sensitivity':'peak_sensitivity_linear_log_kde.json; compares linear and log bins and KDE modes; mode depends on density measure and binning.',
    'springer_forward_digitization': {
        'paper_I_points': 'paper_I_fig4a_digitized_approx.csv',
        'paper_II_points': 'paper_II_fig2a_digitized_approx.csv',
        'paper_II_exact_parameter_interpolation': 'paper_II_exact_param_interpolation.csv',
        'qualification': 'Digitized figure pixels have finite visual resolution. The universal-library delta=1 ms curve is a finite-pulse proxy, not an exact narrow-pulse limit.'
    },
    'provenance': 'provenance_reconciliation.json; distinguishes canonical and rhoV2x grids and analysis snapshots.'
}
lib = np.load(out.parent.parent / 'cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb.npz')
lib_keep=(lib['vis']>=.4)&(lib['vis']<=.99)&(~lib['is_free_water'].astype(bool))
v_nodes=np.unique(np.round(lib['Vs'][lib_keep],3));v_steps=np.diff(v_nodes)
metrics['library_V_grid_spacing']={'rounded_unique_V_nodes':int(len(v_nodes)),
    'support_pL':[float(v_nodes.min()),float(v_nodes.max())],
    'adjacent_step_quantiles_pL':{str(q):float(x) for q,x in zip([0,25,50,75,100],np.percentile(v_steps,[0,25,50,75,100]))},
    'max_to_min_adjacent_step_ratio':float(v_steps.max()/v_steps.min()),
    'note':'Unique Vs rounded to 0.001 pL across retained library; coarse diagnostic only. KDE and log-bin mode comparisons are reported separately.'}
pi = pd.read_csv(out / 'paper_I_fig4a_digitized_approx.csv')
pii = pd.read_csv(out / 'paper_II_exact_param_interpolation.csv')
metrics['springer_forward_digitization']['error_summary_vs_digitized_pixels'] = {
    'paper_I_Fig4a': {'n': int(len(pi)), 'median_abs_signal_difference': float(np.median(np.abs(pi.difference))),
                      'max_abs_signal_difference': float(np.max(np.abs(pi.difference)))},
    'paper_II_Fig2a_exact_parameter_interpolation': {
        'by_delta_ms': {str(int(d)): {'n': int(len(g)), 'median_abs_signal_difference': float(np.median(np.abs(g.difference))),
                                       'max_abs_signal_difference': float(np.max(np.abs(g.difference)))}
                        for d, g in pii.groupby('delta')}
    }
}
(out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
