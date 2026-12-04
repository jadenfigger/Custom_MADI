"""Final P1.1 metrics consolidation and finite-value audit."""
from pathlib import Path
import json, math
import numpy as np, pandas as pd
O=Path(__file__).resolve().parent
metrics=json.loads((O/'metrics.json').read_text(encoding='utf-8'))
files=['subject_tiers_canonical.csv','subject_tiers_rhoV2x.csv','subject_tier_summary.csv',
       'thermal_proxy_by_subject_region.csv','c2_full_fit_summary.csv',
       'c2_full_block_bootstrap.csv','c2_full_transfer_residuals.csv',
       'c2_full_transfer_block_bootstrap.csv']
audit={}
for f in files:
    df=pd.read_csv(O/f); numeric=df.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy()).all(), f'nonfinite numeric value in {f}'
    audit[f]={'rows':len(df),'numeric_finite':True}
assert pd.read_csv(O/'subject_tiers_canonical.csv').subject.nunique()==14
assert pd.read_csv(O/'subject_tiers_rhoV2x.csv').subject.nunique()==14
fit=pd.read_csv(O/'c2_full_fit_summary.csv')
assert set(fit.n_voxels.unique())=={42655,22302}
rep=json.loads((O/'c2_full_subset_reproduction.json').read_text(encoding='utf-8'))
assert max(x['max_abs_error'] for x in rep['checks']) < .001
support=json.loads((O/'c2_transfer_support.json').read_text(encoding='utf-8'))
assert support['observed_b50_held_out'] and support['excluded_out_of_support_shells']==[[30.0,13500.0],[30.0,17800.0]]
metrics.update({
 'analysis_status':'final P1.1 CPU-only; supersedes prior sampled exploratory summaries',
 'outputs_audit':audit,
 'c2_full_mask_voxels':support['n_voxels'],
 'c2_fit_summary_rows':len(fit),
 'c2_transfer_rows':audit['c2_full_transfer_residuals.csv']['rows'],
 'c2_transfer_block_bootstrap_rows':audit['c2_full_transfer_block_bootstrap.csv']['rows'],
 'c2_fit_rule':'fixed-S0 MAP comparator is unweighted minimum SSE; Bayes uses quadrature volume weights q and fixed_sigma profile likelihood; free amplitude is profiled with bounds [0.5,1.5]. q is not applied to MAP.',
 'c2_uncertainty':'500 spatial block-bootstrap replicates using 5-voxel cubes for parameter medians and signed transfer residual medians; C2 independent fit samples are full tissue masks.',
 'c2_support':support,
 'c2_reproduction':rep,
 'caveat':metrics['caveat']+' Thermal values are b0-propagated proxy units, not an independent scanner thermal calibration. C2 low-b evaluations are held out of the fit and include b=50; b=13500 and 17800 are outside the library b support and excluded.'
})
(O/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
