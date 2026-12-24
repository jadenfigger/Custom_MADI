"""Eligibility for W4 and its subsets, from QC tables and sigma_rel rows only."""
import glob, json
import numpy as np, pandas as pd
from c2_effect import ROOT
P = ROOT/'data/external/wand_w0_private'
def cohort():
    p = pd.read_csv(P/'release/participants.csv').set_index('participant_id'); s = pd.read_parquet(P/'release/axcaliber_long.parquet', filters=[('measurement', '==', 'sigma_rel')], columns=['participant_id', 'acquisition', 'run_qc_pass']).drop_duplicates()
    r = s[s.run_qc_pass].groupby('participant_id').acquisition.agg(set); d = pd.DataFrame(index=p.index[p.index.isin(r.index)]); d['runs12'] = r[d.index].map(lambda x: {'AxCaliber1', 'AxCaliber2'} <= x); d['runs1234'] = r[d.index].map(len) == 4
    d['strict'] = p.dwi_qc_pass[d.index]; d['primary'] = d.runs12 & d.strict; d['qmt'] = p.qmt_qc_pass[d.index]; d['no_flag'] = p.dwi_flag[d.index].fillna('').eq(''); d['original_rule'] = p.dwi_qc_pass_original_rule[d.index]
    w = pd.read_csv(P/'release/predictors_wide_gm70.csv', usecols=['participant_id', 'in_visual', 'H_unstable']); d['stable_visual'] = ~d.index.isin(w[w.in_visual & w.H_unstable].participant_id)
    q = {json.load(open(f))['participant_id']: json.load(open(f))['runs'] for f in glob.glob(str(P/'ax_qc/*.json'))}; d['motion_max'] = [max([v['motion_max_mm'] for k, v in q[i].items() if k in '12' and isinstance(v, dict)] or [np.nan]) for i in d.index]; d['fov_moved'] = [any(v.get('fov_moved', False) for k, v in q[i].items() if k in '12' and isinstance(v, dict)) for i in d.index]; return d
if __name__ == '__main__':
    d = cohort(); e = d[d.primary]; print('table', len(d), {k: int(d[k].sum()) for k in ('runs12', 'runs1234', 'strict', 'primary')}, 'four runs & strict', int((d.runs1234 & d.strict).sum()))
    print('within primary:', {k: int(e[k].sum()) for k in ('runs1234', 'qmt', 'no_flag', 'original_rule', 'stable_visual', 'fov_moved')}, 'motion>2mm', int((e.motion_max > 2).sum()), 'no_flag&stable', int((e.no_flag & e.stable_visual).sum()), 'median motion', e.motion_max.median())
