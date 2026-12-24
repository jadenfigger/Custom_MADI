"""Gate 1 tables: counts over people for run1 vs run2 (all with sidecars, and the 163 with four passing runs). Metadata only."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; W0 = ROOT/'data/external/wand_w0_private'; OUT = ROOT/'data/external/wand_w4_private'; V = Path(__file__).resolve().parents[1]/'verification'
d = pd.read_pickle(OUT/'g1_sidecars.pkl'); p = pd.read_csv(W0/'release/participants.csv').set_index('participant_id')
sec = lambda t: sum(float(x)*k for x, k in zip(t.split(':'), (3600, 60, 1)))
d['t'] = d.AcquisitionTime.map(sec); ax = d[d.acq.str.fullmatch(r'AxCaliber\d')]
print('repeated files per person/run:\n', ax.groupby(['participant_id', 'acq']).size().loc[lambda x: x > 1])
# the run W0 used: last acquired complete one
use = ax[ax.n_vol == 66].sort_values('t').groupby(['participant_id', 'acq']).tail(1); W = use.pivot(index='participant_id', columns='acq'); ids = set(p.index[p.axcaliber_runs_ok == 4]); print('people with 4 passing runs', len(ids), 'strict person flag', int(p.dwi_qc_pass[list(ids)].sum()), 'original rule', int(p.dwi_qc_pass_original_rule[list(ids)].sum()))
from cohort import cohort; _c = cohort(); prim = _c.index[_c.primary]; SAME = 'EchoTime RepetitionTime PartialFourier ParallelReductionFactorInPlane EffectiveEchoSpacing DerivedVendorReportedEchoSpacing TotalReadoutTime PixelBandwidth PulseSequenceDetails SequenceName DiffusionScheme SoftwareVersions WipMemBlock ReceiveCoilName ReceiveCoilActiveElements CoilCombinationMethod MatrixCoilMode PhaseEncodingDirection FlipAngle ShimSetting TxRefAmp gseq'.split(); res = []
for g, S in (('all with runs 1+2', W.index[W['file'][['AxCaliber1', 'AxCaliber2']].notna().all(axis=1)]), ('163 passing', sorted(ids)), ('primary 133', sorted(prim))):
    X = W.loc[S]
    for f in SAME: a, b = X[f]['AxCaliber1'], X[f]['AxCaliber2']; res.append((g, f, len(X), int((a.astype(str) == b.astype(str)).sum())))
    t = X['t']; s = X['SeriesNumber']; order = t.apply(lambda r: ''.join(str(int(k[-1])) for k in r.dropna().sort_values().index), axis=1); print(g, len(X), 'order by time:', order.value_counts().to_dict(), '| by series:', s.apply(lambda r: ''.join(k[-1] for k in r.dropna().sort_values().index), axis=1).value_counts().to_dict())
    gap = (t['AxCaliber2']-t['AxCaliber1'])/60; print('  run2-run1 start, min:', gap.describe().round(2).to_dict()); print('  pattern of layout identical (b0/low/high positions):', int(sum(re.sub('4000', 'L', re.sub('8000', 'H', b)) == re.sub('2200', 'L', re.sub('4400', 'H', a)) for a, b in zip(X['bseq']['AxCaliber1'], X['bseq']['AxCaliber2']))))
    def mis(r):
        a, b = (np.array(json.loads(r[('gseq', k)])) for k in ('AxCaliber1', 'AxCaliber2')); m = np.linalg.norm(a, axis=0) > .5; return np.degrees(np.arccos(np.clip(np.abs((a*b).sum(0)[m]), 0, 1))).max() if a.shape == b.shape else 99
    q = X.apply(mis, axis=1); print('  max direction mismatch deg, volume by volume:', q.max().round(3))
    ch = d[d.acq == 'CHARMED'].groupby('participant_id').t.max().reindex(X.index); print('  AxCaliber1 start minus CHARMED start, min:', ((t['AxCaliber1']-ch)/60).describe()[['min', '50%', 'max']].round(1).to_dict())
r = pd.DataFrame(res, columns=['set', 'field', 'n', 'n_same_run1_run2']); print(r.pivot(index='field', columns='set', values='n_same_run1_run2').to_string()); r.to_csv(V/'g1_match_counts.csv', index=False)
# implied gradient for upper shells
gam = 2.6752218744e8
for D, b in ((17.3, 4400), (18, 4400), (30, 8000), (42, 11600), (55, 15500)):
    print(D, b, [round(1e3*np.sqrt(b*1e6/(gam**2*(s*1e-3)**2*(D-s/3)*1e-3)), 1) for s in (6.5, 7, 7.5)], 'mT/m at delta 6.5/7/7.5')
