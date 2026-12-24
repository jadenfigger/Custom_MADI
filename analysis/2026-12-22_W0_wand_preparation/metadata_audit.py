"""Cohort-wide check of actual diffusion metadata (sidecars, b-values, gradient vectors, official eddy QC). Writes metadata_audit.csv."""
import json, re, glob
from pathlib import Path
import numpy as np, pandas as pd
PRIVATE = Path(__file__).resolve().parents[2] / 'data/external/wand_w0_private'; D = PRIVATE / 'downloads'; NOM = [200, 500, 1200, 2400, 4000, 6000]

def shells(b): return {0: int((b < 50).sum()), **{s: int((np.abs(b-s) <= max(30, .035*s)).sum()) for s in NOM}}

def main():
    man = pd.read_csv(PRIVATE / 'official/official_manifest.csv'); rows = []
    ids = sorted(set(re.findall(r'^(sub-\d+)/', '\n'.join(man.path), re.M))); corr = set(man.path[man.path.str.contains('eddy_corrected_data.nii')].str.extract(r'(sub-\d+)')[0])
    for s in ids:
        r = dict(participant_id=s, has_official_corrected=s in corr)
        for d in ('AP', 'PA'):
            f = sorted(glob.glob(str(D / s / f'ses-02/dwi/*CHARMED*dir-{d}*.json'))); r[f'n_{d}_runs'] = len(f)
            if not f: continue
            j = json.load(open(f[0])); b = np.loadtxt(f[0][:-4]+'bval').ravel(); g = np.loadtxt(f[0][:-4]+'bvec'); sh = shells(b)
            r.update({f'{d}_nvol': len(b), f'{d}_shells': '/'.join(map(str, sh.values())), f'{d}_unassigned': len(b)-sum(sh.values()), f'{d}_TE': j.get('EchoTime'), f'{d}_TR': j.get('RepetitionTime'), f'{d}_PE': j.get('PhaseEncodingDirection'),
                      f'{d}_readout': j.get('TotalReadoutTime'), f'{d}_ND': 'ND' in j.get('ImageType', []), f'{d}_bvec_ok': bool(g.shape == (3, len(b)) and np.allclose(np.linalg.norm(g[:, b > 50], axis=0), 1, atol=.02)), f'{d}_sw': j.get('SoftwareVersions')})
        for i in range(1, 5):
            f = sorted(glob.glob(str(D / s / f'ses-02/dwi/*AxCaliber{i}_*.json')))
            if f: j = json.load(open(f[0])); b = np.loadtxt(f[0][:-4]+'bval').ravel(); r[f'ax{i}'] = f"{j.get('t_bdel')}ms TE{j.get('EchoTime')} n{len(b)} b{int(round(b.max(), -1))}"
        e = D / f'derivatives/eddy_qc/preprocessed/{s}'; q = list(e.glob('**/qc.json'))
        if q:
            q = json.load(open(q[0])); r.update(qc_mot_abs=q['qc_mot_abs'], qc_mot_rel=q['qc_mot_rel'], qc_outliers_pct=q['qc_outliers_tot'], **{f'qc_outliers_b{int(b)}': v for b, v in zip(q['data_unique_bvals'], q['qc_outliers_b'])})
        o = list(e.glob('*eddy_outlier_report')); r['n_outlier_slices'] = sum(1 for _ in open(o[0])) if o else np.nan
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(PRIVATE / 'metadata_audit.csv', index=False); return t

if __name__ == '__main__':
    t = main(); t = t[t.n_AP_runs > 0]
    for c in ('n_AP_runs', 'n_PA_runs', 'AP_shells', 'AP_unassigned', 'PA_shells', 'AP_TE', 'AP_TR', 'AP_PE', 'PA_PE', 'AP_readout', 'AP_ND', 'AP_bvec_ok', 'AP_sw', 'ax1', 'ax2', 'ax3', 'ax4'): print(c, t[c].value_counts(dropna=False).head(6).to_dict())
    print(t[[c for c in t if c.startswith('qc_')]].describe().round(3).T[['count', '50%', 'max']].to_string()); print('corrected by shells', t.groupby('has_official_corrected').AP_shells.value_counts().to_dict())
    print(t.groupby('has_official_corrected').n_outlier_slices.describe().round(0).to_string())
