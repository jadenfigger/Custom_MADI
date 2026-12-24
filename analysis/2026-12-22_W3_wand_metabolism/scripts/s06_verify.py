"""Independent check. Shares no function with s01-s05: own FLIRT conversion, own (label-to-map) sampling, own statistics.
1 published summary numbers reproduced; 2 unit identity; 3 regional values; 4 primary and companion statistics; 5 registration target."""
import json, sys
from pathlib import Path
import nibabel as nib, numpy as np, pandas as pd
from nibabel.affines import apply_affine as ap
from scipy import stats
sys.dont_write_bytecode = True
ST = Path(__file__).resolve().parents[1]; RT = ST.parents[1]; W3 = RT/'data/external/wand_w3_private'; W0 = RT/'data/external/wand_w0_private'; SH = W3/'share'; O = W3/'derived'; res = []
def check(n, ok, **k): res.append(dict(check=n, ok=bool(ok), **k)); print('PASS' if ok else 'FAIL', n, k)
g = lambda s, c, m: np.asarray(nib.load(SH/s/c/f'{m}.nii.gz').dataobj, float)
S = sorted(p.name for p in SH.glob('sub-*'))
V = {k: [] for k in ('cbf0_est', 'oef_est', 'cmro2_est')}
for s in S:
    m = g(s, 'rest', 'GMmask') > 0
    for k in V: x = g(s, 'rest', k)[m]; V[k].append(np.nanmean(x) if k == 'cmro2_est' else x[x > 0].mean())   # the published CMRO2 mean counts failed voxels (OEF = 0) as zero
for k, (mu, sd) in dict(cbf0_est=(54, 10), oef_est=(.37, .04), cmro2_est=(138, 19)).items(): a = np.array(V[k]); check(f'published grey-matter {k}', abs(a.mean()-mu) <= .03*mu and abs(a.std(ddof=1)-sd) <= .15*sd, got=f'{a.mean():.3f} +/- {a.std(ddof=1):.3f}', published=f'{mu} +/- {sd}')
sp = []; ca = {}
for s in S:
    for c in ('rest', 'vis'):
        a, b, d = g(s, c, 'cbf0_est'), g(s, c, 'oef_est'), g(s, c, 'cmro2_est'); m = (a > 1) & (b > .05); q = d[m]/(a[m]*b[m]); ca[s, c] = np.median(q); sp.append(q.std()/q.mean())
check('CMRO2 = constant x CBF x OEF in every map', max(sp) < 1e-4, max_rel_spread=float(max(sp))); 
P = pd.read_csv(O/'person_table.csv', index_col=0); cd = {s: abs(ca[s, 'rest']/ca[s, 'vis']-1) for s in S}; check('same arterial oxygen content in both conditions, analysed people', max(cd[s] for s in P.index) < 1e-5, others_differing=str({s: round(float(v), 5) for s, v in cd.items() if v > 1e-5})); Q = pd.read_csv(O/'registration_qc.csv').set_index('participant_id'); lab = [1000+k for k in (21, 5, 13, 11)] + [2000+k for k in (21, 5, 13, 11)]; mine = {}
def rigid(img):      # voxel index -> FSL scaled coordinates
    z = np.array(img.header.get_zooms()[:3], float); f = np.linalg.det(img.affine[:3, :3]) > 0; n = img.shape[0]; return lambda v: np.c_[((n-1-v[:, 0]) if f else v[:, 0])*z[0], v[:, 1]*z[1], v[:, 2]*z[2]]
for s in P.index:
    L = nib.load(W0/f'fastsurfer/{s}/mri/aparc.DKTatlas+aseg.deep.mgz'); la = np.asarray(L.dataobj).astype(int); pts = ap(L.affine, np.argwhere(np.isin(la, lab)))
    for c in ('rest', 'vis'):
        d = SH/s/c; ses = int(Q.at[s, c+'_target']); im = nib.load(d/'cbf0_est.nii.gz'); M = np.loadtxt(O/f'xfm/{s}_{c}_via{ses:02d}.txt'); v = np.rint(ap(np.linalg.inv(im.affine) @ np.linalg.inv(M), pts)).astype(int); ok = ((v >= 0) & (v < im.shape)).all(1); v = v[ok]
        inv = np.loadtxt(d/'cbf0_est_MPRAGEspace_to_CBF0.mat'); fw = np.loadtxt(d/'cbf0_est_to_MPRAGEspace.mat'); mine[s, c, 'inv'] = abs(inv @ fw - np.eye(4)).max()
        T1 = None if ses == 99 else [p for p in (W3/f'wand/{s}/ses-{ses:02d}/anat/{s}_ses-{ses:02d}_T1w.nii.gz', W0/f'downloads/{s}/ses-{ses:02d}/anat/{s}_ses-{ses:02d}_T1w.nii.gz') if p.exists()][0]
        if T1:                 # sub-42565 has no public target;
            ti = nib.load(T1)  # round trip: published inverse matrix sends T1 points back to the voxel obtained through our forward chain
            t = np.random.default_rng(0).integers(0, im.shape, (50, 3)); w = ap(fw, rigid(im)(t.astype(float))); z = np.array(ti.header.get_zooms()[:3], float); q = w/z; q[:, 0] = (ti.shape[0]-1-q[:, 0]) if np.linalg.det(ti.affine[:3, :3]) > 0 else q[:, 0]; mine[s, c, 'w'] = ap(ti.affine, q); mine[s, c, 'x'] = ap(M @ im.affine, t)
        a, b, r, d2 = (g(s, c, k)[tuple(v.T)] for k in ('cbf0_est', 'oef_est', 'cbf_cbf0_est', 'cmro2_est')); u = (a > 0) & (b > .0411) & (b < .999) & (r > .5) & (r < 3); mine[s, c, 'CMRO2'], mine[s, c, 'CBF'], mine[s, c, 'OEF'] = d2[u].mean(), a[u].mean(), b[u].mean()
check('published forward and inverse matrices agree', max(v for k, v in mine.items() if k[2] == 'inv') < .01)
r3 = [np.linalg.svd((lambda A, B: (A-A.mean(0)).T @ (B-B.mean(0)))(mine[s, c, 'w'], mine[s, c, 'x']))[1].sum()/np.linalg.norm(mine[s, c, 'w']-mine[s, c, 'w'].mean(0))**2 for s in P.index for c in ('rest', 'vis') if (s, c, 'w') in mine]; check('own FLIRT conversion matches the stored transform up to the rigid ses-03 to ses-02 step', max(abs(np.array(r3)-1)) < 1e-3, worst=float(max(abs(np.array(r3)-1))))
for k in ('CMRO2', 'CBF', 'OEF'):
    e = [mine[s, c, k]/P.at[s, f'{k}|VISUAL|{c}']-1 for s in P.index for c in ('rest', 'vis')]; check(f'visual {k} re-extracted by label-to-map sampling', np.abs(e).max() < .02, max_rel_diff=float(np.abs(e).max()))
w = pd.read_csv(W0/'release/predictors_wide_gm70.csv'); w = w[w.parcel.isin(['pericalcarine', 'cuneus', 'lingual', 'lateraloccipital'])]
def part(y, x, C):   # partial correlation from the inverse correlation matrix
    K = np.linalg.inv(np.corrcoef(np.vstack([y, x, *C]))); r = -K[0, 1]/np.sqrt(K[0, 0]*K[1, 1]); df = len(y)-2-len(C); return r, 2*stats.t.sf(abs(r)*np.sqrt(df/(1-r*r)), df)
tab = pd.read_csv(ST/'tables/primary_and_sensitivity.csv').set_index('analysis'); y, b = (np.array([mine[s, c, 'CMRO2'] for s in P.index]) for c in ('vis', 'rest')); f = lambda k: w.groupby('participant_id')[k].mean().reindex(P.index).to_numpy()
for nm, x, C in (('PRIMARY H', f('H'), [b]), ('companion H_rc', f('H_rc'), [b]), ('companion H_b0w', f('H_b0w'), [b]), ('companion H + sigma_rel', f('H'), [b, f('sigma_rel')])):
    r, p = part(y, x, C); check(f'statistic: {nm}', abs(r-tab.at[nm, 'partial_r']) < .03 and abs(p-tab.at[nm, 'p_param']) < .05, own_r=round(float(r), 4), reported_r=round(float(tab.at[nm, 'partial_r']), 4), own_p=round(float(p), 4))
fr = json.loads((ST/'PLAN_FREEZE.json').read_text()); import hashlib
am = json.loads((ST/'AMENDED_HASHES.json').read_text())
for k, h in fr['sha256'].items(): check(f'file matches freeze{" (as amended)" if k in am else ""}: {k}', hashlib.sha256((ST/k).read_bytes()).hexdigest() == am.get(k, h))
pd.DataFrame(res).to_csv(ST/'tables/verification.csv', index=False); print(sum(r['ok'] for r in res), 'of', len(res), 'passed')
