"""Regional values of the published native-space maps, using fractional DKT occupancy (W0 anatomy). `geometry` mode writes coverage only and reads no metabolic map."""
import sys
from concurrent.futures import ProcessPoolExecutor
from common import *
MAPS = dict(CBF='cbf0_est', OEF='oef_est', CMRO2='cmro2_est', CBF_CVR='cbf_cbf0_est', BOLD_CVR='ge_est', M='M_est', MTT='MTTcap_est', shift='shift_est')
CONTROL = ['precentral', 'postcentral', 'paracentral', 'superiorfrontal', 'caudalmiddlefrontal', 'rostralmiddlefrontal', 'parsopercularis', 'parsorbitalis', 'parstriangularis', 'supramarginal', 'superiortemporal', 'transversetemporal']  # no visual or visually adjacent association cortex
names = np.array([anat.NAME[k] for _, k, _ in anat.PARCELS]); hemi = np.array([h for h, _, _ in anat.PARCELS])
UNITS = [(h, n, (names == n) & (hemi == h)) for h, n in zip(hemi, names)] + [('B', 'VISUAL', np.isin(names, VISUAL)), ('B', 'V1', names == 'pericalcarine'), ('B', 'CONTROL', np.isin(names, CONTROL)), ('B', 'CORTEX', np.ones(62, bool)), ('B', 'NONVISUAL', ~np.isin(names, VISUAL)), ('B', 'M1', names == 'precentral'), ('B', 'S1', names == 'postcentral')]
def run(a):
    s, geometry, zs = a; T, Ta = anat.labels(s); lv = abs(np.linalg.det(Ta)); cnt = np.bincount(T.ravel(), minlength=2100); q = pd.read_csv(OUT/'registration_qc.csv').set_index('participant_id'); rows = []
    for c in CONDS:
        d = SHARE/s/c; ref = nib.load(d/'cbf0_est.nii.gz'); M = np.loadtxt(OUT/f"xfm/{s}_{c}_via{int(q.at[s, c+'_target']):02d}.txt"); M = np.block([[np.eye(3), np.array([[0], [0], [zs]])], [np.zeros((1, 3)), np.ones((1, 1))]]) @ M; f, par = anat.fractions(T, Ta, M, ref.shape, ref.affine, 5); vv = abs(np.linalg.det(ref.affine))
        if not geometry:
            X = {k: nib.load(d/f'{v}.nii.gz').get_fdata().ravel() for k, v in MAPS.items()}
            fit = (X['CBF'] != 0) | (X['CBF_CVR'] != 0)                                               # voxels the published code attempted (M0 > 6000)
            ok = (X['CBF'] > 0) & (X['OEF'] > .0411) & (X['OEF'] < .999) & (X['CBF_CVR'] > .5) & (X['CBF_CVR'] < 3)   # hard failures and hard limits of the published code only
            X = {k: np.where(ok, x, 0.) for k, x in X.items()}                                           # Amendment 1: maps are NaN outside valid voxels; 0-weight * NaN poisoned the sums
        for h, n, m in UNITS:
            w = par[m].sum(0); lab = [anat.PARCELS[i][2] for i in np.flatnonzero(m)]; r = dict(participant_id=s, cond=c, hemisphere=h, region=n, fov_coverage=w.sum()*vv/(cnt[lab].sum()*lv), eff_vox=float(w.sum()))
            if not geometry:
                u = w*ok; r.update(attempted=float((w*fit).sum()/w.sum()), valid=float(u.sum()/w.sum()), gm=float((u*f['gm']).sum()/u.sum()), wm=float((u*f['wm']).sum()/u.sum()), csf=float((u*f['csf']).sum()/u.sum())) if u.sum() > 0 else r.update(valid=0.)
                g = u*(f['gm'] >= .5); 
                for k, x in X.items():
                    r[k] = float((u*x).sum()/u.sum()) if u.sum() > 0 else np.nan; r[k+'_gm50'] = float((g*x).sum()/g.sum()) if g.sum() > 3 else np.nan
                    if h == 'B' and k in ('CBF', 'OEF', 'CMRO2'):
                        z = ok & (w > .05); A = np.stack([f['gm'], f['wm'], f['csf'], f['other']], 1)[z]; r[k+'_pvc'] = float(np.linalg.lstsq(A, x[z], rcond=None)[0][0])
                r['CaO2_flux'] = float(np.median((X['CMRO2'][ok]/(X['CBF'][ok]*X['OEF'][ok])))) if h == 'B' else np.nan    # = 39.34*CaO2,0: recovers the [Hb] used
            rows.append(r)
    return rows
if __name__ == '__main__':
    geo = sys.argv[1] == 'geometry'; zz = pd.read_csv(OUT/'zshift.csv').set_index('participant_id').dz if sys.argv[1] == 'zshift' else {}; ids = [s for s in RELEASE_IDS if (OUT/f'xfm/{s}_rest_via02.txt').exists()]
    with ProcessPoolExecutor(3) as ex: d = pd.DataFrame([r for l in ex.map(run, [(s, geo, float(zz.get(s, 0.))) for s in ids]) for r in l])
    d = d.sort_values(['participant_id', 'cond'], kind='stable'); d.to_csv(OUT/({'geometry': 'geometry.csv', 'zshift': 'regional_zshift.csv'}.get(sys.argv[1], 'regional.csv')), index=False)
    print(d[d.hemisphere == 'B'].groupby(['region', 'cond']).fov_coverage.describe().round(3).to_string())
