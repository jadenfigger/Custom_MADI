"""T1w-only regional anatomy per hemisphere x DKT parcel. usage: surface.py [k n] (all segmented participants not yet done; optional share k of n, then run once without arguments to merge)
thickness/curvature: same label-based definitions as C1 (validated there against FreeSurfer in one session: r=0.95 thickness, |r|=0.90 curvature; NOT surfaces).
Also raw T1w label volumes, GM-WM interface area, eTIV-like brain volume and segmentation sanity checks."""
import json, sys, numpy as np, pandas as pd, nibabel as nib
from scipy.ndimage import distance_transform_edt, gaussian_filter
import anat
from account import PRIVATE
def main(s):
    A, aff = anat.labels(s); lo = np.argwhere(A > 0).min(0)-6; hi = np.argwhere(A > 0).max(0)+7; A = A[tuple(slice(max(a, 0), b) for a, b in zip(lo, hi))]; vx = float(abs(np.linalg.det(aff[:3, :3])))
    ctx = (A >= 1000) & (A < 3000); wm = np.isin(A, anat.WM); oth = (A > 0) & ~ctx & ~wm; dw = distance_transform_edt(~wm); dc = distance_transform_edt(~((A == 0) | (A == 24))); th = dw+dc-1
    phi = gaussian_filter((wm | oth).astype(np.float32), 1.5); g = np.gradient(phi); n = np.sqrt(sum(x*x for x in g))+1e-6; H = -.5*sum(np.gradient(g[i]/n, axis=i) for i in range(3)); mid = ctx & (np.abs(dw-dc) <= 1); edge = ctx & (dw <= 1.01); rows = []
    for h, k, l in anat.PARCELS:
        m = A == l; a, b = m & mid, m & edge; add = lambda q, v, u: rows.append((s, h, anat.NAME[k], q, float(v), u, 'pass' if a.sum() > 20 and b.sum() > 20 else 'insufficient_support'))
        add('thickness_label_mm', th[a].mean() if a.sum() > 20 else np.nan, 'mm'); add('curvature_label', H[b].mean() if b.sum() > 20 else np.nan, '1/mm'); add('gyral_fraction', (H[b] > 0).mean() if b.sum() > 20 else np.nan, '1'); add('volume_mm3', m.sum()*vx, 'mm3'); add('gmwm_interface_vox', b.sum(), 'voxel')
    d = PRIVATE / 'anat_parcels'; d.mkdir(exist_ok=True); pd.DataFrame(rows, columns='participant_id hemisphere parcel measurement value units qc'.split()).to_csv(d / f'{s}.csv', index=False)
    L = [int((A == l).sum()) for _, _, l in anat.PARCELS]; return dict(participant_id=s, cortex_ml=ctx.sum()*vx/1e3, wm_ml=wm.sum()*vx/1e3, brain_ml=float((A > 0).sum()*vx/1e3), ventricle_ml=float(np.isin(A, anat.VENT).sum()*vx/1e3), n_missing_parcels=int(sum(x < 50 for x in L)), cortex_asym=float((sum(L[:31])-sum(L[31:]))/sum(L)*2), mean_thickness=float(th[mid].mean()))
if __name__ == '__main__':
    f = PRIVATE / 'anat_qc.csv'; q = pd.read_csv(f).to_dict('records') if f.exists() else []; done = {r['participant_id'] for r in q}
    for p in sorted(anat.FS.glob('sub-*/mri/mask.mgz')):
        s = p.parts[-3]
        if s not in done and (len(sys.argv) < 3 or int(s[4:]) % int(sys.argv[2]) == int(sys.argv[1])): q.append(main(s)); json.dump(q[-1], open(PRIVATE / 'anat_parcels' / f'{s}.json', 'w'))
    q += [json.load(open(j)) for j in sorted((PRIVATE / 'anat_parcels').glob('*.json'))]; d = pd.DataFrame(q).drop_duplicates('participant_id').sort_values('participant_id'); d.to_csv(f, index=False); print(len(d)); print(d.describe().loc[['min', '50%', 'max']].round(2).to_string())
