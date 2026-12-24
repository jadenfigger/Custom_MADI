"""Voxel-level noise and tissue spread inside each parcel, from released CHARMED (single diffusion time) maps of 12 evenly spaced strict people.
Does NOT open raw_diagnostics, ax_parcels or any multi-time map."""
import sys, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, nibabel as nib
ROOT = Path(__file__).resolve().parents[3]; W0 = ROOT/'data/external/wand_w0_private'; OUT = ROOT/'data/external/wand_w4_private/voxel_templates'
sys.path.insert(0, str(ROOT/'analysis/2026-12-22_W0_wand_preparation'))
def one(s):
    import anat
    M = np.loadtxt(W0/f'transforms/{s}_from-CHARMED_to-ses02T1w_world-RAS.txt'); L = lambda k: nib.load(W0/f'maps/{s}/{k}.nii.gz'); i0 = L('b0_mean'); T, Ta = anat.labels(s); fr, par = anat.fractions(T, Ta, M, i0.shape, i0.affine)
    v = {k: np.asarray(L(k).dataobj).ravel() for k in ('b0_mean', 'S_1200', 'S_2400', 'sigma_rel')}; xyz = nib.affines.apply_affine(i0.affine, np.stack(np.unravel_index(np.arange(v['b0_mean'].size), i0.shape), 1)); iso = np.linalg.norm(xyz, axis=1)
    rows = []
    for k in range(62):
        u = (par[k] > 0) & (fr['gm'] >= .7) & np.isfinite(v['b0_mean']) & (np.nan_to_num(v['b0_mean']) > 0) & np.isfinite(v['sigma_rel']); rows.append(np.stack([np.full(u.sum(), k), par[k][u], v['sigma_rel'][u], v['S_1200'][u], v['S_2400'][u], iso[u]], 1))
    np.save(OUT/f'{s}.npy', np.concatenate(rows).astype(np.float32)); return s, sum(map(len, rows))
if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); p = pd.read_csv(W0/'release/participants.csv'); q = p[p.dwi_qc_pass & (p.axcaliber_runs_ok == 4)].participant_id.tolist(); S = q[::len(q)//12][:12]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, S): print(r, flush=True)
