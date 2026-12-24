"""Shared paths, IDs and geometry for W3. W0 is imported and read only."""
import json, os, sys
from pathlib import Path
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1'); sys.dont_write_bytecode = True
import nibabel as nib, numpy as np, pandas as pd
STUDY = Path(__file__).resolve().parents[1]; ROOT = STUDY.parents[1]
W0 = ROOT/'data/external/wand_w0_private'; W3 = ROOT/'data/external/wand_w3_private'; SHARE = W3/'share'; RAW = W3/'wand'; OUT = W3/'derived'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT/'analysis/2026-12-22_W0_wand_preparation'))
import anat                       # W0 helper: labels, fractions, ants_rigid (not modified)
R0 = W0/'release'; CONDS = ('rest', 'vis')
RELEASE_IDS = sorted({p.split('/')[1] for p, s in json.loads((W3/'share_listing.json').read_text()) if p.startswith('/sub-')})
_e = pd.read_csv(R0/'W3_visual_eligibility.csv').set_index('participant_id').status
MAIN = [i for i in RELEASE_IDS if _e.get(i) == 'eligible']                               # official diffusion correction + W0 QC
REDUCED = [i for i in RELEASE_IDS if _e.get(i) == 'reduced_correction_sensitivity_only'] # never pooled in the primary analysis
VISUAL = ['pericalcarine', 'cuneus', 'lingual', 'lateraloccipital']

def t1(s, ses): 
    for b in (RAW, W0/'downloads'):
        p = b/f'{s}/ses-{ses}/anat/{s}_ses-{ses}_T1w.nii.gz'
        if p.exists(): return p

def flirt_world(mat, src, ref):
    """FLIRT matrix (scaled voxels, x flipped when det>0) -> world RAS 4x4, source -> reference."""
    def fsl(i):
        z = i.header.get_zooms()[:3]; S = np.diag([*z, 1.]).astype(float)
        if np.linalg.det(i.affine) > 0: S = np.array([[-1, 0, 0, (i.shape[0]-1)*z[0]], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]) @ S
        return S
    return ref.affine @ np.linalg.inv(fsl(ref)) @ np.loadtxt(mat) @ fsl(src) @ np.linalg.inv(src.affine)

def tissue_r2(img, M, T, Ta, n=3):
    """Variance of a resting CBF map explained by GM/WM/CSF fractions under transform M (map world -> ses-02 T1w world)."""
    y = img.get_fdata().ravel(); f, _ = anat.fractions(T, Ta, M, img.shape, img.affine, n); ok = (y > 0) & (y < 200) & (f['csf'] < .9)
    X = np.stack([f['gm'], f['wm'], f['csf'], np.ones(y.size)], 1)[ok]; y = y[ok]; b = np.linalg.lstsq(X, y, rcond=None)[0]; return 1 - ((y - X @ b)**2).sum()/((y - y.mean())**2).sum()
