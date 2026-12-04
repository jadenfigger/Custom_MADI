"""Independently recompute preprocessed D13 b50 normalized arithmetic mean."""
from pathlib import Path
import sys,json
import nibabel as nib,numpy as np
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent; sys.path.insert(0,str(R/'scripts')); from prepare_cdmd_inputs import iter_volumes
p=R/'data/subjects/connectome2_ds006181/derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi'
im=nib.load(str(p)+'.nii.gz'); b=np.loadtxt(str(p)+'.bval'); seg=np.asanyarray(nib.load(str(R/'analysis/post_abstract_strategy/work/c2_sub01_harmonized/sub-01_tissue_seg.nii.gz')).dataobj); ids=np.flatnonzero((seg==2).ravel())[::4000]; ijk=np.unravel_index(ids,seg.shape)
s=0.; s0=0.; n=0; n0=0
for i,vol in iter_volumes(im):
 if 746<=i<896:
  if b[i]<25: s0=s0+vol[ijk]; n0+=1
  elif abs(b[i]-50)<1: s=s+vol[ijk]; n+=1
z=np.load(R/'analysis/post_abstract_strategy/work/c2pre_sub-01_maps.npz'); j=[tuple(x) for x in z['shells']].index((13.,50.)); observed=z['mean'][j].ravel()[ids]; direct=(s/n)/(s0/n0); err=float(np.max(np.abs(direct-observed)))
assert err<1e-6,err
(O/'c2_source_check.json').write_text(json.dumps({'n_vox':len(ids),'b0_volumes':n0,'shell_volumes':n,'max_absolute_difference':err,'method':'arithmetic mean of original preprocessed b50 volumes divided by mean block b0; no second moment'},indent=2)); print(err,flush=True)
