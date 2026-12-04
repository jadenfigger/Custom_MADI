"""Spatial block bootstrap of full-mask voxel summaries; 5-voxel cubes."""
from pathlib import Path
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent; rng=np.random.default_rng(20261205); rows=[]
import nibabel as nib
R=Path(__file__).resolve().parents[3]
shape=nib.load(str(R/'analysis/post_abstract_strategy/work/c2_sub01_harmonized/sub-01_tissue_seg.nii.gz')).shape
names=['map_kio','map_rho','map_V','map_vi','bayes_kio','bayes_rho','bayes_V','bayes_vi','map_amp','map_chi2']
for region in ['cortical_GM','deep_WM']:
 for mode in ['fixed','free']:
  z=np.load(O/f'c2_{region}_{mode}_full.npz'); ids=z['ras_flat']; x=z['summary']; coords=np.array(np.unravel_index(ids,shape)).T//5
  _,group=np.unique(coords,axis=0,return_inverse=True); groups=[np.flatnonzero(group==i) for i in range(group.max()+1)]
  boots=np.empty((500,len(names)))
  for j in range(500):
   select=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); boots[j]=np.median(x[select],axis=0)
  for k,name in enumerate(names): rows.append(dict(region=region,mode=mode,parameter=name,n_vox=len(ids),n_blocks=len(groups),median=np.median(x[:,k]),block_bootstrap_lo=np.quantile(boots[:,k],.025),block_bootstrap_hi=np.quantile(boots[:,k],.975)))
pd.DataFrame(rows).to_csv(O/'c2_full_block_bootstrap.csv',index=False)
