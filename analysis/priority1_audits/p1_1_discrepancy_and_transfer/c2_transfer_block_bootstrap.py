"""Spatial block-bootstrap C2 frozen/refit residuals (5-voxel cubes)."""
from pathlib import Path
import numpy as np, pandas as pd
O=Path(__file__).resolve().parent; z=np.load(O/'c2_full_transfer_residuals_voxels.npz')
rng=np.random.default_rng(20261206); shape=tuple(z['mask_shape']); shells=[tuple(x) for x in z['valid_shells']]
rows=[]
for region,prefix in [('cortical_GM','gm'),('deep_WM','wm')]:
 ids=z[f'{prefix}_ras_flat']; sigma=z[f'{prefix}_sigma_proxy']; coords=np.array(np.unravel_index(ids,shape)).T//5
 _,group=np.unique(coords,axis=0,return_inverse=True); groups=[np.flatnonzero(group==i) for i in range(group.max()+1)]
 family=['frozen','fixed','free']; resid={f:z[f'{prefix}_{f}_residual'] for f in family}
 boots=np.empty((500,len(shells),len(family),2),float)
 for b in range(500):
  pick=rng.integers(0,len(groups),len(groups)); ix=np.concatenate([groups[j] for j in pick])
  for fi,f in enumerate(family):
   boots[b,:,fi,0]=np.median(resid[f][ix]/.010934,axis=0)
   boots[b,:,fi,1]=np.median(resid[f][ix]/sigma[ix],axis=0)
 for j,s in enumerate(shells):
  for fi,f in enumerate(family):
   for ui,unit in enumerate(['sigma_m','b0_propagated_thermal']):
    den=.010934 if ui==0 else sigma
    med=np.median(resid[f][:,j]/(den if np.isscalar(den) else den[:,j]))
    rows.append({'region':region,'prediction':f,'delta_ms':s[0],'b_s_mm2':s[1],
      'status':'fit_shell' if s in [(13.,1500.),(13.,2400.),(13.,3450.),(13.,4750.),(13.,6000.),
                                    (30.,2300.),(30.,4250.),(30.,6750.),(30.,9850.)] else 'held_out_low_b',
      'unit':unit,'n_voxels':len(ids),'n_spatial_blocks':len(groups),
      'median_signed_residual':med,'block_bootstrap_lo':np.quantile(boots[:,j,fi,ui],.025),
      'block_bootstrap_hi':np.quantile(boots[:,j,fi,ui],.975)})
pd.DataFrame(rows).to_csv(O/'c2_full_transfer_block_bootstrap.csv',index=False)
