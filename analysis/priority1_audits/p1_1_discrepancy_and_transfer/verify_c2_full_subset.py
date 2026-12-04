"""Recompute deterministic random full-mask C2 voxels vs saved fits."""
import sys, json
from pathlib import Path
import numpy as np, nibabel as nib
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'analysis/post_abstract_strategy/probes'))
import pas
shc=[(13.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(30.,b) for b in [2300.,4250.,6750.,9850.]]
lib=pas.Lib(pas.WORK/'lib_d6_D13-30_allb_rhoV2x.npz'); A=lib.signals(shc); q=lib.q
pars=np.array([lib.kio,lib.rho,lib.V,lib.vi]).T; aa=np.sum(A*A,axis=1)[None,:]
z=np.load(pas.WORK/'c2pre_sub-01_maps.npz'); shell=[tuple(x) for x in z['shells']]
M=np.stack([z['mean'][shell.index(s)] for s in shc],axis=-1).reshape(-1,9)
rng=np.random.default_rng(13012026); rows=[]
for region,seg_label in [('cortical_GM',2),('deep_WM',5)]:
 for mode in ['fixed','free']:
  saved=np.load(O/f'c2_{region}_{mode}_full.npz'); chosen=saved['ras_flat']; data=saved['summary']
  picks=np.sort(rng.choice(len(chosen),size=64,replace=False)); idx=chosen[picks]; y=M[idx]
  yy=np.sum(y*y,axis=1)[:,None]; xy=y@A.T
  amp=np.ones_like(xy) if mode=='fixed' else np.clip(xy/aa,.5,1.5)
  chi=np.maximum(yy-2*amp*xy+amp*amp*aa,0)/.010934**2
  ii=chi.argmin(1); w=q[None,:]*np.exp(-.5*(chi-chi.min(1,keepdims=True))); w/=w.sum(1,keepdims=True)
  check=np.c_[pars[ii],w@pars,amp[np.arange(len(y)),ii],chi[np.arange(len(y)),ii]]
  err=np.max(np.abs(check-data[picks]),axis=0)
  rows.append({'region':region,'mode':mode,'n':len(picks),'max_abs_error_per_column':err.tolist(),
               'max_abs_error':float(err.max()),'full_mask_voxels':len(chosen)})
out={'method':'recomputed exact fixed-S0 and bounded profile-amplitude chi2; Bayes q-weighted profile likelihood',
     'fit_shells':shc,'sigma_m':.010934,'amplitude_bounds':[.5,1.5],'checks':rows}
(O/'c2_full_subset_reproduction.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
