"""Full-mask C2 deep-WM fixed-S0/profile-amplitude fits (CPU only)."""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'analysis/post_abstract_strategy/probes'))
import pas
S=.010934
shells=[(13.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(30.,b) for b in [2300.,4250.,6750.,9850.]]
lib=pas.Lib(pas.WORK/'lib_d6_D13-30_allb_rhoV2x.npz'); A=lib.signals(shells); q=lib.q
pars=np.array([lib.kio,lib.rho,lib.V,lib.vi]).T; aa=(A*A).sum(1)[None,:]
z=np.load(pas.WORK/'c2pre_sub-01_maps.npz'); segim=nib.load(str(pas.WORK/'c2_sub01_harmonized/sub-01_tissue_seg.nii.gz'))
seg=np.asanyarray(segim.dataobj); shell=[tuple(x) for x in z['shells']]
M=np.stack([z['mean'][shell.index(s)] for s in shells],axis=-1).reshape(-1,9).astype(float)
chosen=np.flatnonzero((seg==5).ravel()); x=M[chosen]
for mode in ['fixed','free']:
 out=[]
 for start in range(0,len(x),512):
  y=x[start:start+512]; yy=(y*y).sum(1)[:,None]; xy=y@A.T
  amp=np.ones_like(xy) if mode=='fixed' else np.clip(xy/aa,.5,1.5)
  chi=np.maximum(yy-2*amp*xy+amp*amp*aa,0)/S**2
  ii=chi.argmin(1); w=q[None,:]*np.exp(-.5*(chi-chi.min(1,keepdims=True))); w/=w.sum(1,keepdims=True)
  out.append(np.c_[pars[ii],w@pars,amp[np.arange(len(y)),ii],chi[np.arange(len(y)),ii]])
 data=np.concatenate(out); np.savez_compressed(O/f'c2_deep_WM_{mode}_full.npz',ras_flat=chosen,summary=data)
 print(mode,len(chosen),flush=True)
