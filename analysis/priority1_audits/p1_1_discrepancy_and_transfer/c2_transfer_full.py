"""Full-mask C2 fits and frozen CDMD posterior predictive diagnostic."""
import sys,json
from pathlib import Path
import numpy as np, nibabel as nib, pandas as pd
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'analysis/post_abstract_strategy/probes'))
import pas
S=0.010934
shc=[(13.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(30.,b) for b in [2300.,4250.,6750.,9850.]]
shd=[(19.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(49.,b) for b in [2300.,4250.,6750.,9850.]]
lc=pas.Lib(pas.WORK/'lib_d6_D13-30_allb_rhoV2x.npz'); ld=pas.Lib(pas.WORK/'lib_d8_D19-49_allb_rhoV2x.npz')
assert all(np.allclose(getattr(lc,k),getattr(ld,k)) for k in ['rho','V','kio','vi','q'])
A=lc.signals(shc); B=ld.signals(shd); q=lc.q; pars=np.array([lc.kio,lc.rho,lc.V,lc.vi]).T
pred=[]
for n in range(1,15):
 z=np.load(O/f'sub-{n:03d}_roi_a8.npz'); x=z['measured'][z['region']==0]; yh=[]
 for start in range(0,len(x),512):
  y=x[start:start+512]; ll=pas.loglik(y,B,np.full(9,S)); w=q*np.exp(ll-ll.max(axis=1,keepdims=True)); w/=w.sum(axis=1,keepdims=True); yh.append(w@A)
 pred.append(np.concatenate(yh).mean(0))
frozen=np.mean(pred,axis=0)
z=np.load(pas.WORK/'c2pre_sub-01_maps.npz'); segim=nib.load(str(pas.WORK/'c2_sub01_harmonized/sub-01_tissue_seg.nii.gz')); seg=np.asanyarray(segim.dataobj)
assert seg.shape==z['b0'].shape and np.allclose(segim.affine,z['affine'],atol=1e-6)
shell=[tuple(x) for x in z['shells']]; im=z['mean']; assert abs(float(np.median(im[shell.index((13.,50.))][seg==2]))-.89295)<.00001
M=np.stack([im[shell.index(s)] for s in shc],axis=-1); sd=z['b0sd_rel']; nd=z['n_dirs']; rng=np.random.default_rng(20261204)
results=[]; residuals=[]; transfer_store={}
for region,label in [('cortical_GM',2),('deep_WM',5)]:
 inds=np.flatnonzero((seg==label).ravel()); chosen=np.sort(rng.choice(inds,len(inds),replace=False)); x=M.reshape(-1,9)[chosen].astype(float)
 b0=float(np.median(sd.ravel()[chosen])); sigma=np.array([b0/np.sqrt(nd[shell.index(s)]) for s in shc])
 for mode in ['fixed','free']:
  out=[]
  for start in range(0,len(x),512):
   y=x[start:start+512]; yy=(y*y).sum(1)[:,None]; xy=y@A.T; aa=(A*A).sum(1)[None,:]
   amp=np.ones_like(xy) if mode=='fixed' else np.clip(xy/aa,.5,1.5)
   chi=np.maximum(yy-2*amp*xy+amp*amp*aa,0)/S**2
   # Match madi.fitters' fixed_sigma convention: profile bounded amplitude,
   # then weight candidates by exp(-profile SSE / 2 sigma_m^2), with q used
   # only for posterior integration. This deliberately does not marginalize
   # amplitude (the core fitter does not do so in fixed_sigma mode).
   ll=-.5*chi
   logpost=np.log(q)[None,:]+ll; logpost-=logpost.max(axis=1,keepdims=True)
   w=np.exp(logpost); w/=w.sum(axis=1,keepdims=True); ii=np.argmin(chi,axis=1)
   am=np.ones(len(y)) if mode=='fixed' else amp[np.arange(len(y)),ii]
   out.append(np.c_[pars[ii],w@pars,am,chi[np.arange(len(y)),ii]])
  out=np.concatenate(out); np.savez_compressed(O/f'c2_{region}_{mode}_full.npz',ras_flat=chosen,summary=out)
  for j,name in enumerate(['map_kio','map_rho','map_V','map_vi','bayes_kio','bayes_rho','bayes_V','bayes_vi','map_amp','map_chi2']):
   v=out[:,j]; boots=np.array([np.median(rng.choice(v,len(v),replace=True)) for _ in range(500)])
   results.append(dict(region=region,mode=mode,parameter=name,n=len(v),median=np.median(v),q25=np.quantile(v,.25),q75=np.quantile(v,.75),bootstrap_lo=np.quantile(boots,.025),bootstrap_hi=np.quantile(boots,.975)))
  if mode=='fixed':
   fr=(x-frozen); excess=(fr*fr).sum(1)/S**2-out[:,-1]
   transfer_store[region]=(chosen,fr,sigma,excess)
   for j,s in enumerate(shc): residuals.append(dict(region=region,delta=s[0],b=s[1],frozen_prediction=frozen[j],median_residual_sigma_m=np.median(fr[:,j]/S),b0_proxy_sigma=float(sigma[j]),median_residual_b0_proxy=np.median(fr[:,j]/sigma[j]),median_excess_chi2_sigma_m=float(np.median(excess))))
pd.DataFrame(results).to_csv(O/'c2_full_fit_summary.csv',index=False); pd.DataFrame(residuals).to_csv(O/'c2_full_transfer.csv',index=False)
np.savez_compressed(O/'c2_full_transfer_voxels.npz',
    mask_shape=np.array(seg.shape),
    gm_ras_flat=transfer_store['cortical_GM'][0], gm_residual=transfer_store['cortical_GM'][1],
    gm_sigma_proxy=transfer_store['cortical_GM'][2], gm_excess_chi2=transfer_store['cortical_GM'][3],
    wm_ras_flat=transfer_store['deep_WM'][0], wm_residual=transfer_store['deep_WM'][1],
    wm_sigma_proxy=transfer_store['deep_WM'][2], wm_excess_chi2=transfer_store['deep_WM'][3])
print('completed full-mask C2 fits; cortical b50 median',np.median(im[shell.index((13.,50.))][seg==2]),flush=True)

