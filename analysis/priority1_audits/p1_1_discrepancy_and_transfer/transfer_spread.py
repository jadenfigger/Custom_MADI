"""Predictive spread of the equally weighted CDMD cortical posteriors."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent; sys.path.insert(0,str(R/'analysis/post_abstract_strategy/probes')); import pas
shc=[(13.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(30.,b) for b in [2300.,4250.,6750.,9850.]]
shd=[(19.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(49.,b) for b in [2300.,4250.,6750.,9850.]]
c=pas.Lib(pas.WORK/'lib_d6_D13-30_allb_rhoV2x.npz'); d=pas.Lib(pas.WORK/'lib_d8_D19-49_allb_rhoV2x.npz'); A=c.signals(shc); B=d.signals(shd); means=[]; seconds=[]
assert all(np.allclose(getattr(c,k),getattr(d,k)) for k in ['rho','V','kio','q'])
for n in range(1,15):
 z=np.load(O/f'sub-{n:03d}_roi_a8.npz'); x=z['measured'][z['region']==0]; mm=[]; ss=[]
 for st in range(0,len(x),16):
  ll=pas.loglik(x[st:st+16],B,np.full(9,.010934)); w=d.q*np.exp(ll-ll.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); mm.append(w@A); ss.append(w@(A*A))
 means.append(np.mean(np.concatenate(mm),axis=0)); seconds.append(np.mean(np.concatenate(ss),axis=0))
means=np.array(means); mu=means.mean(0); sd=np.sqrt(np.maximum(np.mean(seconds,axis=0)-mu**2,0))
pd.DataFrame({'delta':[a for a,b in shc],'b':[b for a,b in shc],'mean':mu,'posterior_mixture_sd':sd,'between_subject_mean_sd':means.std(axis=0,ddof=1)}).to_csv(O/'c2_frozen_posterior_spread.csv',index=False)
