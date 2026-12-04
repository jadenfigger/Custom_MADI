"""LOSO noise-proxy tiers; region-specific b0 propagation and PSD projection."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R)); from madi.library import load_library,load_library_meta
from madi.fitters import prepare_bayes_candidates
ds=[np.load(O/f'sub-{n:03d}_roi_a8.npz') for n in range(1,15)]; ns=[np.load(O/f'sub-{n:03d}_noise.npz') for n in range(1,15)]
noise=np.empty((14,6,9,9))
for i,(d,n) in enumerate(zip(ds,ns)):
 for reg in range(6):
  sig=float(n['b0_rel_sigma'][reg]); avg=d['measured'][d['region']==reg].mean(0).astype(float); N=n['counts'].sum(axis=1)
  noise[i,reg]=np.diag(sig**2/N)+(sig**2/int(n['n_b0']))*np.outer(avg,avg)
np.savez_compressed(O/'subject_noise_covariances.npz',covariance=noise,meaning='estimated normalized b0 temporal variance / shell directions plus shared normalization covariance; approximation')
for name in ['madi_cdmd_d8_D19-49.npz','madi_cdmd_d8_D19-49_rhoV2x.npz']:
 f=R/'data/libraries'/name; lib=load_library(str(f)); meta=load_library_meta(str(f))
 L,k,r,v,q=prepare_bayes_candidates(lib,lib_delta_pairs=meta['delta_pairs'],lib_b_values=meta['b_values'],n_b=meta['n_b'],fit_triples=ds[0]['triples'],vi_min=.4,vi_max=.99,rho_max=None,include_free_water=False)
 L=np.array(L,float); P=np.array([k,np.asarray(r)/1e6,v]).T; q=np.array(q); order=np.argsort(P,axis=0); residual=np.empty((14,6,100,9))
 for sub in range(14):
  x=ds[sub]['measured'].astype(float)
  for start in range(0,len(x),16):
   y=x[start:start+16]; d=(y*y).sum(1)[:,None]-2*y@L.T+(L*L).sum(1); idx=d.argmin(1); residual[sub].reshape(-1,9)[start:start+len(y)]=y-L[idx]
 rows=[]
 for held in range(14):
  train=np.arange(14)!=held
  for reg in range(6):
   rr=residual[train,reg].reshape(-1,9); C=rr.T@rr/len(rr)-noise[train,reg].mean(0); eig,U=np.linalg.eigh(C); disc=(U*np.maximum(eig,0))@U.T
   x=ds[held]['measured'][ds[held]['region']==reg].astype(float)
   for tier,cov in [('T0',np.eye(9)*.010934**2),('T1',np.diag(np.diag(noise[held,reg]))),('T2',noise[held,reg]+disc)]:
    inv=np.linalg.inv(cov); l2=np.einsum('ij,ij->i',L@inv,L); rec=[]
    for start in range(0,len(x),8):
     y=x[start:start+8]; d=np.einsum('ij,ij->i',y@inv,y)[:,None]-2*(y@inv)@L.T+l2; logw=np.log(q)-.5*d; w=np.exp(logw-logw.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); mean=w@P
     widths=[]
     for j in range(3):
      o=order[:,j]; cw=np.cumsum(w[:,o],axis=1); lo=np.minimum((cw<.05).sum(1),len(o)-1); hi=np.minimum((cw<.95).sum(1),len(o)-1); widths.append(P[o[hi],j]-P[o[lo],j])
     rec.append(np.c_[mean,np.array(widths).T,d.min(1)])
    arr=np.vstack(rec); med=np.median(arr,axis=0); rows.append([held+1,reg,str(ds[held]['region_names'][reg]),tier,len(x),*med,int(np.sum(eig<0))])
  print(name,held+1,flush=True)
 cols=['subject','region_id','region','tier','n_vox','kio_mean_median_s-1','rho_mean_median_1e6_per_uL','V_mean_median_pL','kio_90width_median','rho_90width_median','V_90width_median','profile_mahalanobis_median','negative_disc_eigenvalues']
 pd.DataFrame(rows,columns=cols).to_csv(O/('subject_tiers_rhoV2x.csv' if 'rhoV2x' in name else 'subject_tiers_canonical.csv'),index=False)
