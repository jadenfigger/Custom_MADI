"""Exploratory T0/T1/T2 on sampled A8 voxels with shared sub-002 noise proxy."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R)); from madi.library import load_library,load_library_meta
from madi.fitters import prepare_bayes_candidates
noise=np.array([.006224,.004378,.004040,.003923,.004310,.005904,.003995,.004190,.003762]); therm=np.diag(noise**2); sigma=.010934
data=[np.load(O/f'sub-{n:03d}_roi_a8.npz') for n in range(1,15)]
for libname in ['madi_cdmd_d8_D19-49.npz','madi_cdmd_d8_D19-49_rhoV2x.npz']:
 path=R/'data/libraries'/libname; lib=load_library(str(path)); meta=load_library_meta(str(path))
 L,k,r,v,q=prepare_bayes_candidates(lib,lib_delta_pairs=meta['delta_pairs'],lib_b_values=meta['b_values'],n_b=meta['n_b'],fit_triples=data[0]['triples'],vi_min=.4,vi_max=.99,rho_max=None,include_free_water=False)
 L=np.array(L,float); P=np.array([k,np.asarray(r)/1e6,v]).T; q=np.array(q); order=np.argsort(P,axis=0); residual=[]
 for z in data:
  x=z['measured'].astype(float); chunks=[]
  for b in range(0,len(x),16):
   y=x[b:b+16]; d=np.sum(y*y,1)[:,None]-2*y@L.T+np.sum(L*L,1); chunks.append(y-L[np.argmin(d,1)])
  residual.append(np.vstack(chunks))
 residual=np.array(residual); rows=[]
 for held in range(14):
  if held==1: continue # common noise proxy estimated from this subject; avoid leakage
  tr=residual[np.arange(14)!=held].reshape(-1,9); second=tr.T@tr/len(tr)-therm
  eig,U=np.linalg.eigh(second); disc=(U*np.maximum(eig,0))@U.T; cov=disc+therm
  x=data[held]['measured'].astype(float); reg=data[held]['region']
  for tier,C in [('T0',np.eye(9)*sigma**2),('T1_proxy',therm),('T2_proxy',cov)]:
   inv=np.linalg.inv(C); yy=L@inv; l2=np.einsum('ij,ij->i',yy,L)
   for a in range(0,len(x),8):
    y=x[a:a+8]; d=np.einsum('ij,ij->i',y@inv,y)[:,None]-2*(y@inv)@L.T+l2
    logw=np.log(q)-.5*d; w=np.exp(logw-logw.max(1,keepdims=True)); w/=w.sum(1,keepdims=True)
    means=w@P; intervals=[]
    for j in range(3):
     o=order[:,j]; cw=np.cumsum(w[:,o],axis=1); lo=np.minimum((cw<.05).sum(1),len(o)-1); hi=np.minimum((cw<.95).sum(1),len(o)-1); intervals.append(P[o[hi],j]-P[o[lo],j])
    for i in range(len(y)):
     rows.append([held+1,int(reg[a+i]),tier,*means[i],*[v[i] for v in intervals]])
  print(libname,held+1,flush=True)
 df=pd.DataFrame(rows,columns=['subject','region','tier','kio_mean_s-1','rho_mean_1e6_per_uL','V_mean_pL','kio_90width','rho_90width','V_90width'])
 out=O/('tiers_rhoV2x.csv' if 'rhoV2x' in libname else 'tiers_canonical.csv'); df.to_csv(out,index=False)
