"""Exploratory held-out residual diagnostics; not calibrated thermal inference."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from madi.library import load_library, load_library_meta
from madi.fitters import prepare_bayes_candidates

libfile=ROOT/'data/libraries/madi_cdmd_d8_D19-49.npz'
lib=load_library(str(libfile)); meta=load_library_meta(str(libfile))
first=np.load(OUT/'sub-001_roi_a8.npz')
L,k,r,v,q=prepare_bayes_candidates(lib,lib_delta_pairs=meta['delta_pairs'],lib_b_values=meta['b_values'],n_b=meta['n_b'],fit_triples=first['triples'],vi_min=.4,vi_max=.99,rho_max=None,include_free_water=False)
L=np.asarray(L,dtype=np.float64); k=np.asarray(k); r=np.asarray(r); v=np.asarray(v)
res=[]; summaries=[]
for n in range(1,15):
 z=np.load(OUT/f'sub-{n:03d}_roi_a8.npz'); m=z['measured'].astype(float); assert np.array_equal(z['triples'],first['triples'])
 rr=[]
 for st in range(0,len(m),32):
  x=m[st:st+32]; dist=np.maximum((x*x).sum(1)[:,None]-2*x@L.T+(L*L).sum(1),0); idx=dist.argmin(1)
  rr.append(x-L[idx])
  for j in range(len(idx)):
   summaries.append([n,int(z['region'][st+j]),float(k[idx[j]]),float(r[idx[j]]/1e6),float(v[idx[j]])])
 res.append(np.concatenate(rr))
 print(n,flush=True)
res=np.array(res); S=np.array(summaries)
rows=[]
for held in range(14):
 train=res[np.arange(14)!=held].reshape(-1,9)
 mu=train.mean(0); cov=np.cov(train,rowvar=False)+np.eye(9)*1e-8
 test=res[held]; centred=test-mu
 chi=np.einsum('ij,jk,ik->i',centred,np.linalg.inv(cov),centred)
 for region in range(6):
  block=chi[region*100:(region+1)*100]
  rows.append(dict(subject=held+1,region=str(first['region_names'][region]),n=len(block),median_heldout_mahalanobis=float(np.median(block))))
pd.DataFrame(rows).to_csv(OUT/'canonical_loso_residual_diagnostic.csv',index=False)
pd.DataFrame(S,columns=['subject','region','kio_s-1','rho_1e6_per_uL','V_pL']).to_csv(OUT/'canonical_sampled_map.csv',index=False)
metrics={'scope':'exploratory fixed-S0 canonical A8 only; 100 sampled voxels/ROI/subject', 'subjects':14,'voxels':int(len(S)), 'candidates':len(L), 'median_heldout_residual_mahalanobis':float(np.median([x['median_heldout_mahalanobis'] for x in rows])), 'warning':'Covariance is empirical in-sample fitted residual covariance from the other 13 subjects; includes noise, model mismatch, fitting bias, and anatomy. Not Sigma_disc, T2 posterior calibration, truth coverage or a chi-square test.'}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics,flush=True)
