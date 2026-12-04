import os,sys
from pathlib import Path
import numpy as np,pandas as pd,nibabel as nib
from scipy.special import logsumexp
from scipy.interpolate import interp1d
OUT=Path('analysis/priority1_audits/p1_4_springer_reconciliation'); src=Path('analysis/priority1_audits/p1_1_discrepancy_and_transfer/sub-001_roi_a8.npz'); sample=np.load(src); ras=sample['ras']; reg=sample['region']; names=sample['region_names'];
p=Path('data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi/sub-001_ses-01_part-real_acq-delta49_desc-shellavg_dwi.nii.gz'); img=nib.as_closest_canonical(nib.load(p)); vol=np.asarray(img.dataobj,dtype=np.float32).reshape(-1,img.shape[-1]); bv=np.loadtxt(str(p).replace('.nii.gz','.bval')); ii=[np.where(bv==x)[0][0] for x in [200,950,2300,4250]]; M=vol[ras][:,ii]/vol[ras,0,None];
f='analysis/cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb.npz'; d=np.load(f); mask=(d['vis']>=.4)&(d['vis']<=.99)&(~d['is_free_water'].astype(bool)); idx=np.flatnonzero(mask); par=np.column_stack([d['kios'][idx],d['rhos'][idx]/1e6,d['Vs'][idx]]); logw=np.log(d['weights'][idx]); b=d['b_values']; nb=len(b); L=np.column_stack([d['vectors'][idx,nb+np.where(b==x)[0][0]] for x in [200,950,2300,4250]])
rows=[]
for label,m,l in [('L2s_four',M,L),('L2s_interpolated15_extrapolated_to5000',interp1d([200,950,2300,4250],M,axis=1,fill_value='extrapolate')(np.linspace(333,5000,15)),interp1d([200,950,2300,4250],L,axis=1,fill_value='extrapolate')(np.linspace(333,5000,15)))]:
 allm=[];allb=[]
 for start in range(0,len(m),80):
  x=m[start:start+80];sse=np.maximum(np.sum(x*x,axis=1)[:,None]+np.sum(l*l,axis=1)[None,:]-2*x@l.T,0);lw=logw[None,:]-sse/(2*.010934**2);w=np.exp(lw-logsumexp(lw,axis=1)[:,None]);allm.append(par[np.argmin(sse,axis=1)]);allb.append(w@par)
 for method,z in [('MAP',np.concatenate(allm)),('Bayes',np.concatenate(allb))]:
  for j,name in enumerate(names):
   q=z[reg==j];rows.append(dict(arm=label,method=method,region=str(name),n=len(q),kio=np.median(q[:,0]),rho_1e6=np.median(q[:,1]),V=np.median(q[:,2]),frac_V_2to4=np.mean((q[:,2]>=2)&(q[:,2]<4)),frac_V_ge3=np.mean(q[:,2]>=3)))
pd.DataFrame(rows).to_csv(OUT/'sub001_L2s_sensitivity.csv',index=False)
