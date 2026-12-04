from pathlib import Path
import json,csv
import numpy as np
from scipy.interpolate import PchipInterpolator
out=Path(__file__).resolve().parent; root=Path.cwd()
z=np.load(root/'data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz'); rho=z['nominal_rhos']; vs=z['nominal_Vs']; ks=z['nominal_kios']; S=z['vectors']; b=z['b_values']; nb=len(b)
rows=[]
for f in sorted(out.glob('point_*.npz')):
 q=np.load(f); ii=np.flatnonzero(np.isclose(rho,float(q['rho']),rtol=1e-7,atol=0)&np.isclose(vs,float(q['V']),rtol=1e-7,atol=0)&(~z['is_free_water']))
 ii=ii[np.argsort(ks[ii])]; kk=ks[ii]; pred=np.exp(PchipInterpolator(kk,np.log(np.maximum(S[ii],1e-6)),axis=0)(float(q['kio']))).reshape(2,nb)
 Bs=q['b_values']; mc=q['S']; ens=q['ensemble_S'];
 for di in range(2):
  for bi,bv in enumerate(b):
   j=np.flatnonzero(Bs==bv)
   if not len(j) or bv==0: continue
   j=int(j[0]); truth=mc[di,j]; se=float(np.std(ens[:,di,j],ddof=1)/np.sqrt(len(ens))) if ens.ndim==3 else float(np.std(ens[:,di*len(Bs)+j],ddof=1)/np.sqrt(len(ens)))
   rows.append({'point':f.stem,'delta':8,'Delta':[19,49][di],'b':bv,'S_mc':truth,'S_2x':pred[di,bi],'abs_error':abs(pred[di,bi]-truth),'mc_se':se,'error_sigma_m':abs(pred[di,bi]-truth)/.010934})
if rows:
 with (out/'interpolation_partial.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('points',len(set(x['point'] for x in rows)),'rows',len(rows))

import runpy
runpy.run_path(str(out/'compare_c2.py'),run_name='__main__')
