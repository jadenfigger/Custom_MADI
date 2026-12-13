import sys,json,time
from pathlib import Path
import numpy as np,nibabel as nib,pandas as pd
from scipy.stats import spearmanr
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'pi_update'))
import posterior_width as pw
c=pw.C
lib=pw.PE.LIB
z=np.load(lib)
meta=json.loads(str(z['build_metadata_json']))
ok=(z['vis']>=.4)&(z['vis']<=.99)&~z['is_free_water']
k=z['kios'][ok]
kap=z['pps'][ok]*np.sqrt(meta['D0_um2_ms']/(6*meta['ts_ms']))*1000 # um/s
np.testing.assert_allclose(k,z['kio_analytic_eq5'][ok],atol=1e-10)
q=z['weights'][ok]
ratio=np.divide(kap,k,out=np.zeros_like(k),where=k>0)
assert np.all(k.reshape(-1,51)[:,0]==0)
ratio[::51]=ratio[1::51]
np.testing.assert_allclose(np.ptp(ratio.reshape(-1,51),axis=1),0,atol=1e-9)
params=np.stack([k,kap,kap**2,k**2,ratio,1/ratio,z['Vs'][ok]],axis=1)
def fit(sub,arm,g,idx,ses='ses-01'):
 m,t,mask,sh,path=pw.load_arm(sub,arm,z['b_values'],ses=ses)
 rows=pw.PE.native_rows(path,mask,sh,idx)
 assert min(rows)>=0
 cols=[list(z['pair_Deltas']).index(D)*10+list(z['b_values']).index(b) for _,D,b in t]
 L=z['vectors'][ok][:,cols].astype(float)
 ref,a,_=c.load_ras(c.fit_folder(sub,ses,'real',arm,'bayes')/'kio_mean.nii.gz')
 assert np.allclose(a,g.affine)
 ref=ref.ravel()[idx]
 res=[]
 for s in range(0,len(idx),256):
  w=pw.PE.posterior(m[rows[s:s+256]],L,q)
  h=w@params
  if s==0:np.testing.assert_allclose(h[:,0],ref[:len(h)],atol=.0005,rtol=.0001)
  res.append(h)
 h=np.vstack(res)
 print(sub,arm,len(idx),np.max(abs(ref-h[:,0])),time.time()-start,flush=True)
 np.testing.assert_allclose(h[:,0],ref,atol=.0005,rtol=.0001)
 return h
start=time.time()
if __name__=='__main__' and len(sys.argv)==1:
 g=c.Geom('sub-002','ses-01','real')
 idx=np.flatnonzero(g.keep)
 h=fit('sub-002','A8_all',g,idx)
 for name,v in zip(['kio','kappa','kappa_sd','kio_sd','inverse_AV','AV','V'],[h[:,0],h[:,1],np.sqrt(np.maximum(0,h[:,2]-h[:,1]**2)),np.sqrt(np.maximum(0,h[:,3]-h[:,0]**2)),*h[:,4:].T]):
  arr=np.zeros(g.keep.shape,np.float32)
  arr.ravel()[idx]=v
  nib.save(nib.Nifti1Image(arr,g.affine),out/f'sub-002_A8_{name}.nii.gz')

