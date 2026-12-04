"""Compare CPU bounded-amplitude posterior with an independent direct calculation."""
from pathlib import Path
import sys,json
import numpy as np
R=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(R))
from madi.fitters import bayes_fit
L=np.array([[.7,.35,.14],[.55,.25,.12],[.8,.55,.3]])
k=np.array([5.,30.,80.]); rho=np.array([1e6,2e6,3e6]); V=np.array([1.,.4,.2]); q=np.array([.2,.5,.3])
y=np.array([[.63,.32,.15],[.85,.4,.22]]); ref=np.array([137.,250.]); raw=y*ref[:,None]
out=bayes_fit(y,None,sigma_m=.08,lib_delta_pairs=None,lib_b_values=None,n_b=None,fit_triples=None,fit_s0=True,raw_signal=raw,s0_ref=ref,a_bounds=(.5,1.5),use_gpu=False,candidates=(L,k,rho,V,q))
a=np.clip(y@L.T/(L*L).sum(1),.5,1.5)
res=((y[:,None,:]-a[:,:,None]*L[None,:,:])**2).sum(2)
w=q*np.exp(-res/(2*.08**2)); w/=w.sum(1,keepdims=True)
err=float(np.max(np.abs(out['s0_fit']-(w*a).sum(1)*ref)))
assert err<1e-9,err
(Path(__file__).parent/'fit_s0_check.json').write_text(json.dumps({'max_absolute_s0_difference':err,'case':'two positive synthetic voxels, three candidates, bounded profile likelihood','bounds':[.5,1.5]},indent=2))
print(err)
