from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator,RBFInterpolator,PchipInterpolator
root=Path.cwd();out=Path(__file__).resolve().parent;sys.path.insert(0,str(root/'scripts'))
from prepare_protocol_library import member_memmap
z=np.load(root/'data/libraries/madi_dense_universal_remediated.npz')
rho=z['nominal_rhos']; V=z['nominal_Vs']; kk=z['nominal_kios']; cell=~z['is_free_water']
pd=z['pair_deltas']; pD=z['pair_Deltas']; bs=z['b_values']; nb=int(z['n_b'])
sampling=json.loads((out/'sampling.json').read_text()); geom=sampling['geometries']
Xq=np.array([[np.log(g['V']),np.log(1-g['vi'])] for g in geom])
m=member_memmap(root/'data/libraries/madi_dense_universal_remediated.npz','vectors')
# These are the shell centers in the acquired C2 D13/D30 protocols, including
# low-b shells. Dense-library b is spaced by 500, so evaluate exact target b by
# log-PCHIP in b before the geometric Clough-Tocher interpolation.
bsel=[200,350,500,800,950,1500,2300,2400,3000,3450,4250,4750,6000,6750,9850,10000]
kgrid=np.unique(kk[cell]); pair_idx=[int(np.flatnonzero((pd==6)&(pD==D))[0]) for D in [13,30]]
preds=[];fallback=[]
for k in kgrid:
 idx=np.flatnonzero(cell&(kk==k));x=np.column_stack((np.log(V[idx]),np.log1p(-rho[idx]*V[idx]*1e-6)))
 target=[]
 for pi in pair_idx:
  cols=pi*nb+np.arange(nb)
  grid=np.log(np.maximum(m[idx[:,None],cols[None,:]],1e-6))
  evals=PchipInterpolator(bs,grid,axis=1)(np.asarray(bsel))
  target.append(evals)
 y=np.concatenate(target,axis=1)
 pred=CloughTocher2DInterpolator(x,y)(Xq); bad=~np.isfinite(pred).all(axis=1)
 if bad.any():pred[bad]=RBFInterpolator(x,y,kernel='thin_plate_spline')(Xq[bad])
 preds.append(pred);fallback.append(bad)
preds=np.asarray(preds);fallback=np.asarray(fallback);rows=[]
for f in sorted(out.glob('point_*.npz')):
 q=np.load(f);gi=int(f.stem.split('_')[1]); pred=np.exp(PchipInterpolator(kgrid,preds[:,gi,:],axis=0)(float(q['kio']))).reshape(2,len(bsel)); ens=q['ensemble_S'];sim=q['S']; bmc=q['b_values']
 for di,D in enumerate([13,30]):
  for bi,b in enumerate(bsel):
   j=int(np.flatnonzero(bmc==b)[0]);val=sim[di+2,j]; se=np.std(ens[:,di+2,j],ddof=1)/np.sqrt(10)
   rows.append(dict(point=f.stem,delta=6,Delta=D,b=b,S_mc=val,S_CT=pred[di,bi],abs_error=abs(val-pred[di,bi]),mc_se=se,error_sigma_m=abs(val-pred[di,bi])/.010934,any_k_rbf=bool(fallback[:,gi].any())))
if rows:
 with (out/'interpolation_c2.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('C2 points',len(set(r['point'] for r in rows)),'rows',len(rows),'acquired b targets',bsel,flush=True)
