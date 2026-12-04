import os,sys,time,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3';os.environ['NUMBA_NUM_THREADS']='3';os.environ['NUMBA_CACHE_DIR']=str(Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis/cache').resolve())
import numpy as np,pandas as pd
from scipy.spatial import Delaunay
sys.path.insert(0,'analysis/cdmd_cohort/nexi_comparison');import nexi_model as nm
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');P=Path('analysis/priority1_audits/p1_1_discrepancy_and_transfer');z=np.load('data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz');b=z['b_values'];vs=z['Vs'];vi=z['vis'];ki=z['kios'];kn=z['nominal_kios'];good=(~z['is_free_water'])&(vi>=.4)&(vi<=.99);ids=np.flatnonzero(good);vs=vs[ids];vi=vi[ids];ki=ki[ids];kn=kn[ids]; raw=z['vectors'][ids].reshape(len(ids),2,len(b));bS=[1500,2400,3450,4750,6000];bL=[2300,4250,6750,9850];short=raw[:,0,[np.flatnonzero(b==q)[0] for q in bS]].astype('float32');long=raw[:,1,[np.flatnonzero(b==q)[0] for q in bL]].astype('float32')
Y=[];meta=[]
for n in range(1,15):
 f=np.load(P/f'sub-{n:03d}_roi_a8_fullmeans.npz');
 for region in range(2):
  Y.append(f['means'][region]);meta.append(('human',f'sub-{n:03d}',str(f['region_names'][region])))
xi,w=nm.legendre01(64);bs=np.array(bS+bL)/1000;DD=np.array([19.]*5+[49.]*4);rng=np.random.default_rng(20261205)
candidates=np.flatnonzero(ki==0);j=candidates[np.argmin(np.log(vs[candidates]/.815)**2+((vi[candidates]-.9)*4)**2)]
closed=np.r_[short[j],long[j]]
for label,tex in [('sticks',1e6),('smex_tex20',20.),('smex_tex30',30.),('smex_tex50',50.)]:
 y=nm.smex_signal(tex,2.,1.,.4,bs,DD,8.,xi,w,16)
 for rep in range(100):Y.append(y+rng.normal(0,.010934,9));meta.append((label,str(rep),'f=.4,Di=2,De=1'))
for rep in range(100):Y.append(closed+rng.normal(0,.010934,9));meta.append(('closed',str(rep),f'row={ids[j]},V={vs[j]},vi={vi[j]}'))
Y=np.asarray(Y,dtype='float32'); yy=(Y*Y).sum(1);pts=np.column_stack((vi,np.log(vs)));groups=[]
for k in np.unique(kn):
 idx=np.flatnonzero(kn==k);tri=Delaunay(pts[idx]);groups.append((idx,tri))
print('profiles',len(Y),'nodes',len(ids),'groups',len(groups),flush=True)
profiles=[];ratio=(49-8/3)/(19-8/3);t0=time.time()
for beta in np.linspace(-1,6,71):
 valididx=[]; longparts=[]
 for idx,tri in groups:
  q=pts[idx].copy();q[:,1]+=beta*np.log(ratio);simplex=tri.find_simplex(q);valid=simplex>=0;ii=idx[valid];si=simplex[valid];transform=tri.transform[si];diff=q[valid]-transform[:,2,:];bc=np.einsum('nij,nj->ni',transform[:,:2,:],diff);bc=np.c_[bc,1-bc.sum(1)];vertices=idx[tri.simplices[si]];inter=np.einsum('ni,nij->nj',bc,long[vertices]);valididx.append(ii);longparts.append(inter)
 inds=np.concatenate(valididx);X=np.ascontiguousarray(np.column_stack((short[inds],np.concatenate(longparts))),dtype='float32');sq=(X*X).sum(1);C=yy[:,None]+sq[None,:]-2*Y@X.T;ii=C.argmin(axis=1);mins=np.maximum(C[np.arange(len(Y)),ii],0)/.010934**2
 for i,j in enumerate(ii):
  r=inds[j];profiles.append((i,float(beta),float(mins[i]),float(vs[r]),float(vs[r]*ratio**beta),float(vi[r]),float(ki[r]),int(ids[r]),len(inds)))
 print('beta',round(beta,2),'n',len(inds),'seconds',round(time.time()-t0),flush=True)
 df=pd.DataFrame(profiles,columns=['case','beta','chi2','V19_pL','V49_pL','vi','kio','row','valid_nodes']);df.to_csv(O/'replicated_profiles_partial.csv',index=False)
df['delta_chi2']=df.chi2-df.groupby('case').chi2.transform('min');m=pd.DataFrame(meta,columns=['type','subject_or_tissue','detail']);m.index.name='case';m.to_csv(O/'replicated_cases.csv');df.to_csv(O/'replicated_profiles.csv',index=False)
print('DONE',flush=True)


