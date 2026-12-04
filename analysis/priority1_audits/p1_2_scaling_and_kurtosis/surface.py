import os,sys,json,time,itertools
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3';os.environ['NUMBA_NUM_THREADS']='3'
os.environ['NUMBA_CACHE_DIR']=str(Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis/cache').resolve())
import numpy as np,pandas as pd
sys.path.insert(0,'scripts');from prepare_protocol_library import member_memmap
sys.path.insert(0,'analysis/cdmd_cohort/nexi_comparison');import nexi_model as nm
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis'); P=Path('data/libraries/madi_dense_universal_remediated.npz')
M=lambda s:np.asarray(member_memmap(P,s)); vec=member_memmap(P,'vectors')
b=M('b_values');pdlt=M('pair_deltas');pD=M('pair_Deltas');V=M('Vs');vi=M('vis');ki=M('kios');fw=M('is_free_water')
ids=np.flatnonzero(~fw&(vi>=.4)&(vi<=.99)); pairs=np.flatnonzero((pdlt>=1)&(pdlt<=20)&(pD>=10)&(pD<=60));
bs=np.array([1500,2500,3500,4500,6000,7000,8500,10000]); bi=np.array([np.flatnonzero(b==v)[0] for v in bs]);
T=np.array([[tex,di,de,f] for f,di,de,tex in itertools.product([.3,.4,.5],[1.5,2.,2.5],[.6,1.],[10.,30.,70.,1e6])]);xi,w=nm.legendre01(64)
print('candidates',len(ids),'pairs',len(pairs),'grid',b.tolist(),flush=True)
# Stable representative closed-cell row, ensemble includes both compartments.
z=ids[ki[ids]==0]; row=z[np.argmin((np.log(V[z]/.815))**2+((vi[z]-.9)*4)**2)];print('phase row',row,V[row],vi[row],flush=True)
rows=[];phase=[];t0=time.time()
# Full timing block: read contiguous b range once, preserving low-b for cumulants.
for st in range(0,len(pairs),10):
 pp=pairs[st:st+10]; cols=(pp[:,None]*len(b)+np.arange(len(b))).ravel(); block=np.asarray(vec[ids[:,None],cols],dtype=np.float32).reshape(len(ids),len(pp),len(b))
 ph=np.asarray(vec[row,cols]).reshape(len(pp),len(b))
 for j,p in enumerate(pp):
  d=float(pdlt[p]); D=float(pD[p]); x=np.ascontiguousarray(block[:,j,bi],dtype=np.float32);bb=np.ascontiguousarray(bs/1000.);DD=np.full(len(bs),D)
  y=np.asarray(nm.smex_dictionary(T,bb,DD,d,xi,w,16),dtype=np.float32)
  # Batched squared distances, fixed amplitude; 72 x candidates.
  dist=(y*y).sum(1)[:,None]+(x*x).sum(1)[None,:]-2*(y@x.T);ix=dist.argmin(1); mn=dist[np.arange(len(T)),ix];sort=np.partition(dist,1,axis=1)[:,1]
  for k,n in enumerate(ix):
   rid=ids[n]; rows.append((int(k),d,D,float(V[rid]),float(vi[rid]),float(ki[rid]),float(max(0,mn[k]))/.010934**2,float((sort[k]-mn[k])/.010934**2),int(rid)))
  s=ph[j]; logs=np.log(np.maximum(s,1e-30))
  vals=[]
  for lim in (1000,1500,2000):
   ii=np.flatnonzero(b<=lim); xx=b[ii]/1000; fit=np.polyfit(xx,logs[ii],2); Dapp=-fit[1]; K=6*fit[0]/Dapp**2 if Dapp>0 else np.nan; vals.extend([Dapp,K])
  phase.append((d,D,*vals))
 if st%50==0: print(st,'/',len(pairs),'seconds',round(time.time()-t0),flush=True)
 df=pd.DataFrame(rows,columns=['tissue_id','delta_ms','Delta_ms','V_fit_pL','vi_fit','kio_fit_s','chi2_sigma_m','delta_chi2_second_node','library_row']);df.to_csv(O/'surface_partial.csv',index=False)
phase=pd.DataFrame(phase,columns=['delta_ms','Delta_ms','D_0_1000','K_0_1000','D_0_1500','K_0_1500','D_0_2000','K_0_2000']);phase.to_csv(O/'phase_proxy.csv',index=False)
df=pd.DataFrame(rows,columns=['tissue_id','delta_ms','Delta_ms','V_fit_pL','vi_fit','kio_fit_s','chi2_sigma_m','delta_chi2_second_node','library_row']);
# Derivatives use finite differences in log coordinates, with interpolation along Delta to maintain fixed t_eff when varying delta.
df['teff_ms']=df.Delta_ms-df.delta_ms/3;df['dlnV_dlnteff']=np.nan;df['dlnV_dlndelta_at_teff']=np.nan
for ti,g in df.groupby('tissue_id'):
 lookup={(int(r.delta_ms),int(r.Delta_ms)):r for r in g.itertuples()}
 for idx,r in g.iterrows():
  d=int(r.delta_ms);D=int(r.Delta_ms);t=r.teff_ms
  if (d,D-1) in lookup and (d,D+1) in lookup:
   lo=lookup[d,D-1];hi=lookup[d,D+1];df.at[idx,'dlnV_dlnteff']=(np.log(hi.V_fit_pL)-np.log(lo.V_fit_pL))/(np.log(hi.teff_ms)-np.log(lo.teff_ms))
  if 1<d<20:
   dd=[d-1,d+1]; values=[]
   for dv in dd:
    target=t+dv/3.;a=int(np.floor(target));u=target-a
    if (dv,a) not in lookup or (dv,a+1) not in lookup:break
    values.append((1-u)*np.log(lookup[dv,a].V_fit_pL)+u*np.log(lookup[dv,a+1].V_fit_pL))
   if len(values)==2:df.at[idx,'dlnV_dlndelta_at_teff']=(values[1]-values[0])/(np.log(d+1)-np.log(d-1))
df.to_csv(O/'surface.csv',index=False)
print('DONE',len(df),time.time()-t0,flush=True)
