import os,sys,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.signal import find_peaks
ROOT=Path.cwd(); OUT=ROOT/'analysis/priority1_audits/p1_4_springer_reconciliation'; sys.path.insert(0,str(ROOT/'scripts'))
from prepare_protocol_library import member_memmap
SRC=ROOT/'analysis/priority1_audits/p1_1_discrepancy_and_transfer'
lib=np.load('data/libraries/madi_cdmd_d8_D19-49.npz'); valid=(lib['vis']>=.4)&(lib['vis']<=.99)&(~lib['is_free_water'].astype(bool)); idx=np.flatnonzero(valid)
params=np.column_stack([lib['kios'][idx],lib['rhos'][idx]/1e6,lib['Vs'][idx]])
weights=lib['weights'][idx]; logw=np.log(weights); vectors=lib['vectors'][idx]; b=lib['b_values']; nb=len(b)
rows=[]; vox=[]
def fit(M,L):
 l2=np.sum(L*L,axis=1); out=[]
 for m in np.array_split(M,max(1,int(np.ceil(len(M)/80)))):
  sse=np.maximum(np.sum(m*m,axis=1)[:,None]+l2-2*m@L.T,0)
  im=np.argmin(sse,axis=1); lw=logw[None,:]-sse/(2*.010934**2); w=np.exp(lw-logsumexp(lw,axis=1)[:,None]); out.append((params[im],w@params))
 return np.concatenate([x[0] for x in out]),np.concatenate([x[1] for x in out])
for sub in range(1,15):
 d=np.load(SRC/f'sub-{sub:03d}_roi_a8.npz'); tri=d['triples']; M=d['measured']; regions=d['region']; names=d['region_names']
 for arm,sel in [('A2_D49_3shell',np.array([5,6,7])),('A8_9shell',np.arange(9))]:
  L=np.column_stack([vectors[:,(0 if tri[j,1]==19 else 1)*nb+np.flatnonzero(b==tri[j,2])[0]] for j in sel]); a,c=fit(M[:,sel],L)
  for method,z in [('MAP',a),('Bayes',c)]:
   for reg,name in enumerate(names):
    zz=z[regions==reg]; rows.append(dict(subject=sub,arm=arm,method=method,region=str(name),n=len(zz),kio=np.median(zz[:,0]),rho_1e6=np.median(zz[:,1]),V=np.median(zz[:,2]),frac_V_2to4=np.mean((zz[:,2]>=2)&(zz[:,2]<4)),frac_V_ge3=np.mean(zz[:,2]>=3)))
    if reg==0:
     for v in zz[:,2]:vox.append(dict(subject=sub,arm=arm,method=method,V=v))
pd.DataFrame(rows).to_csv(OUT/'cohort_sampled_A2_A8.csv',index=False); df=pd.DataFrame(vox); df.to_csv(OUT/'sampled_cortical_V.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(9,3.4),sharey=True)
for ax,arm in zip(axes,['A2_D49_3shell','A8_9shell']):
 for method in ['MAP','Bayes']:
  z=df[(df.arm==arm)&(df.method==method)].V; ax.hist(z,bins=np.arange(0,8.25,.25),density=True,histtype='step',label=method)
 ax.set(title=arm,xlabel='V (pL)',xlim=(0,8)); ax.legend(frameon=False)
axes[0].set_ylabel('Density');fig.tight_layout();fig.savefig(OUT/'cohort_V_histograms.png',dpi=160);plt.close(fig)
# Universal NPZ vectors are directly memory-mapped; metadata JSON is never read.
u=ROOT/'data/libraries/madi_dense_universal_remediated.npz'; z=np.load(u); vec=member_memmap(u,'vectors'); pdlt=z['pair_deltas']; pdel=z['pair_Deltas']; bs=z['b_values']; n=int(z['n_b']); K=z['kios']; R=z['rhos']; V=z['Vs']; vi=z['vis']; fw=z['is_free_water'];
rr=[]
for case,rho,v,ks,timing in [('I_fig4a',180000,5,[3,6,12,24,48],[(20,50,50)]),('II_fig2a',1200000,.66,[12,39,71],[(8,38,39),(1,36,37)])]:
 for k in ks:
  cost=(np.log(np.maximum(K,1e-9)/k))**2+np.log(R/rho)**2+np.log(V/v)**2; cost[fw.astype(bool)]=np.inf; i=int(np.nanargmin(cost))
  for delta,lo,hi in timing:
   target=50 if case=='I_fig4a' else 36+delta/3
   a=np.flatnonzero((pdlt==delta)&(pdel==lo))[0]; bb=np.flatnonzero((pdlt==delta)&(pdel==hi))[0]; f=0 if lo==hi else (target-lo)/(hi-lo)
   for j,bval in enumerate(bs):
    if bval>(4000 if case=='I_fig4a' else 5000):continue
    sig=float((1-f)*vec[i,a*n+j]+f*vec[i,bb*n+j]);rr.append(dict(case=case,delta_ms=delta,Delta_target_ms=target,target_kio=k,target_rho=rho,target_V=v,entry=i,actual_kio=float(K[i]),actual_rho=float(R[i]),actual_V=float(V[i]),actual_vi=float(vi[i]),b=float(bval),signal=sig,Delta_interpolated=lo!=hi))
pd.DataFrame(rr).to_csv(OUT/'forward_nearest_curves.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for ax,case in zip(axes,['I_fig4a','II_fig2a']):
 for (k,delta),g in pd.DataFrame(rr).query('case == @case').groupby(['target_kio','delta_ms']):ax.plot(g.b,g.signal,label=f'k={k}, δ={delta}',ls='--' if delta==1 else '-')
 ax.set(yscale='log',xlabel='b (s/mm²)',ylabel='S/S₀',title=case);ax.legend(frameon=False,fontsize=7)
fig.tight_layout();fig.savefig(OUT/'forward_nearest_curves.png',dpi=160)
summary={'cohort_rows':len(rows),'n_subjects':14,'sampling':'100 randomly sampled voxels per ROI per subject, from P1.1; not whole-brain','sigma_m':.010934,'regions':names.tolist(),'paper_I':'Fig 4a: rho=180000, V=5, vi=.90; delta=20, Delta=50, tD=43.3 ms; b<=4000','paper_II':'Fig 2a: rho=1.2e6, V=.66, tD=36 ms; no finite-pulse delta established here; approximations delta 1 and 8 with Delta interpolated in signal to tD 36','forward':'Nearest library entries in log(k,rho,V); no interpolation in parameters or b. delta=1 ms is finite-pulse proxy, NOT exact narrow-pulse. No published curve points digitized, so equivalence untested.','restriction':'L2s b=200,950 unavailable in shared extracts; A2 includes 6750, so this is not L2s.'}
(OUT/'metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
