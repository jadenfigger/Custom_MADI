from pathlib import Path
import os,sys,time,json
import numpy as np
from cooldown import cool
root=Path.cwd(); sys.path.insert(0,str(root)); out=root/'analysis/priority1_audits/p1_3_gm_mc_and_microphysics'
from madi.config import SimConfig
from madi.signal import build_columns,_assemble
from madi.walker_gpu import _build_ensembles_for_entry,_walk_and_reduce_one_ensemble,_merge_results,_walk_seed,kio_to_pp
z=np.load(root/'data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz')
r=z['nominal_rhos']; v=z['nominal_Vs']; k=z['nominal_kios']; vi=r*v/1e6
ru=np.geomspace(1e4,1e7,127); vu=np.geomspace(.01,200,127)
ir=np.rint(np.log(r/ru[0])/np.log(ru[1]/ru[0])).astype(int); iv=np.rint(np.log(v/vu[0])/np.log(vu[1]/vu[0])).astype(int)
sel=np.flatnonzero((k==30)&(ir%2==1)&(iv%2==1)&(vi>=.85)&(vi<=.98)&(v>=.25)&(v<=1.5))
sel=sel[np.lexsort((v[sel],vi[sel]))]
chosen=sel[np.linspace(0,len(sel)-1,10,dtype=int)]; ks=[12.5,32.5,57.5,82.5,107.5]
cfg=SimConfig(n_walkers=10000,n_ensembles=10,T_max_ms=64.,classifier_mode='exact_cached',small_deltas=[6.,8.],big_deltas=[13.,19.,30.,49.])
b=[0,200,350,500,800,950,1000,1500,2300,2400,3000,3450,4250,4750,6000,6750,9850,10000]
cols=build_columns(cfg,delta_pairs=[(8.,19.),(8.,49.),(6.,13.),(6.,30.)],b_values=b)
(out/'sampling.json').write_text(json.dumps({'seed':147,'geometries':[{'rho':float(r[j]),'V':float(v[j]),'vi':float(vi[j])} for j in chosen],'kios':ks,'b_values':b},indent=2))
for gi,j in enumerate(chosen):
 if all((out/f'point_{gi:02d}_{ki:02d}.npz').exists() for ki in range(5)):continue
 t=time.perf_counter(); ensembles=_build_ensembles_for_entry(float(r[j]),float(v[j]),cfg,147,False); print('geometry',gi,'seconds',time.perf_counter()-t,flush=True)
 for ki,kv in enumerate(ks):
  target=out/f'point_{gi:02d}_{ki:02d}.npz'
  if target.exists():continue
  t=time.perf_counter(); res=[]
  for ei,ens in enumerate(ensembles):
   pp=kio_to_pp(kv,ens.mean_AV,cfg)
   res.append(_walk_and_reduce_one_ensemble(ens,pp,cfg,cols.j_delta,cols.j_Delta,cols.j_sum,cols.phase_coef,_walk_seed(147,ei)))
  result=_assemble(_merge_results(res),cols)
  np.savez_compressed(target,S=result['S'],ensemble_S=result['ensemble_S'],rho=r[j],V=v[j],vi=vi[j],kio=kv,n_eff=result['n_eff'],seconds=time.perf_counter()-t,b_values=b)
  print('point',gi,ki,'seconds',time.perf_counter()-t,'n_eff',result['n_eff'],'escaped',result['n_escaped'],flush=True); cool()

