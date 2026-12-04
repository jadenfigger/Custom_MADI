from pathlib import Path
import sys,time
from dataclasses import replace
import numpy as np
from cooldown import cool
root=Path.cwd();sys.path.insert(0,str(root));out=root/'analysis/priority1_audits/p1_3_gm_mc_and_microphysics'
from madi.config import SimConfig
from madi.signal import build_columns,_assemble
from madi.walker_gpu import _build_ensembles_for_entry,_walk_and_reduce_one_ensemble,_merge_results,_walk_seed,kio_to_pp
base=SimConfig(n_walkers=10000,n_ensembles=10,T_max_ms=64.,classifier_mode='exact_cached',small_deltas=[6.,8.],big_deltas=[13.,19.,30.,49.])
b=[0,200,350,500,800,950,1000,1500,2300,2400,3000,3450,4250,4750,6000,6750,9850,10000]
for vi in [.92,.96]:
 for v in [.4,.8]:
  rho=vi/v*1e6;t=time.perf_counter();enslist=_build_ensembles_for_entry(rho,v,base,151,False);print('geometry',vi,v,time.perf_counter()-t,flush=True)
  for ts in [.001,.0005,.00025]:
   cfg=replace(base,ts=ts);cols=build_columns(cfg,delta_pairs=[(8.,19.),(8.,49.),(6.,13.),(6.,30.)],b_values=b)
   for k in [25.,70.]:
    p=out/f'cleft_vi{int(vi*100)}_v{int(v*10)}_ts{int(ts*1e6)}_k{int(k)}.npz'
    if p.exists():continue
    t=time.perf_counter();rr=[]
    for ei,ens in enumerate(enslist):
     rr.append(_walk_and_reduce_one_ensemble(ens,kio_to_pp(k,ens.mean_AV,cfg),cfg,cols.j_delta,cols.j_Delta,cols.j_sum,cols.phase_coef,_walk_seed(151,ei)))
    result=_assemble(_merge_results(rr),cols)
    np.savez_compressed(p,S=result['S'],ensemble_S=result['ensemble_S'],rho=rho,V=v,vi=vi,kio=k,ts=ts,n_eff=result['n_eff'],seconds=time.perf_counter()-t,b_values=b)
    print('cleft',vi,v,ts,k,'seconds',time.perf_counter()-t,flush=True); cool()


import runpy
runpy.run_path(str(out/'compare_cleft.py'),run_name='__main__')
