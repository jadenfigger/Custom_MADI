import os,sys,time,json
from pathlib import Path
root=Path.cwd(); sys.path.insert(0,str(root)); d=root/'analysis/priority1_audits/p1_3_gm_mc_and_microphysics'
for key in ('TEMP','TMP','MPLCONFIGDIR','NUMBA_CACHE_DIR'): os.environ[key]=str(d)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from madi.config import SimConfig
from madi.signal import build_columns,compute_signals
cfg=SimConfig(n_walkers=10000,n_ensembles=10,T_max_ms=64., classifier_mode='exact_cached', small_deltas=[6.,8.], big_deltas=[13.,19.,30.,49.])
cols=build_columns(cfg,delta_pairs=[(8.,19.),(8.,49.),(6.,13.),(6.,30.)],b_values=[500.,1500.,3000.,6000.,10000.])
t=time.perf_counter()
try:
 r=compute_signals(0.9e6,1.0,50,cfg,cols,seed=147,verbose=True)
 out={'seconds':time.perf_counter()-t,'S':r['S'].tolist(),'n_eff':r['n_eff'],'escaped':r['n_escaped']}
except Exception as e:
 out={'seconds':time.perf_counter()-t,'error':repr(e)}
(d/'pilot.json').write_text(json.dumps(out,indent=2)); print(out,flush=True)
