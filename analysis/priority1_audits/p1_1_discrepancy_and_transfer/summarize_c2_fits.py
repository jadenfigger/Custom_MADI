"""Summarize full-mask C2 fixed-S0 and bounded-amplitude fits."""
from pathlib import Path
import numpy as np, pandas as pd
O=Path(__file__).resolve().parent
bb=pd.read_csv(O/'c2_full_block_bootstrap.csv')
cols=['map_kio','map_rho','map_V','map_vi','bayes_kio','bayes_rho','bayes_V','bayes_vi','map_amp','map_chi2']
rows=[]
for region in ['cortical_GM','deep_WM']:
 for mode in ['fixed','free']:
  z=np.load(O/f'c2_{region}_{mode}_full.npz'); a=z['summary']
  for j,name in enumerate(cols):
   row=bb[(bb.region==region)&(bb['mode']==mode)&(bb.parameter==name)].iloc[0]
   vals=a[:,j]
   rows.append({'region':region,'mode':mode,'parameter':name,'n_voxels':len(vals),
     'median':float(np.median(vals)),'q25':float(np.quantile(vals,.25)),'q75':float(np.quantile(vals,.75)),
     'block_bootstrap_lo':float(row.block_bootstrap_lo),'block_bootstrap_hi':float(row.block_bootstrap_hi),
     'block_size_voxels':5,'n_blocks':int(row.n_blocks),
     'amp_lower_bound_fraction':float(np.mean(np.isclose(a[:,8],.5))) if mode=='free' else 0.,
     'amp_upper_bound_fraction':float(np.mean(np.isclose(a[:,8],1.5))) if mode=='free' else 0.})
pd.DataFrame(rows).to_csv(O/'c2_full_fit_summary.csv',index=False)
