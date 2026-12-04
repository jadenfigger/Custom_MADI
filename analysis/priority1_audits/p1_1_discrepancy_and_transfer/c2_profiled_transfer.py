"""Frozen mean-parameter predictive waveform with nuisance-amplitude profiling."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
z=np.load(R/'analysis/post_abstract_strategy/work/c2pre_sub-01_maps.npz'); sh=[tuple(s) for s in z['shells']]
shells=[(13.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(30.,b) for b in [2300.,4250.,6750.,9850.]]
tr=pd.read_csv(O/'c2_sampled_transfer.csv'); out=[]
for region in ['cortical_GM','deep_WM']:
 s=np.load(O/f'c2_{region}_free_sample.npz'); ids=s['ras_flat']; prediction=tr[tr.region==region].frozen_prediction.to_numpy()
 x=np.stack([z['mean'][sh.index(q)].ravel()[ids] for q in shells],axis=1)
 amp=np.clip(x@prediction/(prediction@prediction),.5,1.5); res=x-amp[:,None]*prediction
 chi=(res*res).sum(1)/.010934**2; excess=chi-s['summary'][:,-1]
 out.append(dict(region=region,n=len(ids),median_frozen_amp=np.median(amp),median_chi2_sigma_m=np.median(chi),median_excess_chi2_sigma_m=np.median(excess)))
pd.DataFrame(out).to_csv(O/'c2_profiled_transfer.csv',index=False)
