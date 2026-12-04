"""Full-mask frozen and independent C2 residuals; no b-value extrapolation."""
import sys, json
from pathlib import Path
import numpy as np, nibabel as nib, pandas as pd
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'analysis/post_abstract_strategy/probes'))
import pas
S=.010934
fit_c=[(13.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(30.,b) for b in [2300.,4250.,6750.,9850.]]
fit_d=[(19.,b) for b in [1500.,2400.,3450.,4750.,6000.]]+[(49.,b) for b in [2300.,4250.,6750.,9850.]]
lc=pas.Lib(pas.WORK/'lib_d6_D13-30_allb_rhoV2x.npz'); ld=pas.Lib(pas.WORK/'lib_d8_D19-49_allb_rhoV2x.npz')
assert np.array_equal(lc.bg,ld.bg) and np.allclose(lc.pD,[13.,30.]) and np.allclose(ld.pD,[19.,49.])
fitA=lc.signals(fit_c); fitB=ld.signals(fit_d); q=ld.q; dpars=np.array([ld.kio,ld.rho,ld.V,ld.vi]).T
z=np.load(pas.WORK/'c2pre_sub-01_maps.npz'); shell=[tuple(map(float,x)) for x in z['shells']]
valid=[s for s in shell if lc.bg[0] <= s[1] <= lc.bg[-1]]
excluded=[s for s in shell if s not in valid]
assert all(s in valid for s in fit_c) and (13.,50.) in valid
Lall=lc.signals(valid)
subject_predictions=[]
for n in range(1,15):
 dat=np.load(O/f'sub-{n:03d}_roi_a8.npz'); x=dat['measured'][dat['region']==0].astype(float); ys=[]
 for start in range(0,len(x),16):
  y=x[start:start+16]; yy=(y*y).sum(1)[:,None]; xy=y@fitB.T; aa=(fitB*fitB).sum(1)[None,:]
  chi=np.maximum(yy-2*xy+aa,0)/S**2; w=q[None,:]*np.exp(-.5*(chi-chi.min(1,keepdims=True))); w/=w.sum(1,keepdims=True); ys.append(w@Lall)
 subject_predictions.append(np.vstack(ys).mean(0))
frozen=np.mean(subject_predictions,axis=0)
segim=nib.load(str(pas.WORK/'c2_sub01_harmonized/sub-01_tissue_seg.nii.gz')); seg=np.asanyarray(segim.dataobj); shape=seg.shape
M=np.stack([z['mean'][shell.index(s)] for s in valid],axis=-1).reshape(-1,len(valid)).astype(float)
sd=z['b0sd_rel'].ravel(); nd=z['n_dirs']; idxshell=np.array([shell.index(s) for s in valid]); sigma=sd[:,None]/np.sqrt(nd[idxshell])[None,:]
pars=np.array([lc.kio,lc.rho,lc.V,lc.vi]).T; key={tuple(np.round(row,10)):i for i,row in enumerate(pars)}
all_rows=[]; store={'mask_shape':np.array(shape),'valid_shells':np.array(valid),'excluded_shells':np.array(excluded),'frozen_prediction':frozen}
fit_idx=np.array([j for j,s in enumerate(valid) if s in fit_c],dtype=int)
for region,label,prefix in [('cortical_GM',2,'gm'),('deep_WM',5,'wm')]:
 ids=np.flatnonzero((seg==label).ravel()); y=M[ids]; sig=sigma[ids]
 store[f'{prefix}_frozen_residual']=y-frozen[None,:]
 for mode in ['fixed','free']:
  saved=np.load(O/f'c2_{region}_{mode}_full.npz'); summ=saved['summary']
  assert len(saved['ras_flat'])==len(ids) and set(saved['ras_flat'].tolist())==set(ids.tolist()), f'{region}/{mode} mask IDs mismatch'
  mapparams=summ[:,:4]; mapidx=np.array([key[tuple(np.round(row,10))] for row in mapparams],dtype=int)
  amp=summ[:,8] if mode=='free' else np.ones(len(ids))
  pred=Lall[mapidx]*amp[:,None]; resid=y-pred
  store[f'{prefix}_{mode}_residual']=resid
  for j,s in enumerate(valid):
   isfit=s in fit_c; fr=y[:,j]-frozen[valid.index(s)]
   all_rows.append({'region':region,'mode':mode,'delta_ms':s[0],'b_s_mm2':s[1],
     'status':'fit_shell' if isfit else 'held_out_low_b','n_voxels':len(ids),
     'frozen_median_residual_sigma_m':float(np.median(fr/S)),
     'frozen_median_residual_b0_thermal':float(np.median(fr/sig[:,j])),
     'independent_median_residual_sigma_m':float(np.median(resid[:,j]/S)),
     'independent_median_residual_b0_thermal':float(np.median(resid[:,j]/sig[:,j])),
     'frozen_median_excess_chi2_sigma_m':float(np.median(np.sum((y[:,fit_idx]-frozen[None,fit_idx])**2,axis=1)/S**2-summ[:,-1]))})
pd.DataFrame(all_rows).to_csv(O/'c2_full_transfer_residuals.csv',index=False)
store['gm_ras_flat']=np.flatnonzero((seg==2).ravel()); store['wm_ras_flat']=np.flatnonzero((seg==5).ravel())
store['gm_sigma_proxy']=sigma[store['gm_ras_flat']]; store['wm_sigma_proxy']=sigma[store['wm_ras_flat']]
np.savez_compressed(O/'c2_full_transfer_residuals_voxels.npz',**store)
out={'fit_shells':fit_c,'fit_timing_shell_pairs':fit_c,'c2_library_delta_support_ms':lc.pD.tolist(),
 'c2_library_b_support_s_per_mm2':[float(lc.bg[0]),float(lc.bg[-1])],
 'evaluated_shells_within_support':valid,'excluded_out_of_support_shells':excluded,
 'observed_b50_held_out':(13.,50.) in valid,'mask_shape':list(shape),
 'n_voxels':{'cortical_GM':int(np.sum(seg==2)),'deep_WM':int(np.sum(seg==5))},
 'noise_units':'sigma_m=0.010934 normalized signal; per-voxel b0 temporal SD / sqrt(shell direction count)',
 'note':'Frozen waveform is equal-subject average CDMD posterior prediction. Independent residuals use unweighted min-SSE parameter candidate on 9 fit shells; amplitude fixed at 1 or bounded-profile [0.5,1.5]. Low-b rows are held out from candidate fits. Shell timing uses exact (Delta,b) tuples from C2 maps; out-of-support b-values are excluded, never extrapolated.'}
(O/'c2_transfer_support.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
