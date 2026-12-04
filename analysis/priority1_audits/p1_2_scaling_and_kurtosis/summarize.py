import os,sys,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['NUMBA_CACHE_DIR']=str(Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis/cache').resolve());os.environ['NUMBA_NUM_THREADS']='3'
import numpy as np,pandas as pd
sys.path.insert(0,'scripts');from prepare_protocol_library import member_memmap
sys.path.insert(0,'analysis/cdmd_cohort/nexi_comparison');import nexi_model as nm
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');P=Path('data/libraries/madi_dense_universal_remediated.npz');m=lambda x:np.asarray(member_memmap(P,x)); b=m('b_values');ds=m('pair_deltas');DD=m('pair_Deltas');V=m('Vs');v=m('vis');ki=m('kios');vec=member_memmap(P,'vectors');D=pd.read_csv(O/'surface.csv'); Q=pd.read_csv(O/'phase_proxy.csv'); F=pd.read_csv(O/'beta_profiles.csv'); C=pd.read_csv(O/'beta_cases.csv');B=F.loc[F.groupby('case').chi2.idxmin()].merge(C,on='case');
coords=[(6,13),(6,30),(8,19),(8,49)];case=[]; xi,w=nm.legendre01(64);xi2,w2=nm.legendre01(32); bs=np.array([1500,2500,3500,4500,6000,7000,8500,10000]);ind=np.array([np.flatnonzero(b==x)[0] for x in bs]);import itertools
T=np.array([[tex,di,de,f] for f,di,de,tex in itertools.product([.3,.4,.5],[1.5,2.,2.5],[.6,1.],[10.,30.,70.,1e6])]);checks=[]
for d,dt in coords:
 a=D[(D.delta_ms==d)&(D.Delta_ms==dt)];p=Q[(Q.delta_ms==d)&(Q.Delta_ms==dt)].iloc[0];case.append({'delta_ms':d,'Delta_ms':dt,'V_median':float(a.V_fit_pL.median()),'V_iqr':a.V_fit_pL.quantile([.25,.75]).tolist(),'chi2_median':float(a.chi2_sigma_m.median()),'phase_proxy_0_1000':float(p.K_0_1000),'phase_proxy_0_1500':float(p.K_0_1500),'phase_proxy_0_2000':float(p.K_0_2000),'derivative_teff_finite':int(a.dlnV_dlnteff.notna().sum()),'derivative_delta_finite':int(a.dlnV_dlndelta_at_teff.notna().sum())})
 pair=np.flatnonzero((ds==d)&(DD==dt))[0]
 for t in (0,35,71):
  r=a[a.tissue_id==t].iloc[0];row=int(r.library_row);x=np.asarray(vec[row,pair*len(b)+ind]);yy=nm.smex_signal(*T[t],bs/1000,np.full(8,float(dt)),float(d),xi,w,16);low=nm.smex_signal(*T[t],bs/1000,np.full(8,float(dt)),float(d),xi2,w2,8);sse=float(np.sum((x-yy)**2)/.010934**2);checks.append({'delta':d,'Delta':dt,'tissue_id':t,'recorded_chi2':r.chi2_sigma_m,'direct_float64_chi2':sse,'difference':sse-r.chi2_sigma_m,'quadrature_max_abs_diff':float(np.max(np.abs(yy-low)))})
pd.DataFrame(checks).to_csv(O/'numerical_checks.csv',index=False)
# Flag global volume boundary proximity; all fitted nodes have an explicit index to permit stricter per-geometry checking.
Vmin=float(V[V>0].min());Vmax=float(V.max());D['global_volume_boundary']=((D.V_fit_pL<=Vmin*1.01)|(D.V_fit_pL>=Vmax/1.01));D.to_csv(O/'surface.csv',index=False)
summary={'protocol_coordinates':case,'beta_by_group':{},'surface':{'rows':len(D),'tissues':int(D.tissue_id.nunique()),'timing_pairs':int(D[['delta_ms','Delta_ms']].drop_duplicates().shape[0]),'global_boundary_fraction':float(D.global_volume_boundary.mean()),'derivative_teff_fraction':float(D.dlnV_dlnteff.notna().mean()),'derivative_delta_at_teff_fraction':float(D.dlnV_dlndelta_at_teff.notna().mean()),'single_node_delta_chi2_median':float(D.delta_chi2_second_node.median()),'finite_0_to_1000_phase_proxy_ensemble_median':float(Q.K_0_1000.median()),'phase_proxy_window_difference_median_abs':float(np.median(np.abs(Q.K_0_1000-Q.K_0_2000)))},'numerical_validation':{'max_abs_score_difference_float32_vs_direct_float64':float(max(abs(q['difference']) for q in checks)),'max_smex_quadrature_difference_32x8_vs_64x16':float(max(q['quadrature_max_abs_diff'] for q in checks))},'phase_probe':{'library_row':12904,'V_pL':float(V[12904]),'vi':float(v[12904]),'kio_s':float(ki[12904])},'limitations':['Finite-b ensemble cumulant proxy is not exact phase kurtosis or single-cell phase kurtosis.','ROI means; sigma_m is a working scale, not their standard error; do not interpret chi-square intervals as calibrated.','Timing derivatives require stored immediate neighbors and no boundary extrapolation; fitted volume is discrete and derivatives are quantized.','All MADI candidates are retained irrespective of fit quality; a best match is not evidence of a good match.','72 grid has tex=10,30,70,1000000 ms, so 20 and 50 ms requested synthetic endpoints are not separately sampled.']}
for name,g in B.groupby(['type']):
 summary['beta_by_group'][str(name)]={'n':len(g),'median':float(g.beta.median()),'min':float(g.beta.min()),'max':float(g.beta.max()),'median_min_chi2':float(g.chi2.median())}
for name,g in B[B.type=='human'].groupby('detail'):
 summary['beta_by_group'][name]={'n':len(g),'median':float(g.beta.median()),'min':float(g.beta.min()),'max':float(g.beta.max())}
(O/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); B.to_csv(O/'beta_best.csv',index=False)
print(json.dumps(summary,indent=2))
