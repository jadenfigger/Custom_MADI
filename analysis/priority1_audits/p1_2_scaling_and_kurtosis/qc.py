import os,json,sys
from pathlib import Path
os.environ['MPLBACKEND']='Agg';os.environ['OPENBLAS_NUM_THREADS']='3'
import numpy as np,pandas as pd,matplotlib.pyplot as plt
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');sys.path.insert(0,'scripts');from prepare_protocol_library import member_memmap
P=Path('data/libraries/madi_dense_universal_remediated.npz');m=lambda x:member_memmap(P,x);b=np.asarray(m('b_values'));ds=np.asarray(m('pair_deltas'));Ds=np.asarray(m('pair_Deltas'));sv=m('signal_variance');s=m('vectors');
F=pd.read_csv(O/'beta_profiles.csv');C=pd.read_csv(O/'beta_cases.csv');G=pd.read_csv(O/'beta_coarse_profiles.csv');D=pd.read_csv(O/'surface.csv');Q=pd.read_csv(O/'phase_proxy.csv');summary=json.loads((O/'metrics.json').read_text());
R=F.loc[F.groupby('case').chi2.idxmin()].merge(C,on='case'); coarse=G.loc[G.groupby('case').chi2.idxmin()].set_index('case'); R['coarse_beta']=R.case.map(coarse.beta);R['coarse_minus_refined_beta']=R.coarse_beta-R.beta
zero=F[np.isclose(F.beta,0)].set_index('case');R['delta_chi2_beta_zero']=R.case.map(zero.delta_chi2);within=F[F.delta_chi2<=1].groupby('case').agg(near_min_beta=('beta','min'),near_max_beta=('beta','max'),near_count=('beta','size'));R=R.join(within,on='case');R.to_csv(O/'beta_best.csv',index=False)
for region,g in R[R.type=='human'].groupby('detail'):
 summary['beta_by_group'][region].update({'delta_chi2_zero_median':float(g.delta_chi2_beta_zero.median()),'delta_chi2_zero_range':[float(g.delta_chi2_beta_zero.min()),float(g.delta_chi2_beta_zero.max())],'coarse_minus_refined_median':float(g.coarse_minus_refined_beta.median()),'coarse_minus_refined_abs_max':float(abs(g.coarse_minus_refined_beta).max()),'subject_beta_sd':float(g.beta.std()),'near_min_width_median':float((g.near_max_beta-g.near_min_beta).median())})
summary['beta_by_group']['smex_tex_20_50']=[{'tex':tex,'beta_noiseless':float(R[(R.subject_or_tissue==str(i))&(R.type=='smex_noiseless')].beta.iloc[0]),'beta_noisy':float(R[(R.subject_or_tissue==str(i))&(R.type=='smex_noisy')].beta.iloc[0])} for i,tex in [(72,20),(73,50)]]
summary['limitations'][-1]='72-tissue surface uses tex=10,30,70,1000000 ms; beta profiles separately include tex=20 and 50 for f=0.4, Di=2, De=1.'
summary['support']={'stored_pair_count':805,'requested_20_by_51_nominal_pair_count':1020,'unsupported_pair_count':215,'explanation':'Stored timing grid is sparse; missing or delta>Delta pairs are not synthesized.','b_s_per_mm2_used':[1500,2500,3500,4500,6000,7000,8500,10000],'valid_refined_nodes_beta_0':74613,'valid_refined_nodes_beta_6':6987,'valid_refined_nodes_beta_minus_1':63495,'signal_variance_divisor':40}
phase=[]
for d,Dl in [(6,13),(6,30),(8,19),(8,49)]:
 p=np.flatnonzero((ds==d)&(Ds==Dl))[0];idx=p*len(b)+np.array([1,2,3,4]); signal=np.asarray(s[12904,idx]);se=np.sqrt(np.asarray(sv[12904,idx])/40.);phase.append({'delta':d,'Delta':Dl,'b':b[1:5].tolist(),'signal':signal.tolist(),'monte_carlo_signal_se':se.tolist()})
summary['phase_signal_mc_se']=phase
assert len(D)==72*805 and np.isfinite(D[['V_fit_pL','vi_fit','kio_fit_s','chi2_sigma_m']]).all().all() and (D.V_fit_pL>0).all() and (D.vi_fit>0).all()
assert D.groupby(['delta_ms','Delta_ms']).size().eq(72).all() and np.isfinite(Q.select_dtypes('number')).all().all()
summary['checks']={'all_surface_values_finite':True,'all_805_groups_have_72':True,'all_volumes_and_intracellular_fractions_positive':True,'all_phase_proxy_values_finite':True}
(O/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
fig,ax=plt.subplots(1,2,figsize=(9,3.7));
for typ,color in [('cortical_GM','tab:orange'),('cerebral_WM','tab:blue')]:
 cases=C[(C.type=='human')&(C.detail==typ)].case; x=F[F.case.isin(cases)].groupby('beta').delta_chi2.median();ax[0].plot(x.index,x.values,label=typ,color=color)
ax[0].set(xlim=(-1,3),ylim=(0,20),xlabel='β',ylabel='Median Δχ² (working σm)');ax[0].legend(frameon=False)
for d,dt in [(6,13),(6,30),(8,19),(8,49)]:
 p=Q[(Q.delta_ms==d)&(Q.Delta_ms==dt)].iloc[0];ax[1].plot([1000,1500,2000],[p.K_0_1000,p.K_0_1500,p.K_0_2000],marker='o',label=f'{d}/{dt} ms')
ax[1].set(xlabel='Maximum b in quadratic fit (s/mm²)',ylabel='Ensemble cumulant proxy');ax[1].legend(frameon=False);fig.tight_layout();fig.savefig(O/'profiles_and_cumulant_window.png',dpi=160);plt.close(fig)
print(json.dumps({'regions':{k:summary['beta_by_group'][k] for k in ['cortical_GM','cerebral_WM']},'endpoints':summary['beta_by_group']['smex_tex_20_50'],'mc_se':phase},indent=2))
