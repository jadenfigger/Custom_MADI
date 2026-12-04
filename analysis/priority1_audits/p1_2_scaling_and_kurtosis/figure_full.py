import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import matplotlib.pyplot as plt,pandas as pd
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');F=pd.read_csv(O/'beta_full_profiles.csv');C=pd.read_csv(O/'beta_full_cases.csv');Q=pd.read_csv(O/'phase_proxy.csv');fig,ax=plt.subplots(1,2,figsize=(9,3.7))
for typ,color in [('cortical_GM','tab:orange'),('cerebral_WM','tab:blue')]:
 cases=C[(C.type=='human')&(C.detail==typ)].case;x=F[F.case.isin(cases)].groupby('beta').delta_chi2.median();ax[0].plot(x.index,x.values,label=typ,color=color)
ax[0].set(xlim=(-1,3),ylim=(0,20),xlabel='β',ylabel='Median Δχ² (working σm)');ax[0].legend(frameon=False)
for d,dt in [(6,13),(6,30),(8,19),(8,49)]:
 p=Q[(Q.delta_ms==d)&(Q.Delta_ms==dt)].iloc[0];ax[1].plot([1000,1500,2000],[p.K_0_1000,p.K_0_1500,p.K_0_2000],marker='o',label=f'{d}/{dt} ms')
ax[1].set(xlabel='Maximum b in quadratic fit (s/mm²)',ylabel='Ensemble cumulant proxy');ax[1].legend(frameon=False);fig.tight_layout();fig.savefig(O/'profiles_and_cumulant_window.png',dpi=160)
