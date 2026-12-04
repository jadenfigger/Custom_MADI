import json
from pathlib import Path
import pandas as pd,numpy as np
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');a=pd.read_csv(O/'beta_profiles.csv');b=pd.read_csv(O/'beta_full_profiles.csv');c=pd.read_csv(O/'beta_cases.csv');a=a.loc[a.groupby('case').chi2.idxmin()].merge(c,on='case');b=b.loc[b.groupby('case').chi2.idxmin()];a=a[a.type=='human'].merge(b[['case','beta']],on='case',suffixes=('_sample','_full'));a['full_minus_sample']=a.beta_full-a.beta_sample;a.to_csv(O/'roi_mean_sensitivity.csv',index=False)
j=json.loads((O/'metrics.json').read_text());j['full_roi_sensitivity']={}
for region,g in a.groupby('detail'):
 j['full_roi_sensitivity'][region]={'n':len(g),'median_full_beta':float(g.beta_full.median()),'range_full_beta':[float(g.beta_full.min()),float(g.beta_full.max())],'median_full_minus_sample':float(g.full_minus_sample.median()),'max_abs_full_minus_sample':float(abs(g.full_minus_sample).max())}
(O/'metrics.json').write_text(json.dumps(j,indent=2),encoding='utf8');print(j['full_roi_sensitivity'])
