import json
from pathlib import Path
import pandas as pd,numpy as np
O=Path('analysis/priority1_audits/p1_2_scaling_and_kurtosis');f=pd.read_csv(O/'beta_full_profiles.csv');c=pd.read_csv(O/'beta_full_cases.csv');x=f.loc[f.groupby('case').chi2.idxmin()].merge(c,on='case');z=f[np.isclose(f.beta,0)].set_index('case');x['delta_chi2_zero']=x.case.map(z.delta_chi2);q=f[f.delta_chi2<=1].groupby('case').beta.agg(['min','max']);x=x.join(q,on='case');j=json.loads((O/'metrics.json').read_text());j['human_full_roi_primary']={}
for n,g in x[x.type=='human'].groupby('detail'):j['human_full_roi_primary'][n]={'median_beta':float(g.beta.median()),'beta_range':[float(g.beta.min()),float(g.beta.max())],'median_delta_chi2_zero':float(g.delta_chi2_zero.median()),'median_delta_chi2_le_1_width':float((g['max']-g['min']).median())}
(O/'metrics.json').write_text(json.dumps(j,indent=2),encoding='utf8')
