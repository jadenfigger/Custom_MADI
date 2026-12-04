from pathlib import Path
import csv,json
import numpy as np
p=Path(__file__).resolve().parent; rows=[]
for vi in [92,96]:
 for v in [4,8]:
  for k in [25,70]:
   q=np.load(p/f'cleft_vi{vi}_v{v}_ts250_k{k}.npz')
   for ts in [500,1000]:
    r=np.load(p/f'cleft_vi{vi}_v{v}_ts{ts}_k{k}.npz');d=r['S']-q['S']; se=np.std(r['ensemble_S']-q['ensemble_S'],axis=0,ddof=1)/np.sqrt(10)
    for i in range(d.shape[0]):
     for j,b in enumerate(q['b_values']):
      rows.append(dict(vi=vi/100,V=v/10,kio=k,ts_us=ts/1000,reference_ts_us=.25,delta=[8,8,6,6][i],Delta=[19,49,13,30][i],b=b,signal_difference=d[i,j],paired_ensemble_se=se[i,j]))
with (p/'cleft_comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('cleft rows',len(rows),'max absolute',max(abs(r['signal_difference']) for r in rows),flush=True)
