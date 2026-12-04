import colorsys,sys
import numpy as np,pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('analysis/priority1_audits/p1_4_springer_reconciliation');sys.path.insert(0,'scripts');from prepare_protocol_library import member_memmap
u=Path('data/libraries/madi_dense_universal_remediated.npz');z=np.load(u);v=member_memmap(u,'vectors');K=z['kios'];R=z['rhos'];V=z['Vs'];mask=(R>0)&(V>0)&~z['is_free_water'].astype(bool);p=z['pair_deltas'];D=z['pair_Deltas'];b=z['b_values'];n=int(z['n_b']);im=Image.open(out/'paper2_page5.png').convert('RGB');rows=[]
for kval,col in [(12,'blue'),(22,'green'),(39,'red'),(71,'cyan')]:
 score=np.full(len(K),np.inf);score[mask]=np.log(np.maximum(K[mask],1e-9)/kval)**2+np.log(R[mask]/1.2e6)**2+np.log(V[mask]/.66)**2;idx=int(np.argmin(score))
 for B in [1000,2000,3000,4000,5000]:
  x=round(151+B/5000*(360-151));ys=[]
  for y in range(474,610):
   r,g,blue=im.getpixel((x,y));h,s,val=colorsys.rgb_to_hsv(r/255,g/255,blue/255);name='red' if h<.06 or h>.94 else 'green' if .22<h<.44 else 'cyan' if .44<h<.58 else 'blue' if .58<h<.78 else None
   if s>.25 and val>.45 and name==col:ys.append(y)
  if len(ys)>3 or not ys:continue
  pub=10**(-(np.mean(ys)-473)/121)
  for delta in [1,8]:
   t=36+delta/3;lo=int(t);hi=lo+1;f=t-lo;i=np.flatnonzero((p==delta)&(D==lo))[0];j=np.flatnonzero((p==delta)&(D==hi))[0];ib=np.flatnonzero(b==B)[0];sig=float((1-f)*v[idx,i*n+ib]+f*v[idx,j*n+ib]);rows.append(dict(k_target=kval,color=col,b=B,digitized_S=pub,library_delta_ms=delta,library_S=sig,difference=sig-pub,entry_kio=float(K[idx]),entry_rho=float(R[idx]),entry_V=float(V[idx]),pixel_x=x,pixel_y=float(np.mean(ys))))
df=pd.DataFrame(rows);df.to_csv(out/'paper_II_fig2a_digitized_approx.csv',index=False)
fig,ax=plt.subplots(figsize=(6,4));cols={12:'blue',22:'green',39:'red',71:'cyan'}
for k,g in df.groupby('k_target'):
 for delta,h in g.groupby('library_delta_ms'):ax.plot(h.b,h.library_S,linestyle='--' if delta==1 else '-',color=cols[k],alpha=.8)
 h=g[g.library_delta_ms==8];ax.scatter(h.b,h.digitized_S,marker='x',color=cols[k],label=f'published k={k}')
ax.set(yscale='log',xlabel='b (s/mm²)',ylabel='S/S₀',title='Approximate figure digitization');ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'paper_II_digitized_comparison.png',dpi=160)
print(df.groupby('library_delta_ms').difference.agg(['count','median',lambda x:x.abs().max()]).to_string())
