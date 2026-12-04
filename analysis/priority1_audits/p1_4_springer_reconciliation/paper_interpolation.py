from pathlib import Path
import sys,colorsys
import numpy as np,pandas as pd
from PIL import Image
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'scripts');from prepare_protocol_library import member_memmap
out=Path('analysis/priority1_audits/p1_4_springer_reconciliation');u=Path('data/libraries/madi_dense_universal_remediated.npz');z=np.load(u);vec=member_memmap(u,'vectors');K=z['kios'];R=z['rhos'];V=z['Vs'];good=(R>0)&(V>0)&np.isfinite(K)&(~z['is_free_water'].astype(bool));ks=np.unique(K[good]);b=z['b_values'];nb=int(z['n_b']);pdlt=z['pair_deltas'];pdel=z['pair_Deltas'];
def locate(k,r,v):
 lower=ks[ks<=k].max();upper=ks[ks>=k].min();nodes=[]
 for kval in sorted(set([lower,upper])):
  ix=np.flatnonzero(good & np.isclose(K,kval,rtol=0,atol=1e-7));coords=np.column_stack([np.log(R[ix]),np.log(V[ix])]);tri=Delaunay(coords);pos=np.log([r,v]);s=int(tri.find_simplex(pos));
  if s<0:return None
  affine=tri.transform[s];v2=affine[:2]@(pos-affine[2]);w=np.r_[v2,1-v2.sum()];mix=1 if lower==upper else (upper-k)/(upper-lower) if kval==lower else (k-lower)/(upper-lower);nodes.extend((int(i),float(a*mix)) for i,a in zip(ix[tri.simplices[s]],w))
 return nodes
im=Image.open(out/'paper1_page12.png').convert('RGB'); rows=[]
for k,color in [(3,'blue'),(6,'orange'),(24,'red')]:
 nodes=locate(k,180000,5);print('I',k,nodes)
 for B in [1000,2000,3000]:
  x=round(176+B/4000*175);ys=[]
  for y in range(797,949):
   r,g,bl=im.getpixel((x,y));h,s,v=colorsys.rgb_to_hsv(r/255,g/255,bl/255);name='red' if h<.06 or h>.94 else 'orange' if .06<h<.16 else 'blue' if .52<h<.66 else None
   if s>.22 and v>.45 and name==color:ys.append(y)
  if not ys or len(ys)>3:continue
  y=float(np.mean(ys));pub=10**(-(y-796)/153);pair=np.flatnonzero((pdlt==20)&(pdel==50))[0];bi=np.flatnonzero(b==B)[0];val=sum(w*vec[i,pair*nb+bi] for i,w in nodes) if nodes else np.nan;rows.append(dict(case='I',k_target=k,b=B,digitized=pub,library=val,difference=val-pub,pixel_x=x,pixel_y=y,n_nodes=len(nodes) if nodes else 0))
df=pd.DataFrame(rows);df.to_csv(out/'paper_I_fig4a_digitized_approx.csv',index=False)
ii=pd.read_csv(out/'paper_II_fig2a_digitized_approx.csv');extra=[]
for (k,delta),q in ii.groupby(['k_target','library_delta_ms']):
 nodes=locate(k,1.2e6,.66); print('II',k,'supported',nodes is not None)
 for _,row in q.iterrows():
  t=36+delta/3;lo=int(t);hi=lo+1;f=t-lo;i=np.flatnonzero((pdlt==delta)&(pdel==lo))[0];j=np.flatnonzero((pdlt==delta)&(pdel==hi))[0];bi=np.flatnonzero(b==row.b)[0];val=sum(w*((1-f)*vec[n0,i*nb+bi]+f*vec[n0,j*nb+bi]) for n0,w in nodes) if nodes else np.nan;extra.append(dict(k_target=k,delta=delta,b=row.b,digitized=row.digitized_S,library_interpolated=val,difference=val-row.digitized_S,library_nearest=row.library_S,n_nodes=len(nodes) if nodes else 0))
pd.DataFrame(extra).to_csv(out/'paper_II_exact_param_interpolation.csv',index=False)
fig,ax=plt.subplots(figsize=(6,4));colors={3:'tab:blue',6:'tab:orange',24:'tab:red'}
for k,g in df.groupby('k_target'):
 ax.plot(g.b,g.library,color=colors[k],label=f'k={k}: interpolated');ax.scatter(g.b,g.digitized,color=colors[k],marker='x')
ax.set(yscale='log',xlabel='b (s/mm²)',ylabel='S/S₀',title='MADI I, Fig 4a: approximate digitization');ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'paper_I_digitized_comparison.png',dpi=160)
print(df.to_string(index=False))
