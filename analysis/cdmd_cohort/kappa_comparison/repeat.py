from estimate import *
rng=np.random.default_rng(93541)
records=[]
for sub in pw.SUBS[:7]:
 g=c.Geom(sub,'ses-02','real')
 idx=np.sort(rng.choice(g.region_idx()['cortical_GM'],2400,replace=False))
 for arm in ['A1_D19','A2_D49']:
  h=fit(sub,arm,g,idx,'ses-02')
  records.append(dict(sub=sub,arm=arm,kio=np.median(h[:,0]),kappa=np.median(h[:,1])))
df=pd.DataFrame(records)
df.to_csv(out/'sampled_repeats.csv',index=False)
first=pd.read_csv(out/'sampled_cortex.csv')
for col in ['kio','kappa']:
 a,b=first.pivot(index='sub',columns='arm',values=col).values[:7].T
 x,y=df.pivot(index='sub',columns='arm',values=col).values.T
 i,j=np.triu_indices(7,1)
 for label,f,g in [('A1 visits',a,x),('A2 visits',b,y),('first',a,b),('repeat',x,y)]:
  print(col,label,spearmanr(f,g).statistic,sum((f[i]-f[j])*(g[i]-g[j])<0),np.median(g-f))
