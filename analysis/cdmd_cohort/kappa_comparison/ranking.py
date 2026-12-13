from estimate import *
rng=np.random.default_rng(78411)
records=[]
for sub in pw.SUBS:
 g=c.Geom(sub,'ses-01','real')
 idx=np.sort(rng.choice(g.region_idx()['cortical_GM'],2400,replace=False))
 for arm in ['A1_D19','A2_D49']:
  h=fit(sub,arm,g,idx)
  rec=dict(sub=sub,arm=arm)
  for name,v in [('kio',h[:,0]),('kappa',h[:,1]),('AV',h[:,5])]:
   rec[name]=np.median(v)
   for i,x in enumerate(np.array_split(v[rng.permutation(len(v))],2)):
    rec[name+str(i)]=np.median(x)
  records.append(rec)
df=pd.DataFrame(records)
df.to_csv(out/'sampled_cortex.csv',index=False)
for col in df.columns[2:]:
 a,b=df.pivot(index='sub',columns='arm',values=col).values.T
 i,j=np.triu_indices(len(a),1)
 print(col,spearmanr(a,b).statistic,sum((a[i]-a[j])*(b[i]-b[j])<0),np.median(a),np.median(b))
