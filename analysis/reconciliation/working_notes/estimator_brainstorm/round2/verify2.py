from mobility import *
from scipy.stats import norm
E,t=subset()
j=t.query('G<=300 and b>0').index.to_numpy()
A=E[:,:,:20].mean(2);B=E[:,:,20:].mean(2)
rec=[]
for key,tv in [('middle',.05),('middle',.1),('local',.1),('local',.2)]:
    a=dom(key)
    d,w,u,v=bounded(A,a,j,tv)
    p=u@B[a,2]-v@B[a,0]
    test=abs(p[j]).max()/scale
    print(key,tv,d,test,norm.cdf(test-norm.ppf(.95)))
    pd.DataFrame(dict(id=a,u=u,v=v)).to_csv(here/f'split{key}{tv}.csv',index=False)
V,F=dense()
valid=F.query('G<=300 and b>0').index.to_numpy()
print('including touching lobes',len(valid))
for name in ['middle200_0.05','middle200_0.1','pairmiddle0.15','motion0.03_same','local200_0.1']:
    r=pd.read_csv(here/(name+'.csv'))
    r=r[r.u+r.v>0]
    x=V[entry[r.id.values,D.kidx(60)]]
    y=V[entry[r.id.values,D.kidx(70)]]
    delta=abs(r.v.values@x-r.u.values@y)/scale
    print(name,delta[valid].max(),delta.max(),F.iloc[np.argmax(delta)].values)
    # create compact witness with easy-to-read headings
    r.rename(columns={'V':'pL','vi':'packing','u':'step','v':'null'}).to_csv(here/('compact_'+name+'.csv'),index=False)
    assert np.linalg.norm(r.u.values-r.v.values,1)/2<=1+1e-10
