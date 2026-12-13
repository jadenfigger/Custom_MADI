from mixture import *
from scipy.stats import norm
nine=[1,3,4,6,7,12,15,18,19]
t=pd.read_csv(out/'triangles.csv').query("stratum=='step+_same'")
for cap in [.9]:
    for cols in [p.cols,c.protocol_by_name('SIX').cols,nine]:
        results=[]
        for g in t.g1:
            if D.vi[g]>cap:continue
            z=run(cols,g,2,.20,cap)
            if z:results.append((z[0],g))
        print(cap,cols,len(results),max(results,default=None))
        if len(cols)==9:
            _,g=max(results)
            mass,i,u,v=run(cols,g,2,.20,cap)
            x,y=[D.S[i,D.kidx(k)] for k in [60,70]]
            print('nine witness',g,u.sum(),v.sum(),u.min(),v.min(),(u@x)[cols],(u@y)[cols],max(abs((u@y-v@x)[cols])))
            q=pd.DataFrame(dict(id=i,V=D.V_nom[i],vi=D.vi[i],u=u,v=v))
            q.to_csv(out/'nine.csv',index=False)
            print(q[u+v>0])
        if cap==.9 and len(cols)==4:
            _,g=max(results)
            mass,i,u,v=run(cols,g,2,.20,cap)
            q=pd.DataFrame(dict(id=i,V=D.V_nom[i],vi=D.vi[i],u=u,v=v))
            print(q[u+v>0])
            q.to_csv(out/'interior.csv',index=False)
            x,y=[D.S[i,D.kidx(k)] for k in [60,70]]
            print('input',(u@x)[cols],(u@y)[cols],(v@x)[cols])
            print('packing',u@D.vi[i],v@D.vi[i])
            rng=np.random.default_rng(20261213)
            # Same perturbed atom where shared. Independent errors across distinct atoms/shells.
            gap=u@y-v@x
            e=rng.normal(size=(10000,4))*.0003*np.sqrt(u@u+v@v)
            print('perturbed d',np.quantile(np.linalg.norm((gap[cols]+e)/sd,axis=1),[.5,.95,.99]))
            for col,directions in [(cols,p.ndirs),(c.protocol_by_name('SIX').cols,np.full(6,32)),(nine,np.array([32,64,64,64,64,32,64,64,64]))]:
                d=np.linalg.norm(gap[col]/(.00125*np.sqrt(64/directions)))
                print(d,norm.cdf(d-norm.ppf(.95)),gap[col])

