from search import *
from test_rules import rows,cases,z,p,sd,cal,pair
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
sys.path.insert(0,str(here.parent.parent))
from phase1_interpretation_check import capacity_bound,oracle_bound
def projection(a,b,g):
    # a = noiseless nodes, b = segment endpoints, g = observations
    d=cdist(g,a,'sqeuclidean')
    e=cdist(g,b,'sqeuclidean')
    r=((a-b)**2).sum(1)
    pos=(d+r-e)/2
    t=np.clip(pos/np.maximum(r,1e-20),0,1)
    return d+t*(t*r-2*pos)
def distances(S,Y):
    i,j=np.array([edge for r in rows for x in [r['geoms']] for edge in (zip(x,x[1:]) if len(x)>1 else [(x[0],x[0])])]).T
    node=[];seg=[]
    for L in S.transpose(1,0,2):
        node.append(cKDTree(L).query(Y)[0]**2)
        a,b=L[i],L[j]
        res=[]
        for g in Y.reshape(-1,Y.shape[2],4):
            m=g.mean(0,keepdims=True)
            d=np.sqrt(np.maximum(0,projection(a,b,m)[0]))
            ix=d<=d.min()+2*np.linalg.norm(g-m,axis=1).max()+1e-6
            res.append(projection(a[ix],b[ix],g).min(1))
        seg.append(np.array(res).reshape(Y.shape[:-1]))
    return {'node':np.stack(node,-1),'segment':np.stack(seg,-1)}
def score(d):
    a,b=pair(d,cases)
    up,down=a[...,0]+b[...,2],a[...,2]+b[...,0]
    return np.sign(down-up)*np.maximum(0,np.minimum((a+b).min(-1),np.maximum(up,down))-np.minimum(up,down))
def bound(s):
    def get(tag):
        t=cases.query("family=='EVAL' and stratum==@tag")
        return np.c_[s[t.g1,(t.k1.astype(int)-60)//5],s[t.g2,(t.k2.astype(int)-60)//5]],t.w.to_numpy()/t.w.sum()
    x,u=get('step+_same');y,v=get('null60_down')
    d=cdist(x,y)
    return capacity_bound(d,u,v),oracle_bound(d,u,v)
if __name__=='__main__':
    base=D.S[:,[D.kidx(k) for k in rates]][:,:,p.cols]
    low,high=[np.load(c.RESULTS/f'source_aux_{t}.npz')['grid'][entry[:,[D.kidx(k) for k in rates]]] for t in [19,49]]
    np.testing.assert_allclose(base[:,:,0],low[:,:,3],atol=1e-7)
    designs={'original':{},'short500':{0:low[:,:,1]},'long500':{1:high[:,:,1]},'both500':{0:low[:,:,1],1:high[:,:,1]},'short1000':{0:low[:,:,2]},'long1000':{1:high[:,:,2]}}
    rec=[]
    for name,repl in designs.items():
        S=base.copy()
        for k,v in repl.items():S[:,:,k]=v
        S=S/sd
        upper,oracle=bound(S)
        print(name,upper,oracle,flush=True)
        shift=np.zeros_like(S)
        for r in rows:
            g=r['geoms']
            if len(g)<2:continue
            a=np.linspace(.5,-.5,len(g))
            shift[g]=abs(a[:,None,None])*(S[g[np.arange(len(g))+np.sign(a).astype(int)]]-S[g])
        cuts={}
        # common standardized noise per slot across replacement designs
        for test,target in [('node',S),('move',S+shift),('offset',S+np.array([.001,0,0,0])/sd)]:
            Y=target[:,:,None]+z[...,p.cols]
            for method,d in distances(S,Y).items():
                G=score(d)
                assert np.isfinite(G).all()
                if test=='node':cuts[method]=cal(cases,G)
                cut=cuts[method]
                for (family,stratum),ix in cases.groupby(['family','stratum']).indices.items():
                    sign=np.sign(cases.step.iloc[ix[0]])
                    avg=lambda x:np.average(x.mean(1),weights=cases.w.iloc[ix])
                    rec.append([name,test,method,upper,oracle,cut,family,stratum,avg(G[ix]*sign>cut) if sign else np.nan,avg(G[ix]*sign<-cut) if sign else np.nan,avg(abs(G[ix])>cut) if not sign else np.nan])
        df=pd.DataFrame(rec,columns='design test method upper oracle cut family stratum correct wrong false'.split())
        df.to_csv(here/'replay.csv',index=False)
