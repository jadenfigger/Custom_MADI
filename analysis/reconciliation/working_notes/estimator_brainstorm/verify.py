from test_rules import *
from stress import fast
from scipy.stats import norm
nine=[1,3,4,6,7,12,15,18,19]
cuts=pd.read_csv(out/'original.csv').groupby('method').cutoff.first()
for f in ['interior','witness1.5','pass0.9_2','pass0.9_4']:
    t=pd.read_csv(out/(f+'.csv'))
    a,b=[D.S[t.id,D.kidx(k)] for k in [60,70]]
    x,y,z0=t.u.to_numpy()@a,t.u.to_numpy()@b,t.v.to_numpy()@a
    for w in [t.u,t.v]:
        assert abs(w.sum()-1)<1e-10 and min(w)>=0
    assert max(abs((y-z0)[nine if f.startswith('pass') else p.cols]))<1e-10
    print(f, 'TV',abs(t.u-t.v).sum()/2,'max9',max(abs((y-z0)[nine])),x[1],y[1])
    # independent observations per pair. Score endpoint, profile and empty directly.
    rng=np.random.default_rng(45001)
    obs=np.array([x[p.cols],y[p.cols]])[:,None,:]+rng.normal(size=(2,2000,4))*sd
    L=D.S[:,:,p.cols]/sd
    d=np.stack([cKDTree(m).query(obs/sd)[0]**2 for m in L.transpose(1,0,2)],axis=-1)
    u,v=d
    def loss(a,b):return (np.minimum.accumulate(a,axis=-1)+b).min(-1)
    q=loss(v,u)-loss(u,v)
    ix=[D.kidx(k) for k in N.LABELS]
    plus,minus=u[:,ix[0]]+v[:,ix[2]],u[:,ix[2]]+v[:,ix[0]]
    n=(u[:,ix]+v[:,ix]).min(-1)
    e=np.sign(minus-plus)*np.maximum(0,np.minimum(n,np.maximum(plus,minus))-np.minimum(plus,minus))
    for k,g in [('endpoints',e),('profile',q)]:
        print(k,np.mean(g>cuts[k]),np.mean(g< -cuts[k]),'misfit',np.mean(u.min(1)+v.min(1)>15.5073))
