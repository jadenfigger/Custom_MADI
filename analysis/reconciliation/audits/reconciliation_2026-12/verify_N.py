import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.stats import beta
from pathlib import Path
import sys
p=Path("analysis/reconciliation/phase1_dictionary_screen")
sys.path.insert(0,str(p/"src"))
import common as c
D=c.load_dictionary()
t=pd.read_csv(p/"results/panel_primary.csv").query("family=='EVAL'")
def densities(name,n,seed):
    # 961/962/963 fit/calibrate/test. 964 shifts truth. 971/972 fit/test at n64.
    pr=c.protocol_by_name(name)
    S=D.S[:,:,pr.cols]/(c.thermal_sd(pr)/(8 if seed in (971,972) else 4))
    rng=np.random.default_rng(seed)
    G=[]
    for key,x in t.groupby("stratum",sort=True):
        m=np.hstack([S[x["g"+i],[D.kidx(k) for k in x["k"+i]]] for i in "12"])
        G.append((m,x.w.to_numpy()/x.w.sum()))
    if seed==964:
        target=S.copy()
        for _,x in t.query("stratum=='step+_same'").groupby('row_V'):
            g=x.sort_values('vi1').g1.to_numpy()
            a=np.linspace(.5,-.5,len(g))
            target[g]+=abs(a[:,None,None])*(S[g[np.arange(len(g))+np.sign(a).astype(int)]]-S[g])
        blocks=[]
        for key,x in t.groupby("stratum",sort=True):
            m=np.hstack([target[x["g"+i],[D.kidx(k) for k in x["k"+i]]] for i in "12"])
            blocks.append(m[rng.choice(len(x),n,p=x.w.to_numpy()/x.w.sum())])
        y=np.vstack(blocks)
    else:
        samples=G[9:] if seed==972 else G
        y=np.vstack([m[rng.choice(len(w),n,p=w)] for m,w in samples])
    y+=rng.normal(size=y.shape)
    def block(x):
        # Same density scale in each row. Recenter distant points on underflow.
        f=np.stack([np.exp(-.5*cdist(x,m,"sqeuclidean"))@w for m,w in G],1)
        if np.any(f.sum(1)==0):
            mask=f.sum(1)==0
            logd=[-.5*cdist(x[mask],m,"sqeuclidean") for m,w in G]
            center=np.max([h.max(1) for h in logd],axis=0)
            f[mask]=np.stack([np.exp(h-center[:,None])@w for h,(m,w) in zip(logd,G)],1)
        return 15*f/f.sum(1,keepdims=True)
    return np.vstack([block(y[i:i+512]) for i in range(0,len(y),512)])
def scores(d,v):
    return np.c_[d[:,9:12]@v[:3],d[:,12:]@v[3:6]],d[:,:9]@v[6:]
def fit(d):
    def obj(v):
        # Order is nine nulls, three increases, three decreases.
        f,g=scores(d,v)
        up=(f[:,0]>g)&(f[:,0]>=f[:,1])
        dn=(f[:,1]>g)&~up
        grad=np.r_[up@d[:,9:12],dn@d[:,12:],-((up|dn)@d[:,:9])]/len(d)
        grad[6:]+=.05
        return np.maximum(f.max(1)-g,0).mean()+.05*v[6:].sum(),grad
    v=minimize(obj,np.r_[np.ones(6)/6,np.ones(9)/9],jac=True,method="SLSQP",
        bounds=[(0,1)]*6+[(0,20)]*9,
        constraints={"type":"eq","fun":lambda z:z[:6].sum()-1},
        options={"ftol":1e-10,"maxiter":150}).x.clip(1e-12)
    v[:6]/=v[:6].sum()
    return v
def run(name):
    v=fit(densities(name,1500,961))
    f,g=scores(densities(name,3000,962),v)
    cutoff=np.quantile((f[:27000].max(1)/g[:27000]).reshape(9,-1),.963,axis=1).max()
    N=12000
    f,g=scores(densities(name,N,963),v)
    e=.05/85
    h=(np.maximum(f[9*N:].max(1)-g[9*N:],0)/f[9*N:].sum(1)).reshape(6,N)
    u=v[:6]@h.mean(1)+.05*v[6:].sum()+np.sqrt(np.log(1/e)*(v[:6]@v[:6])/(2*N))
    calls=np.where(f.max(1)>cutoff*g,np.where(f[:,0]>=f[:,1],1,-1),0).reshape(15,N)
    z=(calls[:9]!=0).sum(1).max()
    k=(calls[9:]==np.repeat([1,-1],3)[:,None]).sum(1).min()
    hi=beta.ppf(1-e,z+1,N-z)
    lo=beta.ppf(e,k,N-k+1)
    assert hi<.05
    f,g=scores(densities(name,N,964),v)
    shifted=np.where(f.max(1)>cutoff*g,np.where(f[:,0]>=f[:,1],1,-1),0).reshape(15,N)
    print(name,cutoff,z,k,hi,lo,u,(shifted[:9]!=0).sum(1).max(),
          (shifted[9:]==np.repeat([1,-1],3)[:,None]).sum(1).min(),flush=True)
for name in ["T_19-2400_19-6000_49-9850","SIX","A2+1500"]:
    run(name)
def extra(name):
    v=fit(densities(name,600,971))
    N=4000
    f,g=scores(densities(name,N,972),v)
    h=(np.maximum(f.max(1)-g,0)/f.sum(1)).reshape(6,N)
    u=v[:6]@h.mean(1)+.05*v[6:].sum()+np.sqrt(np.log(85/.05)*(v[:6]@v[:6])/(2*N))
    print(name,round(u,6),flush=True)
for pr in c.all_protocols():
    extra(pr.name)
