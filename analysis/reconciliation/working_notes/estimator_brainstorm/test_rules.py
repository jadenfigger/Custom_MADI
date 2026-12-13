"""Run from any directory with python -B. All inputs read only."""
from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'phase1_dictionary_screen'/'src'))
import common as c, s02_panel as P, s03_expA as A, s05_noisy as N
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

D=c.load_dictionary()
rows=P.assign_families(P.rows_and_edges(D))
cases=pd.concat([P.build_cases(D,rows,60,70),P.adverse_cases(D,rows)],ignore_index=True)
p=c.protocol_by_name('A2+1500')
sd=c.thermal_sd(p)/4
z=N.base_normals(D)
Y=N.observations(D,p,A.PRIMARY,z,A.reference_signal(D,rows))
assert p.cols[0]==1
def fit(y,bank):
    # Exact minimum at every rate. Integrate neighbours through 12 SD
    # beyond best squared distance (relative likelihood < exp(-72) omitted).
    y=y.reshape(-1,4)/sd
    L=bank.S[:,:,p.cols]/sd
    d=np.column_stack([cKDTree(a).query(y)[0]**2 for a in L.transpose(1,0,2)])
    tree=cKDTree(L.reshape(-1,4))
    w=np.empty_like(d)
    for i in range(0,len(y),500):
        a=y[i:i+500]
        ids=tree.query_ball_point(a,np.sqrt(d[i:i+500].min(1)+144))
        j=np.concatenate(ids).astype(int)
        h=np.repeat(np.arange(len(a)),list(map(len,ids)))
        ds=((a[h]-tree.data[j])**2).sum(1)
        mass=bank.q.ravel()[j]*np.exp((d[i:i+len(a)].min(1)[h]-ds)/2)
        w[i:i+len(a)]=np.bincount(h*51+j%51,mass,minlength=len(a)*51).reshape(-1,51)
    w/=w.sum(1,keepdims=True)
    sub=np.arange(0,len(y),777)
    np.testing.assert_allclose(w[sub]@D.kgrid,c.posterior_mean(y[sub]*sd,*c.candidates(bank,p.cols),sd),atol=1e-7)
    return d.reshape(D.G,3,-1,51),w.reshape(D.G,3,-1,51)
def pair(x,t):
    return x[t.g1,(t.k1.astype(int)-60)//5],np.roll(x[t.g2,(t.k2.astype(int)-60)//5],-x.shape[2]//2,axis=1)
def scores(d,w,t):
    a,b=pair(w@D.kgrid,t)
    yield 'mean',b-a
    v1,v2=pair(np.maximum(0,w@(D.kgrid**2)-(w@D.kgrid)**2),t)
    yield 'standard',(b-a)/np.sqrt(np.maximum(1e-14,v1+v2))
    ids=[D.kidx(k) for k in N.LABELS]
    # Avoid full-panel arrays with 51 columns
    vals=[]
    for i in range(0,len(t),100):
        s=t.iloc[i:i+100]
        a,b=pair(w,s)
        prob=lambda x,y:(np.cumsum(x,axis=-1)[...,:-1]*y[...,1:]).sum(-1)
        u,v=prob(a,b),prob(b,a)
        x,y=pair(d,s)
        def loss(a,b):
            return (np.minimum.accumulate(a,axis=-1)+b).min(-1)
        def profile(a,b):
            return loss(b,a)-loss(a,b)
        X,Z=x[...,ids],y[...,ids]
        up,down=X[...,0]+Z[...,2],X[...,2]+Z[...,0]
        null=(X+Z).min(-1)
        vals.append(np.stack([np.where(u>v,u,-v),profile(x,y),np.sign(down-up)*np.maximum(0,np.minimum(null,np.maximum(up,down))-np.minimum(up,down))],-1))
    yield from zip(['sign','profile','endpoints'],np.concatenate(vals).transpose(2,0,1))
def cal(t,g,mask=None):
    from s04_expB import wquant
    vals=[]
    for (family,s),idx in t.groupby(['family','stratum']).indices.items():
        if family=='CAL' and s.startswith('null'):
            wt=np.broadcast_to(t.w.to_numpy()[idx,None],g[idx].shape)
            if mask is not None:wt=wt*mask[idx]
            vals.append(wquant(abs(g[idx]).ravel(),(wt/wt.sum()).ravel(),.975))
    return max(vals)
def report(label,y,results,t=cases,locked=None):
    a,b=pair(y[...,0],t)
    eligible=np.minimum(a,b)>=np.exp(-2.25)
    records=[]
    cuts={}
    for name,g in results:
        assert np.isfinite(g).all()
        cut=cal(t,g) if locked is None else locked[name]
        cuts[name]=cut
        for (family,s),idx in t.groupby(['family','stratum']).indices.items():
            w=t.w.to_numpy()[idx,None]
            sign=np.sign(t.step.iloc[idx[0]])
            x=g[idx]
            for group,mask in [('all',np.ones_like(x,bool)),('pass',eligible[idx]),('fail',~eligible[idx])]:
                m=w*mask
                if not m.sum():continue
                avg=lambda v:(m*v).sum()/m.sum()
                records.append([name,cut,family,s,group,m.sum()/w.sum()/x.shape[1],avg(x*sign>cut) if sign else np.nan,avg(x*sign< -cut) if sign else np.nan,avg(abs(x)>cut) if not sign else np.nan,avg(abs(x)<=cut)])
    df=pd.DataFrame(records,columns='method cutoff family stratum group retention correct wrong false abstain'.split())
    df.to_csv(out/(label+'.csv'),index=False)
    print(label,df.query("family in ['EVAL','ADVERSE'] and group!='fail'").groupby(['family','group','method']).agg(dict(retention='min',correct='min',wrong='max',false='max')).round(4),flush=True)
    return cuts
def saved():
    for name in ['ORD','DW']:
        tab=np.load(c.RESULTS/'amendment'/'noisy'/f'K_A2+1500_{name}_{A.PRIMARY}.npz')['K']
        yield name,N.gaps(D,tab,cases)
if __name__=='__main__':
    d,w=fit(Y,D)
    cuts=report('original',Y,[*saved(),*scores(d,w,cases)])
    broad=pd.read_csv(c.RESULTS/'panel_broad.csv')
    report('broad',Y,scores(d,w,broad),broad,cuts)


