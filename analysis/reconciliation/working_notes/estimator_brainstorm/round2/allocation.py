from search import *
from scipy.sparse import csr_matrix
from scipy.stats import norm
def solve(S,a,j,features=None,tolerance=None,floor=None,tv=None):
    # match 60 against 70; weights v (null second), u (step both)
    x,y=S[a,0],S[a,2]
    n=len(a)
    Aeq=np.zeros((2,2*n+1));Aeq[0,:n]=1;Aeq[1,n:2*n]=1
    extra=[];b=[]
    if features is not None:
        H=features[a].T
        M=np.c_[H,-H,np.zeros(len(H))]
        extra.extend(np.r_[M,-M]);b.extend(np.tile(tolerance,2))
    if floor is not None:
        for i,k in [(0,0),(1,0),(1,2)]:
            f=np.zeros(2*n+1);f[i*n:i*n+n]=-D.S[a,D.kidx(rates[k]),1]
            extra.append(f);b.append(-floor)
    if tv is not None:
        # generate TV cuts
        assert tv>=0
    cuts=list(j[::max(1,len(j)//14)])
    for iteration in range(200):
        m=np.c_[x[:,cuts].T,-y[:,cuts].T]/scale
        aub=np.c_[np.r_[m,-m],-np.ones(len(m)*2)]
        if extra:aub=np.vstack([aub,extra])
        lp=linprog(np.r_[np.zeros(2*n),1],A_ub=aub,b_ub=np.r_[np.zeros(len(m)*2),b],A_eq=Aeq,b_eq=np.ones(2),method='highs-ds')
        if not lp.success:raise ValueError(lp.message)
        v,u=lp.x[:-1].reshape(2,n)
        gap=(v@x-u@y)/scale
        upper=abs(gap[j]).max()
        diff=abs(u-v).sum()/2
        if tv is not None and diff>tv+1e-7:
            mask=(v>u).astype(float)
            extra.append(np.r_[mask,-mask,0]);b.append(tv)
        elif upper<=lp.fun+2e-6:
            w=np.zeros(S.shape[-1])
            q=lp.ineqlin.marginals[:2*len(cuts)]
            w[cuts]=q[len(cuts):]-q[:len(cuts)]
            assert abs(w).sum()<1+1e-6
            return upper,w,u,v
        cuts.extend([h for h in j[np.argsort(-abs(gap[j]))[:4]] if h not in cuts and abs(gap[h])>lp.fun+1e-7])
    raise ValueError('no convergence')
def load():
    v,F=dense()
    j=F.query('G<=300 and b>0 and Delta>delta').index.to_numpy()
    S=v[entry[:,[D.kidx(k) for k in rates]]][:,:,j]
    return S,F.loc[j].reset_index(drop=True)
if __name__=='__main__':
    S,t=load()
    print(t.shape,t.describe())
    rec=[]
    for key in ['local','middle','tight','small','adverse']:
        a=dom(key)
        for dur in [57,200]:
            j=t.query('delta+Delta<=@dur').index.to_numpy()
            gap,w,u,v=solve(S,a,j,floor=.115 if key not in ['tight'] else None)
            print(key,dur,len(j),round(gap,4),'TV',round(abs(u-v).sum()/2,3),'top',t.iloc[np.argsort(-abs(w))[:3],:3].values.tolist())
            rec.append([key,dur,gap,abs(u-v).sum()/2])
            pd.DataFrame(dict(id=a,V=D.V_nom[a],vi=D.vi[a],u=u,v=v)).to_csv(here/f'{key}{dur}.csv',index=False)
            t.assign(weight=w).loc[abs(w)>1e-9].to_csv(here/f'{key}{dur}_w.csv',index=False)
    pd.DataFrame(rec,columns='window duration gap TV'.split()).to_csv(here/'limits.csv',index=False)
