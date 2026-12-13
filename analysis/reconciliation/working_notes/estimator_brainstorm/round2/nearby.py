from allocation import *
from paired import edges
def nearby(S,t,a,dv,dl):
    i,j,h=edges(a,2*dv,2*dl)
    x,y=S[a,0],S[a,2]
    f=D.S[a,D.kidx(60),1,None];g=D.S[a,D.kidx(70),1,None]
    # first state is midpoint of second-world alternatives on one edge
    # endpoints (1-h) i+h j and i, both orientations
    x2=f[i]+(f[j]-f[i])*h;y2=g[i]+(g[j]-g[i])*h
    floors=np.c_[np.r_[x2,f[i]],np.r_[g[i],y2],np.tile((x2+f[i])/2,(2,1))]
    n=len(floors)
    cuts=list(range(0,len(t),900))
    for it in range(100):
        X=x[:,cuts];Y=y[:,cuts]
        M=np.r_[X[i]-Y[i]+(X[j]-X[i])*h,X[i]-Y[i]-(Y[j]-Y[i])*h]/scale
        A=np.c_[np.c_[M,-M,-floors].T,np.r_[-np.ones(2*len(cuts)),np.zeros(3)]]
        lp=linprog(np.r_[np.zeros(n),1],A_ub=A,b_ub=np.r_[np.zeros(2*len(cuts)),np.full(3,-.115)],A_eq=np.r_[np.ones(n),0][None],b_eq=[1])
        assert lp.success,lp.message
        p,q=lp.x[:-1].reshape(2,-1)
        def project(b):
            return np.bincount(i,p+q-b*h[:,0],len(a))+np.bincount(j,b*h[:,0],len(a))
        v,u=project(p),project(q)
        gap=abs(v@x-u@y)/scale
        if gap.max()<lp.fun+1e-6:
            m=pd.DataFrame(dict(i=a[i],j=a[j],fraction=h[:,0],null_moves=p,step_moves=q))
            return gap.max(),m[p+q>1e-10],u,v
        cuts.extend([k for k in np.argsort(-gap)[:4] if k not in cuts and gap[k]>lp.fun+1e-7])
    raise ValueError('convergence')
if __name__=='__main__':
    S,t=load()
    a=dom('middle')
    for dv,dl in [(.01,.025),(.02,.05),(.03,.075),(.02,1e-10),(.03,1e-10)]:
        bound,m,u,v=nearby(S,t,a,dv,dl)
        print(dv,dl,bound,len(m),abs(v-u).sum()/2,(v-u)@D.vi[a],flush=True)
        tag='motion'+str(dv)+('_same' if dl<1e-8 else '')
        m.to_csv(here/(tag+'_moves.csv'),index=False)
        pd.DataFrame(dict(id=a,V=D.V_nom[a],vi=D.vi[a],u=u,v=v)).to_csv(here/(tag+'.csv'),index=False)
