from search import *
from scipy.stats import norm
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix
from scipy.special import ndtr
def edges(a,dv,dl):
    # Intersection of a box centered at each node with rays to local neighbors.
    # Include staying put. Points on each chord out to that maximum are admissible.
    i,j=np.indices((len(a),len(a)))
    f=abs(np.subtract.outer(D.vi[a],D.vi[a]))
    l=abs(np.subtract.outer(np.log(D.V_nom[a]),np.log(D.V_nom[a])))
    mask=(f<=.125)&(l<=.16)
    h=np.minimum(1,np.minimum(dv/np.maximum(f,1e-12),dl/np.maximum(l,1e-12)))
    mask&=(h>0)|(i==j)
    return i[mask],j[mask],h[mask,None]
def domain(S,a,dv,dl):
    x=S[a]
    i,j,h=edges(a,dv,dl)
    # both orientations, all three null rates
    y=x[i]+(x[j]-x[i])*h[:,None,:]
    step=np.r_[x[i,0]-y[:,2],y[:,0]-x[i,2]]
    null=(x[i]-y).reshape(-1,x.shape[2])
    return step,null
def optimize(step,null):
    # maximize worst step minus worst absolute null, L1 conductance constraint
    step=step/scale;null=null/scale
    n=step.shape[1]
    L=np.r_[-step,null,-null]
    add=np.zeros((len(L),2))
    add[:len(step),0]=1;add[len(step):,1]=-1
    A=np.c_[L,-L,add]
    keep=np.arange(0,len(A),max(1,len(A)//25))
    for _ in range(150):
        lp=linprog(np.r_[np.zeros(2*n),-1,1],A_ub=np.vstack([A[keep],np.r_[np.ones(n*2),0,0]]),b_ub=np.r_[np.zeros(len(keep)),1],method='highs-ipm')
        assert lp.success,lp.message
        err=A@lp.x
        if err.max()<1e-6:break
        keep=np.unique(np.r_[keep,np.argsort(-err)[:8]])
    assert lp.success
    w=lp.x[:n]-lp.x[n:2*n]
    assert abs(lp.fun+((step@w).min()-abs(null@w).max()))<1e-5
    return w
def performance(st,nu,w,N,cut=None):
    se=.005/4*np.sqrt(2*np.sum(w[N>0]**2*64/N[N>0]))
    assert se>0
    lower=(st@w).min();worst=abs(nu@w).max()
    if cut is None:cut=worst+norm.ppf(.975)*se
    return cut,(lower-worst)/se,ndtr((lower-cut)/se),ndtr((worst-cut)/se)+ndtr((-worst-cut)/se)
def rounded(w,k=3):
    idx=np.argsort(-abs(w))[:k]
    x=np.zeros_like(w);x[idx]=w[idx];x/=abs(x).sum()
    N=np.zeros_like(w)
    N[idx]=32
    for _ in range(6-k):
        h=np.argmax(x*x/np.maximum(1,N*(N+32)))
        N[h]+=32
    return x,N
def one(st,nu):
    r=st.min(0)-abs(nu).max(0)
    return np.eye(len(r))[r.argmax()]
if __name__=='__main__':
    E,t=subset()
    j=t.query('G<=300 and b>0 and delta+Delta<=57').index
    A=E[:,:,:20].mean(2)[:,:,j];B=E[:,:,20:].mean(2)[:,:,j]
    rec=[]
    for key in ['middle','local','small','adverse']:
        a=dom(key)
        for dv,dl in [(0,0),(.01,.025),(.02,.05),(.04,.10),(.125,.16)]:
            st,nu=domain(A,a,dv,dl);s2,n2=domain(B,a,dv,dl)
            w=optimize(st,nu)
            if abs(w).sum()<.01:print(key,dv,'no separation');continue
            for method,x,n in [('optimal',w,abs(w)*192),('three',*rounded(w)),('one',one(st,nu),one(st,nu)*192)]:
                cut,d,ptr,ftr=performance(st,nu,x,n)
                _,d2,pow2,err2=performance(s2,n2,x,n,cut)
                desc=' '.join('%g/%g/%g:%+.5f@%.2f'%(*t.loc[j[i],['delta','Delta','b']],x[i],n[i]) for i in np.where(abs(x)>1e-7)[0])
                rec.append([key,dv,dl,method,cut,d,ptr,ftr,d2,pow2,err2,desc])
    df=pd.DataFrame(rec,columns='window dv dl method cut d train false_train d2 power false shells'.split())
    print(df.pivot(index=['window','dv'],columns='method',values=['power','false']).round(3).to_string())
    print(df.query("window=='middle' and method=='three'").to_string(index=False))
    df.to_csv(here/'paired_fast.csv',index=False)

