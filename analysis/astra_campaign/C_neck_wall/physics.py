import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu,expm_multiply
from design import lobes,q

def grid(w,P,D,h,center=4,half=False):
    n=round(12/h)
    if not all(abs(v/h-round(v/h))<1e-9 for v in (6,8,12,center-w/2,center+w/2)):
        raise ValueError('unaligned face')
    a=np.arange(n*(n//2 if half else n)).reshape(n,-1)
    y,x=np.indices(a.shape)
    x=(x+.5)*h-(0 if half else 6)
    y=(y+.5)*h
    cut=(y[:,0]>=8)|(abs(y[:,0]-center)<w/2)
    horiz=np.ones_like(a[:,:-1],float)*D/h**2
    if not half:
        horiz[:,n//2-1]*=cut
    vert=np.ones_like(a[:-1],float)*D/h**2
    r=round(8/h)
    vert[r-1]=0 if P==0 else 1/(1/P+h/D)/h
    i=np.r_[a[:,:-1].ravel(),a[:-1].ravel()]
    j=np.r_[a[:,1:].ravel(),a[1:].ravel()]
    L=sp.coo_matrix((np.r_[horiz.ravel(),vert.ravel()],(i,j)),shape=(a.size,)*2)
    L=L+L.T
    L-=sp.diags(np.asarray(L.sum(1)).ravel())
    odd=np.zeros_like(x)
    odd[cut,0]=2*D/h**2
    return L.tocsc(),odd.ravel(),x.ravel(),y.ravel()-6

def factor(L,dt):
    return splu((sp.eye(L.shape[0],format='csc')-dt*.5*L).tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0)

def echo(case,ch,h,dt,center=4,sign=1):
    w,P,D=case
    k,axis,b=ch
    if axis=='x':
        L,odd,x,y=grid(w,P,D,h,center,True)
    if axis=='y':
        v=D/h**2*np.ones(round(12/h)-1)
        v[round(8/h)-1]=0 if P==0 else 1/(1/P+h/D)/h
        L=sp.diags([v,-np.r_[v,0]-np.r_[0,v],v],[-1,0,1],format='csc')
        x=(np.arange(len(v)+1)+.5)*h-6
    F=factor(L,dt)
    G=factor(L-sp.diags(odd),dt) if axis=='x' else F
    starts,d,_=lobes(k,b)
    t=np.arange(round((starts[-1]+d-starts[0])/dt))*dt+starts[0]
    a=q(t+dt/2,k,b)*sign
    u=np.ones(len(x),complex)
    for delta in np.diff(np.r_[0,a]):
        u*=np.exp(-1j*delta*x)
        u.real=2*F.solve(u.real)-u.real
        u.imag=2*G.solve(u.imag)-u.imag
    u*=np.exp(1j*a[-1]*x)
    return complex(u.real.mean()) if axis=='x' else u.mean()

def depletion(P,D,h):
    v=np.full(round(12/h)-1,D/h**2)
    r=round(8/h)
    v[r-1]=0 if P==0 else 1/(1/P+h/D)/h
    L=sp.diags([v,-np.r_[v,0]-np.r_[0,v],v],[-1,0,1]).toarray()
    from scipy.linalg import eigh
    a,U=eigh(L)
    m=U@(np.exp(a[:,None]*[10,40,100])*U[:r].sum(0)[:,None])
    return np.array([m[:r].mean(0),m[r:].mean(0)])
