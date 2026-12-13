"""Tensor grid. Split the first two strips next to each crack tip on each side."""
import numpy as np
import scipy.sparse as sp
from physics import factor
from design import q,lobes

def strips(length,h,tips):
    edges=set(np.arange(0,length+h/2,h))
    for z in tips:
        if z not in edges:
            raise ValueError('tip off grid')
        for side in (-1,1):
            for a in (1,2,3,4,6,8,10,12,16,20,24,28,32,40,48):
                v=z+side*h*a/32
                if 0<v<length:
                    edges.add(v)
    edges=np.array(sorted(edges))
    return (edges[1:]+edges[:-1])/2,np.diff(edges)

def mesh(case,h,center):
    w,P,D=case
    x,dx=strips(6,h,[0])
    y,dy=strips(12,h,[center-w/2,center+w/2])
    m=(dy[:,None]*dx).ravel()
    a=np.arange(m.size).reshape(len(y),len(x))
    gx=D*dy[:,None]/np.diff(x)
    gy=D/np.diff(y)
    r=np.searchsorted(y,8)-1
    gy[r]=0 if not P else 1/(1/P+1/gy[r])
    i=np.r_[a[:,1:].ravel(),a[1:].ravel()]
    j=np.r_[a[:,:-1].ravel(),a[:-1].ravel()]
    L=sp.coo_matrix((np.r_[gx.ravel(),(gy[:,None]*dx).ravel()],(i,j)),shape=(m.size,)*2)
    L=L+L.T
    L=L-sp.diags(L@np.ones(m.size))
    odd=np.zeros_like(m)
    odd[a[:,0]]=np.where((y>=8)|(abs(y-center)<w/2),D*dy/x[0],0)
    R=sp.diags(1/np.sqrt(m))
    return R@L@R,odd/m,np.tile(x,len(y)),np.sqrt(m)

def solve(case,ks,h,dt,center=4,b=3,sign=1):
    L,odd,x,root=mesh(case,h,center)
    F=factor(L,dt)
    G=factor(L-sp.diags(odd),dt)
    nx=len(np.unique(x))
    for k in ks:
        starts,d,_=lobes(k,b)
        t=np.arange(round((starts[-1]+d-starts[0])/dt))*dt+starts[0]
        a=q(t+dt/2,k,b)*sign
        u=root.astype(complex)
        for delta in np.diff(np.r_[0,a]):
            u.reshape(-1,nx)[:]*=np.exp(-1j*delta*x[:nx])
            u.real=2*F.solve(u.real)-u.real
            u.imag=2*G.solve(u.imag)-u.imag
        u*=np.exp(1j*a[-1]*x)
        yield float(root@u.real/72)
