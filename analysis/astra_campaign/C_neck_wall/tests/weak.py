"""Mass-lumped rectangular Q1 with endpoint quadrature on each edge."""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from design import q
from reference import nodes

def weak_x(h,dt):
    # Right half, imaginary trace vanishes on open symmetry plane only.
    _,dx=nodes(6,h,[0])
    _,dy=nodes(12,h,[2.5,5.5])
    x=np.r_[0,dx.cumsum()]
    y=np.r_[0,dy.cumsum()]
    y=np.insert(y,np.searchsorted(y,8),8.)
    def lump(d):
        return (np.r_[d,0]+np.r_[0,d])/2
    def stiff(g):
        return sp.diags([-g,2*lump(g),-g],[-1,0,1])
    mx,my=lump(dx),lump(np.diff(y))
    gx=1.5/dx
    gy=np.divide(1.5,np.diff(y),out=np.full(len(y)-1,.04),where=np.diff(y)>0)
    K=sp.kron(sp.diags(my),stiff(gx))+sp.kron(stiff(gy),sp.diags(mx))
    mass=np.kron(my,mx)
    X=np.tile(x,len(y))
    free=(X!=0)|np.repeat((abs(y-4)>1.5)&(y<=8),len(x))
    free[np.where(y==8)[0][-1]*len(x)]=False
    H=(sp.diags(mass)+dt/2*K).tocsc()
    even=splu(H,permc_spec='MMD_AT_PLUS_A')
    odd=splu(H[free][:,free],permc_spec='MMD_AT_PLUS_A')
    u=np.ones(len(mass),complex)
    mid=q(31+(np.arange(round(18/dt))+.5)*dt,2,3)
    for dq in np.diff(np.r_[0,mid]):
        u*=np.exp(-1j*dq*X)
        u.real=2*even.solve(mass*u.real)-u.real
        u.imag[free]=2*odd.solve(mass[free]*u.imag[free])-u.imag[free]
    return mass@(u*np.exp(1j*mid[-1]*X)).real/72
