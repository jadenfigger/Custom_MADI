"""Independent assembly from control-volume incidence. Integrating-factor SDIRK2."""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.integrate import solve_ivp
from design import lobes,q

def nodes(n,h,points):
    edges=list(np.linspace(0,n,int(n/h)+1))
    for tip in points:
        for step in (1,2,3,4,6,8,10,12,16,20,24,28,40,48):
            for direction in [1,-1]:
                v=tip+direction*step*h/32
                if 0<v<n:
                    edges.append(v)
    edges=np.unique(edges)
    return edges[:-1]+np.diff(edges)/2,np.diff(edges)

def assemble(case,h,center,axis):
    w,P,D=case
    if axis=='x':
        x,a=nodes(6,h,[0])
        y,b=nodes(12,h,[center+w/2,center-w/2])
    else:
        x,a=np.array([3.]),np.array([6.])
        y,b=nodes(12,h,[])
    N=len(x)*len(y)
    ind=np.arange(N).reshape(len(y),-1)
    i=np.concatenate([ind[:-1].flatten(),ind[:,:-1].flatten()])
    j=np.concatenate([ind[1:].flatten(),ind[:,1:].flatten()])
    R=(b[1:]+b[:-1])/(2*D)
    R[np.searchsorted(y,8)-1]+=1/P if P else np.inf
    g=np.r_[(a[None,:]/R[:,None]).flatten(),np.outer(b,2*D/(a[:-1]+a[1:])).flatten()]
    B=sp.csr_matrix((np.tile([1.,-1.],len(i)),np.stack([i,j],1).flatten(),np.arange(0,len(i)*2+1,2)),shape=(len(i),N))
    mass=np.outer(b,a).flatten()
    L=-sp.diags(1/mass)@B.T@sp.diags(g)@B
    loss=np.zeros(N)
    if axis=='x':
        loss[ind[:,0]]=2*D/a[0]**2*((abs(y-center)<w/2)|(y>8))
    return L,L-sp.diags(loss),np.tile(x,len(y)) if axis=='x' else y-6,mass

def truth(case,ch,h,dt,center=4):
    k,axis,b=ch
    even,odd,pos,mass=assemble(case,h,center,axis)
    gamma=1-1/np.sqrt(2)
    def make(A):
        return splu((sp.eye(len(pos))-gamma*dt*A).tocsc(),permc_spec='MMD_AT_PLUS_A').solve
    f=make(even)
    g=make(odd) if axis=='x' else f
    def step(u):
        return f(u.real)+1j*g(u.imag)
    starts,d,_=lobes(k,b)
    times=np.linspace(starts[0],starts[-1]+d,round((starts[-1]+d-starts[0])/dt)+1)
    ends=q(times,k,b)
    mid=q(times[:-1]+gamma*dt,k,b)
    u=np.ones(len(pos),complex)
    for da,db in zip(mid-ends[:-1],ends[1:]-mid):
        v=u*np.exp(-1j*da*pos)
        u=step((v+(1-gamma)/gamma*(step(v)-v))*np.exp(-1j*db*pos))
    s=mass@u/mass.sum()
    return complex(s.real) if axis=='x' else s

def cosine(k,b,D,n):
    # Neumann basis on [-6,6]. Exact integral of x cos(i) cos(j).
    r=np.arange(n)
    def integral(j):
        return np.where(j%2,-24/(np.pi*np.maximum(1,abs(j)))**2,0.)
    X=(integral(r[:,None]+r)+integral(r[:,None]-r))
    X[0]/=np.sqrt(2)
    X[:,0]/=np.sqrt(2)
    u=np.eye(n,dtype=complex)[0]
    t,d,_=lobes(k,b)
    for left,right in zip(np.unique(np.r_[t,t+d])[:-1],np.unique(np.r_[t,t+d])[1:]):
        sol=solve_ivp(lambda time,v:-D*(r*np.pi/12)**2*v-1j*q(time,k,b,1)*(X@v),
                      (left,right),u,method='DOP853',rtol=1e-10,atol=1e-12)
        if not sol.success: raise RuntimeError(sol.message)
        u=sol.y[:,-1]
    return u[0]

def fem_y(P,D,k,b,h,dt):
    # Tensor P1 in y on the x-constant invariant subspace. Separate traces at 8.
    y=np.r_[np.arange(0,8+h,h),np.arange(8,12+h,h)]
    a=np.arange(len(y)-1)
    i=a[np.diff(y)>0]
    j=i+1
    M=sp.coo_matrix((np.tile([2.,1.,1.,2.],len(i))*h/6,
                    (np.stack([i,i,j,j],1).flatten(),np.stack([i,j,i,j],1).flatten())),shape=(len(y),)*2).tocsc()
    coeff=np.where(np.diff(y)==0,P,D/h)
    K=sp.diags([-coeff,np.r_[0,coeff]+np.r_[coeff,0],-coeff],[-1,0,1])
    f=splu((M+dt/2*K).astype(complex).tocsc())
    u=np.ones(len(y),complex)
    t,d,_=lobes(k,b)
    mid=q(np.arange(t[0],t[-1]+d,dt)+dt/2,k,b)
    for dq in np.diff(np.r_[0,mid]):
        u*=np.exp(-1j*dq*(y-6))
        u=2*f.solve(M@u)-u
    return (M@(u*np.exp(1j*mid[-1]*(y-6)))).sum()/12
