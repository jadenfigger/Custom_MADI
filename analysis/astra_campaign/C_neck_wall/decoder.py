"""The only inputs are library axes, training echoes, observation and noise SD."""
import numpy as np
from itertools import product
from scipy.optimize import least_squares
from design import C

def features(z):
    a,b,c=z
    return np.array([1,a,b,c,a*b,a*c,b*c,a*b*c])

def jac(z):
    a,b,c=z
    return np.array([[0,1,0,0,b,c,0,b*c],[0,0,1,0,a,0,c,a*c],[0,0,0,1,0,a,b,a*b]]).T

corners=np.array(list(product([0,1],repeat=3)))
transform=np.linalg.inv(np.array([features(z) for z in corners]))
class Library:
    def __init__(self,axes,signals):
        self.low=np.array([x[0] for x in axes])
        self.high=np.array([x[-1] for x in axes])
        self.cells=[]
        for idx in np.ndindex(*(len(x)-1 for x in axes)):
            pts=corners+idx
            lo=np.array([x[j] for x,j in zip(axes,idx)])
            scale=np.array([x[j+1]-x[j] for x,j in zip(axes,idx)])
            coef=(transform@signals[tuple(pts.T)]).T
            self.cells.append((lo,scale,coef))

    def fit(self,y,sd):
        rows=[]
        for cell,(lo,scale,A) in enumerate(self.cells):
            for sealed in ([False,True] if lo[1]==0 else [False]):
                active=[0,2] if sealed else [0,1,2]
                def full(z):
                    return np.array([z[0],0,z[1]]) if sealed else z
                def fun(z):
                    return (A@features(full(z))-y)/sd
                def grad(z):
                    return (A@jac(full(z)))[:,active]/sd
                # Profile D exactly on a coarse w,P lattice before bounded polishing.
                guesses=[]
                for w0 in (0.,.5,1.):
                    for p0 in ([0.] if sealed else [0.,.5,1.]):
                        base=A@features((w0,p0,0))
                        step=A@features((w0,p0,1))-base
                        d0=np.clip((y-base)@step/max(step@step,1e-30),0,1)
                        seed=np.array([w0,p0,d0])[active]
                        guesses.append((np.linalg.norm(fun(seed)),seed))
                guesses.sort(key=lambda item:item[0])
                first=guesses[0][1]
                second=next(v for _,v in reversed(guesses) if np.linalg.norm(first-v)>=.5)
                for start,seed in enumerate((first,second)):
                    r=least_squares(fun,seed,jac=grad,bounds=(0,1),
                                    method='dogbox',ftol=1e-12,xtol=1e-12,gtol=1e-11,max_nfev=150)
                    z=full(r.x)
                    par=lo+scale*z
                    J=(A@jac(z))/scale/sd
                    rows.append([cell,int(sealed),start,r.status,2*r.cost,*par,*(J.T@r.fun),r.optimality])
        t=np.array(rows)
        good=t[:,3]>0
        zero=good&(t[:,1]==1)
        if not zero.any() or not np.all(good.reshape(-1,2).any(1)):
            return dict(failure='unresolved cell',attempts=t)
        best=t[good,4].min()
        tied=t[good&(t[:,4]<=best+C['tie'])]
        selected=tied[np.lexsort((tied[:,4],tied[:,6]))[0]]
        par=selected[5:8]
        lo,scale,A=self.cells[int(selected[0])]
        z=(par-lo)/scale
        J=(A@jac(z))/scale/sd
        nuisance=J[:,[0,2]]
        perp=J[:,1]-nuisance@np.linalg.lstsq(nuisance,J[:,1],rcond=None)[0]
        dist=np.minimum(par-self.low,self.high-par)/(self.high-self.low)
        return dict(failure='',attempts=t,par=par,chi=best,delta=t[zero,4].min()-best,
                    sensitivity=np.linalg.norm(perp),distance=dist,bound=dist<1e-8,
                    equivalent=[tied[:,6].min(),tied[:,6].max()],
                    ambiguous=bool(np.ptp(tied[:,6])>1e-8),residual=(A@features(z)-y)/sd)
