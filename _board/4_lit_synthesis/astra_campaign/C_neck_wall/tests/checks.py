import numpy as np
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import differential_evolution
from scipy.interpolate import RegularGridInterpolator
from design import C,q,lobes,channels,rng,observations
from physics import grid,echo,depletion
from graded import solve
from reference import cosine,fem_y,truth
from decoder import Library
from tests.refine import job,ks,cases
from itertools import product

def waves(check,save):
    a,b=[np.array(C[k]) for k in 'AB']
    lag=lambda x:np.correlate(x,x,'full')[4:]
    sq=lambda x:sum((x[1:]*x[:-1])**2)
    check('lags',max(abs(lag(x)-[75,20,-17,-16,-12]).max() for x in (a,b)),0)
    check('fourth',abs(sq(a)-1138)+abs(sq(b)-322),0)
    t=np.linspace(0,80,16001)
    waves=np.array([q(t,k,v) for k,_,v in channels])
    check('balanced',abs(waves[:,[0,-1]]).max(),1e-13)
    check('b',abs(np.trapezoid(waves**2,t)/np.array([v for _,_,v in channels])-1).max(),1e-8,'relative')
    check('immobile',abs(np.prod(np.exp(-1j*5.7*np.diff(waves)),axis=1)-1).max(),1e-10)
    power=lambda w:abs(np.fft.rfft(w,n=32768))**2
    A,B=power(waves[12]),power(waves[16])
    check('spectrum',abs(A-B).max()/A.max(),1e-10,'relative')
    f=np.fft.rfftfreq(32768,.005)
    resp=lambda p,s:np.exp(-p@s/32768*.005)
    colors=[1/(1+f**2),np.exp(-f),1/(1+(f/.1)**4)]
    check('colored',max(abs(resp(A,s)-resp(B,s)) for s in colors),1e-9)
    bad=power(waves[12]+.1*q(t,'A',1)*(t<25))
    check('altered_rejected',int(np.max(abs(bad-B))/B.max()<1e-10),0)
    save('peaks',[[k,x,v,float(max(abs(q(t,k,v,j))) )] for k,x,v in channels for j in [1,2]])

def transport(check,save):
    h=.5
    D=1.5
    P=.02
    L,_,x,y=grid(2,P,D,h)
    inside=y<2
    a=np.where(y==2-h/2)[0]
    z=a+24
    g=L[a,z].A1*h
    slit=(x==-h/2)&inside
    cols=np.where(slit)[0]
    check('geometry',max(abs(inside.sum()*h*h-96),abs(len(a)*h-12),
          np.max(abs(L[cols,cols+1].A1-(abs(y[cols]+2)<1)*D/h**2))),0)
    check('uniform',abs(expm_multiply(10*L,np.ones(len(x)))-1).max(),1e-9)
    u=expm_multiply(10*L,inside.astype(float))
    check('mass',abs(u.sum()-inside.sum())*h*h,1e-9)
    check('positive',max(0,-u.min()),1e-9)
    j=g*(u[a]-u[z])
    rev=L[z,a].A1*h*(u[z]-u[a])
    ci=u[a]-j*h/(2*D)
    ce=u[z]+j*h/(2*D)
    check('flux',max(abs(j+rev).max(),abs(j-P*(ci-ce)).max(),max(0,-j.min()))/abs(j).max(),1e-11)
    def rates(v):
        net=g*(v[a]-v[z])
        return np.array([P*h*sum(v[a]-net*h/(2*D))/96,P*h*sum(v[z]+net*h/(2*D))/48])
    check('rates',abs(rates(expm_multiply(L,np.ones(len(x))))/[P/8,P/4]-1).max(),1e-8,'relative')
    bug=grid(2,P*.05,D,h)[0][a,z].A1*h
    wrong=bug/(1-h*bug/D)
    check('step_bug_rejected',int(max(abs(wrong/P-1))<=1e-8),0)
    closed=grid(0,0,D,h)[0]
    v=expm_multiply(40*closed,((x>0)&inside).astype(float))
    check('sealed',abs(v[~inside]).max(),1e-10)
    check('closed',abs(v[inside&(x<0)]).max(),1e-10)
    err=[abs(grid(2,p,D,h)[0][a,z].A1*h*h/D-1).max() for p in [10,1e4,1e12]]
    check('continuous',err[-1] if np.all(np.diff(err)<0) else 1,1e-10)
    save('depletion',depletion(P,D,.125).tolist())

def independent(check,save):
    h=.03125
    D=1.5
    import scipy.sparse as sp
    n=round(12/h)
    U=sp.diags([np.ones(n-1),-np.ones(n-1)],[0,1],shape=(n-1,n))
    m=np.cos((np.arange(n)+.5)*np.pi/n)
    check('interval',max(abs(expm_multiply(-t*D/h**2*(U.T@U),m)-m*np.exp(-t*D*(np.pi/12)**2)).max() for t in [1,4,10]),1e-4)
    s=cosine(2,3,D,40)
    check('basis',abs(cosine(2,3,D,28)-s),1e-6)
    check('rectangle',abs(echo((8,0,D),(2,'x',3),.0625,.025)-s),5e-5)
    case=cases[1]
    ch=('A','y',3)
    f=echo(case,ch,h,.025)
    check('polarity',abs(echo(case,ch,h,.025,sign=-1)-f.conjugate()),1e-8)
    check('weak',abs(f-fem_y(.04,D,'A',3,h,.025)),1e-4)
    check('reference_y',abs(f-truth(case,ch,h,.025)),1e-4)
    save('cross',[s.real,f.real,f.imag])

def refinement(check,save):
    for i in range(2):
        def seq(mode,steps):
            out=np.array([job((mode,i,h,dt))['s'] for h,dt in steps])
            return np.column_stack([out,out[:,0]-out[:,1]])
        for mode in ['fv','y','ref']:
            for kind in ['space','time']:
                if mode=='ref' and kind=='space': continue
                steps=[(h,.05) for h in [.5,.25,.125,.0625,.03125]] if kind=='space' else [(.125,t) for t in [.2,.1,.05]]
                vals=seq(mode,steps)
                name=f'{mode}_{i}_{kind}'
                save(name,vals.tolist())
                diff=abs(np.diff(vals,axis=0))
                check(name+'_fall',int(np.any((diff[-1]>=diff[-2])&(diff[-1]>1e-11))),0)
                check(name+'_echo',max(diff[-1,:3]),C['limits'][0])
                check(name+'_pair',diff[-1,-1],C['limits'][1])
        check('integrators'+str(i),max(abs(seq('fv',[(.125,.05)])[0]-seq('ref',[(.125,.05)])[0])),1e-4)
    check('corner',abs(job(('corner',0,.015625,.05))['s'][0]-job(('fv',0,.03125,.05))['s'][0]),C['limits'][0])

def decoding(check,save):
    axes=[[0,1]]*3
    data=np.array(list(product(*axes)),float)
    L=Library(axes,data.reshape(2,2,2,3))
    draws=rng('verify','linear').uniform(.1,.9,(128,3))
    for sd in [0,.0025]:
        errors=[abs(L.fit(y+sd*rng('verify',i).normal(size=3),.0025)['par']-y) for i,y in enumerate(draws)]
        check('synthetic'+str(sd),np.median(errors) if sd else np.max(errors),.01 if sd else 1e-6)
    flat=data.copy()
    flat[:,1]=0
    a=Library(axes,flat.reshape(2,2,2,3)).fit([.3,0,.7],.0025)
    check('tie',max(int(not a['ambiguous']),abs(a['delta']),abs(a['equivalent'][1]-1)),1e-8)
    axes=[[1,3],[0,.02],[1,1.5,2]]
    def tiny(w,p,d):
        return [*solve((w,p,d),[2],.5,.2,b=1),echo((w,p,d),(2,'y',3),.5,.2).real,echo((w,p,d),('B','y',1),.5,.2).real]
    S=np.array([tiny(*v) for v in product(*axes)]).reshape(2,2,3,3)
    interp=RegularGridInterpolator(axes,S)
    lib=Library(axes,S)
    for d in axes[2]:
        y=np.array(tiny(2,.01,d))
        check('nodes'+str(d),max(abs(interp([[1,0,d]])[0]-S[0,0,axes[2].index(d)])),1e-12)
        save('bias'+str(d),(interp([[2,.01,d]])[0]-y).tolist())
        result=lib.fit(y,.0025)
        independent=differential_evolution(lambda x:np.sum(((interp(x)-y)/.0025)**2),[(1,3),(0,.02),(1,2)],tol=1e-10,atol=1e-10,seed=rng('verify','de',d))
        check('physical'+str(d),abs(independent.fun-result['chi']),1e-4,'chi2')
    ch=(2,'y',3)
    check('rerun',abs(echo(cases[0],ch,.25,.1)-echo(cases[0],ch,.25,.1)),1e-10)
    def keys(order):
        return {i:observations(np.zeros(20),'verify',0,.0025,i)['AB'].tolist() for i in order}
    check('order',int(keys(range(8))!=keys(reversed(range(8)))),0)
