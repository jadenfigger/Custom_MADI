from replay import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
def getbank(S):
    t=cases.query("family=='EVAL'")
    groups=[]
    names=[]
    for key,r in t.groupby('stratum'):
        m=np.c_[S[r.g1,(r.k1.astype(int)-60)//5],S[r.g2,(r.k2.astype(int)-60)//5]]
        groups.append((m,r.w.to_numpy()/r.w.sum()))
        names.append(key)
    return groups,names
def sample(groups,n,seed):
    # Equal draws within each stratum with iid case index and noise.
    rng=np.random.default_rng(seed)
    x=np.vstack([m[rng.choice(len(w),n,p=w)] for m,w in groups])+rng.normal(size=(15*n,8))
    density=[]
    for m,w in groups:
        density.append(np.concatenate([logsumexp(np.log(w)-.5*cdist(y,m,'sqeuclidean'),axis=1) for y in np.array_split(x,len(x)//500)]))
    f=np.array(density).T
    return np.exp(f-logsumexp(f,axis=1,keepdims=True))*15
def scores(d,w):
    return np.c_[d[:,9:12]@w[:3],d[:,12:]@w[3:6]]-(d[:,:9]@w[6:])[:,None]
def fit(d):
    def fun(w):
        a=scores(d,w)
        g=a.max(1)
        plus=(a[:,0]>0)&(a[:,0]>=a[:,1])
        minus=(a[:,1]>0)&~plus
        grad=np.r_[plus@d[:,9:12],minus@d[:,12:],-1.*(plus|minus)@d[:,:9]]/len(d)
        grad[6:]+=.05
        return np.maximum(g,0).mean()+.05*w[6:].sum(),grad
    x=np.r_[np.ones(6)/6,np.ones(9)/9]
    sol=minimize(fun,x,method='SLSQP',jac=True,bounds=[(0,1)]*6+[(0,20)]*9,constraints={'type':'eq','fun':lambda w:w[:6].sum()-1},options={'maxiter':80,'ftol':1e-8})
    w=sol.x.clip(0);w[:6]/=w[:6].sum()
    return w
def evaluate(d,w):
    h=scores(d,w)
    r=np.maximum(0,h.max(1))
    # E_q bound. Also compute unbiased integral via sampling from equal-step-only q.
    f=d[:,9:]@w[:6]
    ratio=np.divide(r,f,out=np.zeros_like(f),where=f>0).reshape(15,-1)[9:]
    expected=w[:6]@ratio.mean(1)+.05*w[6:].sum()
    pad=np.sqrt((w[:6]@w[:6])*np.log(6/.05)/(2*ratio.shape[1]))
    rates=np.where(h.max(1)>0,np.where(h[:,0]>h[:,1],1,-1),0).reshape(15,-1)
    return [expected,pad,expected+pad,(rates[:9]!=0).mean(1).max(),np.min(np.r_[(rates[9:12]==1).mean(1),(rates[12:]==-1).mean(1)])]
if __name__=='__main__':
    base=D.S[:,[D.kidx(k) for k in rates]][:,:,p.cols]
    low,high=[np.load(c.RESULTS/f'source_aux_{t}.npz')['grid'][entry[:,[D.kidx(k) for k in rates]]] for t in [19,49]]
    designs={'original':{},'short500':{0:low[:,:,1]},'long500':{1:high[:,:,1]},'both500':{0:low[:,:,1],1:high[:,:,1]},'short1000':{0:low[:,:,2]},'long1000':{1:high[:,:,2]}}
    rec=[]
    for name,repl in designs.items():
        S=base.copy()
        for k,v in repl.items():S[:,:,k]=v
        groups,names=getbank(S/sd)
        assert all(s.startswith('step+') for s in names[9:12]) and all(s.startswith('step-') for s in names[12:])
        w=fit(sample(groups,500,555))
        data=sample(groups,4000,979)
        values=evaluate(data,w)
        print(name,np.round(values,4),flush=True)
        rec.append([name,*values,*w])
    pd.DataFrame(rec,columns=['design','estimate','pad','upper','oracle_false','oracle_correct']+names[9:]+names[:9]).to_csv(here/'dual.csv',index=False)
