from score import *
from scipy.stats import norm
from scipy.special import ndtr
def margin(sig,op,N,x):
    return 2*sig*np.sqrt(x/N)+2*op*x/N
def predict(s,w,N,cut):
    step,null,sig,op=evaluate(s,w,True)
    return [step,null,sig,cost(step,null,sig,op),cut-null-margin(sig,op,N,np.log(40)),step-cut-margin(sig,op,N,np.log(5))]
def challenge(x):
    i,j=np.triu_indices(len(x),1)
    mid=(x[i]+x[j])/2
    return np.concatenate([x,mid])
def near(x,a):
    i,j=np.triu_indices(len(x),1)
    ix=(abs(np.log(D.V_nom[a[i]]/D.V_nom[a[j]]))<=.16)&(abs(D.vi[a[i]]-D.vi[a[j]])<.125)
    return np.concatenate([x,((x[i]+x[j])/2)[ix]])
def simu(s,w,N,cut,seed):
    # Homogeneous worst-mean comparisons, exact Gaussian noise using independent chi-square residual
    rng=np.random.default_rng(seed)
    f,L,Q=feat(s.reshape(-1,s.shape[-1]))
    B=Q@w
    ev,V=np.linalg.eigh(B)
    vals=(f@w).reshape(-1,3)
    h=vals.argmin(0);l=vals.argmax(0)
    a=np.ptp(vals,axis=0).argmax()
    def obs(i):
        z=rng.standard_normal((20000,len(ev)))
        xi=rng.chisquare(N-1,z.shape)
        return f[i]@w+(z@V.T@(L[i]@w))/np.sqrt(N)+(z*z+xi-N)@ev/N
    up=obs(3*h[2]+2)-obs(3*l[0]);nul=obs(3*l[a]+a)-obs(3*h[a]+a)
    return np.mean(up>cut),np.mean(abs(nul)>cut)
if __name__=='__main__':
    E,t=subset()
    j=[3,4,31,35,59,79,103,111]
    print(t.loc[j])
    a=dom('small')
    s=E[a][:,:,:,j]/(.005*np.sqrt(64/24))
    A,B,C=[x.mean(2) for x in np.split(s,[10,20],axis=2)]
    w=design(A,True)
    np.savetxt(here/'q10.txt',w)
    step,null,sig,op=evaluate(B,w,True)
    N=1024
    cut=(null+margin(sig,op,N,np.log(40))+step-margin(sig,op,N,np.log(5)))/2
    print('cut',cut)
    rec=[]
    for name,x in [('design',A),('cal',B),('check',C),('neighbor',near(C,a)),('mixture',challenge(C)),('scale',C*1.01),('shell',C*(1+np.eye(8)[0]*.01)),('outside',E[dom('local')][:,:,20:,j].mean(2)/(.005*np.sqrt(64/24)))]:
        rec.append([name,*predict(x,w,N,cut),*simu(x,w,N,cut,101)])
    df=pd.DataFrame(rec,columns='case step null sigma sufficient safety_margin power_margin MC_correct MC_false'.split())
    print(df.round(5).to_string(index=False));df.to_csv(here/'testq.csv',index=False)
