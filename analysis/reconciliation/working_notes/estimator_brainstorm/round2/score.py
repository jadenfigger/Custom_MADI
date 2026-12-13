from search import *
from scipy.stats import norm
def feat(x,quad=True):
    m=x.shape[-1]
    # standardized coordinates in units of 20 thermal SD
    z=x/20
    i,j=np.triu_indices(m)
    if not quad:i,j=i[:0],j[:0]
    f=np.c_[z,z[:,i]*z[:,j]]
    L=np.zeros((len(f),m,f.shape[1]))
    L[:,:,:m]=np.eye(m)/20
    for a,(h,k) in enumerate(zip(i,j),m):
        L[:,h,a]+=z[:,k]/20
        L[:,k,a]+=z[:,h]/20
    Q=np.zeros((m,m,f.shape[1]))
    for a,(h,k) in enumerate(zip(i,j),m):
        Q[h,k,a]+=.5/400;Q[k,h,a]+=.5/400
    return f,L,Q
def design(s,quad):
    # maximize min step gap minus maximum null width, scaled to worst SD 1
    x=s.reshape(-1,s.shape[-1]);f,L,Q=feat(x,quad)
    n=f.shape[1]
    rows=[]
    for i in range(3):
        # min[k] <= f @ w <= max[k], each width <= R
        H=np.zeros((len(f[i::3]),n+7))
        H[:,:n]=f[i::3];H[:,n+2*i+1]=-1
        rows.append(H.copy());H[:,n+2*i+1]=0;H[:,n+2*i]=-1
        rows.append(-H)
        r=np.zeros(n+7);r[n+2*i:n+2*i+2]=[-1,1];r[-1]=-1;rows.append(r[None])
    A=np.vstack(rows)
    obj=np.zeros(n+7);obj[n+1]=1;obj[n+4]=-1;obj[-1]=1
    G=L.transpose(0,2,1)@L+2*Q.reshape(-1,n).T@Q.reshape(-1,n)
    # inner accuracy not required for validity. Certify by direct recomputation.
    cut=np.linalg.cholesky(G.mean(0)).T
    cut=np.r_[cut,-cut]
    for it in range(60):
        sol=linprog(obj,A_ub=np.vstack([A,np.pad(cut,((0,0),(0,7)))]),b_ub=np.r_[np.zeros(len(A)),np.ones(len(cut))],bounds=(None,None))
        assert sol.success,sol.message
        w=sol.x[:n]
        if -sol.fun<1e-7:return np.zeros(n)
        g=G@w
        sd=np.sqrt(g@w)
        if sd.max()<1.002:break
        ix=np.argsort(-sd)[:6]
        cut=np.vstack([cut,g[ix]/sd[ix,None]])
    return w/sd.max()
def evaluate(s,w,quad):
    f,L,Q=feat(s.reshape(-1,s.shape[-1]),quad)
    u=(f@w).reshape(-1,3)
    B=Q@w
    sigma=np.sqrt(((L@w)**2).sum(1).max()+2*(B**2).sum())
    op=np.linalg.norm(B,2)
    step=u[:,2].min()-u[:,0].max()
    null=np.ptp(u,axis=0).max()
    return step,null,sigma,op
def cost(step,null,sig,op):
    # each sample has N fixed means; difference of two independent sample averages
    if step<=null+1e-7:return np.inf
    lo=np.log(40);hi=np.log(5)
    a=2*sig*(np.sqrt(lo)+np.sqrt(hi));b=2*op*(lo+hi)
    return np.ceil(((a+np.sqrt(a*a+4*b*(step-null)))/(2*(step-null)))**2)
def getdata():
    nine=[1,3,4,6,7,12,15,18,19]
    for cols in [[1,12,15,18],nine]:
        sd=.005*np.sqrt(64/np.array([32 if j in [1,12] else 64 for j in cols]))
        S=D.S[:,[D.kidx(k) for k in rates]][:,:,cols]/sd
        yield str(len(cols)),S,S
    E,t=subset()
    ix=[3,4,31,35,59,79,103,111]
    s=E[:,:,:,ix]/(.005*np.sqrt(64/24))
    yield 'eight',s[:,:,:20].mean(2),s[:,:,20:].mean(2)
if __name__=='__main__':
    records=[]
    for tag,A,B in getdata():
        for key in ['tight','local','small','middle','adverse']:
            a=dom(key)
            for quad in [False,True]:
                w=design(A[a],quad)
                step,null,sig,op=evaluate(A[a],w,quad)
                s2,n2,g2,o2=evaluate(B[a],w,quad)
                rec=[tag,key,quad,step,null,cost(step,null,sig,op),s2,n2,cost(s2,n2,g2,o2)]
                print(tag,key,quad,np.round(rec[3:],4),flush=True)
                records.append(rec)
                if step>null:np.savetxt(here/f'score{tag}{key}{int(quad)}.txt',w)
    pd.DataFrame(records,columns='bank window quadratic step null N step2 null2 N2'.split()).to_csv(here/'scores.csv',index=False)
