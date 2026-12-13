from stress import *
from scipy.stats import chi2
def segments(u,bank):
    # Project onto all within-row segments including singleton rows.
    pairs=[]
    for r in P.rows_and_edges(bank):
        g=r['geoms']
        pairs.extend(zip(g[:-1],g[1:]) if len(g)>1 else [(g[0],g[0])])
    i,j=np.array(pairs).T
    L=bank.S[:,:,p.cols].transpose(1,0,2)/sd
    left,right=L[:,i],L[:,j]
    def project(a,b,f):
        h=cdist(a,b,'sqeuclidean')
        t=np.clip((h+f-cdist(a,b+delta,'sqeuclidean'))/(2*np.maximum(f,1e-30)),0,1)
        return h-f*t*t-2*t*np.maximum(0,(h+f-cdist(a,b+delta,'sqeuclidean'))/2-f)
    us=u.reshape(-1,u.shape[2],4)/sd
    ds=[]
    delta=(right-left).reshape(-1,4)
    f=(delta**2).sum(1)
    for a in us:
        m=a.mean(0)
        r=np.linalg.norm(a-m,axis=1).max()
        delta=(right-left).reshape(-1,4)
        dist=np.sqrt(project(m[None],left.reshape(-1,4),f).clip(0)).reshape(51,-1)
        k,h=np.nonzero(dist<=dist.min(1,keepdims=True)+2*r+1e-7)
        delta=right[k,h]-left[k,h]
        d=project(a,left[k,h],(delta**2).sum(1))
        ds.append(np.minimum.reduceat(d,np.searchsorted(k,np.arange(51)),axis=1))
    return np.array(ds).reshape(D.G,3,-1,51)
def evidence(d,t):
    vals=[]
    for i in range(0,len(t),100):
        a,b=pair(d,t.iloc[i:i+100])
        def loss(x,y):return (np.minimum.accumulate(x,axis=-1)+y).min(-1)
        x,z=loss(a,b),loss(b,a)
        ix=[D.kidx(k) for k in N.LABELS]
        A,B=a[...,ix],b[...,ix]
        plus,minus=A[...,0]+B[...,2],A[...,2]+B[...,0]
        null=(A+B).min(-1)
        q=chi2.ppf(.95,8)
        vals.append(np.stack([z-x,np.sign(minus-plus)*np.maximum(0,np.minimum(null,np.maximum(plus,minus))-np.minimum(plus,minus)),(x<=q).astype(float)-(z<=q).astype(float),(np.minimum(x,z)>q).astype(float)],-1))
    return dict(zip(['profile','endpoints','strict','empty'],np.concatenate(vals).transpose(2,0,1)))
if __name__=='__main__':
    for bank,tag in [(D,'seg'),(c.load_dictionary(c.LIB_REF),'fine')]:
        cuts=None
        for name,u in [('node',y),('move',y+shift[:,:,None]),('bias',y*(1+np.array([.01,0,0,0])))]:
            d=segments(u,bank)
            res=evidence(d,cases)
            if cuts is None:
                a,b=pair(u[...,0],cases)
                cuts={k:cal(cases,g,np.minimum(a,b)>=np.exp(-2.25)) for k,g in res.items()}
                cuts.update(strict=0,empty=0)
            report(tag+name,u,res.items(),locked=cuts)
