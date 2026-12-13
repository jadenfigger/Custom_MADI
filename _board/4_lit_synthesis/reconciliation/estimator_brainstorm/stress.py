from test_rules import *
from scipy.spatial.distance import cdist
# 40 paired draws; move every node linearly in signal space inward,
# half an edge at either end, keeping order and a common displacement across rates.
y=Y[:,:,np.r_[0:20,100:120]].copy()
S=D.S[:,[D.kidx(k) for k in N.LABELS]][:,:,p.cols]
shift=np.zeros_like(S)
for r in rows:
    g=r['geoms']
    if len(g)<2:continue
    a=np.linspace(.5,-.5,len(g))
    shift[g]=abs(a[:,None,None])*(S[g[np.arange(len(g))+np.sign(a).astype(int)]]-S[g])
def fast(y,bank):
    # exact rate-wise profiling. Keep all nodes that can win for any
    # draw by triangle inequality around each block centre. Also retain
    # all atoms within 12 whitened units beyond the closest atom.
    results=[]
    L=bank.S[:,:,p.cols].transpose(1,0,2)/sd
    for a in y.reshape(-1,y.shape[2],4)/sd:
        m=a.mean(0)
        radius=np.linalg.norm(a-m,axis=1).max()
        dist=np.linalg.norm(L-m,axis=2)
        keep=dist<=np.maximum(dist.min(1,keepdims=True),dist.min()+12)+2*radius
        k,j=np.nonzero(keep)
        ds=cdist(a,L[k,j],'sqeuclidean')
        start=np.searchsorted(k,np.arange(51))
        d=np.minimum.reduceat(ds,start,axis=1)
        w=np.add.reduceat(np.exp((d.min(1,keepdims=True)-ds)/2)*bank.q[j,k],start,axis=1)
        results.append((d,w/w.sum(1,keepdims=True)))
    return [np.array(x).reshape(D.G,3,-1,51) for x in zip(*results)]
if __name__=='__main__':
    cuts=None
    for name,u in [('subset',y),('shift',y+shift[:,:,None]),('bias',y*(1+np.array([.01,0,0,0])))]:
        d,w=fast(u,D)
        res=list(scores(d,w,cases))
        if cuts is None:
            a,b=pair(u[...,0],cases)
            gate=np.minimum(a,b)>=np.exp(-2.25)
            extra={k+'Gate':cal(cases,g,gate) for k,g in res}
            cuts={k:cal(cases,g) for k,g in res}|extra
        report(name,u,res+[(k+'Gate',g) for k,g in res],locked=cuts)

