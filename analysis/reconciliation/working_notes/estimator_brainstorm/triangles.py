from test_rules import *
from scipy.spatial import Delaunay
from scipy.optimize import nnls
# Lower-dimensional subsets of the convex mixture null family.
s=D.S[:,:,p.cols]/sd
tri=Delaunay(np.c_[np.log(D.V_nom),np.log(1-D.vi)]).simplices
tri=tri[(np.ptp(np.log(D.V_nom[tri]),axis=1)<.17)&(np.ptp(D.vi[tri],axis=1)<.23)]
def project(x,L):
    a,b,c=L[tri].transpose(1,0,2)
    u=b-a;v=c-a
    M=np.stack([u,v],axis=2)
    w=np.einsum('nij,nj->ni',np.linalg.pinv(M),x-a)
    q=a+u*w[:,0,None]+v*w[:,1,None]
    valid=(w.min(1)>=0)&(w.sum(1)<=1)
    options=[(np.linalg.norm(x-q,axis=1)+(~valid)*1e6,np.c_[1-w.sum(1),w])]
    for i,j in [(0,1),(1,2),(2,0)]:
        l=L[tri[:,i]]
        diff=L[tri[:,j]]-l
        t=(((x-l)*diff).sum(1)/(diff**2).sum(1)).clip(0,1)
        options.append((np.linalg.norm(x-l-diff*t[:,None],axis=1),(1-t[:,None])*np.eye(3)[i]+t[:,None]*np.eye(3)[j]))
    h,r=min((d.min(),n) for n,(d,_) in enumerate(options))
    j=options[r][0].argmin()
    if np.linalg.norm(x-L,axis=1).min()<h:
        j=np.linalg.norm(x-L,axis=1).argmin()
        return np.linalg.norm(x-L[j]),[j]*3,np.array([1.,0,0])
    return h,tri[j],options[r][1][j]
def calc():
    rec=[]
    for g in cases.query("family in ['EVAL','ADVERSE']").g1.unique():
        for k in [60,70]:
            x=s[g,D.kidx(k)]
            for m in N.LABELS:
                L=s[:,D.kidx(m)]
                h,j,v=project(x,L)
                assert np.isclose(h,np.linalg.norm(x-v@L[j]))
                rec.append((g,k,m,h,np.linalg.norm(x-L,axis=1).min(),*j,*v))
    tab=pd.DataFrame(rec,columns='g k m dist node i j l a b c'.split())
    tab.to_csv(out/'rivals.csv',index=False)
    t=cases.query("family in ['EVAL','ADVERSE'] and step==10").copy()
    t=t[np.minimum(D.S[t.g1,D.kidx(60),1],D.S[t.g2,D.kidx(70),1])>=np.exp(-2.25)]
    for field in ['node','dist']:
        a=tab.pivot(index=['g','k'],columns='m',values=field)
        d=np.hypot(a.loc[list(zip(t.g1,t.k1))].values,a.loc[list(zip(t.g2,t.k2))].values)
        t[field]=d.min(1)
        t[field+'k']=np.array(N.LABELS)[d.argmin(1)]
    t.to_csv(out/'triangles.csv',index=False)
    for key,u in t.groupby(['family','stratum']):
        print(key,*[np.average(u[f]>=A.D_CRIT,weights=u.w) for f in ['node','dist']],u.dist.median())
    print(t.query('g1==191 and g2==191')[['dist','distk','node']])
    print(tab.query('g==191'))
if __name__=='__main__':calc()
