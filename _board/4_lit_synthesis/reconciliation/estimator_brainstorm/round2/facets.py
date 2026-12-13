from paired import *
from itertools import combinations
def corners(a,dv,dl):
    Z=np.c_[D.vi[a],np.log(D.V_nom[a])]
    tri=Delaunay(Z).simplices
    tri=tri[(np.ptp(Z[tri][:,:,0],axis=1)<.14)&(np.ptp(Z[tri][:,:,1],axis=1)<.16)]
    base=np.array([[-1,0],[0,-1],[1,1]])
    r=np.r_[np.c_[base,base*0],np.c_[base*0,base]]
    b=np.r_[0,0,1,0,0,1,dv,dl,dv,dl]
    comb=np.array(list(combinations(range(10),4)))
    out=[]
    for ids in tri:
        M=(Z[ids[1:]]-Z[ids[0]]).T
        G=np.r_[r,np.c_[M,-M],np.c_[-M,M]]
        ii=comb[abs(np.linalg.det(G[comb]))>1e-10]
        vals=np.linalg.solve(G[ii],b[ii][:,:,None])[:,:,0]
        vals=vals[(vals@G.T<=b+1e-9).all(axis=1)]
        for x in vals:
            out.append([*ids,1-x[0]-x[1],x[0],x[1],1-x[2]-x[3],x[2],x[3]])
    o=np.array(out)
    return o[:,:3].astype(int),o[:,3:6],o[:,6:]
def checks(x,a,dv,dl):
    i,u,v=corners(a,dv,dl)
    st,nu=domain(x,a,dv,dl)
    L=np.einsum('ij,ijab->iab',u,x[a][i]);R=np.einsum('ij,ijab->iab',v,x[a][i])
    return np.r_[st,L[:,0]-R[:,2]],np.r_[nu,(L-R).reshape(-1,x.shape[-1])]
if __name__=='__main__':
    E,t=subset()
    a=dom('middle')
    j=t.query('G<=300 and b>0 and delta+Delta<=57').index.to_numpy()
    A=E[:,:,:20].mean(2)[:,:,j];B=E[:,:,20:].mean(2)[:,:,j]
    rec=[]
    se=np.sqrt(2)*scale
    for dv in [.0025,.005,.01]:
        dl=2.5*dv
        st,nu=checks(A,a,dv,dl);s2,n2=checks(B,a,dv,dl)
        for ii,h in enumerate(j):
            lower=st[:,ii].min();upper=abs(nu[:,ii]).max()
            limit=s2[:,ii].min();worst=abs(n2[:,ii]).max()
            for drift in [0,.0005]:
                cut=upper+se*norm.ppf(.975)+drift
                rec.append([dv,h,drift,cut,lower,upper,limit,worst,norm.cdf((limit-drift-cut)/se),norm.cdf((worst+drift-cut)/se)+norm.cdf((-worst-drift-cut)/se),lower-upper])
    df=pd.DataFrame(rec,columns='dv shell drift cut stepA nullA stepB nullB power false gap'.split())
    print(df.loc[df.groupby(['dv','drift']).gap.idxmax()].to_string(index=False))
    print(df.query('shell==101').to_string(index=False))
    df.to_csv(here/'facets.csv',index=False)
