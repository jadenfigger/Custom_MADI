from paired import *
if __name__=='__main__':
    E,t=subset()
    idx=t.query("G<=300 and b>0 and delta+Delta<=57").index.to_numpy()
    A=E[:,:,:20].mean(2)[:,:,idx];B=E[:,:,20:].mean(2)[:,:,idx]
    a=dom('middle')
    rec=[]
    for dv in [.0025,.005,.01,.02]:
        st,nu=domain(A,a,dv,dv*2.5);s2,n2=domain(B,a,dv,dv*2.5)
        for r in [0,.1,.2,.3,.4,.5,.6,.7,.8,.9]:
            # two opposite-sign shells. screen worst with a subset, verify finalists.
            ix=np.arange(0,len(st),max(1,len(st)//100))
            iz=np.arange(0,len(nu),max(1,len(nu)//100))
            upper=np.min(st[ix,:,None]-r*st[ix,None,:],0)-np.max(abs(nu[iz,:,None]-r*nu[iz,None,:]),0)
            if r==0:upper[:,1:]=-np.inf
            else:np.fill_diagonal(upper,-np.inf)
            best=-np.inf
            for h,k in zip(*np.unravel_index(np.argsort(-upper.ravel()),upper.shape)):
                if upper[h,k]<=best:break
                score=(st[:,h]-r*st[:,k]).min()-abs(nu[:,h]-r*nu[:,k]).max()
                if score>best:
                    best=score;pair=h,k
            i,j=pair
            w=np.eye(len(idx))[i]-r*np.eye(len(idx))[j]
            N=np.zeros(len(idx))
            N[j]=32*max(int(r>0),round(6*r/(1+r)))
            N[i]=192-N[j]
            cut,d,ptr,ftr=performance(st,nu,w,N)
            _,d2,pow2,err2=performance(s2,n2,w,N,cut)
            rec.append([dv,idx[i],idx[j],r,N[i],cut,d,d2,pow2,err2])
    df=pd.DataFrame(rec,columns='dv main subtract ratio nmain cut d d2 power false'.split())
    print(df.loc[df.groupby('dv').d.idxmax()].to_string(index=False))
    print(df.query('ratio==0').to_string(index=False))
    df.to_csv(here/'two.csv',index=False)
