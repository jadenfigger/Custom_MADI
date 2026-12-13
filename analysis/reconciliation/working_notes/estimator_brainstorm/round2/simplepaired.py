from paired import *
if __name__=='__main__':
    E,t=subset()
    j=[3,4,31,35,59,79,103,111]
    A=E[:,:,:20].mean(2)[:,:,j]
    B=E[:,:,20:].mean(2)[:,:,j]
    out=[]
    for key in ['middle','local','small','adverse','wide']:
        a=dom(key)
        for dv,dl in [(0,0),(.01,.025),(.02,.05),(.04,.10),(.125,.16)]:
            st,nu=domain(A,a,dv,dl);s2,n2=domain(B,a,dv,dl)
            w=optimize(st,nu)
            for method,x,n in [('one',one(st,nu),one(st,nu)*192),('three',*(rounded(w) if abs(w).sum()>.01 else (w,w)))]:
                if abs(x).sum()<.01:continue
                cut,d,ptr,ftr=performance(st,nu,x,n)
                _,d2,pow2,err2=performance(s2,n2,x,n,cut)
                desc=' '.join('%s:%+.5f@%.2f'%(j[i],x[i],n[i]) for i in np.where(abs(x)>1e-7)[0])
                out.append([key,dv,dl,method,cut,d,ptr,ftr,d2,pow2,err2,desc])
    df=pd.DataFrame(out,columns='window dv dl method cut d train false_train d2 power false shells'.split())
    print(df.pivot(index=['window','dv'],columns='method',values=['power','false']).round(3).to_string())
    print(df.query("window=='middle' and method=='three'").to_string(index=False))
    df.to_csv(here/'simplepaired.csv',index=False)
