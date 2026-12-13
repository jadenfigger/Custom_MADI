from paired import *
if __name__=='__main__':
    E,t=subset()
    rec=[]
    for key in ['middle','local','small','adverse','wide']:
        a=dom(key)
        for h in [3,103]:
            A=E[:,:,:20,h:h+1].mean(2);B=E[:,:,20:,h:h+1].mean(2)
            for dv,dl in [(0,0),(.0025,0.00625),(.005,.0125),(.01,.025),(.02,.05)]:
                st,nu=domain(A,a,dv,dl);s2,n2=domain(B,a,dv,dl)
                for N in [32,192]:
                    w=np.ones(1);n=np.array([N])
                    cut,d,ptr,ftr=performance(st,nu,w,n)
                    _,d2,pow2,err2=performance(s2,n2,w,n,cut)
                    se=np.sqrt(2)*.005/4*np.sqrt(64/N)
                    budget=min(cut-abs(n2).max()-norm.ppf(.975)*se,s2.min()-cut-norm.ppf(.8)*se)
                    rec.append([key,h,dv,dl,N,cut,st.min(),abs(nu).max(),s2.min(),abs(n2).max(),pow2,err2,budget])
    df=pd.DataFrame(rec,columns='window shell dv dl N cut step1 null1 step2 null2 power false spare'.split())
    print(df.query("window=='middle'").round(6).to_string(index=False))
    df.to_csv(here/'lock.csv',index=False)
