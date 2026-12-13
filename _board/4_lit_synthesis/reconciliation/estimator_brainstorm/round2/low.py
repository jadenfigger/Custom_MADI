from paired import *
from allocation import load
def calc(S,T,n,a,dv,dl,cut=None):
    st,nu=domain(S,a,dv,dl)
    s2,n2=domain(T,a,dv,dl)
    se=.005/4*np.sqrt(2*64/n)
    if cut is None:cut=abs(nu).max()+norm.ppf(.975)*se
    z=norm.ppf(.975)+norm.ppf(.80)
    budget=(s2.min()-abs(n2).max()-z*se)/2
    return [cut,s2.min(),abs(n2).max(),norm.cdf((s2.min()-cut)/se),norm.cdf((abs(n2).max()-cut)/se)+norm.cdf((-abs(n2).max()-cut)/se),budget]
if __name__=='__main__':
    E,t=subset()
    S,T=load()
    a=dom('middle');rec=[]
    for tag,d,b in [('19',8,19),('49',8,49),('40',15,40),('15',5,15)]:
        for level in [500,1000,1500]:
            j=T.query('delta==@d and Delta==@b and b==@level').index[0]
            x=S[:,:,j:j+1]
            for dv in [0,.0025,.005,.01]:
                rec.append([tag,level,dv,*calc(x,x,192,a,dv,dv*2.5)])
    df=pd.DataFrame(rec,columns='Delta b dv cut step null power false budget'.split())
    df.to_csv(here/'low.csv',index=False);print(df.query('dv==.005').round(6))
    A=E[:,:,:20,101:102].mean(2);B=E[:,:,20:,101:102].mean(2)
    x=calc(A,B,192,a,.005,.0125)
    print('base',x)
    print('signal',B[a].min(),B[a].max())
    for key in ['middle','wide','small','adverse','local']:
        print(key,calc(A,B,192,dom(key),.005,.0125,x[0]))
    # fixed offset in second, choose adverse side of null (both orientations present)
    for h in [0,.0005,.001,.002,.004]:
        se=.005/4*np.sqrt(2/3)
        print(h,norm.cdf((x[1]-x[0]-h)/se),norm.cdf((x[2]+h-x[0])/se)+norm.cdf((-x[2]-h-x[0])/se))
    # test fixed candidate with disjoint split rotations; labels not reselected
    rows=[]
    for i in range(4):
        H=E[:,:,:,101:102]
        test=np.arange(i*10,(i+1)*10);train=np.setdiff1d(np.arange(40),test)
        rows.append(calc(H[:,:,train].mean(2),H[:,:,test].mean(2),192,a,.005,.0125))
    print(np.array(rows))
    # gap using just packing and just size, controls; si bound assumes same nominal V when dl approaches zero
    for dv,dl in [(.005,1e-12),(.000001,.0125),(.005,.025),(.01,.0125)]:
        print(dv,dl,calc(A,B,192,a,dv,dl,x[0]))
