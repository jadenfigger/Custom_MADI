from test_rules import *
from scipy.optimize import linprog
def run(cols,anchor,fac,vi,cap=1,floor=0):
    ids=np.where((D.vi<=cap)&(abs(np.log(D.V_nom/D.V_nom[anchor]))<=np.log(fac))&(abs(D.vi-D.vi[anchor])<=vi))[0]
    n=len(ids)
    x,y=[D.S[ids,D.kidx(k)][:,cols] for k in [60,70]]
    # step uses weights u both times. Null copies first sample then switches to v.
    # maximize common mass at a chosen anchor.
    a=(ids==anchor).astype(float)
    e=np.r_[np.c_[y.T*1000,-x.T*1000],np.r_[np.ones(n),np.zeros(n)][None],np.r_[np.zeros(n),np.ones(n)][None]]
    sol=linprog(np.r_[np.zeros(2*n),-1],A_eq=np.c_[e,np.zeros(len(e))],b_eq=np.r_[np.zeros(len(cols)),1,1],A_ub=[np.r_[-a,a*0,1],np.r_[a*0,-a,1],np.r_[-D.S[ids,D.kidx(70),1],a*0,0],np.r_[-D.S[ids,D.kidx(60),1],a*0,0]],b_ub=[0,0,-floor,-floor])
    if not sol.success:
        assert sol.status==2
        return
    u,v=sol.x[:-1].reshape(2,n)
    assert np.max(abs(u@y-v@x))<1e-8
    return -sol.fun,ids,u,v
if __name__=='__main__':
    t=pd.read_csv(out/'triangles.csv').query("stratum=='step+_same'")
    rec=[]
    for f,vi in [(1.5,.12),(2,.20),(4,.35),(2000,1)]:
        for g in t.g1:
            z=run(p.cols,g,f,vi)
            if z:
                val,i,u,v=z
                rec.append((f,g,val))
    tab=pd.DataFrame(rec,columns=['factor','anchor','mass'])
    print(tab.groupby('factor').mass.describe())
    if len(tab):
        for f,a in tab.groupby('factor'):
            g=int(a.loc[a.mass.idxmax(),'anchor'])
            val,i,u,v=run(p.cols,g,f,{1.5:.12,2:.2,4:.35,2000:1}[f])
            active=(u+v)>1e-10
            proof=pd.DataFrame(dict(id=i,V=D.V_nom[i],vi=D.vi[i],u=u,v=v))[active]
            print(f,g,proof.round(5))
            proof.to_csv(out/f'witness{f}.csv',index=False)
            for cols in [p.cols,c.protocol_by_name('SIX').cols,[1,3,4,6,7,12,15,18,19]]:
                x,y=[D.S[i,D.kidx(k)][:,cols] for k in [60,70]]
                print(u@x,u@y,np.max(abs(u@y-v@x)))
    tab.to_csv(out/'mixtures.csv',index=False)


