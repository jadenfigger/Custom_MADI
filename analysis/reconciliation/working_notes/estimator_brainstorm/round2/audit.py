from mobility import *
from scipy.stats import norm
def audit(name,S,t,E,tab):
    df=pd.read_csv(here/(name+'.csv'))
    a=df.id.to_numpy()
    u,v=df.u.to_numpy(),df.v.to_numpy()
    for wt in u,v:
        assert min(wt)>=-1e-10 and abs(wt.sum()-1)<1e-9
    gap=u@S[a,2]-v@S[a,0]
    M=D.S[a]
    nine=[1,3,4,6,7,12,15,18,19]
    one=u@M[:,D.kidx(60)]
    two=u@M[:,D.kidx(70)]
    other=v@M[:,D.kidx(60)]
    r=two-other
    h=abs(gap).argmax()
    f=np.einsum('i,ijk->jk',u,E[a,2])-np.einsum('i,ijk->jk',v,E[a,0])
    valid=tab.query('G<=300 and b>0').index.to_numpy()
    f=f[:,valid]/scale
    idx=t.reset_index().merge(tab.loc[valid],on=['delta','Delta','b'])['index'].values
    assert np.max(abs(gap[idx]/scale-f.mean(0)))<.0001
    agg=[name,abs(v-u).sum()/2,(v-u)@D.vi[a],(v-u)@np.log(D.V_nom[a]),one[1],two[1],other[1],abs(gap[h])/scale,norm.cdf(abs(gap[h])/scale-norm.ppf(.95)),abs(r[nine]).max()/scale,np.linalg.norm(r[nine]/(.00125*np.sqrt(64/np.array([32,64,64,64,64,32,64,64,64])))),abs(f.mean(0)).max(),abs(f[:20].mean(0)).max(),abs(f[20:].mean(0)).max()]
    print(name,np.round(agg[1:],4),t.loc[h].to_list())
    return agg
if __name__=='__main__':
    S,t=load();E,tab=subset()
    names=['middle200_0.05','local200_0.1','middle200_0.1','local200_0.2']
    names+=['pairmiddle0.15','pairmiddle0.05','pairlocal0.15']
    pd.DataFrame([audit(name,S,t,E,tab) for name in names],columns='name TV dvi dlogV first second rival dmax power_max max9 d9 sub subA subB'.split()).to_csv(here/'audit.csv',index=False)

