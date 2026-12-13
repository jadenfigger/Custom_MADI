from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from test_rules import c,D,np,pd
from scipy.optimize import linprog
z=np.load(c.LIB_ORIG)
ok=(z['vis']>=.4)&(z['vis']<=.99)&~z['is_free_water']
ids=np.flatnonzero(ok)
geo=np.c_[z['nominal_rhos'][ok],z['nominal_Vs'][ok]]
g,inv=np.unique(geo,axis=0,return_inverse=True)
entry=ids[np.lexsort((z['kios'][ok],inv.ravel()))].reshape(-1,51)
for field in ['kios','nominal_Vs','nominal_rhos']:
    np.testing.assert_array_equal(z[field][entry],c.source_member(field)[entry])
rates=[60,65,70]
def subset():
    E=c.source_member('ensemble_means_subset')[entry[:,[D.kidx(k) for k in rates]]].astype(float)
    delta,Delta,bs=[c.source_member('ensemble_subset_'+s) for s in ['pair_deltas','pair_Deltas','b_values']]
    tab=pd.DataFrame([(d,t,b) for d,t in zip(delta,Delta) for b in bs],columns=['delta','Delta','b'])
    tab['G']=np.sqrt(tab.b*1e6/(tab.delta**2*(tab.Delta-tab.delta/3)*1e-9))/267.522e3
    return E,tab
def dense():
    ds,ts=[c.source_member(q) for q in ['pair_deltas','pair_Deltas']]
    tab=pd.DataFrame([(d,t,b) for d,t in zip(ds,ts) for b in np.arange(0,12001,500)],columns=['delta','Delta','b'])
    tab['G']=np.sqrt(tab.b*1e6/(tab.delta**2*(tab.Delta-tab.delta/3)*1e-9))/267.522e3
    return c.source_member('vectors'),tab
windows={'local':(1.1,4,.5,.9),'small':(.4,1,.4,.9),'middle':(.4,4,.4,.9),'wide':(.04,100,.4,.99),'adverse':(.94,.96,.4,.99),'tight':(1.7,2.5,.6,.8)}
def dom(key):
    a,b,l,h=windows[key]
    return np.flatnonzero((D.vi>=l)&(D.vi<=h)&(D.V_nom>=a)&(D.V_nom<=b))
scale=.005/4/np.sqrt(3)
def separate(x,y):
    # min max absolute difference, dual signed weights from paired inequalities
    n,m=len(x),len(y)
    M=np.c_[x.T,-y.T]/scale
    lp=linprog(np.r_[np.zeros(n+m),1],A_ub=np.c_[np.r_[M,-M],-np.ones(2*len(M))],b_ub=np.zeros(2*len(M)),A_eq=[np.r_[np.ones(n),np.zeros(m+1)],np.r_[np.zeros(n),np.ones(m),0]],b_eq=[1,1])
    assert lp.success,lp.message
    q=lp.ineqlin.marginals
    w=q[len(M):]-q[:len(M)]
    gap=((x@w).min()-(y@w).max())/scale
    assert abs(lp.fun-gap)<2e-5 and abs(w).sum()<1+1e-6
    return gap,w,lp.x[:n],lp.x[n:-1]
if __name__=='__main__':
    E,t=subset()
    v,F=dense()
    idx=F.reset_index().merge(t,on=['delta','Delta','b'])['index'].values
    np.testing.assert_allclose(E[:,:, :, :].mean(2)[::23],v[entry[::23][:,[D.kidx(k) for k in rates]]][:,:,idx],atol=2e-7)
    for dur in [55,80,110]:
        j=t.query('G<=300 and b>0 and delta+Delta<=@dur').index
        print(dur,len(j),t.loc[j].groupby('delta').b.max().to_dict())
        for key in ['local','small','middle','adverse','tight']:
            a=dom(key)
            s=E[a].mean(2)[:,:,j]
            gap,w,u,vv=separate(s[:,0],s[:,2])
            print(key,len(a),round(gap,3),[(tuple(t.loc[h,['delta','b']].astype(int)),round(float(k),2)) for h,k in zip(j,w) if abs(k)>.05])

