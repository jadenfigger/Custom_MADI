from mobility import *
from scipy.spatial.distance import cdist
S,t=load()
# dominant anchor i with one outlier j replaced by k. First = .95i+.05j.
for key in ['middle','local']:
    a=dom(key)
    for tv in [.05,.1,.15]:
        # prune exactly by checking a subset first
        cols=np.arange(0,len(t),251)
        x,y=S[a,0]/scale,S[a,2]/scale
        first=D.S[a,D.kidx(60),1]
        second=D.S[a,D.kidx(70),1]
        cand=[]
        for l,i in enumerate(a):
            step=(1-tv)*(y[l]-x[l])
            d=cdist(step[cols]+tv*y[:,cols],tv*x[:,cols],'chebyshev')
            ok=((1-tv)*second[l]+tv*second>=.115)&((1-tv)*first[l]+tv*first>=.115)
            ok2=(1-tv)*first[l]+tv*first>=.115
            d[~ok,:]=np.inf;d[:,~ok2]=np.inf
            h,k=np.where(d<6)
            cand.extend(zip(d[h,k],np.full(len(h),l),h,k))
        best=6.
        for bound,i,j,k in sorted(cand):
            if bound>=best:break
            gap=(1-tv)*(y[i]-x[i])+tv*(y[j]-x[k])
            if abs(gap).max()<best:
                best=abs(gap).max();ids=a[[i,j,k]]
        if best==6:print(key,tv,'>=6');continue
        print(key,tv,best,ids)
        pd.DataFrame(dict(id=ids,V=D.V_nom[ids],vi=D.vi[ids],u=[1-tv,tv,0],v=[1-tv,0,tv])).to_csv(here/f'pair{key}{tv}.csv',index=False)
