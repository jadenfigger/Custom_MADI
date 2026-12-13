from allocation import *
def bounded(S,a,j,tv,features=None,tolerance=None,floor=.115):
    # common c of mass 1-tv, separate replacements v,u each of mass tv
    n=len(a)
    x,y=S[a,0],S[a,2]
    B=np.vstack([x-y,x,-y])/scale
    eq=np.c_[np.repeat(np.eye(3),n,axis=1),np.zeros(3)]
    extra=[];b=[]
    if features is not None:
        H=features[a].T
        M=np.c_[H*0,H,-H,np.zeros(len(H))]
        extra.extend(np.r_[M,-M]);b.extend(np.tile(tolerance,2))
    if floor is not None:
        for i,k in [(1,0),(2,0),(2,2)]:
            f=np.zeros(3*n+1);f[:n]=f[i*n:i*n+n]=-D.S[a,D.kidx(rates[k]),1]
            extra.append(f);b.append(-floor)
    cuts=list(j[::max(1,len(j)//15)])
    for it in range(150):
        m=B[:,cuts].T
        aub=np.c_[np.r_[m,-m],-np.ones(len(m)*2)]
        if extra:aub=np.vstack([aub,extra])
        lp=linprog(np.r_[np.zeros(3*n),1],A_ub=aub,b_ub=np.r_[np.zeros(len(m)*2),b],A_eq=eq,b_eq=[1-tv,tv,tv])
        if not lp.success:raise ValueError(lp.message)
        h,v,u=lp.x[:-1].reshape(3,n)
        v=v+h;u=u+h
        gap=(v@x-u@y)/scale
        upper=abs(gap[j]).max()
        if upper<=lp.fun+2e-6:
            w=np.zeros(S.shape[-1])
            q=lp.ineqlin.marginals[:2*len(cuts)]
            w[cuts]=q[len(cuts):]-q[:len(cuts)]
            assert abs(w).sum()<1+1e-6 and abs(u-v).sum()/2<=tv+1e-6
            return upper,w,u,v
        cuts.extend([k for k in j[np.argsort(-abs(gap[j]))[:5]] if k not in cuts and abs(gap[k])>lp.fun+1e-7])
    raise ValueError('no convergence')
if __name__=='__main__':
    S,t=load()
    rec=[]
    for key in ['local','middle','tight','small','adverse']:
        a=dom(key)
        for dur in [57,200]:
            j=t.query('delta+Delta<=@dur').index.to_numpy()
            for tv in [0,.025,.05,.10,.15,.20,.30,.5,1]:
                d,w,u,v=bounded(S,a,j,tv)
                rec.append([key,dur,tv,'none',d])
                if tv in [.05,.1,.15,.2,.3] and key in ['local','middle']:
                    pd.DataFrame(dict(id=a,V=D.V_nom[a],vi=D.vi[a],u=u,v=v)).to_csv(here/f'{key}{dur}_{tv}.csv',index=False)
            if key in ['local','middle']:
                for fields in ['pack','vol','both','moments']:
                    g,l=D.vi,np.log(D.V_nom)
                    features={'pack':g[:,None],'vol':l[:,None],'both':np.c_[g,l],'moments':np.c_[g,l,g*g,l*l,l*g]}[fields]
                    d,w,u,v=bounded(S,a,j,1,features,np.zeros(features.shape[1]))
                    rec.append([key,dur,1,fields,d])
    df=pd.DataFrame(rec,columns='window duration tv constraint gap'.split())
    print(df.pivot(index=['constraint','tv'],columns=['window','duration'],values='gap').round(3).to_string())
    df.to_csv(here/'mobility.csv',index=False)
