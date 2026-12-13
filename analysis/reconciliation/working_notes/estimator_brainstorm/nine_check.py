from mixture import *
nine=[1,3,4,6,7,12,15,18,19]
for cap in [.90,.99]:
    for fac,vi in [(2,.2),(4,.35)]:
        best=0
        for g in pd.read_csv(out/'triangles.csv').query("stratum=='step+_same'").g1:
            if D.vi[g]>cap:continue
            try:z=run(nine,g,fac,vi,cap,.115)
            except AssertionError:
                print('unresolved',g,cap,fac)
                continue
            if not z or z[0]<=best:continue
            best,i,u,v=z
            x,y=[D.S[i,D.kidx(k)] for k in [60,70]]
            assert min(u.min(),v.min())>=-1e-10 and abs(u.sum()-1)+abs(v.sum()-1)<1e-10
            assert min((u@x)[1],(u@y)[1])>=.115-1e-10
            assert max(abs((u@y-v@x)[nine]))<1e-10
            q=pd.DataFrame(dict(id=i,V=D.V_nom[i],vi=D.vi[i],u=u,v=v))
            q[u+v>0].to_csv(out/f'pass{cap}_{fac}.csv',index=False)
            info=(g,(u@x)[1],(u@y)[1],max(abs((u@y-v@x)[nine])))
        print(cap,fac,best,info if best else None)
