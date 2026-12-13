from test_rules import *
from scipy.spatial.distance import cdist
from s04_expB import wquant
t=cases.query("family=='EVAL' and stratum=='step+_same'").copy()
g=t.g1.to_numpy()
s=D.S[:,:,p.cols]
x,y=[s[g,D.kidx(k)] for k in (60,70)]
i,j=P.adjacent_null_pairs(rows).T
bank=np.vstack([np.c_[s[i,D.kidx(k)],s[j,D.kidx(k)]] for k in N.LABELS])
dist=cdist(np.c_[x,y]/np.tile(sd,2),bank/np.tile(sd,2))
t['distance']=dist.min(1)
t['raw']=np.linalg.norm((x-y)/sd,axis=1)
t['amplitude']=np.linalg.norm(x/sd,axis=1)
t['relative']=t.raw/t.amplitude
t['equalized']=t.relative*wquant(t.amplitude.to_numpy(),t.w.to_numpy(),.5)
t['gate']=((x[:,0]>=np.exp(-2.25)).astype(int)+(y[:,0]>=np.exp(-2.25)))
t['known65']=np.linalg.norm((np.c_[x,y]-np.tile(s[g,D.kidx(65)],2))/np.tile(sd,2),axis=1)
for k,a in t.groupby('gate'):
    print(k,len(a),a.row_V.min(),a.row_V.max())
    for name in ['raw','amplitude','relative','equalized','known65','distance']:
        print(name,wquant(a[name].to_numpy(),a.w.to_numpy(),.5),np.average(a[name]>=A.D_CRIT,weights=a.w))
    print('unweighted',np.mean(a.distance>=A.D_CRIT))
# middle-distance passing case with different packing null
ids=np.where((t.gate==2)&(i[dist.argmin(1)%len(i)]!=j[dist.argmin(1)%len(i)]))[0]
r=ids[np.argmin(abs(t.distance.to_numpy()[ids]-2.49))]
h=dist[r].argmin()
a,b=i[h%len(i)],j[h%len(i)]
print(g[r],a,b,N.LABELS[h//len(i)],D.vi[[g[r],a,b]],D.V_nom[[g[r],a,b]],dist[r,h])
print(np.c_[x,y][r],bank[h],sd)
t.to_csv(out/'geometry.csv',index=False)
