from facets import *
from json import dumps
from scipy.special import ndtri
a=dom('middle')
i,u,v=corners(a,.005,.0125)
p,q,h=edges(a,.005,.0125)
# Represent chord moves with a third, zero-weight component.
I=np.r_[i,np.c_[p,q,p],np.c_[p,q,p]]
one=np.tile([1.,0,0],(len(p),1))
other=np.c_[1-h,h,np.zeros(len(p))]
U=np.r_[u,one,other];V=np.r_[v,other,one]
E,t=subset()
A=E[:,:,:20,:].mean(2)
def endpoint(idx,w):
    ix=a[I[idx]]
    return dict(ids=ix.tolist(),weights=w[idx].tolist(),vi=float(w[idx]@D.vi[ix]),V=float(np.exp(w[idx]@np.log(D.V_nom[ix]))))
rec=[]
for j in [51,101,103]:
    f=np.einsum('ij,ijk->ik',U,A[a[I],:,j]);g=np.einsum('ij,ijk->ik',V,A[a[I],:,j])
    step=f[:,0]-g[:,2]
    dif=abs(f-g)
    m,k=np.unravel_index(np.argmax(dif),dif.shape)
    ref=pd.read_csv(here/'facets.csv').query("shell==@j and dv==.005 and drift==.0005").iloc[0]
    np.testing.assert_allclose([step.min(),dif.max()],[ref.stepA,ref.nullA],atol=1e-10)
    for label,l,k1,k2 in [('step',np.argmin(step),0,2),('null',m,k,k)]:
        z=endpoint(l,U);y=endpoint(l,V)
        assert abs(z['vi']-y['vi'])<=.0050001 and abs(np.log(z['V']/y['V']))<=.0125001
        rec.append(dict(shell=j,delta=float(t.loc[j,'delta']),Delta=float(t.loc[j,'Delta']),b=float(t.loc[j,'b']),cutoff=float(ref.cut),case=label,first=z|dict(rate=rates[k1],signal=float(f[l,k1])),second=y|dict(rate=rates[k2],signal=float(g[l,k2]))))
        print(j,label,z['V'],y['V'],z['vi'],y['vi'],rates[k1],rates[k2])
(here/'vertices.json').write_text(dumps(rec,indent=2))
