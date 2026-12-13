from continuous import *
from scipy.spatial.distance import cdist
# Compare reduced search and profile to brute force.
d,w=fast(y[:,:,:1],D)
a=y[:,:,:1].reshape(-1,4)[::37]
full=cdist(a/sd,D.S[:,:,p.cols].reshape(-1,4)/sd,'sqeuclidean').reshape(-1,D.G,51)
np.testing.assert_allclose(d.reshape(-1,51)[::37],full.min(1),atol=1e-9)
np.testing.assert_allclose(w.reshape(-1,51)[::37]@D.kgrid,c.posterior_mean(a,*c.candidates(D,p.cols),sd),atol=1e-7)
for bank in [D,c.load_dictionary(c.LIB_REF)]:
    u=y[:,:,:1].copy()
    h=segments(u,bank).reshape(-1,51)[::37]
    for k in [0,36,50]:
        s=bank.S[:,k,p.cols]/sd
        best=cdist(a/sd,s,'sqeuclidean').min(1)
        for r in P.rows_and_edges(bank):
            for i,j in zip(r['geoms'][:-1],r['geoms'][1:]):
                v=s[j]-s[i]
                b=a/sd-s[i]
                b-=np.clip((b@v)/(v@v),0,1)[:,None]*v
                best=np.minimum(best,(b**2).sum(1))
        np.testing.assert_allclose(h[:,k],best,atol=1e-8)
print('Distance, projection and quadrature checks passed')
