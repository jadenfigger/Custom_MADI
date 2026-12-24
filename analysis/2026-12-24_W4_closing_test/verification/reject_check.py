# second method for section 4: plain rejection sampling, person-average maps, direct lstsq fits, no weights/conditioning formula
import sys; sys.path.insert(0,'analysis/2026-12-24_W4_closing_test/scripts'); sys.argv=['x','10']
import numpy as np, pass_chance as q
sig=.013; L=25; rng=np.random.default_rng(5); n=q.n; vis=q.vis; Nn=60000
C=np.linalg.cholesky(np.exp(-q.dist/L)+1e-9*np.eye(24)); xs={s:q.start[s].mean(0) for s in q.SIGNALS}; m=q.my[0]; th=q.P['thick'].mean(0); z,y=q.P['height'][0],q.P['frontback'][0]
D={}; a=rng.standard_normal((Nn,24))@C.T; b=rng.standard_normal((Nn,24))@C.T; D['S_rc']=sig*a+.026/np.sqrt(n)*rng.standard_normal((Nn,24)); D['S']=.75*sig*(.8*a+.6*b)+.0197/np.sqrt(n)*rng.standard_normal((Nn,24))
def st(D,cols,g): A=np.column_stack([np.ones(24)]+cols); B=np.linalg.lstsq(A[~g],D[:,~g].T,rcond=None)[0]; return (D[:,g]-(A[g]@B).T).mean(1)
def ep(D,cols): o=st(D,cols,vis); S=np.stack([st(D,cols,g) for g in q.G]); return o,((S>=o-1e-12)*q.k[:,None]).sum(0)/3067+1/3067
w={s:st(D[s],[xs[s],m],vis) for s in q.SIGNALS}; keep=(abs(w['S_rc']-.0224)<.003)&(abs(w['S']-.0177)<.003); print('no real effect, maps matching W4:',keep.sum(),'of',Nn)
E={s:D[s][keep] for s in D}; g=np.all([ep(E[s],[xs[s],m])[1]<.05 for s in E],0); ok=g.copy()
for s in E:
    for c in ([xs[s],m,th],[xs[s],m,z,y]): o,p=ep(E[s],c); ok&=(o>=.010)&(p<.05)
print('of those, W4 shuffle passes',g.sum(),'; closing test PASS among them',round(ok.sum()/g.sum(),3))
