from pathlib import Path
import sys,json
import numpy as np
root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
from prepare_protocol_library import member_memmap
p=root/'data/libraries/madi_dense_universal_remediated.npz'; z=np.load(p); vi=z['vis'];v=z['Vs'];k=z['kios']; ids=np.flatnonzero((vi>=.85)&(vi<=.98)&(v>=.25)&(v<=1.5)&(k>=10)&(k<=110)); pd=z['pair_deltas'];pD=z['pair_Deltas'];nb=int(z['n_b']); pairs=[13,19,30,49]
def get(delta):
 ix=[np.flatnonzero((pd==delta)&(pD==D))[0] for D in pairs];cols=[j*nb+q for j in ix for q in range(nb)];m=member_memmap(p,'vectors');return np.stack([m[ids,c] for c in cols],axis=1).astype('float64')
x=get(8);y=get(6);groups=np.column_stack([z['nominal_rhos'][ids],z['nominal_Vs'][ids]]);_,inv=np.unique(groups,axis=0,return_inverse=True);perm=np.random.default_rng(20261204).permutation(inv.max()+1); cut=int(.8*len(perm));tr=np.flatnonzero(np.isin(inv,perm[:cut]));te=np.flatnonzero(np.isin(inv,perm[cut:]));mu=x[tr].mean(0);_,_,vt=np.linalg.svd(x[tr]-mu,full_matrices=False);W=vt[:20]
def err(a):
 e=np.max(abs(mu+(a-mu)@W.T@W-a),axis=1)/.010934;return dict(zip(['median','p95','p99','max'],map(float,np.percentile(e,[50,95,99,100]))))
o={'train_geometries':cut,'test_geometries':len(perm)-cut,'train_entries':len(tr),'test_entries':len(te),'delta8_sigma_m':err(x[te]),'delta6_sigma_m':err(y[te]),'note':'geometry-held-out on nominal rho,V across all k; matched Delta 13,19,30,49 and b=0..12000 step500, 20 PCs trained exclusively on delta8.'};(root/'analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca_geometry_heldout.json').write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
