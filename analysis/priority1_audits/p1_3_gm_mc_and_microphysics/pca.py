from pathlib import Path
import sys, json
import numpy as np
root=Path.cwd(); sys.path.insert(0,str(root/'scripts'))
from prepare_protocol_library import member_memmap
p=root/'data/libraries/madi_dense_universal_remediated.npz'; z=np.load(p)
vi=z['vis']; v=z['Vs']; k=z['kios']; ids=np.flatnonzero((vi>=.85)&(vi<=.98)&(v>=.25)&(v<=1.5)&(k>=10)&(k<=110))
pd=z['pair_deltas']; pD=z['pair_Deltas']; nb=int(z['n_b']); pairs=[13,19,30,49]
def get(delta):
 ix=[np.flatnonzero((pd==delta)&(pD==D))[0] for D in pairs]
 cols=np.array([j*nb+q for j in ix for q in range(nb)])
 mm=member_memmap(p,'vectors')
 return np.stack([mm[ids, c] for c in cols],axis=1).astype(np.float64)
x=get(8); y=get(6); order=np.random.default_rng(20261204).permutation(len(ids)); n=int(.8*len(ids)); tr=order[:n]; te=order[n:]
mu=x[tr].mean(0); _,_,vt=np.linalg.svd(x[tr]-mu,full_matrices=False); W=vt[:20]
def pct(a): return {q:float(np.percentile(a,v)) for q,v in [('median',50),('p95',95),('p99',99),('max',100)]}
def err(a):return pct(np.max(np.abs(mu+(a-mu)@W.T@W-a),axis=1)/.010934)
out={'n_train':len(tr),'n_test':len(te),'pairs_ms':pairs,'b_values':z['b_values'].tolist(),'pca_k':20,'seed':20261204,'sigma_m':.010934,'test_delta8_worst_column_over_sigma_m':err(x[te]),'test_delta6_worst_column_over_sigma_m':err(y[te]),'note':'delta6 projected directly into delta8-trained 100-dimensional basis aligned by Delta and b, not trained on delta6; library-node reconstruction, not off-grid validation; test rows held out from training; b=0 included'}
(root/'analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
