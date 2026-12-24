"""Raw run bookkeeping: order, length, timing (sidecars and headers only)."""
from common import *
rows=[]
for s in RELEASE_IDS:
    for p in sorted((RAW/s/'ses-07/perf').glob('*breathhold*_cbf.nii.gz')):
        j=json.loads(p.with_name(p.name.replace('.nii.gz','.json')).read_text()); h=nib.load(p).header; rows.append((s,'vis' if 'checker' in p.name else 'rest',j.get('AcquisitionTime'),h.get_data_shape()[3],j.get('RepetitionTime'),j.get('DelayTime'),float(h.get_zooms()[3]),p.stat().st_size))
r=pd.DataFrame(rows,columns='s c t n tr delay hdr_tr size'.split()); print(r.groupby(['c','n','tr','hdr_tr'],dropna=False).size()); print(r[(r.n==221)]); r.to_csv(OUT/'raw_runs.csv',index=False)
w=r.pivot(index='s',columns='c',values='t'); to=lambda x:sum(float(a)*b for a,b in zip(x.split(':'),(60,1,1/60))); g=w.vis.map(to)-w.rest.map(to); print(g.describe()); print('visual first:',g[g<0])
print(r[r.n!=272].groupby('s').n.first()); print(pd.read_csv(W0/'official/root_participants.tsv',sep='\t').head(3)); print('main n',len(MAIN),'reduced',REDUCED)
