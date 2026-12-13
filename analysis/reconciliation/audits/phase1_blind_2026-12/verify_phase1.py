"""Run with PYTHONDONTWRITEBYTECODE=1 python -B verify_phase1.py.
--check repeats Step 1 without replacing the record. --claims checks the
decision and complete preregistration hashes and renders figures in memory.
Only use --claims after Step 1. No study code is imported for the calculations
in Step 1. Run on the original Windows checkout with the archived inputs.
Requires the study's Python stack, git, and trusted local study pickles.
"""
import os,sys,re,json,hashlib,subprocess,itertools,math
from pathlib import Path
os.environ.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
sys.dont_write_bytecode=True
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.special import ndtr,ndtri
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.interpolate import PchipInterpolator
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
P=OUT.parents[1]/'phase1_dictionary_screen'
R=P/'results'
M=R/'amendment'
T=R/'report'
dest=OUT/'independent_branches.json'
log={'missing':[],'diffs':{}}
def rel(f): return f.relative_to(ROOT).as_posix()
def exists(f):
    if f.is_file(): return True
    msg='[MISSING] '+rel(f)
    if msg not in log['missing']: print(msg,flush=True); log['missing'].append(msg)
    return False
def read(f): return json.loads(f.read_text(encoding='utf-8-sig')) if exists(f) else {}
def digest(f):
    if exists(f):
        h=hashlib.sha256()
        with f.open('rb') as stream:
            for b in iter(lambda:stream.read(2**23),b''): h.update(b)
        return h.hexdigest()
manifest=(P/'MANIFEST.md').read_text(encoding='utf-8')
hashes=dict(re.findall(r'^\| \x60([^\x60]+)\x60.*?\x60([a-f0-9]{64})\x60',manifest,re.M))
def claims_hashes():
    assert dest.exists()
    for f in ['reports/decision.json','prereg.md']:
        h=digest(P/f)
        print(f,h,h==hashes[f])
    print('figures',len(list((P/'figures').glob('*.*'))))
    return
cfg=read(P/'config/phase1_config.json')
inp=read(R/'input_manifest.json')
def integrity():
    lib=inp['source_library_read_columns_only']
    log['inputs']={}
    for path,meta in {**inp['inputs'],lib['path']:lib}.items():
        f=ROOT/path.replace('\\','/')
        assert f.parent==ROOT/'data/libraries' and (f.suffix=='.npz' or f.name=='madi_cdmd_d8_D19-49.json')
        if not exists(f): continue
        h=digest(f)
        log['inputs'][f.name]=dict(bytes=f.stat().st_size,size_match=f.stat().st_size==meta['bytes'],
          sha256=h,reference_match=h==meta['sha256'] if 'sha256' in meta else 'NEW BASELINE',
          manifest_match=str(f.stat().st_size) in manifest and (h in manifest if 'sha256' in meta else None))
    checks=log['manifest']={}
    # Defer hashing files containing protected prose to --claims. Count via metadata only.
    for name in ['results/input_manifest.json','run_commands_snapshot.txt','results/logs/run_commands.txt']:
        h=digest(P/name)
        checks[name if name!="run_commands_snapshot.txt" else "snapshot_hash"]=[h,h==hashes.get(name,hashes['run_commands_snapshot.txt'])]
    tracked=set(subprocess.check_output(['git','ls-files','--',rel(P)],cwd=ROOT,text=True).splitlines())
    for name,a,b,c in re.findall(r'^\| \x60([^\x60]+)\x60.*?\| (\d+)(?: file)? \| (\d+) \| (\d+) \|',manifest,re.M):
        f=P/name
        files=[x for x in f.rglob('*') if x.is_file()] if name.endswith('/') else ([f] if exists(f) else [])
        n=sum(rel(x) in tracked for x in files)
        v=[len(files),n,len(files)-n]
        checks[name]=dict(found=v,expected=list(map(int,[a,b,c])),match=v==list(map(int,[a,b,c])))
    for name in ['data_contract.json','controls_reproduction.json','panel_summary.json','panel_primary.csv',
        'panel_secondary.csv','panel_broad.csv','panel_adverse_row.csv','input_manifest.json','source_aux_19.npz','source_aux_49.npz']:
        exists(R/name)
    t=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',rel(P/'tests')],cwd=ROOT,text=True,capture_output=True)
    log['pytest']=dict(code=t.returncode,output=t.stdout,stderr=t.stderr)
    print(log["pytest"],flush=True)
if __name__=='__main__' and '--claims' not in sys.argv: integrity()

def csv(f):
    return pd.read_csv(f,float_precision='round_trip') if exists(f) else pd.DataFrame()
def combine(files): return pd.concat([csv(f) for f in files],ignore_index=True)
def compare(name,x,y,keys,tol=1e-10):
    if x.empty or y.empty:
        log['diffs'][name]='incomplete'; return
    a,b=[z.set_index(keys).sort_index() for z in (x,y)]
    d=dict(n=len(a),expected=len(b),keys_equal=a.index.equals(b.index),duplicates=int(a.index.duplicated().sum()),errors={})
    if d['keys_equal']:
        for col in b.columns:
            if col not in a:
                d['errors'][col]='missing';continue
            l,h=a[col].to_numpy(),b[col].to_numpy()
            bad=~np.isclose(l,h,atol=tol,rtol=1e-11,equal_nan=True) if h.dtype.kind!='O' else (l!=h)
            if bad.any():
                i=bad.argmax()
                d['errors'][col]=[int(bad.sum()),str(a.index[i]),str(l[i]),str(h[i])]
    else:
        d['examples']=[str(a.index.difference(b.index)[:2]),str(b.index.difference(a.index)[:2])]
    log['diffs'][name]=d
def table(name,x,keys):
    compare(name,x,csv(T/(name+'.csv')),keys.split())
def columns(z):
    ok=(z['vis']>=.4)&(z['vis']<=.99)&~z['is_free_water']
    ix=np.flatnonzero(ok)
    return ix[np.lexsort(tuple(z[k][ix] for k in ('kios','nominal_Vs','nominal_rhos')))].reshape(-1,51)
B=[0,1500,2300,2400,3450,4250,4750,6000,6750,9850]
def label(j):return (19 if j<10 else 49,B[j%10])
def tag(j):return '%s-%s'%label(j)
proto={'A1':[3,6,7],'A3':[3,7,15],'SIX':[3,6,7,12,15,18],'DC':[6,7,15],'MATCH':[3,5,7,13,15,17],'A2':[12,15,18],'A4':[6,12,18]}
core=list(proto)
trips={'T_'+'_'.join(map(tag,c)):list(c) for c in itertools.combinations([3,4,6,7,15,18,19],3) if min(c)<10<max(c)}
proto.update(trips)
orig=list(proto)
dirs={p:[32 if len(c)==6 or j==12 else 64 for j in c] for p,c in proto.items()}
def amend(selected):
    def add(p,c,n):
        proto[p]=[1]+c;dirs[p]=[32]+n
    for j in proto['SIX']: add('SIXr'+tag(j),[i for i in proto['SIX'] if i!=j],[32]*5)
    for p in ['A2','A4']:add(p+'+1500',proto[p],dirs[p])
    for p in ['A3']+selected:
        for j in proto[p]: add(p+'+1500r'+tag(j),proto[p],[32 if i==j else 64 for i in proto[p]])
    return [p for p in proto if p not in orig]
alpha=cfg['decision_bounds']['alpha']
dc=ndtri(1-alpha)+ndtri(cfg['decision_bounds']['power'])
cuts=cfg['decision_bounds']['matching_cutoffs_r'][:-1]+[dc]
primary='th_s1_n16'
high='th_s1_n64'
noise=['base1','base2','shell1','shell2','ang0.5','ang1']
steps=cfg['panel']['step_strata']
nulls=['null%d_%s'%(i,j) for i in (60,65,70) for j in ('same','up','down')]
def split(df,key):return df if key=='DEV' else df[df.family==key]
def weights(df):
    w=df.w.to_numpy();return w/w.sum()
def quant(x,w,q=.5):
    order=np.argsort(x);return x[order[np.searchsorted(np.cumsum(w[order])/w.sum(),q)]]
def prepare():
    global S,V,vi,rho,K,ix,pan,ad,st,ref,kidx,keep,adj,groups,prior
    z=np.load(ROOT/cfg['dictionaries']['primary'])
    ix=columns(z)
    S=z['vectors'][ix].astype(float);prior=z['weights'][ix].astype(float)
    V,vi,rho=[z[k][ix[:,0]] for k in ('nominal_Vs','vis','nominal_rhos')]
    K=z['kios'][ix[0]]
    assert np.all(z['kios'][ix]==K) and np.all(z['vis'][ix]==vi[:,None])
    kidx=lambda a:np.searchsorted(K,np.asarray(a))
    keep=~np.isclose(V,cfg['panel']['held_out_row_V_pL'])
    pan=csv(R/'panel_primary.csv');ad=csv(R/'panel_adverse_row.csv')
    rows=[];pairs=[];expected=[]
    for v in np.unique(V[keep]):
        g=np.where(V==v)[0];g=g[np.argsort(vi[g])]
        pairs.extend((a,b) for i,a in enumerate(g) for j,b in enumerate(g) if abs(i-j)<=1)
        if len(g)>1:rows.append(g)
    for i,g in enumerate(rows):
        for s in steps+nulls:
            if 'step' in s: k,l=(60,70) if '+' in s else (70,60)
            else:k=l=int(s[4:6])
            for a,b in zip(g,g[1:]):
                edges=[(a,a),(b,b)] if 'same' in s else [(a,b)] if 'up' in s else [(b,a)]
                for u,v in edges:expected.append((s,['CAL','SEL','EVAL'][i%3],u,k,v,l,1/(len(rows)*(len(g)-1)*len(edges))))
    keys='stratum family g1 k1 g2 k2'.split()
    ex=pd.DataFrame(expected,columns=keys+['w']).groupby(keys,as_index=False).sum()
    compare('panel',ex,pan[keys+['w']],keys)
    # Restore full precision weights, preserve original order for pairing with archives
    pan.w=ex.set_index(keys).w.reindex(pd.MultiIndex.from_frame(pan[keys])).to_numpy()
    adj=np.array(pairs)
    st=pan[pan.step!=0].reset_index(drop=True)
    ref=np.median(S[np.concatenate(rows)][:,kidx([60,65,70])].reshape(-1,20),axis=0)
    f=R/'expA/reference_signal.npy'
    groups={r:{s:x for s,x in split(pan,r).groupby('stratum')} for r in ('CAL','SEL','EVAL','DEV')}
    groups['ADVERSE']=dict(list((s,x) for s,x in ad.groupby('stratum')))
    log['panel']=dict(G=len(V),labels=len(K),adj_pairs=len(pairs),rivals=int(sum(keep)),held=int(sum(~keep)),
        rows={r:(1 if r=="ADVERSE" else split(pan,r).row_V.nunique()) for r in groups},weights={r:{s:[len(x),weights(x).sum(),weights(x).min(),weights(x).max()] for s,x in d.items()} for r,d in groups.items()},
        ref_error=float(abs(ref-np.load(f)).max()) if exists(f) else None,dcrit=dc,cutoffs=cuts)
def cov(p,sc):
    a,n=sc.split('_n');n=float(n)
    m=64/np.array(dirs[p]);v=ref[proto[p]]
    level=float(re.search('[0-9.]+',a).group())
    C=np.diag(m*(.005*(level if a.startswith('th') else 1))**2/n)
    if a.startswith('base'):C+=np.outer(v,v)*(level/100)**2
    if a.startswith('shell'):C+=np.diag((v*level/100)**2)
    if a.startswith('ang'):C+=np.diag((v*level/100)**2*m)
    return C
def vals(x,Y):
    return np.concatenate([Y[x.g1,kidx(x.k1)],Y[x.g2,kidx(x.k2)]],axis=-1)
def whiten(p,sc,X):
    return X[:,:,proto[p]]@np.linalg.inv(np.linalg.cholesky(cov(p,sc))).T
def distances(Y):
    a,b=adj.T
    null=np.vstack([np.c_[Y[a,k],Y[b,k]] for k in kidx([60,65,70])])
    return cKDTree(null).query(vals(st,Y))[0]
def frac(d,r):
    sub=split(st,r)
    return {s:float(weights(g)@(d[g.index]>=dc)) for s,g in sub.groupby('stratum')}
def smallest(d,r):return min(frac(d,r).values())
def flow(a,b,i,j):
    if not len(i):return 0.
    u,v=np.unique(i),np.unique(j)
    x,y=[np.floor(w*1e9).astype('int64') for w in (a,b)]
    if len(u)==len(i)==len(v):return np.minimum(x[i],y[j]).sum()/1e9
    # Use only vertices incident to an edge.
    ii=np.searchsorted(u,i)+1;jj=np.searchsorted(v,j)+1+len(u)
    t=1+len(u)+len(v)
    G=csr_matrix((np.r_[x[u],np.minimum(x[i],y[j]),y[v]],
        (np.r_[np.zeros(len(u),int),ii,np.arange(len(u)+1,t)],np.r_[np.arange(1,len(u)+1),jj,np.full(len(v),t)])),shape=(t+1,t+1))
    return maximum_flow(G,0,t).flow_value/1e9
swap=lambda s:s.replace('up','@').replace('down','up').replace('@','down').replace('+','-')
def ceiling(p,sc,r,Y,allrows=False,variance=None):
    g=groups[r];trees={s:cKDTree(vals(x,Y)) for s,x in g.items() if '-' not in s}
    w={s:weights(x) for s,x in g.items()}
    out=[];best={}
    for s in steps[:3]:
        low=1.
        for z in nulls:
            radius=dc if variance is None else np.sqrt(dc**2+4*variance.max())
            m=trees[s].sparse_distance_matrix(trees[z],radius,output_type='coo_matrix')
            if variance is not None:
                correction=np.zeros(len(m.data))
                for suffix in "12":
                    a,b=[(g[t]["g"+suffix].to_numpy()*len(K)+kidx(g[t]["k"+suffix]))[idx] for t,idx in [(s,m.row),(z,m.col)]]
                    correction+=(a!=b)*(variance.flat[a]+variance.flat[b])
                m.data=np.sqrt(np.maximum(m.data**2-correction,0))
            last=-1
            for c in cuts:
                use=m.data<=c
                if use.sum()!=last:
                    mass=flow(w[s],w[z],m.row[use],m.col[use]); last=use.sum()
                b=1 if mass<=alpha else 1-mass*ndtr(-c-ndtri(alpha/mass))
                low=min(low,b)
                if allrows:
                    for i,j in [(s,z),(swap(s),swap(z))]:out.append((p,sc,r,i,j,c,mass,b))
        best[s]=best[swap(s)]=low
    return best,out
def noisy_analysis(folder,ps):
    data=[];meta=[];front={};errs=[];fail=0
    base=folder/'noisy'
    files=csv(base/'noisy_meta.csv')
    C=S[:,:,15]-1.4*S[:,:,6]+.4*S[:,:,7]
    contrasts={'C':C,**{'T'+str(B[j]):S[:,:,10+j]-S[:,:,j] for j in (3,5,7)}}
    cal=groups['CAL']['step+_same']
    orient={k:np.sign(quant(v[cal.g1,kidx(70)]-v[cal.g1,kidx(60)],weights(cal))) for k,v in contrasts.items()}
    N=cfg['noisy_estimator']['draws_per_entry']
    norms=np.random.default_rng(cfg['noisy_estimator']['seed']).standard_normal((len(V),3,N,20))
    for (p,v,sc),d in files.groupby(['protocol','variant','scenario']):
        assert p in ps
        f=base/f'K_{p}_{v}_{sc}.npz'
        if not exists(f):continue
        z=np.load(f)
        # Direct likelihood check at three entries per fit
        Y=S[:,:,proto[p]]
        if v=='REF':
            zz=np.load(ROOT/cfg['dictionaries']['sensitivity']);idx=columns(zz)
            L=zz['vectors'][idx][:,:,proto[p]].astype(float);q=zz['weights'][idx]
        else:L=Y;q=prior
        sig=cfg['estimator']['production']['sigma']
        if v in ('TW','DW'):sig=(.005 if v=='TW' else sig)*np.sqrt(64/np.array(dirs[p]))
        for g,j,m in [(0,0,0),(160,1,77),(len(V)-1,2,N-1)]:
            obs=Y[g,kidx(60+5*j)]+np.linalg.cholesky(cov(p,sc))@norms[g,j,m,proto[p]]
            ll=np.log(q)-.5*(((L-obs)/sig)**2).sum(2)
            post=np.exp(ll-ll.max())
            errs.append(abs((post*K).sum()/post.sum()-z['K'][g,j,m]))
        for e in d.endpoint:
            t=z[e]*orient.get(e,1);fail+=int((~np.isfinite(t)).sum())
            def gap(x):
                a=t[x.g1,(x.k1.to_numpy().astype(int)-60)//5]
                b=t[x.g2,(x.k2.to_numpy().astype(int)-60)//5]
                return np.roll(b,-N//2,axis=1)-a
            def qabs(x,q):return quant(abs(gap(x)).ravel(),np.repeat(weights(x)/N,N),q)
            cutoff=max(qabs(groups['CAL'][s],.975) for s in nulls)
            rec=dict(protocol=p,variant=v,scenario=sc,endpoint=e,t_cal=cutoff)
            for r,G in groups.items():
                mae=[]
                for s,x in G.items():
                    w=weights(x);h=gap(x);a=h*np.sign(x.step.iloc[0])
                    def avg(b):return w@b.mean(1)
                    item=dict(protocol=p,variant=v,scenario=sc,endpoint=e,rows=r,stratum=s,t=cutoff,tie=avg(h==0))
                    if s in steps:item.update(correct=avg(a>cutoff),wrong=avg(a< -cutoff),abstain=avg(abs(a)<=cutoff),failed=avg(~np.isfinite(h)))
                    else:item['false_call']=avg((abs(h)>cutoff)|~np.isfinite(h))
                    data.append(item)
                    if e=='K' and r in ('SEL','DEV','EVAL'):
                        for a1,b1 in [(x.g1,x.k1),(x.g2,x.k2)]:
                            mae.append(avg(abs(t[a1,(b1.to_numpy().astype(int)-60)//5]-b1.to_numpy()[:,None])))
                if mae:rec['mean_abs_err_'+r]=np.mean(mae)
            if sc==primary and folder==R and e in ['K','C']:
                # Diagnostic only: compare at identical worst EVAL false-call budgets
                G=groups['EVAL'];u={}
                for budget in [.025,.05]:
                    th=max(qabs(G[s],1-budget) for s in nulls)
                    u[str(budget)]=[min(weights(G[s])@((gap(G[s])*np.sign(G[s].step.iloc[0]))>th).mean(1) for s in steps),
                       max(weights(G[s])@(abs(gap(G[s]))>th).mean(1) for s in nulls)]
                front[p+'/'+v+'/'+e]=u
            meta.append(rec)
    n=pd.DataFrame(data);mt=pd.DataFrame(meta)
    # Keep archived summaries usable if local fit files are absent. Explicitly
    # label fallback rather than treating that comparison as independent.
    if len(mt)<len(files):
        archived=csv(base/'noisy_strata.csv').query("threshold=='calibrated'").drop(columns='threshold')
        missing=[(p,v,sc) for p,v,sc in files[['protocol','variant','scenario']].itertuples(index=False,name=None)
                 if not (base/f'K_{p}_{v}_{sc}.npz').is_file()]
        log[rel(base)+'_summary_fallback']=missing
        def fill(x,source):
            return pd.concat([x,source[[t in missing for t in zip(source.protocol,source.variant,source.scenario)]]],ignore_index=True)
        n=fill(n,archived);mt=fill(mt,files)
    keys='protocol variant scenario endpoint'.split()
    compare(rel(base)+'/meta',mt,files,keys)
    compare(rel(base)+'/rates',n,csv(base/'noisy_strata.csv').query("threshold=='calibrated'").drop(columns='threshold'),keys+['rows','stratum'])
    log['amendment_fit_checks' if folder==M else 'results_noisy']=dict(failed=fail,orientation=orient,max_fit_error=max(errs,default=None),spot_checks=len(errs),matched_budget=front)
    return n,mt


def noisy_summary(n):
    return n.groupby('protocol variant scenario rows endpoint'.split(),as_index=False).agg(worst_correct=('correct','min'),mean_correct=('correct','mean'),worst_false=('false_call','max'),worst_wrong=('wrong','max'),mean_abstain=('abstain','mean'))
def selection(ps,n,mt,ds,am=False):
    score=[]
    for p in ps:
        a=list(frac(ds[p],'SEL').values())
        b=n[(n.protocol==p)&(n.scenario==primary)&(n.rows=='SEL')&(n.variant=='ORD')&(n.endpoint=='K')]
        m=mt[(mt.protocol==p)&(mt.scenario==primary)&(mt.variant=='ORD')&(mt.endpoint=='K')]
        score.append(dict(protocol=p,minimum=min(a),mean=np.mean(a),worst_correct=b.worst_correct.min(),worst_false=b.worst_false.max(),mae=m.mean_abs_err_SEL.min()))
    x=pd.DataFrame(score);q=x[x.worst_false<=alpha]
    info=x.sort_values(['minimum','mean','protocol'],ascending=[False,False,True])
    practical=(q if len(q) else x).sort_values(['worst_correct','worst_false','protocol'],ascending=[False,True,True])
    conv=x.sort_values(['mae','protocol'])
    names=[info.protocol.iloc[0],practical.protocol.iloc[0]]+([] if am else [conv.protocol.iloc[0]])
    old=read(M/'selection_amendment.json' if am else R/'noisy/selection.json')
    rec=dict(names=names,qualified=len(q),table=x.set_index('protocol').to_dict('index'),frozen=old.get('frozen_utc'))
    for k,d in zip(['information','practical','conventional'][:len(names)],[info,practical,conv]):
        name=k+('_challenger' if am else '_triplet')
        rec[k+'_match']=old[name]['protocol']==d.protocol.iloc[0]
        u=pd.DataFrame(old[k+'_ranking'])
        compare(name,d.head(len(u)).rename(columns={'minimum':'min','mae':'mean_abs_err_SEL'}).assign(rank=np.arange(len(u))),u.assign(rank=np.arange(len(u))),['rank'])
    log['amendment_selection' if am else 'selection']=rec
    return list(dict.fromkeys(names))
def info_engine(folder,ps,ds,summary):
    am=folder==M;name='amendment' if am else 'original'
    directories=sorted((M/'expA').glob('batch*')) if am else [R/'expA']
    scans=combine([f for d in directories for f in d.glob('strata_scan*.csv')])
    ce=combine([f for d in directories for f in d.glob('ceilings_*.csv')])
    covered=set(zip(ce.protocol,ce.scenario))
    records=[];ans={};checks=[];pkl={};errors=[]
    if not directories:
        log['missing'].append('[MISSING] '+rel(folder/'expA'))
    for d in directories:
        f=d/'cases_th_s1_n16.pkl'
        if exists(f):
            x=pd.read_pickle(f)
            pkl.update({p:y.reset_index(drop=True) for p,y in x.groupby('protocol')})
    scs=[primary,high,'th_s1_n1']+([] if am else ['th_s0.5_n16','th_s2_n16']+[a+'_n'+n for a in noise for n in ('16','64')])
    for sc in scs:
        print(name,sc,flush=True)
        for p in ps:
            Y=whiten(p,sc,S)
            d=ds[p] if sc==primary else distances(Y)
            if sc==primary and p in pkl:
                y=pkl[p]
                assert np.array_equal(y[['g1','g2','k1','k2']],st[['g1','g2','k1','k2']])
                errors.append(np.max(abs(d-y.ADJ)))
            for r in ('EVAL','DEV'):
                a=frac(d,r)
                b,detail=ceiling(p,sc,r,Y,(p,sc) in covered)
                records.extend(detail)
                ans.setdefault(r,{}).setdefault(sc,{})[p]=dict(adj=min(a.values()),ceiling=min(b.values()),fractions=a,bounds=b)
                checks.extend((p,sc,r,s,v) for s,v in a.items())
    key='protocol scenario rows step_stratum null_stratum r'.split()
    cm=pd.DataFrame(records,columns=key+['matched','ceiling'])
    compare(name+'/flow',cm,ce,key,2e-7)
    key='protocol scenario rows stratum'.split()
    sm=pd.DataFrame(checks,columns=key+['ADJ_frac_ge_dcrit'])
    compare(name+'/distances',sm,scans[scans.rows.isin(['EVAL','DEV'])&scans.scenario.isin(scs)][sm.columns],key)
    log[name+'_max_case_error']=max(errors,default=None)
    log[name+'_A']=ans
    return scans.assign(set=name),cm.assign(set=name),pkl
def noiseless(folder,ps):
    folder=folder/'expB'
    x=combine(folder.glob('strata_noiseless*.csv'))
    gaps={};errs=[]
    for f in ([folder/'cases_noiseless.pkl'] if folder.parent==R else [folder/f'cases_noiseless_{j}.pkl' for j in (9,11)]):
        if not exists(f):continue
        for (p,v),g in pd.read_pickle(f).groupby(['protocol','variant']):
            h=g[g.step!=0]
            assert np.array_equal(h[['g1','g2','k1','k2']],st[['g1','g2','k1','k2']])
            gap=h.gap.to_numpy()
            if folder.parent==R:
                ff=folder/f'fit_{p}_{v}.npz'
                if exists(ff):
                    t=np.load(ff)['K']
                    calc=t[g.g2,kidx(g.k2)]-t[g.g1,kidx(g.k1)]
                    errs.append(np.max(abs(g.gap-calc)))
            if v=='ORD':gaps[p]=gap*np.sign(h.step.to_numpy())
    for p in ps:
        if p not in gaps and folder.parent==R:
            f=folder/f'fit_{p}_ORD.npz'
            if exists(f):
                t=np.load(f)['K'];gaps[p]=(t[st.g2,kidx(st.k2)]-t[st.g1,kidx(st.k1)])*np.sign(st.step.to_numpy())
    log[rel(folder)+'_max_gap_error']=max(errs,default=None)
    return x.assign(set='original' if folder.parent==R else 'amendment'),gaps
def base(folder,ps):
    ds={p:distances(whiten(p,primary,S)) for p in ps}
    n,mt=noisy_analysis(folder,ps);summary=noisy_summary(n)
    names=selection(trips if folder==R else ps,summary,mt,ds,folder==M)
    print('selection',names,flush=True)
    nb,gaps=noiseless(folder,ps)
    scans,ce,pk=info_engine(folder,ps,ds,summary)
    key='original' if folder==R else 'amendment'
    log[key+'_noisy']=summary.merge(mt,on=['protocol','variant','scenario','endpoint']).to_dict('records')
    log[key+'_rates']=n[n.rows.isin(['EVAL','SEL','DEV'])].to_dict('records')
    for r in ('EVAL','DEV'):
        ixr=split(st,r).index
        for p,y in log[key+'_A'][r][primary].items():
            if p in gaps:
                ok=ds[p][ixr]>=dc;rev=gaps[p][ixr]<0
                y.update(separated=ok.sum(),reversed_separated=(ok&rev).sum(),reversed_total=rev.sum())
    return names,scans,ce,pk,nb,gaps,summary


def aux():
    se=np.zeros_like(S);alt=S.copy()
    err={}
    for i,h in enumerate([19,49]):
        f=R/f'source_aux_{h}.npz'
        if not exists(f):return None,None
        z=np.load(f)
        J=slice(10*i,10*i+10)
        se[:,:,J]=z['se_prot'][ix]
        alt[:,:,J]=z['prot_pchip_lin'][ix]
        alt[:,:,10*i+np.array([0,1,7])]=S[:,:,10*i+np.array([0,1,7])]
        err[h]=abs(PchipInterpolator(np.arange(25)*500,z['grid'].astype(float),axis=1)(B)-z['prot_pchip_lin']).max()
    log['linear_aux_error']=err
    return se,alt
def corrected(p,se,D):
    # Subtract difference variance on the archived winning pair. Identical
    # dictionary entries cancel exactly. Also duplicate the archived convention.
    v=se[:,:,proto[p]]**2/np.diag(cov(p,primary))
    tot=np.zeros(len(st));fix=tot.copy();same=tot.copy()
    for j in ['1','2']:
        g,k=D['g'+j].to_numpy(),kidx(D['k'+j])
        a,b=D['ADJ_r'+j+'g'].to_numpy(),kidx(D['ADJ_r'+j+'k'])
        u=(v[g,k]+v[a,b]).sum(1)
        eq=(g==a)&(k==b)
        tot+=u;fix+=u*(~eq);same+=eq
    return np.sqrt(np.maximum(D.ADJ.to_numpy()**2-tot,0)),np.sqrt(np.maximum(D.ADJ.to_numpy()**2-fix,0)),int((same>0).sum())
def broad(p,Z):
    Y=whiten(p,primary,S);U=whiten(p,primary,Z)
    L=[]
    for k in kidx([60,65,70]):
        tree=cKDTree(U[:,k])
        L.append(sum(tree.query(Y[st['g'+j],kidx(st['k'+j])])[0]**2 for j in '12'))
    return np.sqrt(np.min(L,axis=0))
def numerics(pk):
    z=np.load(ROOT/cfg['dictionaries']['sensitivity'])
    ir=columns(z);ir=ir[~np.isclose(z['nominal_Vs'][ir[:,0]],cfg['panel']['held_out_row_V_pL'])]
    Z=z['vectors'][ir].astype(float)
    m=csv(R/'numerics/mc_pair.csv').query("rival_family=='ADJ'")
    se,alt=aux()
    tables={};errors=[]
    for p in orig:
        vals1={'refined_BROAD':broad(p,Z)}
        if se is not None:
            vals1['linear']=distances(whiten(p,primary,alt))
            if p in pk:
                u,v,count=corrected(p,se,pk[p]);vals1.update(mc_pair=u,mc_cancel=v)
                if p in m.protocol.values:
                    errors.append(abs(u-m[m.protocol==p].d_corrected.to_numpy()).max())
                    log.setdefault('shared_entry_counts',{})[p]=count
        for r in ['EVAL','DEV']:
            tables.setdefault(r,{})[p]={k:smallest(d,r) for k,d in vals1.items()}
    log['sensitivity']=tables
    log['mc_pair_max_error']=max(errors,default=None)
    if se is None:return
    rng=np.random.default_rng(777)
    inject=combine([R/'numerics/mc_inject.csv',M/'numerics/mc_inject.csv']).drop_duplicates()
    errors=[];out={}
    for j in range(5):
        Y=S+rng.standard_normal(S.shape)*se
        for p,g in inject[inject.sensitivity==f'MC_INJECT_{j}'].groupby('protocol'):
            d=distances(whiten(p,primary,Y))
            for (sc,r),h in g.groupby(['scenario','rows']):
                a=frac(d*np.sqrt(float(sc.split('_n')[1])/16),r)
                errors.append(max(abs(a[s]-val) for s,val in zip(h.stratum,h.ADJ_frac_ge_dcrit)))
                out.setdefault(r,{}).setdefault(sc,{}).setdefault(p,[]).append(min(a.values()))
    log['injection']=out;log['max_injection_error']=max(errors)
    for name,folder in [('original',R),('amendment',M)]:
        for f,col in [('refined_rivals','BROAD'),('binterp','ADJ')]:
            if folder==M and f=='binterp':continue
            x=csv(folder/'numerics'/(f+'.csv'))
            errs=[]
            for (p,r),g in x[x.scenario==primary].groupby(['protocol','rows']):
                v=smallest(broad(p,Z),r) if col=='BROAD' else tables[r][p]['linear']
                errs.append(abs(v-g[col+'_frac_ge_dcrit'].min()))
            log[name+'_'+f+'_error']=max(errs)
def adjudicate(a):
    names,scans,ce,pk,nb,gaps,n=a
    for r in ['EVAL','DEV']:
        A=log['original_A'][r]
        x=A[primary];highs=A[high]
        y=n[(n.rows==r)&(n.scenario==primary)]
        fitted=y[(y.endpoint=='K')&(y.worst_false<=alpha)]
        c=y[(y.endpoint=='C')&(y.variant=='ORD')].iloc[0]
        best=fitted.loc[fitted.worst_correct.idxmax()]
        ords=fitted[fitted.variant=='ORD']
        out=log.setdefault('branches',{}).setdefault(r,{})
        def assess(x,h,delta=None):
            w=lambda p:x[p]['adj'] if delta is None else delta[p]
            bound=lambda p:x[p]['ceiling']
            eq=[p for p in trips if abs(w('SIX')-w(p))<=.1+1e-12 and abs(bound('SIX')-bound(p))<=.1+1e-12]
            gt={p:w('SIX')-w(p) for p in names[:2]}
            lift={p:bound(p)<.8<=bound('SIX') for p in names[:2]}
            return dict(gaps=gt,lift=lift,advantage_gate=all(gt[p]>=.1-1e-12 or lift[p] for p in gt),equivalent=eq,
                eligible=[p for p in orig if w(p)>=.8],max_adj=max((w(p),p) for p in orig),
                best_bound=max((bound(p),p) for p in orig),best_high=max((h[p]['ceiling'],p) for p in orig),
                indistinguishable=all(bound(p)<.8 and h[p]['ceiling']<.8 for p in orig))
        out['thermal']=u=assess(x,highs)
        out['noise']={q:assess(A[q+'_n16'],A[q+'_n64']) for q in noise}
        out['scale']={sc:assess(A[sc],highs)['gaps'] for sc in ['th_s0.5_n16','th_s2_n16']}
        out['numerical_fixed_bounds']={k:assess(x,highs,{p:v[k] for p,v in log['sensitivity'][r].items()})
            for k in log['sensitivity'][r]['SIX'] if all(k in v for v in log['sensitivity'][r].values())}
        flips=lambda v: [v['advantage_gate'],bool(v['equivalent']),bool(v['eligible']),v['indistinguishable']]
        out['positive_robust']=all(d>1e-12 for g in list(out['scale'].values())+[out['noise'][q]['gaps'] for q in ['base1','ang1']]+[v['gaps'] for k,v in out['numerical_fixed_bounds'].items() if k=='refined_BROAD'] for d in g.values())
        out['sign_errors_without_gate']={p:v['reversed_separated'] for p,v in x.items() if v.get('reversed_separated',0)}
        bad=[]
        for p in u['eligible']:
            z=y[(y.protocol==p)&(y.endpoint=='K')&(y.variant=='ORD')]
            if z.worst_correct.min()<.8 or z.worst_false.max()>.05 or x[p].get('reversed_separated',0):bad.append(p)
        out['contrast']=dict(C=c.to_dict(),best=best.to_dict(),best_ORD=ords.loc[ords.worst_correct.idxmax()].to_dict(),
            best_192=fitted[fitted.protocol.map(lambda p:sum(dirs[p])==192)].worst_correct.max())
        out['verdict']={'1':u['advantage_gate'] and out['positive_robust'],'2':bool(u['equivalent']),'3_gated':bool(bad),
            '3_independent_sign_clause':bool(out['sign_errors_without_gate']),'4':u['indistinguishable'],
            '5_proxies_only':any(flips(v)!=flips(u) for v in out['numerical_fixed_bounds'].values()),
            '6':any(flips(v)!=flips(u) for v in out['noise'].values()),
            '7_common_CAL_rule':abs(c.worst_correct-best.worst_correct)<=.10 and c.worst_false<=.05}
        print(r,out['verdict'],flush=True)


def contributions(pk):
    out=[];errs=[]
    for (a,b),x in combine((M/'contrib').glob('contributions*.csv')).query("family=='ADJ'").groupby(['reference','challenger']):
        w=x.w.to_numpy();rr=x.d_ref.to_numpy();old=x.d_ref_rival_under_challenger.to_numpy();new=x.d_challenger_own.to_numpy()
        if a in pk and b in pk:
            h=pk[a];Y=whiten(b,primary,S)
            rival=np.hstack([Y[h['ADJ_r'+j+'g'],kidx(h['ADJ_r'+j+'k'])] for j in '12'])
            d2=((vals(st,Y)-rival)**2).reshape(len(h),2,-1).sum(1)
            errs.append(max(abs(rr-h.ADJ).max(),abs(new-pk[b].ADJ).max(),abs(old**2-d2.sum(1)).max(),abs(d2[:,0]-x.c_19_1500_32.to_numpy()).max()))
        lo=rr<dc
        W=lambda t,m=slice(None):np.average(t[m],weights=w[m])
        out.append(dict(challenger=b,reference=a,frac_ref_below=W(lo),old_rival_now_separated=W(old>=dc,lo),separated_after_reopt=W(new>=dc,lo),
            newly_unseparated=W((new<dc)&~lo),same_rival=W(x.challenger_rival_same_as_reference.to_numpy()),med_share1500=np.median(x.c_19_1500_32/old**2),
            med_d2_ref=np.median(rr**2),med_d2_oldrival=np.median(old**2),med_d2_reopt=np.median(new**2)))
    log['contributions']=out;log['max_contribution_error']=max(errs,default=None)
    table('amend_contributions_summary',pd.DataFrame(out),'challenger reference')
def adc():
    val=-np.log(S[:,:,1])/1500
    ok=(val<=.0015)&(S[:,:,1]>0)
    log['adc']=dict(retained=ok.mean(),min_signal=S[:,:,1].min(),dev=ok[keep][:,kidx([60,65,70])].mean(0),max_adc=val.max(),threshold=np.exp(-2.25))
    out=[]
    for r in ['EVAL','DEV']:
        for s,x in groups[r].items():
            a,b=ok[x.g1,kidx(x.k1)],ok[x.g2,kidx(x.k2)]
            out.append(dict(rows=r,stratum=s,retained_both=weights(x)@(a&b),inclusion_changes_between_samples=weights(x)@(a!=b),excluded_both=weights(x)@(~a&~b)))
    compare('adc_panel',pd.DataFrame(out),csv(M/'adc/adc_panel_strata.csv'),['rows','stratum'])
    x=groups['DEV']['step+_up'];a=S[x.g1,kidx(70)]-S[x.g1,kidx(60)];b=S[x.g2,kidx(65)]-S[x.g1,kidx(65)]
    local=pd.DataFrame([(*label(j),np.median(a[:,j]),np.median(b[:,j]),np.median(a[:,j]/b[:,j])) for j in range(20) if j%10],columns='Delta b rate_med packing_med ratio_med'.split())
    compare('local',local,csv(M/'local_sensitivity.csv'),['Delta','b'])
def example(pk):
    if not all(p in pk for p in ['A3','SIX']):return
    x=pk['A3'].query("stratum=='step+_same'").sort_values('ADJ')
    y=x.iloc[len(x)//2];g=int(y.g1);a=int(y.ADJ_r1g);b=int(y.ADJ_r2g);k=int(y.ADJ_r1k)
    Z=S[:,:,proto['SIX']]
    names=['%d/%d'%label(j)+(' (A3)' if j in proto['A3'] else '') for j in proto['SIX']]
    rep=lambda x:dict(zip(names,x.round(6)))
    v=dict(g1=g,g2=g,k1=60,k2=70,vi1=vi[g],V1=V[g],rho1=rho[g],rival=dict(g1=a,g2=b,k1=k,k2=k,vi1=vi[a],vi2=vi[b]),
       d_A3=y.ADJ,d_SIX_own=pk['SIX'].loc[y.name,'ADJ'],truth_diff_SIX_shells=rep(Z[g,kidx(70)]-Z[g,kidx(60)]),
       rival_diff_SIX_shells=rep(Z[b,kidx(k)]-Z[a,kidx(k)]),sd_diff_SIX_shells=rep(np.sqrt(2*np.diag(cov('SIX',primary)))))
    log['rival_example']=v;log['weighted_median_A3']=quant(x.ADJ.to_numpy(),weights(x))
    def dif(a,b):
        if isinstance(a,dict):return list(a.keys())!=list(b.keys()) and set(a)!=set(b) or any(dif(t,b[k]) for k,t in a.items())
        return not np.isclose(a,b,atol=1e-10,rtol=1e-10)
    log['diffs']['rival_example.json']=dif(v,read(T/'rival_example.json'))
def tables(a,b):
    scans,ce,nb,n=[pd.concat([a[j],b[j]],ignore_index=True) for j in [1,2,4,6]]
    keys='set protocol scenario rows'
    cols=keys.split()
    info=scans.groupby(cols,as_index=False).agg(**{f+'_worst':(f+'_frac_ge_dcrit','min') for f in ['ADJ','BROAD','ANYRATE','OPP','OPP_ANY']},ADJ_mean=('ADJ_frac_ge_dcrit','mean'),ADJ_median_worst=('ADJ_wmedian','min'))
    table('information_summary',info,keys)
    per=ce.groupby(cols+['step_stratum'],as_index=False).ceiling.min()
    table('ceiling_by_stratum',per,keys+' step_stratum')
    table('ceiling_summary',per.groupby(cols,as_index=False).agg(ceiling_worst=('ceiling','min'),ceiling_mean=('ceiling','mean')),keys)
    n['set']=np.where(n.protocol.isin(orig),'original','amendment')
    table('noisy_summary',n[n.endpoint=='K'],keys+' variant')
    table('contrast_vs_fit_EVAL',n[(n.rows=='EVAL')&(n.scenario==primary)],'protocol variant endpoint')
    table('noiseless_all',nb,keys.replace('scenario','variant')+' stratum')
    choose=core+a[0]+[p for p in proto if p not in orig]
    dev=nb[(nb.rows=='DEV')&(nb.variant=='ORD')&nb.protocol.isin(choose)]
    g=dev.groupby('protocol',as_index=False).agg(worst_correct_sign=('correct','min'),worst_med_oriented=('median_oriented','min'),
        worst_reversed=('reversed','max'),worst_barely=('barely_responds','max'),worst_false_at5=('false_at_t','max'),worst_q95_null=('q95_abs','max'),worst_QP=('Q_P','max'))
    table('noiseless_summary_DEV_ORD',g[~g.protocol.str.startswith('SIXr')],'protocol')
    log['noiseless_DEV']=g.set_index('protocol').to_dict('index')
    cost=[]
    for p in choose:
        dw=sum(dirs[p]);adc1=1 in proto[p]
        grad=max(290*math.sqrt(v/6000*(19-8/3)/(d-8/3)) for d,v in map(label,proto[p]))
        sh=' | '.join(str(h)+':'+(','.join(str(v) for d,v in map(label,proto[p]) if d==h) or '-') for h in [19,49])
        cost.append(dict(protocol=p,set='original' if p in orig else 'amendment',n_dwi=dw,shells=sh,has_b1500=adc1,max_gradient_mT_m=round(grad,1),feasible_300=grad<=300,
           minutes_fixed_inclusion=round((dw+17)*3.8/60,2),minutes_with_ADC_screen=round((dw+17+34*(not adc1))*3.8/60,2)))
    table('cost_feasibility',pd.DataFrame(cost),'protocol set')
    log['cost']=cost
    k=['protocol','rows','scenario']
    inj=csv(R/'numerics/mc_inject.csv').groupby(k+['sensitivity']).ADJ_frac_ge_dcrit.min().groupby(level=k).agg(inject_mean='mean',inject_sd='std')
    lin=csv(R/'numerics/binterp.csv').groupby(k).ADJ_frac_ge_dcrit.min().rename('binterp')
    ref1=csv(R/'numerics/refined_rivals.csv').groupby(k).agg(ref_BROAD=('BROAD_frac_ge_dcrit','min'),ref_ANY=('ANYRATE_frac_ge_dcrit','min'))
    base1=info[info['set']=='original'].set_index(k).rename(columns={'ADJ_worst':'base_ADJ','BROAD_worst':'base_BROAD','ANYRATE_worst':'base_ANY'})
    num=inj.join(lin).join(ref1).join(base1).reset_index()
    table('numerics_summary',num[num.scenario.isin([primary,high])],'protocol rows scenario')
    pk={**a[3],**b[3]}
    contributions(pk);example(pk);adc()
    branch=read(T/'branches.json')
    for r,z in log['branches'].items():
        claim=branch['branches'][r]
        check=log.setdefault('derived_branch_diff',{}).setdefault(r,{})
        for j in (1,2,3,4):
            h=next(v for k,v in claim.items() if k.startswith(str(j)+'_'))
            check[str(j)]=h['holds_original' if j==4 else 'holds']!=z['verdict']['3_gated' if j==3 else str(j)]
        check['equivalent_list']=set(claim['2_triplet_equivalent']['triplets_within_0p10'])!=set(z['thermal']['equivalent'])
        check['noise_DEV_max_error']=max(abs(val-log['original_A']['DEV'][sc][p]['adj']) for sc,m in claim['6_noise_dependence']['worst_frac_DEV_by_scenario'].items() for p,val in m.items())
def clean(v):
    if isinstance(v,dict):return {str(k):clean(a) for k,a in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [clean(a) for a in v]
    if isinstance(v,np.generic):v=v.item()
    return None if isinstance(v,float) and not math.isfinite(v) else v
def numerical_verdict():
    for r in ('EVAL','DEV'):
        br=log['branches'][r]
        for key,x in log.get('numerical_research',{}).items():
            z=x[r+'_checks']
            h=z['maximum']
            z['branch4_proxy']=max(h['ceiling'],h['high'])<.8
            z['branch5_proxy']=bool(z['equivalent'])!=br['verdict']['2'] or z['branch4_proxy']!=br['verdict']['4'] or (h['adj']>=.8) or min(z['gaps'])>=.1
        br['verdict']['5_fixed_bounds_only']=br['verdict'].pop('5_proxies_only')
        br['verdict']['5_recomputed_bound_proxy']=any(x[r+'_checks']['branch5_proxy'] for x in log.get('numerical_research',{}).values())
        br['verdict']['5_physical_correction']='unresolved: unknown joint Monte Carlo covariance'
def finish(a,b):
    numerics(a[3]);adjudicate(a);tables(a,b);numerical_verdict()
    print(log['diffs'],flush=True)
    if '--check' in sys.argv:
        prior=read(dest)
        current=clean(log)
        changes=[k for k in set(prior)|set(current) if k!='pytest' and prior.get(k)!=current.get(k)]
        print('Rerun changed keys excluding pytest timing:',changes)
        if changes or log['pytest']['code']:raise SystemExit(1)
    else:
        dest.write_text(json.dumps(clean(log),allow_nan=False,indent=1),encoding='utf-8')


def extra_numerics():
    # MC-adjusted pseudo-distances are a sensitivity only. They need not form
    # a Euclidean metric and cannot certify an actual power bound.
    se,alt=aux()
    if se is None:return
    out=log['numerical_research']={}
    for p in orig:
        for model,X in [('linear',alt),('mc_cancel_reoptimized',S)]:
            Y=whiten(p,primary,X)
            var=(se[:,:,proto[p]]**2/np.diag(cov(p,primary))).sum(2) if X is S else None
            if var is not None:
                j=kidx([60,65,70]);ids=np.vstack([adj*len(K)+k for k in j])
                q=np.column_stack([st['g'+i]*len(K)+kidx(st['k'+i]) for i in '12'])
                L=Y.reshape(-1,len(proto[p]))
                u=cKDTree(L[q].reshape(len(q),-1)).sparse_distance_matrix(cKDTree(L[ids].reshape(len(ids),-1)),np.sqrt(dc**2+4*var.max()),output_type='coo_matrix')
                e=q[u.row];h=ids[u.col]
                dif=u.data**2-((e!=h)*(var.flat[e]+var.flat[h])).sum(1)
                d=np.full(len(q),np.inf)
                np.minimum.at(d,u.row,np.sqrt(np.maximum(0,dif)))
            else:d=distances(Y)
            for r in ['DEV','EVAL']:
                y=out.setdefault(model,{}).setdefault(r,{})
                y[p]=dict(adj=smallest(d,r),ceiling=min(ceiling(p,primary,r,Y,variance=var)[0].values()),
                    high=min(ceiling(p,high,r,Y*2,variance=None if var is None else var*4)[0].values()))
    for model,z in out.items():
        for r,y in list(z.items()):
            x=y['SIX']
            both=[p for p in trips if abs(y[p]['adj']-x['adj'])<=.1+1e-12 and abs(y[p]['ceiling']-x['ceiling'])<=.1+1e-12]
            z[r+'_checks']=dict(equivalent=both,maximum={k:max(h[k] for h in y.values()) for k in x},
                gaps=[x['adj']-y[p]['adj'] for p in log['selection']['names'][:2]])
def main():
    if any(not exists(ROOT/cfg['dictionaries'][k]) for k in ['primary','sensitivity']):
        log['incomplete']='dictionary missing'
        if '--check' not in sys.argv:dest.write_text(json.dumps(clean(log),indent=1))
        return
    prepare()
    a=base(R,orig)
    b=base(M,amend(a[0]))
    extra_numerics()
    finish(a,b)



def figures():
    # Only during Step 2, use the study's plotting functions to check PNG/PDF
    # identity. Never execute its writer/main. Render entirely in memory.
    import io,tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        os.environ['MPLCONFIGDIR']=tmp
        sys.path.insert(0,str(P/'src'))
        import s07_report as plot
        def check(fig,name):
            png=io.BytesIO();pdf=io.BytesIO()
            fig.savefig(png,format='png')
            fig.savefig(pdf,format='pdf')
            def normalize(b):return re.sub(rb'D:[0-9]{14}',b'D:00000000000000',b)
            ref=P/'figures'/name
            print(name,'PNG pixels',np.array_equal(np.asarray(Image.open(png)),np.asarray(Image.open(ref.with_suffix('.png')))),
                'PDF except date',normalize(pdf.getvalue())==normalize(ref.with_suffix('.pdf').read_bytes()))
            plot.plt.close(fig)
        plot.save=check
        _,names=plot.selection();am=list(plot.amended_names());sel=list(dict.fromkeys(names.values()))
        ea=plot.expA_strata();info=plot.info_table(ea)
        ce,per=plot.ceiling_table(plot.ceilings())
        n=plot.noisy_table(plot.noisy())
        plot.fig_heat(info,core+sel,'Worst-stratum separation by noise scenario (original protocols, development rows)','F1_separation_heatmap')
        plot.fig_below(ea,core[:5]+sel,'F2_fraction_below_dcrit')
        plot.fig_ceil(per,core[:5]+sel,'F3_ceilings_by_stratum')
        plot.fig_response(plot.noiseless(),core[:5]+sel,'F4_step_response_vs_packing')
        plot.fig_noise_info(info,n,core+sel,'F5_separation_vs_estimator')
        plot.fig_trip_scatter(info,ce,names,am,'F6_six_vs_triplets')
        if exists(R/'expA/cases_th_s1_n16.pkl'):plot.fig_rival('F7_rival_pair_example')
        plot.fig_heat(info,['SIX','A3']+sel+am,'Amendment A1 (exploratory): separation of b1500 designs','FA1_amend_heatmap')
        plot.fig_amend(info,ce,n,am,['SIX','A3','A2','A4']+sel,'FA2_amend_summary')
def claims():
    claims_hashes()
    l=read(dest);d=read(P/'reports/decision.json');t=read(T/'branches.json')
    print('decision details as derived',d['branch_details']==t['branches'])
    names=l['selection']['names']
    print('frozen names',list(d['frozen_selection'].values())==names)
    v=pd.DataFrame(l['original_noisy']+l['amendment_noisy'])
    e=v.query("rows=='EVAL' and endpoint=='K'").set_index(['protocol','scenario','variant'])
    g=csv(T/'information_summary.csv').query("rows=='EVAL' and scenario=='th_s1_n16'").set_index('protocol')
    def row(p):
        k='original_A' if p in orig else 'amendment_A'
        a,b=[l[k]['EVAL'][sc][p] for sc in (primary,high)]
        h=e.loc[(p,primary,'ORD')]
        return a,b,h
    for key,p in zip(['SIX','A3','info_triplet','practical_triplet','conventional_triplet'],['SIX','A3']+names):
        a,b,h=row(p)
        for f,value in zip(['worst_ADJ_frac','worst_ceiling','worst_noisy_correct_ORD_calibrated'],[a['adj'],a['ceiling'],h.worst_correct]):
            if round(value,3)!=d['key_numbers_EVAL_primary'][f][key]:print('decision mismatch',key,f,value)
    lines=(P/'reports/final.md').read_text(encoding='utf-8').splitlines()
    for start,ps in [(44,core+names),(112,core+names),(151,['SIX','A2','A2+1500',names[0]+'+1500r19-3450',names[2]+'+1500r19-3450','SIXr19-6000','A3+1500r19-6000','A4+1500'])]:
        for i,p in enumerate(ps,start):
            a,b,h=row(p)
            if start==44:values=[a['adj'],b['adj'],g.loc[p].BROAD_worst,g.loc[p].OPP_worst,a['ceiling'],b['ceiling']]
            if start==112:values=[h.worst_correct,h.mean_correct,h.worst_false,h.mean_abstain,h.mean_abs_err_EVAL]
            if start==151:values=[a['adj'],a['ceiling'],h.worst_correct,h.worst_false]+[e.loc[(p,s,j)].worst_correct if (p,s,j) in e.index else None for s,j in [(high,'ORD'),(primary,'DW')]]
            fields=lines[i-1].replace('*','').strip('|').split('|')[1:]
            for f,val in zip(fields,values,strict=True):
                if val is None and not re.search('[0-9]',f):continue
                if abs(float(f)-val)>.5*10**(-len(f.strip().split('.')[-1]))+1e-12:print('final.md',i,p,f,val)
    figures()
if __name__=='__main__':
    if '--claims' in sys.argv:claims()
    else:main()
