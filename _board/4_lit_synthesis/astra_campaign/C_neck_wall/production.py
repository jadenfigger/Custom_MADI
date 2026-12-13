"""One CPU per shard. Only the CLI dispatches jobs after a verified site receipt."""
from itertools import product
from pathlib import Path
import time,json
import numpy as np
from design import C,channels,arms,observations
from physics import echo
from reference import truth
from graded import solve
from decoder import Library
from artifacts import read,dump,write,sha

root=Path('raw')
dense=[C['dense'],*C['train'][1:]]
test=list(product(*C['test']))
validation=list(product(*C['validation']))
corners=[i for i,(w,p,d) in enumerate(test) if p in (0,.06) and d==C['audit_D']]
low=[(k,x,b) for k in 'AB' for x in 'xy' for b in C['low']]
sdlist=[p[2] for p in C['panels'][:3]]
block=50

def signal_jobs():
    for stage,cases in [('train',product(*dense)),('cal',validation),('test',test),('shift',test),
                        ('space',test),('time',test)]:
        for i,case in enumerate(cases):
            if stage in ('space','time') and i not in corners: continue
            for j,ch in enumerate(channels+(low if stage=='test' else [])):
                yield f'{stage}-{i:03}-{j:02}',(stage,case,ch)

def signal(stage,case,ch):
    k,x,b=ch
    if stage=='train':
        if x=='x': return complex(next(solve(case,[k],1/32,.05,b=b)))
        return echo(case,ch,1/32,.05)
    return truth(case,ch,1/32 if stage=='space' else 1/64,.05 if stage=='time' else .025,5 if stage=='shift' else 4)

def panels():
    for j,sd in enumerate(sdlist):
        yield 'cal'+str(j),'cal',sd,C['calibration'],8
    yield 'calDense','cal',sdlist[0],C['calibration'],8
    for name,c,sd,n in C['panels']:
        yield name,'test' if c==4 else 'shift',sd,n,20
    for name in ['dense','plus','minus','refit']:
        yield name,'test',sdlist[0],1000,20

def fit_jobs():
    for name,stage,sd,n,count in panels():
        for i,t in product(range(count),range(0,n,block)):
            yield f'{name}-{i:03}-{t:04}',(name,stage,sd,i,t)

def path(key):
    return root/(key+'.npz')

def vector(stage,i,n=20):
    v=[]
    for j in range(n):
        key=f'{stage}-{i:03}-{j:02}'
        d=read(path(key))
        if d['unit']!='S/S0' or d['id']!=key or d['echo'].shape!=(): raise ValueError(key)
        v.append(complex(d['echo']))
    return np.array(v)

def audit():
    diffs=[]
    for i in corners:
        for mode in ['space','time']:
            d=(vector(mode,i)-vector('test',i)).real
            if max(abs(d))>C['limits'][0] or max(abs(d[12:16]-d[16:]))>C['limits'][1]:
                raise ValueError('Refine and reverify before inference')
            diffs.append(d)
    return np.array(diffs)

def libraries(fine):
    S=np.array([vector('train',i).real for i in range(126)]).reshape(7,6,3,20)
    if not fine: S=S[[0,3,6]]
    return {arm:Library(dense if fine else C['train'],S[...,idx]) for arm,idx in arms.items()}

def predict(lib,signal,key,case,sd,t):
    records=[]
    attempts=[]
    residuals=[]
    for draw in range(t,t+block):
        obs=observations(signal,key,case,sd,draw)
        for arm,y in obs.items():
            r=lib[arm].fit(y,sd)
            attempts.append(r['attempts'])
            if r['failure']:
                records.append([1]+[0]*15)
                residuals.append(np.zeros(20))
            else:
                records.append([0,*r['par'],r['chi'],r['delta'],r['sensitivity'],*r['distance'],
                                *r['bound'],*r['equivalent'],r['ambiguous']])
                residuals.append(r['residual'])
    return dict(pred=np.array(records,float).reshape(block,3,16),attempts=np.stack(attempts),residuals=np.stack(residuals))

def collect(name,n,count):
    rows=[]
    for i in range(count):
        parts=[]
        for t in range(0,n,block):
            key=f'{name}-{i:03}-{t:04}'
            d=read(path(key))
            m=144 if name in ('dense','calDense') else 48
            if d['id']!=key or d['unit']!='um,um/ms,um2/ms' or d['pred'].shape!=(block,3,16) or d['attempts'].shape!=(3*block,m,12) or d['residuals'].shape!=(3*block,20):
                raise ValueError(key)
            if np.any((d['pred'][:,:,2]<0)|(d['pred'][:,:,2]>.0800000001)): raise ValueError(key)
            parts.append(d['pred'])
        rows.append(np.concatenate(parts))
    return np.stack(rows)

def thresholds():
    out={}
    for name,stage,sd,n,count in panels():
        if stage!='cal': continue
        pred=collect(name,n,count)
        if pred[...,0].any(): raise ValueError('calibration failure')
        out[name]=np.max(np.quantile(pred[...,5],C['quantile'],axis=1),axis=0)
    return out

def execute(key):
    p=path(key)
    if p.exists():
        read(p)
        return
    lock=p.with_suffix('.lock')
    lock.touch(exist_ok=False)
    start=time.perf_counter()
    jobs=dict(signal_jobs())
    if key in jobs:
        output=dict(echo=signal(*jobs[key]),unit='S/S0')
    else:
        name,stage,sd,i,t=dict(fit_jobs())[key]
        if stage!='cal':
            if not (root/'thresholds.json').exists(): raise RuntimeError('freeze first')
            shifts=audit()
        s=vector(stage,i)
        if name in ('plus','minus'):
            s+=C['limits'][0]*(1 if name=='plus' else -1)
        if name=='refit': s+=shifts[np.argmax(np.linalg.norm(shifts,axis=1))]
        source={'calDense':'cal0','plus':'primary','minus':'primary','refit':'primary','dense':'primary'}.get(name,name)
        output=predict(libraries(name in ('dense','calDense')),s,source,i,sd,t)
        output['unit']='um,um/ms,um2/ms'
    dump(p,id=key,seconds=time.perf_counter()-start,**output)
    read(p)
    lock.unlink()

def integrity():
    expected=dict(signal_jobs())|dict(fit_jobs())
    present=[p.stem for p in root.glob('*.npz')]
    if sorted(expected)!=sorted(present) or list(root.glob('*.lock')): raise ValueError('incomplete or duplicate return')
    for key in dict_signals:
        d=read(path(key))
        if d['id']!=key or d['unit']!='S/S0' or d['echo'].shape!=(): raise ValueError(key)
    if len(list(root.glob('*.npz.json')))!=len(expected): raise ValueError('receipt count')
    audit()
    if json.loads((root/'thresholds.json').read_text())!={k:v.tolist() for k,v in thresholds().items()}:
        raise ValueError('threshold drift')
    for name,stage,sd,n,count in panels():
        collect(name,n,count)
        if name=='primary':
            check=predict(libraries(False),vector(stage,0),name,0,sd,0)
            original=read(path('primary-000-0000'))
            np.testing.assert_allclose(check['pred'][:,:,:6],original['pred'][:,:,:6],atol=1e-7,rtol=1e-7)

dict_signals=dict(signal_jobs())
