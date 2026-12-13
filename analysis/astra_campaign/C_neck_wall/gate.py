import csv,json,io,time,sys,traceback
from pathlib import Path
import numpy as np
from artifacts import write,atomic,sha,sources,encode
from tests import checks,pipeline
from tests.bench import benchmark
from tests.refine import jobs,signature
from design import C

def verify(folder):
    folder.mkdir(parents=True,exist_ok=False)
    manifest=sources()
    write(folder/'manifest.json',manifest)
    rows=[]
    evidence={}
    def save(name,value): evidence[name]=value
    def check(name,value,tol,units='normalized'):
        nonlocal last
        now=time.perf_counter()
        value=float(value)
        ok=np.isfinite(value) and 0<=value<=tol
        rows.append(dict(id=name,stage=stage,inputs=inputs,seed=C['seed'],expected=0,
                  observed=value if np.isfinite(value) else 'invalid',tolerance=tol,units=units,
                  passed=bool(ok),seconds=now-last,artifact=str(folder/'evidence.json')))
        last=now
        if not ok: print('FAIL',rows[-1],flush=True)
    def profile(check,save):
        bench=benchmark()
        save('profile',bench)
        check('peak',bench['peak_bytes'],8*1024**3,'bytes')
        check('repeat',max(bench[k]['repeat'] for k in ['train','reference','decoder16']),1e-10)
        check('timings',int(any(len(bench[k]['seconds'])!=3 or bench[k]['median']<=0 for k in ['train','reference','decoder16','factor','reuse'])),0)
    stages=[(checks.waves,'20 channels dt=.005'),(checks.transport,'h=.5 P=.02 D=1.5 w=2'),
            (checks.independent,'b=3 D=1.5 full rectangle and y slit'),(checks.refinement,'cases 2/0 and 3/.04 D=1.5, see evidence'),
            (checks.decoding,'128 draws, toy 2x2x3 library'),(pipeline.pipeline,'synthetic panels, x slit, design'),
            (profile,'gap2 x b3 h=.125 dt=.05,16 draws')]
    for fn,inputs in stages:
        stage=fn.__name__
        print(stage,flush=True)
        last=time.perf_counter()
        try:
            fn(check,save)
            if stage=='pipeline': pipeline.corrupt(folder,check)
        except Exception:
            save(stage+'_failure',traceback.format_exc())
            check(stage+'_exception',1,0)
    evidence['cache']={str(p):sha(p) for p in sorted(Path('logs').glob(signature()+'*.json'))}
    check('cache_count',abs(len(evidence['cache'])-len(list(jobs()))),0)
    check('source_change',int(manifest!=sources()),0)
    write(folder/'evidence.json',evidence)
    write(folder/'verification.json',rows)
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    atomic(folder/'verification.csv',buf.getvalue().encode())
    write(folder/'receipt.json',{p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    print(folder,len(rows),sum(r['passed'] for r in rows),sha(folder/'receipt.json'),flush=True)
    if not all(r['passed'] for r in rows): raise SystemExit(1)

def require(folder,signed=True):
    receipt=folder/'receipt.json'
    for name,digest in json.loads(receipt.read_text()).items():
        if sha(folder/name)!=digest: raise ValueError(name)
    rows=json.loads((folder/'verification.json').read_text())
    if len(rows)<75 or not all(r['passed'] and np.isfinite(r['observed']) and r['observed']<=r['tolerance'] for r in rows):
        raise RuntimeError('NO-GO')
    if sources()!=json.loads((folder/'manifest.json').read_text()): raise RuntimeError('source drift')
    if signed and (folder/'GO').read_text().strip()!=sha(receipt): raise RuntimeError('sign-off missing')
    return sha(receipt)
