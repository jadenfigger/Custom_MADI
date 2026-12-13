import sys,hashlib,json,time,os
from pathlib import Path
import numpy as np
from graded import solve
from reference import truth
from physics import echo
from concurrent.futures import ProcessPoolExecutor

cases=[(2,0,1.5),(3,.04,1.5)]
ks=['A','B',2]
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def signature():
    return hashlib.sha256(''.join(digest(p) for p in ['config/design.json','design.py','graded.py','physics.py','reference.py','tests/refine.py']).encode()).hexdigest()[:16]
def job(args):
    mode,i,h,dt=args
    f=Path('logs')/(signature()+'_'+str(mode)+'_'+str(i)+'_'+str(h)+'_'+str(dt)+'.json')
    if f.exists():
        data=json.loads(f.read_text())
        if digest(f)!=f.with_suffix('.sha').read_text() or data['args']!=list(args): raise ValueError(f)
        return data
    t=time.perf_counter()
    case=cases[i]
    if mode=='ref':
        signals=[truth(case,(k,'x',3),h,dt).real for k in ks]
    elif mode=='y':
        signals=[echo(case,(k,'y',3),h,dt).real for k in ks]
    else:
        signals=list(solve(case,ks if mode=='fv' else ['A'],h,dt))
    data=dict(args=args,s=signals,seconds=time.perf_counter()-t)
    tmp=f.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.rename(f)
    f.with_suffix('.sha').write_text(digest(f))
    print(data,flush=True)
    return data

def jobs():
    yield 'corner',0,.015625,.05
    for i in range(2):
        for h in [.03125,.0625,.125,.25,.5]:
            yield 'fv',i,h,.05
        for mode in ['fv','ref','y']:
            for dt in [.2,.1,.05]:
                if mode!='fv' or dt!=.05: yield mode,i,.125,dt
        for h in [.5,.25,.0625,.03125]:
            yield 'y',i,h,.05
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(job,jobs()))
