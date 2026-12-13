import time,psutil,platform,sys,os
import numpy as np
from design import C,rng
from graded import solve,mesh
from physics import factor
from reference import truth
from decoder import Library

def benchmark():
    case=(3,.04,1.5)
    h=.125
    dt=.05
    ch=(2,'x',3)
    S=rng('verify','bench').uniform(0,1,(3,6,3,20))
    lib=Library(C['train'],S)
    L=mesh(case,h,4)[0]
    F=factor(L,dt)
    v=np.ones(L.shape[0])
    def decode():
        return np.stack([lib.fit(y,.0025)['attempts'] for y in S.reshape(-1,20)[:16]+.001])
    out={}
    for key,fn in [('factor',lambda:factor(L,dt).L.data),('reuse',lambda:F.solve(v)),
                   ('train',lambda:list(solve(case,[2],h,dt))),
                   ('reference',lambda:truth(case,ch,h,dt)),('decoder16',decode)]:
        ref=np.asarray(fn())
        times=[]
        diffs=[]
        for _ in range(3):
            start=time.perf_counter()
            val=np.asarray(fn())
            times.append(time.perf_counter()-start)
            diffs.append(abs(ref-val).max())
        out[key]=dict(median=np.median(times),worst=max(times),raw_bytes=ref.nbytes,
                      seconds=times,repeat=max(diffs),first=ref.flat[0].real)
    info=psutil.Process().memory_info()
    out['peak_bytes']=getattr(info,'peak_wset',info.rss)
    out['input']=[case,ch,h,dt]
    return out
