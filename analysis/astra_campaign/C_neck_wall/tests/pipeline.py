from pathlib import Path
import numpy as np
from design import C,observations,rng
from decoder import Library
from artifacts import dump,read
from outcomes import evaluate,null
from production import dense,signal_jobs,fit_jobs,predict,corners
from tests.weak import weak_x
from tests.refine import job

def pipeline(check,save):
    check('split',int(set(C['dense'])!=set(C['train'][0]+C['validation'][0]) or
                      bool(set(C['dense'])&set(C['test'][0]))),0)
    ids=[x for x,_ in signal_jobs()]+[x for x,_ in fit_jobs()]
    check('manifest',int(len(ids)!=len(set(ids)) or len(ids)!=7620 or len(corners)!=4),0)
    test=np.arange(20.)
    obs=observations(test,'verification',1,.0025,3)
    check('shared',max(abs(v[:12]-obs['D'][:12]).max() for v in obs.values()),0)
    check('noise',max(abs(null(s)['variance']/(2*s*s)-1) for s in [.001,.0025,.01]),.15,'relative')
    pred=np.zeros((20,1000,3,16))
    pred[:,:,:,2]=np.tile(np.repeat(C['test'][1],2),2)[:,None,None]
    pred[...,5]=100*pred[...,2]
    pred[:,:,[0,2],2]+=.001
    check('support',int(evaluate(pred,[.1]*3,'verify',20)['decision']!='supported'),0)
    pred[...,5]=0
    check('reject',int(evaluate(pred,[.1]*3,'verify',20)['decision']!='contradicted'),0)
    check('weak_x',abs(weak_x(.03125,.05)-job(('fv',1,.03125,.05))['s'][2]),1e-4)
    raw=rng('verify','pipeline').normal(size=(7,6,3,20))
    for fine in [False,True]:
        library=Library(dense if fine else C['train'],raw if fine else raw[[0,3,6]])
        result=library.fit(raw[0,0,0],.0025)
        check('attempts'+str(fine),abs(len(result['attempts'])-(144 if fine else 48)),0)

def corrupt(folder,check):
    p=folder/'damaged.npz'
    dump(p,signal=np.arange(20))
    read(p)
    with p.open('ab') as f: f.write(b'corrupt')
    try: read(p)
    except ValueError: check('corruption',0,0)
    else: check('corruption',1,0)
