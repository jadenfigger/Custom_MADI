import numpy as np
import json,hashlib
from pathlib import Path
C=json.loads(Path('config/design.json').read_text())
channels=[(k,x,b) for k in C['gaps']+['A','B'] for x in 'xy' for b in C['b']]
arms={k:list(range(12))+extra for k,extra in zip(('D','AB','AA'),[list(range(4))+list(range(8,12)),list(range(12,20)),list(range(12,16))*2])}

def rng(*key):
    words=np.frombuffer(hashlib.sha256(json.dumps(key).encode()).digest(),'<u4')
    return np.random.default_rng(np.random.SeedSequence([C['seed'],*words]))

def lobes(k,b):
    if isinstance(k,str):
        start,d,w=15+10*np.arange(5),10,np.array(C[k])
    else:
        start,d,w=np.array([32-k/2,40+k/2]),8,np.ones(2)
    return start,d,w*np.sqrt(b/(w@w*3*d/8))

def q(t,k,b,der=0):
    start,d,a=lobes(k,b)
    u=(np.asarray(t)[...,None]-start)/d
    z=np.pi*u
    f=[np.sin(z)**2,np.pi/d*np.sin(2*z),2*(np.pi/d)**2*np.cos(2*z)][der]
    return np.where((u>=0)&(u<=1),f,0)@a

def observations(signal,panel,case,sd,draw):
    base=sd*rng(panel,case,sd,draw,'base').normal(size=12)
    return {k:signal.real[idx]+np.r_[base,sd*rng(panel,case,sd,draw,k).normal(size=8)] for k,idx in arms.items()}
