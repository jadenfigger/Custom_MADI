from pathlib import Path
import hashlib,json,os,time,io
import numpy as np

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,indent=2,default=lambda a:a.tolist()).encode()

def atomic(p,data):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.part'+str(time.time_ns()))
    tmp.write_bytes(data)
    if p.exists(): raise FileExistsError(p)
    tmp.rename(p)

def write(p,x):
    atomic(p,encode(x))

def dump(p,**data):
    stream=io.BytesIO()
    np.savez_compressed(stream,**data)
    atomic(p,stream.getvalue())
    write(str(p)+'.json',dict(id=p.stem,sha=sha(p),fields={k:list(np.shape(v)) for k,v in data.items()}))

def read(p):
    receipt=json.loads(Path(str(p)+'.json').read_text())
    if receipt['id']!=p.stem or receipt['sha']!=sha(p): raise ValueError(str(p))
    with np.load(p,allow_pickle=False) as archive:
        data=dict(archive)
    if receipt['fields']!={k:list(v.shape) for k,v in data.items()}: raise ValueError('fields')
    for v in data.values():
        if v.dtype.kind not in 'US' and not np.isfinite(v).all(): raise ValueError('nonfinite')
    return data

def sources():
    return {p.as_posix():sha(p) for pat in ['*.py','tests/*.py','config/*','environment/*','prereg.md','sol/inventory.json'] for p in sorted(Path('.').glob(pat)) if p.is_file()}
