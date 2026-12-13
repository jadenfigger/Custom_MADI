"""Compute-node guards. All paths are relative to the submission directory."""
import sys,os,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from artifacts import sha,read,write
from gate import require
import production as p
from design import C

def need(ok,reason):
    if not ok: raise RuntimeError(reason)

def verify():
    for name,digest in json.loads(Path('sol/upload.json').read_text()).items():
        need(sha(name)==digest,name)
    return require(Path('logs/gate01'))

def main():
    mode=sys.argv[1]
    digest=verify()
    if mode=='verify': return
    site=json.loads(Path('raw/canary.json').read_text())
    need(site['digest']==digest and site['passed'],'canary')
    if mode=='return':
        for group in ('signals','calibration','inference'):
            records=json.loads(Path('raw/'+group+'.ok').read_text())
            for key in Path('sol/'+group+'.txt').read_text().splitlines():
                need(sha(p.path(key))==records[key],key)
            if group=='calibration':
                need(sha('raw/thresholds.json')==records['thresholds'],'calibration')
        print('All stage receipt hashes match')
        return
    if mode=='canary':
        write('raw/canary.ok',dict(receipt=sha('raw/canary.json')))
        return
    stage=sys.argv[2] if mode=='task' else mode.removeprefix('seal-')
    previous={'signals':'canary','calibration':'signals','inference':'calibration'}[stage]
    need(Path('raw/'+previous+'.ok').exists(),previous)
    keys=Path('sol/'+stage+'.txt').read_text().splitlines()
    if mode=='task':
        need(sys.argv[3] in keys,'manifest')
        return
    hashes={}
    for key in keys:
        path=p.path(key)
        data=read(path)
        need(data['id']==key and not path.with_suffix('.lock').exists(),key)
        hashes[key]=sha(path)
    if stage=='signals': p.audit()
    if stage=='calibration':
        write('raw/thresholds.json',p.thresholds())
        hashes['thresholds']=sha('raw/thresholds.json')
    write('raw/'+stage+'.ok',hashes)

if __name__=='__main__': main()
