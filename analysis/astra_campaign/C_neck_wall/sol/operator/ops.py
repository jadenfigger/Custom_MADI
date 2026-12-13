"""Study C operator checks. Does not submit jobs or modify simulation results."""
import hashlib, json, os, subprocess, sys, zipfile
from pathlib import Path
from importlib.metadata import version

groups = ('signals','calibration','inference')
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def require(test, message):
    if not test:
        raise SystemExit('STOP: '+message)

def keys(stage):
    return Path('sol',stage+'.txt').read_text().splitlines()

def preflight():
    require(sys.version_info[:3]==(3,11,9),'expected Python 3.11.9')
    for line in Path('environment/requirements.txt').read_text().splitlines():
        pkg,v=line.split('==')
        require(version(pkg)==v,pkg+' version mismatch')
    for p,h in json.loads(Path('operator/files.json').read_text()).items():
        require(digest(p)==h,'file changed '+p)
    subprocess.run([sys.executable,'sol/control.py','verify'],check=True)
    print('PASS: environment and both manifests')

def status():
    names={p.name for p in Path('raw').iterdir()}
    for stage in groups:
        missing=[]
        for i,k in enumerate(keys(stage),1):
            if k+'.lock' in names or k+'.npz' not in names or k+'.npz.json' not in names:
                missing.append(i)
        n=len(keys(stage))
        print(stage, n-len(missing),'of',n,'pairs without lock. Seal:',stage+'.ok' in names)
        if missing:
            print('First incomplete indices:',missing[:20])
    print('Canary seal:', 'canary.ok' in names, 'Thresholds:', 'thresholds.json' in names)
    print('Counts alone do not verify hashes or scheduler state.')

def package():
    preflight()
    require(json.loads(Path('raw/canary.ok').read_text())['receipt']==digest('raw/canary.json'),'canary hash')
    subprocess.run([sys.executable,'sol/control.py','return'],check=True)
    expected=set(json.loads(Path('sol/jobs.json').read_text()))
    require(len(expected)==7620,'wrong key count')
    require(not list(Path('raw').glob('*.lock')),'locks remain')
    for suffix in ['.npz','.npz.json']:
        require({p.name[:-len(suffix)] for p in Path('raw').glob('*'+suffix)}==expected,'wrong keys '+suffix)
    for k in sorted(expected):
        meta=json.loads(Path('raw',k+'.npz.json').read_text())
        require(meta['id']==k and meta['sha']==digest(Path('raw',k+'.npz')),'sidecar '+k)
    name=Path('C-return.zip')
    tmp=Path('C-return.partial')
    require(not name.exists() and not tmp.exists() and not Path('C-return.sha256').exists(),'archive exists, preserve it first')
    files=set(json.loads(Path('sol/upload.json').read_text()))|{'sol/upload.json'}
    for folder in ['raw','operator','accounting','failed']:
        files.update(p.as_posix() for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for pat in ['slurm.*.out','slurm.*.err']:
        files.update(p.name for p in Path('.').glob(pat))
    with zipfile.ZipFile(tmp,'x',allowZip64=True) as z:
        for filename in sorted(files):
            p=Path(filename)
            require(not p.is_symlink() and p.resolve().is_relative_to(Path.cwd().resolve()),filename)
            z.write(p,filename,compress_type=zipfile.ZIP_STORED if p.suffix=='.npz' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None,'ZIP CRC failed')
    tmp.rename(name)
    h=digest(name)
    with Path('C-return.sha256').open('x') as f:
        f.write(h+'  C-return.zip\n')
    print('RETURN READY',name.stat().st_size,'bytes',h)

if __name__=='__main__':
    {'preflight':preflight,'status':status,'pack':package}[sys.argv[1]]()
