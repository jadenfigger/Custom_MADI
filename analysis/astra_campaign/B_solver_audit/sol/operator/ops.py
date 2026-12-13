"""Study B operator checks. Does not submit jobs or modify results. Run from the study root."""
import hashlib, json, subprocess, sys, zipfile
from importlib.metadata import version
from pathlib import Path

RUN = Path('raw/sol_prod')


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(test, message):
    if not test:
        raise SystemExit('STOP: ' + message)


def keys():
    return Path('sol/shards.txt').read_text().splitlines()


def preflight():
    require(sys.version_info[:3] == (3, 11, 9), 'expected Python 3.11.9, got ' + sys.version.split()[0])
    for line in Path('environment/requirements.lock.txt').read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        pkg, v = line.split('==')
        require(version(pkg) == v, f'{pkg} version mismatch: have {version(pkg)}, need {v}')
    for p, h in json.loads(Path('operator/files.json').read_text()).items():
        require(digest(p) == h, 'file changed ' + p)
    subprocess.run([sys.executable, 'sol/control.py', 'verify'], check=True)
    print('PASS: environment and both manifests')


def status():
    shards = RUN / 'shards'
    names = {p.name for p in shards.iterdir()} if shards.exists() else set()
    missing = [i for i, k in enumerate(keys(), 1)
               if f'shard_{k}.lock' in names or f'shard_{k}.npz' not in names or f'shard_{k}.json' not in names]
    n = len(keys())
    print('shards', n - len(missing), 'of', n, 'complete without lock')
    if missing:
        print('First incomplete one-based indices:', missing[:20])
    print('Canary seal:', Path('raw/canary.ok').exists(), ' Shards seal:', Path('raw/shards.ok').exists())
    print('Counts alone do not verify hashes or scheduler state.')


def package():
    preflight()
    require(json.loads(Path('raw/canary.ok').read_text())['receipt'] == digest('raw/canary.json'), 'canary hash')
    subprocess.run([sys.executable, 'sol/control.py', 'return'], check=True)
    expected = set(keys())
    require(len(expected) == 128, 'wrong key count')
    require(not list((RUN / 'shards').glob('*.lock')), 'locks remain')
    for suffix in ['.npz', '.json']:
        got = {p.name[len('shard_'):-len(suffix)] for p in (RUN / 'shards').glob('shard_*' + suffix)}
        require(got == expected, 'wrong keys ' + suffix)
    name, tmp, side = Path('B-return.zip'), Path('B-return.partial'), Path('B-return.sha256')
    require(not name.exists() and not tmp.exists() and not side.exists(), 'archive exists, preserve it first')
    files = set(json.loads(Path('sol/upload.json').read_text())) | {'sol/upload.json'}
    for folder in ['raw', 'derived', 'operator', 'accounting', 'failed']:
        if Path(folder).exists():
            files.update(p.as_posix() for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for pat in ['slurm.*.out', 'slurm.*.err']:
        files.update(p.name for p in Path('.').glob(pat))
    root = Path.cwd().resolve()
    with zipfile.ZipFile(tmp, 'x', allowZip64=True) as z:
        for filename in sorted(files):
            p = Path(filename)
            require(not p.is_symlink() and p.resolve().is_relative_to(root), filename)
            z.write(p, filename, compress_type=zipfile.ZIP_STORED if p.suffix == '.npz' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None, 'ZIP CRC failed')
    tmp.rename(name)
    h = digest(name)
    with side.open('x', newline='\n') as f:
        f.write(h + '  B-return.zip\n')
    print('RETURN READY', name.stat().st_size, 'bytes', h)


if __name__ == '__main__':
    {'preflight': preflight, 'status': status, 'pack': package}[sys.argv[1]]()
