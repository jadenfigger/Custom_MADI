"""Checksum-verified retrieval of official WAND files (GIN), pinned to one commit. Never overwrites source data.

usage: python -B retrieve.py manifest            # rebuild official_manifest.csv from the metadata clone
       python -B retrieve.py get <regex> [n]     # fetch every path matching regex, n parallel (default 4)
Every file is checked against the byte size and MD5 in its official git-annex pointer. Receipts: downloads/receipts.jsonl
"""
import hashlib, json, re, subprocess, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parents[2]; PRIVATE = ROOT / 'data/external/wand_w0_private'
REV = 'ec6aee8dcdeba820d066e3f99940b5e990ec5eb3'; URL = 'https://gin.g-node.org/CUBRIC/WAND/raw/master/'  # GIN serves raw files by branch only; content is still verified against REV's MD5
MAN = PRIVATE / 'official/official_manifest.csv'; DL = PRIVATE / 'downloads'; lock = threading.Lock()

def manifest():
    git = ['git', '-C', str(PRIVATE / 'official/WAND_git2')]
    assert (PRIVATE / 'official/WAND_git2/.git/HEAD').exists()
    rows = [l.split('\t') for l in subprocess.run(git + ['ls-tree', '-r', REV], capture_output=True, check=True).stdout.decode().splitlines()]
    r = subprocess.run(git + ['cat-file', '--batch'], input='\n'.join(a.split()[2] for a, _ in rows).encode(), capture_output=True, check=True).stdout
    i, out = 0, []
    for _, p in rows:
        j = r.index(b'\n', i); n = int(r[i:j].split()[2]); body = r[j+1:j+1+n]; i = j+n+2
        m = re.match(rb'/annex/objects/MD5-s(\d+)--([0-9a-f]{32})', body) if n < 200 else None
        out.append((p, int(m[1]) if m else n, m[2].decode() if m else hashlib.md5(body).hexdigest(), bool(m)))
    pd.DataFrame(out, columns=['path', 'bytes', 'md5', 'annexed']).to_csv(MAN, index=False)

def table(): return pd.read_csv(MAN).set_index('path')

def from_clone(paths):
    """Small text files live in the git history itself: read them from the metadata clone at REV, no download."""
    r = subprocess.run(['git', '-C', str(PRIVATE / 'official/WAND_git2'), 'cat-file', '--batch'], input='\n'.join(f'{REV}:{p}' for p in paths).encode(), capture_output=True, check=True).stdout
    i, out = 0, []
    for p in paths:
        j = r.index(b'\n', i); n = int(r[i:j].split()[2]); d = DL / p; d.parent.mkdir(parents=True, exist_ok=True); d.write_bytes(r[j+1:j+1+n]); out.append(d); i = j+n+2
    return out

def fetch(path, tab, tries=5):
    """Return local path of a verified copy; download only if absent."""
    size, md5 = int(tab.at[path, 'bytes']), tab.at[path, 'md5']; dest = DL / path
    if dest.exists() and dest.stat().st_size == size: return dest
    if not tab.at[path, 'annexed']: return from_clone([path])[0]
    dest.parent.mkdir(parents=True, exist_ok=True); tmp = dest.with_name(dest.name + '.partial'); err = None
    for k in range(tries):
        try:
            h = hashlib.md5(); n = 0
            with requests.get(URL + urllib.parse.quote(path), stream=True, timeout=(20, 90)) as r, open(tmp, 'wb') as f:
                r.raise_for_status()
                for c in r.iter_content(1 << 20): f.write(c); h.update(c); n += len(c)
            if n != size or h.hexdigest() != md5: raise IOError(f'checksum/size mismatch {n}/{size}')
            for w in range(40):            # antivirus can hold a fresh file briefly on Windows
                try: tmp.replace(dest); break
                except PermissionError:
                    if w == 39: raise
                    time.sleep(3)
            with lock, open(DL / 'receipts.jsonl', 'a') as f: f.write(json.dumps(dict(path=path, bytes=n, md5=md5, rev=REV, verified=True)) + '\n')
            return dest
        except Exception as e: err = e; time.sleep(3 * (k + 1))
    tmp.unlink(missing_ok=True); raise IOError(f'{path}: {err}')

def main():
    if sys.argv[1] == 'manifest': return manifest()
    tab = table(); P = [p for p in tab.index if re.search(sys.argv[2], p)]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 4; bad = []
    loc = [p for p in P if not tab.at[p, 'annexed']]; loc and from_clone(loc); P = [p for p in P if tab.at[p, 'annexed']]
    print(len(loc), 'text files from clone;', len(P), 'files', round(tab.loc[P, 'bytes'].sum()/1e9, 2), 'GB', flush=True)
    def one(p):
        try: fetch(p, tab)
        except Exception as e: bad.append(p); print('FAILED', e, flush=True)
    with ThreadPoolExecutor(n) as ex: list(ex.map(one, P))
    print('done, failed:', len(bad), flush=True); sys.exit(bool(bad))
if __name__ == '__main__': main()
