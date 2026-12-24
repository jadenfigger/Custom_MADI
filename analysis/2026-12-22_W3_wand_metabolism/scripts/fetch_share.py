"""Download the published Driver 2024 parameter maps (public ownCloud share) with resume and a SHA-256 receipt.
usage: python -B fetch_share.py list | get <regex>"""
import concurrent.futures as cf, hashlib, json, re, sys, urllib.parse
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / 'data/external/wand_w3_private/share'
TOK = 'UtdmuMqU80rVRY7'; U = 'https://owncloud.cubric.cf.ac.uk/public.php/webdav'; A = dict(auth=(TOK, ''), headers={'X-Requested-With': 'XMLHttpRequest'})
def ls(d):
    r = requests.request('PROPFIND', U + d, timeout=60, **{**A, 'headers': {**A['headers'], 'Depth': '1'}}); r.raise_for_status(); out = []
    for b in r.text.split('<d:response>')[1:]:
        p = urllib.parse.unquote(re.search('<d:href>([^<]*)', b)[1]).split('/webdav', 1)[1]; s = re.search(r'getcontentlength>(\d+)', b)
        if p != d: out.append((p, int(s[1]) if s else None))
    return out
def walk():
    todo, files = ['/'], []
    with cf.ThreadPoolExecutor(6) as ex:
        while todo:
            res = [x for l in ex.map(ls, todo) for x in l]; todo = [p for p, s in res if s is None]; files += [(p, s) for p, s in res if s is not None]
    return files
def get(a):
    p, s = a; f = OUT / p.lstrip('/'); f.parent.mkdir(parents=True, exist_ok=True)
    if not (f.exists() and f.stat().st_size == s):
        for k in range(4):
            r = requests.get(U + urllib.parse.quote(p), timeout=(20, 120), **A)
            if r.ok and len(r.content) == s: f.write_bytes(r.content); break
        else: return dict(path=p, error=r.status_code)
    return dict(path=p, bytes=s, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
if __name__ == '__main__':
    L = OUT.parent / 'share_listing.json'
    if sys.argv[1] == 'list': L.write_text(json.dumps(walk())); sys.exit()
    F = [x for x in json.loads(L.read_text()) if re.search(sys.argv[2], x[0])]
    with cf.ThreadPoolExecutor(6) as ex: R = list(ex.map(get, F))
    old = OUT.parent / 'share_receipts.json'; m = {r['path']: r for r in (json.loads(old.read_text()) if old.exists() else [])}; m.update({r['path']: r for r in R})
    old.write_text(json.dumps(list(m.values()), indent=0)); print(len(R), 'files', sum(r.get('bytes', 0) for r in R)/1e6, 'MB; errors', [r for r in R if 'error' in r])
