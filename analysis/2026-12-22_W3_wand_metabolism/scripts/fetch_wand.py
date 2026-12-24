"""Checksum-verified WAND downloads for W3, into the W3 private folder (W0's folder is only read).
usage: python -B fetch_wand.py <regex on official path>"""
import hashlib, re, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parents[3]; W0 = ROOT/'data/external/wand_w0_private'; OUT = ROOT/'data/external/wand_w3_private/wand'
T = pd.read_csv(W0/'official/official_manifest.csv').set_index('path')
def get(p):
    f = OUT/p; size, md5 = int(T.at[p, 'bytes']), T.at[p, 'md5']; f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and hashlib.md5(f.read_bytes()).hexdigest() == md5: return
    for k in range(4):
        try:
            b = requests.get('https://gin.g-node.org/CUBRIC/WAND/raw/master/'+urllib.parse.quote(p), timeout=(20, 90)).content
            if len(b) == size and hashlib.md5(b).hexdigest() == md5: f.write_bytes(b); return
        except requests.RequestException: pass
    return p
if __name__ == '__main__':
    L = [p for p in T.index if re.search(sys.argv[1], p)]
    with ThreadPoolExecutor(6) as ex: bad = [b for b in ex.map(get, L) if b]
    print(len(L), 'files', T.loc[L, 'bytes'].sum()/1e6, 'MB; failed', bad)
