"""Checksum-verified retrieval of ses-03 perfusion inputs into data/external/wand_w2_private/downloads.
Reuses W0's retrieve.py read-only (same pinned revision and MD5 checks) but writes nothing into W0 folders."""
import sys, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT/'analysis/2026-12-22_W0_wand_preparation'))
import retrieve as R
R.DL = ROOT/'data/external/wand_w2_private/downloads'; R.DL.mkdir(parents=True, exist_ok=True)
tab = R.table(); ids = pd.read_csv(R.PRIVATE/'release/W2_eligibility.csv').participant_id
kind = sys.argv[1]  # small | invrec
rx = {'small': r'perf/.*(PCASL|TRUST)_cbf\.|m0scan|anat/.*T1w|phasediff|magnitude[12]', 'invrec': r'InvRec'}[kind]
P = [p for p in tab.index if p.split('/')[0] in set(ids) and '/ses-03/' in p and re.search(rx, p)]
txt = [p for p in P if not tab.at[p,'annexed']]; R.from_clone(txt); P = [p for p in P if tab.at[p,'annexed']]
print(len(P), 'files', tab.loc[P,'bytes'].sum()/1e9, 'GB', flush=True); bad = []
def one(p):
    try: R.fetch(p, tab)
    except Exception as e: bad.append(p); print('FAILED', e, flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(one, P))
print('done failed', len(bad), flush=True)
