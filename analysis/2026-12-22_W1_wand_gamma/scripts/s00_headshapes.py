from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from w1 import *
R = w0_retrieve(); t = R.table(); e = pd.read_csv(REL / 'W1_eligibility.csv'); s = e[~e.status.str.contains('not|exclu')].participant_id
p = [f'{x}/ses-01/meg/{x}_ses-01_headshape.pos' for x in s]; p = [x for x in p if x in t.index and not (R.DL / x).exists()]
with ThreadPoolExecutor(6) as ex: print(len(list(ex.map(lambda x: R.fetch(x, t), p))), 'headshapes')
