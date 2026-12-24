"""Participant and condition correspondence tested against the raw images, not names or row order.
For every published rest CBF map: spatial correlation with mean perfusion (surround subtraction, TE1) of EVERY raw run of every person.
Condition: the published map of condition c should match the raw run of condition c better than the other run of the same person."""
import re
from concurrent.futures import ThreadPoolExecutor
from common import *
RUN = {'rest': 'breathhold', 'vis': 'breathholdchecker'}
def raw(s, c):
    L = [p for p in sorted((RAW/s/'ses-07/perf').glob('*_cbf.nii.gz')) if re.search(rf'task-{RUN[c]}(_run-\d+)?_cbf', p.name)]; out = {}
    for p in L:
        try: i = nib.load(p); x = np.asarray(i.dataobj, dtype=np.float32)
        except Exception as e: out[p.name] = dict(error=repr(e)[:80]); continue
        out[p.name] = dict(shape=i.shape, affine=i.affine, tr=float(i.header.get_zooms()[3]), data=x)
    return out
def perf(x):                          # both possible TE orders are evaluated; the TE1 series carries the perfusion weighting
    d = x[..., 1:-1] - (x[..., :-2] + x[..., 2:])/2; d[..., 1::2] *= -1; return d.mean(-1)
def load(a):
    s, c = a; o = []
    for n, r in raw(s, c).items():
        if 'error' in r: o.append((s, c, n, None, r['error'], None, None)); continue
        x = r['data']; T = x.shape[-1]; o.append((s, c, n, dict(half1=perf(x[..., :T//2]), half2=perf(x[..., T//2:]), odd=perf(x[..., ::2]), even=perf(x[..., 1::2])), r['shape'], r['affine'], r['tr']))
    return o
if __name__ == '__main__':
    with ThreadPoolExecutor(4) as ex: L = [x for l in ex.map(load, [(s, c) for s in RELEASE_IDS for c in CONDS]) for x in l]
    print({str(x[4])[:40] for x in L}, len(L)); good = [x for x in L if x[3] is not None]; pub = {(s, c): nib.load(SHARE/s/c/'cbf0_est.nii.gz') for s in RELEASE_IDS for c in CONDS}
    corr = lambda a, b, m: np.corrcoef(a[m], b[m])[0, 1]; rows = []
    for (s, c), im in pub.items():
        y = im.get_fdata(); m = (y > 0) & (y < 150)
        for x in good:
            if x[4][:3] != y.shape: continue
            v = {k: abs(corr(y, p, m)) for k, p in x[3].items()}; k = max(v, key=v.get); rows.append(dict(pub=s, pub_c=c, raw=x[0], raw_c=x[1], file=x[2], r=v[k], series=k, affine_max_diff=float(np.abs(im.affine - x[5]).max())))
    d = pd.DataFrame(rows); d.to_csv(OUT/'correspondence_all.csv', index=False); o = []
    for (s, c), g in d.groupby(['pub', 'pub_c']):
        g = g.sort_values('r', ascending=False); own = g[(g.raw == s)]; same = own[own.raw_c == c]; oth = own[own.raw_c != c]
        o.append(dict(participant_id=s, cond=c, best_raw=g.iloc[0].raw, best_cond=g.iloc[0].raw_c, r_same=same.r.max(), r_other_cond=oth.r.max(), r_best_other_person=g[g.raw != s].r.max(), affine_diff=same.affine_max_diff.min(), series=same.sort_values('r').series.iloc[-1] if len(same) else None))
    o = pd.DataFrame(o); o['person_ok'] = o.r_same > o.r_best_other_person; o['cond_ok'] = o.r_same > o.r_other_cond; o.to_csv(OUT/'correspondence.csv', index=False)
    print(o.round(3).to_string()); print(o[['person_ok', 'cond_ok']].mean())
