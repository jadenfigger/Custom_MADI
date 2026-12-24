"""W4 Stage B, frozen with the plan.  usage: analyse.py synthetic_c2 | synthetic_flat | synthetic_null | real
'real' opens the S / S_rc rows ONCE. It refuses unless PLAN_LOCK.json matches the plan and this code, and APPROVAL.txt holds the PI's words `approved, run`."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from c2_effect import ROOT, VIS, myelin
from cohort import cohort
HERE = Path(__file__).resolve().parents[1]; P = ROOT/'data/external/wand_w0_private/release'; OUT = ROOT/'data/external/wand_w4_private'; TAU = .010; PRIMARY = 'S_rc'
VULN = ['entorhinal', 'fusiform', 'inferiortemporal', 'lateralorbitofrontal', 'medialorbitofrontal', 'parahippocampal', 'rostralanteriorcingulate']
def lock_ok():
    L = json.loads((HERE/'PLAN_LOCK.json').read_text()); bad = [f for f, h in L['sha256'].items() if hashlib.sha256((HERE/f).read_bytes()).hexdigest() != h]; assert not bad, f'changed since lock: {bad}'
    a = HERE/'APPROVAL.txt'; assert a.exists() and 'approved, run' in a.read_text(), 'PI approval not recorded'
def outcomes(kind, ids):
    """lnS per person x hemisphere x region for the four shells."""
    if kind.startswith('synthetic_'): return pd.read_pickle(OUT/f'{kind}.pkl')
    lock_ok(); d = pd.read_parquet(P/'axcaliber_long.parquet', filters=[('measurement', 'in', ['S', 'S_rc']), ('acquisition', 'in', ['AxCaliber1', 'AxCaliber2'])]); d = d[d.participant_id.isin(ids) & d.run_qc_pass & d.qc.eq('pass')]; assert set(zip(d.Delta_ms, d.b)) == {(18, 2200), (18, 4400), (30, 4000), (30, 8000)}; return d[['participant_id', 'hemisphere', 'parcel', 'Delta_ms', 'b', 'measurement', 'value']]
def tables(d, ids):
    d = d[d.value > 0].assign(l=lambda x: np.log(x.value)); w = pd.read_csv(P/'predictors_wide_gm70.csv'); w = w[w.participant_id.isin(ids)]; R = sorted(w.parcel.unique()); f = lambda x, v: x.pivot_table(index='participant_id', columns=['parcel', 'hemisphere'], values=v, dropna=False).T.groupby(level=0).agg(lambda c: c.mean() if c.notna().all() else np.nan).T.reindex(index=ids, columns=R); o = {}
    for m in ('S', 'S_rc'):
        q = d[d.measurement == m]; g = {(D, b): f(q[(q.Delta_ms == D) & (q.b == b)], 'l') for D, b in ((18, 2200), (18, 4400), (30, 4000), (30, 8000))}
        o[m] = dict(D=(g[(30, 4000)]+(g[(30, 8000)]-g[(30, 4000)])*200/4000)-(g[(18, 2200)]+(g[(18, 4400)]-g[(18, 2200)])*2000/2200), x2200=g[(18, 2200)], xCH=f(w.assign(l=np.log(w['S_2400' if m == 'S' else 'S_2400_rc'])), 'l'))
    my = pd.DataFrame(np.tile(myelin()[R].to_numpy(), (len(ids), 1)), ids, R); return o, dict(my=my, bpf=f(w, 'BPF'), wm=f(w, 'wm_fraction'), iso=f(w, 'iso_dist_mm')), R
def resid(D, X, target, keep=None):
    """per person: trend on regions outside `target`; residual of each target region."""
    R = np.array(D.columns); tg = np.isin(R, target); k = np.ones(len(R), bool) if keep is None else keep; r = np.full((len(D), tg.sum()), np.nan)
    for i in range(len(D)):
        y = D.iloc[i].to_numpy(float); A = np.column_stack([np.ones(len(R))]+[x.iloc[i].to_numpy(float) for x in X]); ok = np.isfinite(y) & np.isfinite(A).all(1) & k; f = ok & ~tg
        if f.sum() >= 20 and ok[tg].all(): r[i] = y[tg]-A[tg] @ np.linalg.lstsq(A[f], y[f], rcond=None)[0]
    return pd.DataFrame(r, D.index, R[tg])
def ci(v): v = pd.Series(v).dropna(); s = v.std(ddof=1)/np.sqrt(len(v)); h = tdist.ppf(.975, len(v)-1)*s; return dict(mean=v.mean(), lo=v.mean()-h, hi=v.mean()+h, n=len(v), sd=v.std(ddof=1), positive=int((v > 0).sum()))
def spin(D, X, R, n=2000, seed=20261223):
    """random rotations of the cortical sphere: does any similarly compact group of four regions sit this far above its own trend?"""
    c = pd.read_csv(ROOT/'analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv'); c = c[c.hemi == 'L'].set_index('region').loc[R, ['sph_x', 'sph_y', 'sph_z']].to_numpy(); c = c/np.linalg.norm(c, axis=1, keepdims=True); v = [R.index(r) for r in VIS]; rng = np.random.default_rng(seed); sets = []
    from scipy.spatial.transform import Rotation as Ro
    from scipy.optimize import linear_sum_assignment as lsa
    for q in Ro.random(n, random_state=seed): sets.append(tuple(sorted(lsa(-(q.apply(c[v]) @ c.T))[1])))
    u, k = np.unique(np.array(sets), axis=0, return_counts=True); stat = np.array([resid(D, X, [R[i] for i in s]).mean(axis=1).mean() for s in u]); obs = resid(D, X, VIS).mean(axis=1).mean(); return dict(observed=obs, p_one_sided=float((k[stat >= obs-1e-12].sum()+1)/(n+1)), n_sets=len(u), null_q=np.quantile(np.repeat(stat, k), [.025, .5, .95, .975]).tolist())
def decide(r):
    s, j = r['start only'], r['PRIMARY joint']; up = lambda x: x['lo'] > 0 and x['mean'] >= TAU; low = lambda x: x['hi'] < TAU; li, cu, dl = r['region lingual'], r['region cuneus'], r['lingual minus cuneus']
    if low(j): return ('2 above starting signal only' if up(s) else '3 on both trends' if low(s) else '5 inconclusive (joint killed, starting signal unclear)'), True
    if up(li) and dl['lo'] > 0 and not up(cu): return '4 only lower visual regions depart', False
    return ('1 above both trends' if up(s) and up(j) and up(r['myelin only']) else '5 inconclusive'), False
def main(kind):
    c = cohort(); ids = sorted(c.index[c.primary]); assert len(ids) >= 100; o, a, R = tables(outcomes(kind, ids), ids); r = {}; m = o[PRIMARY]; D, x = m['D'], m['x2200']; e = resid(D, [x, a['my']], VIS); p = e.mean(axis=1, skipna=False); assert p.notna().sum() >= 100
    r['PRIMARY joint'] = ci(p); r['start only'] = ci(resid(D, [x], VIS).mean(axis=1, skipna=False)); r['myelin only'] = ci(resid(D, [a['my']], VIS).mean(axis=1, skipna=False)); r['visual minus rest, no trend'] = ci(D[VIS].mean(axis=1)-D.drop(columns=VIS).mean(axis=1))
    q = [i for i in ids if c.qmt[i]]; r['joint, own BPF (qMT QC)'] = ci(resid(D.loc[q], [x.loc[q], a['bpf'].loc[q]], VIS).mean(axis=1, skipna=False)); r['joint, T1wT2w, same qMT people'] = ci(p[q]); r['BPF only'] = ci(resid(D.loc[q], [a['bpf'].loc[q]], VIS).mean(axis=1, skipna=False))
    for v in VIS: r[f'region {v}'] = ci(e[v])
    r['lingual minus cuneus'] = ci(e['lingual']-e['cuneus'])
    for nm, v in dict(touch='postcentral', motor='precentral', auditory='transversetemporal').items(): r[f'{nm} ({v}), visual also left out'] = ci(resid(D, [x, a['my']], VIS+[v])[v])
    r['joint + white-matter fraction'] = ci(resid(D, [x, a['my'], a['wm']], VIS).mean(axis=1, skipna=False)); r['joint + isocentre distance'] = ci(resid(D, [x, a['my'], a['iso']], VIS).mean(axis=1, skipna=False)); r['joint, 7 vulnerable regions out'] = ci(resid(D, [x, a['my']], VIS, ~np.isin(R, VULN)).mean(axis=1, skipna=False))
    r['joint, start = CHARMED b2400 (independent)'] = ci(resid(D, [m['xCH'], a['my']], VIS).mean(axis=1, skipna=False)); n = o['S']; r['joint, S not noise-corrected'] = ci(resid(n['D'], [n['x2200'], a['my']], VIS).mean(axis=1, skipna=False))
    for nm, k in dict(strict_quality_no_flag=c.no_flag, original_noise_rule=c.original_rule, four_runs=c.runs1234, no_unstable_visual=c.stable_visual, still_and_same_fov=(c.motion_max <= 2) & ~c.fov_moved, without_two_pilot_people=pd.Series(~c.index.isin(['sub-00395', 'sub-01187']), c.index)).items(): r[f'joint, {nm}'] = ci(p[[i for i in ids if k[i]]])
    row, kill = decide(r); res = dict(kind=kind, run=time.strftime('%Y-%m-%d %H:%M:%S'), primary_signal=PRIMARY, threshold=TAU, decision_row=row, killed=kill, results=r, spatial_null=spin(D, [x, a['my']], R)); (OUT/f'results_{kind}.json').write_text(json.dumps(res, indent=1)); p.to_csv(OUT/f'person_{kind}.csv')
    for k, v in r.items(): print(f"{k:42s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] n {v['n']} sd {v['sd']:.4f} positive {v['positive']}")
    print('spatial null', res['spatial_null']); print('DECISION', row, '| killed', kill)
if __name__ == '__main__': main(sys.argv[1])
