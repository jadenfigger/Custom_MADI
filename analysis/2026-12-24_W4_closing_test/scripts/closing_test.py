"""W4 closing test, frozen with the plan.   usage: closing_test.py real | closing_test.py synthetic <long table .pkl>
'real' refuses unless every file in PLAN_LOCK.json is unchanged, APPROVAL.txt holds the PI's `approved, run` and the hash of that lock,
and no earlier result exists. Signal reading, D, the per-person fit and the t interval are W4's own locked functions, imported unchanged."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'analysis/2026-12-23_W4_wand_two_time/scripts'))
from analyse import tables, resid, ci, VULN      # W4, locked
from c2_effect import VIS
REL = ROOT/'data/external/wand_w0_private/release'; PRIV = ROOT/'data/external/wand_w4_closing_private'
PARCELS = ROOT/'analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv'
W4_PERSON = ROOT/'data/external/wand_w4_private/person_real.csv'
SIGNALS = ('S_rc', 'S'); TAU = .010; ALPHA = .05; N_ROT = 5000; SEED = 20261224; MIN_PEOPLE = 100
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def gate():
    lock = HERE/'PLAN_LOCK.json'; assert lock.exists(), 'REFUSED: no lock'
    bad = [f for f, h in json.loads(lock.read_text())['sha256'].items() if not (ROOT/f).exists() or sha(ROOT/f) != h]; assert not bad, f'REFUSED: changed since lock: {bad}'
    a = HERE/'APPROVAL.txt'; t = a.read_text() if a.exists() else ''; assert 'approved, run' in t and sha(lock) in t, 'REFUSED: PI approval of this lock not recorded'
    assert not (PRIV/'results_real.json').exists(), 'REFUSED: already run once'

def load(kind, path=None):
    ids = pd.read_csv(PRIV/'people.csv').participant_id.tolist()
    if kind == 'real':
        gate(); d = pd.read_parquet(REL/'axcaliber_long.parquet', filters=[('measurement', 'in', ['S', 'S_rc']), ('acquisition', 'in', ['AxCaliber1', 'AxCaliber2'])])
        d = d[d.participant_id.isin(ids) & d.run_qc_pass & d.qc.eq('pass')]; assert set(zip(d.Delta_ms, d.b)) == {(18, 2200), (18, 4400), (30, 4000), (30, 8000)}
    else: d = pd.read_pickle(path)
    return d, ids

def predictors(ids, R):
    w = pd.read_csv(REL/'predictors_wide_gm70.csv', usecols=['participant_id', 'hemisphere', 'parcel', 'thickness_label_mm']); w = w[w.participant_id.isin(ids)]
    th = w.pivot_table(index='participant_id', columns=['parcel', 'hemisphere'], values='thickness_label_mm').T.groupby(level=0).agg(lambda c: c.mean() if c.notna().all() else np.nan).T.reindex(index=ids, columns=R)
    g = pd.read_csv(PARCELS).groupby('region')[['mid_y', 'mid_z']].mean().loc[R]; tile = lambda c: pd.DataFrame(np.tile(g[c].to_numpy(), (len(ids), 1)), ids, R)
    return dict(thick=th, height=tile('mid_z'), frontback=tile('mid_y'))

def spin_groups(R31):
    """W4's rotations of all 31 left-hemisphere centres; groups holding a dropped region are discarded. -> distinct groups, draws of each"""
    c = pd.read_csv(PARCELS); c = c[c.hemi == 'L'].set_index('region').loc[R31, ['sph_x', 'sph_y', 'sph_z']].to_numpy(); c = c/np.linalg.norm(c, axis=1, keepdims=True); v = [R31.index(r) for r in VIS]
    s = [tuple(sorted(linear_sum_assignment(-(q.apply(c[v]) @ c.T))[1])) for q in Rotation.random(N_ROT, random_state=SEED)]
    s = [tuple(R31[i] for i in g) for g in s]; s = [g for g in s if not set(g) & set(VULN)]; u = sorted(set(s)); return u, np.array([s.count(g) for g in u])

def shuffle_p(D, X, groups, k, obs):
    st = np.array([resid(D, X, list(g)).mean(axis=1).mean() for g in groups]); return float((k[st >= obs-1e-12].sum()+1)/(k.sum()+1)), st

def decide(r):
    ok = {c: bool(x['mean'] >= TAU and x['lo'] > 0 and x['p_shuffle'] < ALPHA) for c, x in r.items()}
    if all(ok.values()): return 'PASS', ok
    if any(all(r[f'{m}|{s}']['mean'] < TAU for s in SIGNALS) for m in 'AB'): return 'STOP, EXPLAINED', ok
    return 'STOP, UNRESOLVED', ok

def main(kind, path=None):
    d, ids = load(kind, path); o, a, R31 = tables(d, ids); R = [r for r in R31 if r not in VULN]; assert len(R) == 24; P = predictors(ids, R); my = a['my'][R]; groups, k = spin_groups(R31); r, reg, comb = {}, {}, {}
    for s in SIGNALS:
        D, x = o[s]['D'][R], o[s]['x2200'][R]; models = dict(A=[x, my, P['thick']], B=[x, my, P['height'], P['frontback']])
        for m, X in models.items():
            e = resid(D, X, VIS); q = ci(e.mean(axis=1, skipna=False)); assert q['n'] >= MIN_PEOPLE, 'STOP: too few people'
            q['p_shuffle'], st = shuffle_p(D, X, groups, k, q['mean']); q['shuffle_q'] = np.quantile(np.repeat(st, k), [.025, .5, .95]).tolist(); r[f'{m}|{s}'] = q; reg[f'{m}|{s}'] = {v: ci(e[v]) for v in VIS}
        comb[s] = ci(resid(D, [x, my, P['thick'], P['height'], P['frontback']], VIS).mean(axis=1, skipna=False))
    verdict, ok = decide(r); out = dict(kind=kind, run=time.strftime('%Y-%m-%d %H:%M:%S'), decision=verdict, passed=ok, combinations=r, descriptive=dict(regions=reg, thickness_and_position=comb))
    if kind == 'real' or len(sys.argv) > 3:      # across people: saved W4 person-level excess (W4 is not refitted)
        from scipy.stats import pearsonr, spearmanr
        w = pd.read_csv(W4_PERSON if kind == 'real' else sys.argv[3], index_col=0).iloc[:, 0].reindex(ids); t = P['thick'][VIS].mean(axis=1); cmp_ = t-P['thick'].drop(columns=VIS).mean(axis=1); out['descriptive']['across_people'] = {}
        for nm, v in {'visual thickness minus comparison regions': cmp_, 'visual thickness': t}.items(): z = pearsonr(v, w); c = z.confidence_interval(); out['descriptive']['across_people'][nm] = dict(r=z.statistic, lo=c.low, hi=c.high, spearman=spearmanr(v, w).statistic, n=len(w))
    (PRIV/('results_real.json' if kind == 'real' else f'results_{Path(path).stem}.json')).write_text(json.dumps(out, indent=1))
    for c, q in r.items(): print(f"{c:7s} {q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] n {q['n']} shuffle p {q['p_shuffle']:.4f} {'pass' if ok[c] else 'FAIL'}")
    print('DECISION', verdict); print(f"kept rotations {k.sum()} of {N_ROT}, {len(groups)} distinct groups"); print('DESCRIPTIVE', json.dumps(out['descriptive'], indent=1))
if __name__ == '__main__': main(*sys.argv[1:3])
