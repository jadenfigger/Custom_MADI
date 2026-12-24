"""MEG-only summary: detectability, split-half reliability, exclusions, gate. Opens no MRI predictor and no demographics."""
import json, numpy as np, pandas as pd
from w1 import *
def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b); a, b = a[m], b[m]; r = np.corrcoef(a, b)[0, 1]
    ms_b = 2 * np.var((a + b) / 2, ddof=1); ms_w = np.mean((a - b)**2) / 2; return dict(n=len(a), r=float(r), icc1=float((ms_b - ms_w) / (ms_b + ms_w)), spearman_brown=float(2*r / (1 + r)), median_abs_diff=float(np.median(np.abs(a - b))))
def load():
    D = pd.DataFrame([json.load(open(f)) for f in sorted((PRIV / 'gamma').glob('sub-*.json'))]).set_index('sub'); e = pd.read_csv(REL / 'W1_eligibility.csv').set_index('participant_id'); D = D.join(e[['status', 'qmt_qc_pass']]); q = coreg_qc(); D = D.join(q); assert D.coreg_ok.notna().all(); D['coreg_ok'] = D.coreg_ok.astype(bool); D.loc[~D.coreg_ok, 'class'] = 'coreg_fail'; return D
def coreg_qc():                                             # rule from the frozen plan, step 2
    import re; rows = {}
    for l in ''.join(open(f).read() for f in sorted(PRIV.glob('coreg?.log'))).splitlines():
        m = re.match(r'(sub-\d+) corr ([\d.]+) inside ([\d.]+) scalp gap (\S+) sd (\S+) mm n(\d+) stretch \[(.*)\]', l)
        if m: v = [float(x) for x in m[7].split()]; rows[m[1]] = dict(coreg_corr=float(m[2]), coreg_inside=float(m[3]), scalp_gap=float(m[4]), coreg_stretch=max(abs(x - 1) for x in v))
    q = pd.DataFrame(rows).T; q['coreg_ok'] = (q.coreg_corr >= .75) & (q.coreg_inside >= .95) & (q.coreg_stretch <= .05); return q
if __name__ == '__main__':
    D = load(); rng = np.random.default_rng(0); G = {}; c = D['class'] == 'clear'
    G['coreg'] = dict(n=int(D.coreg_ok.count()), failed=int((~D.coreg_ok).sum()), median_corr=float(D.coreg_corr.median()), min_corr=float(D.coreg_corr.min()), min_inside=float(D.coreg_inside.min()), max_stretch=float(D.coreg_stretch.max()), median_scalp_gap_mm=float(D.scalp_gap.median()))
    G['class_by_status'] = pd.crosstab(D.status, D['class']).to_dict('index'); G['main'] = {k: int(v) for k, v in D[D.status == 'eligible']['class'].value_counts().items()}
    E = D[(D.status == 'eligible') & c]
    def ci(a, b): x = E[[a, b]].to_numpy(); s = [rel(*x[rng.integers(0, len(x), len(x))].T)['spearman_brown'] for _ in range(2000)]; return [float(q) for q in np.percentile(s, [2.5, 97.5])]
    for m in ('pgf', 'cog', 'amp_mean'):
        for a, b in (('odd', 'even'), ('first', 'second')): G[f'{m}_{a}_{b}'] = rel(E[f'{a}_{m}'], E[f'{b}_{m}']) | dict(sb_ci=ci(f'{a}_{m}', f'{b}_{m}'))
    G['pgf_all_main'] = rel(D[D.status == 'eligible'].odd_pgf, D[D.status == 'eligible'].even_pgf)
    G['pgf_distribution'] = {k: float(v) for k, v in E.pgf.describe().items()}; G['n_clear_main_qmt'] = int(E.qmt_qc_pass.sum())
    G['agreement'] = {k: float(np.corrcoef(E.pgf, E[k])[0, 1]) for k in ('cog', 'argmax', 'pgf_fixedwin', 'cog_fixedwin')}
    G['qc'] = {k: float(D[k].median()) for k in D if k.startswith('rej_') or k in ('n_good', 'n_long', 'head_move_mm', 'head_move_p95_mm', 'bad_channels')}
    G['vs_label'] = {k: int(v) for k, v in E.vs_label.value_counts().items()}; G['gate_pass'] = bool(len(E) >= 60 and G['pgf_odd_even']['spearman_brown'] >= .7)
    (STUDY / 'tables/meg_gate.json').write_text(json.dumps(G, indent=1)); print(json.dumps(G, indent=1))
