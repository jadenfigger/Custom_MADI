"""Independent recomputation of the headline numbers: predictors rebuilt from W0's long table, partial correlation from the inverse correlation matrix, CV with scikit-learn, integrity checks."""
import hashlib, json, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression; from sklearn.model_selection import KFold, cross_val_predict; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
from w1 import *
f = json.load(open(STUDY / 'PLAN_FREEZE.json')); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); res = json.load(open(STUDY / 'tables/results.json')); o = {}
o['plan_unchanged'] = sha(STUDY / 'ANALYSIS_PLAN.md') == f['plan_sha256']; o['w0_inputs_unchanged'] = all(sha(REL / k) == v for k, v in f['w0_inputs'].items())
q = pd.read_parquet(REL / 'measurements_long.parquet'); names = ['H', 'sigma_rel', 'iso_dist_mm', 'MD', 'FA', 'MK', 'thickness_label_mm', 'volume_mm3', 'csf_fraction', 'BPF', 'R1']
q = q[q.parcel.isin(['pericalcarine', 'cuneus', 'lingual', 'lateraloccipital']) & q.measurement.isin(names) & ((q.gm_threshold == .7) | q.gm_threshold.isna()) & ~q.source.astype(str).str.contains('reduced', case=False)]
X = q.groupby(['participant_id', 'measurement'], observed=True).value.mean().unstack(); d = pd.read_csv(ROOT / 'data/external/wand_w0_private/official/root_participants.tsv', sep='\t').set_index('participant_id'); p = pd.read_csv(REL / 'participants.csv').set_index('participant_id'); e = pd.read_csv(REL / 'W1_eligibility.csv').set_index('participant_id')
J = pd.DataFrame({s.stem: json.load(open(s)) for s in (PRIV / 'gamma').glob('*.json')}).T; ids = [i for i in e.index[(e.status == 'eligible') & (e.qmt_qc_pass == True)] if i in J.index and J.loc[i, 'class'] == 'clear' and i not in ('sub-23042', 'sub-45644')]
Y = X.loc[ids].assign(age=d.age, male=(d.sex == 'Male') * 1., mot=p.qc_mot_rel, mv=J.head_move_p95_mm.astype(float), nt=J.n_long.astype(float), pgf=J.pgf.astype(float)); o['n'] = len(Y); o['missing'] = int(Y.isna().sum().sum())
P = np.linalg.inv(np.corrcoef(Y.to_numpy(float).T)); i, j = Y.columns.get_loc('pgf'), Y.columns.get_loc('H'); o['partial_r'] = float(-P[i, j] / np.sqrt(P[i, i] * P[j, j])); o['partial_r_main'] = res['primary']['partial_r']
def cv(c): m = make_pipeline(StandardScaler(), LinearRegression()); return np.mean([1 - ((Y.pgf - cross_val_predict(m, Y[c], Y.pgf, cv=KFold(10, shuffle=True, random_state=s)))**2).sum() / ((Y.pgf - Y.pgf.mean())**2).sum() for s in range(100)])
c = [k for k in Y if k not in ('pgf', 'H')]; o['dcvR2'] = float(cv(c + ['H']) - cv(c)); o['dcvR2_main'] = res['primary']['dcvR2']
o['pass'] = bool(o['plan_unchanged'] and o['w0_inputs_unchanged'] and abs(o['partial_r'] - o['partial_r_main']) < 1e-6 and o['n'] == res['primary']['n'] and abs(o['dcvR2'] - o['dcvR2_main']) < .015); (STUDY / 'tables/verify_link.json').write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
