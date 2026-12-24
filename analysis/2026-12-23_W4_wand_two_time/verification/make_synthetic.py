"""Synthetic S / S_rc rows (C2 truth + WAND noise) in the real table's layout, to test analyse.py before approval. usage: make_synthetic.py c2|flat|null"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np, pandas as pd, simulate as s
sc = dict(truth=sys.argv[1]); g, s1, s2, c = s.load(); E, m = s.truth(g, sc); T = [np.load(f)[::3] for f in sorted((s.OUT/'voxel_templates').glob('*.npy'))][:4]; rng = np.random.default_rng(5)
ax = pd.read_parquet(s.W0/'release/axcaliber_long.parquet', filters=[('measurement', '==', 'sigma_rel'), ('acquisition', 'in', ['AxCaliber1', 'AxCaliber2']), ('run_qc_pass', '==', True), ('person_qc_pass', '==', True)], columns=['participant_id']); ids = sorted(ax.participant_id.unique()); rows = []
for i, p in enumerate(ids):
    o = s.person(E, i % 7, s1[i], s2[i], c[i], T[i % 4], rng, sc)
    for k, (D, b) in dict(a2200=(18, 2200), a4400=(18, 4400), b4000=(30, 4000), b8000=(30, 8000)).items():
        for v, t in enumerate(('S', 'S_rc')):
            for h in 'LR': rows += [(p, h, r, D, b, t, np.exp(o[k][v][j])) for j, r in enumerate(s.NAMES)]
pd.DataFrame(rows, columns='participant_id hemisphere parcel Delta_ms b measurement value'.split()).to_pickle(s.OUT/f'synthetic_{sys.argv[1]}.pkl')
