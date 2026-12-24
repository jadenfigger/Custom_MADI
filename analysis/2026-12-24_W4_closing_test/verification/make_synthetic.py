"""Invented S / S_rc rows with a planted D, in the real table's layout. No real D is used. usage: make_synthetic.py none|bump|thickness|position"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np, pandas as pd
from closing_test import REL, PRIV, VIS, predictors
kind = sys.argv[1]; ids = pd.read_csv(PRIV/'people.csv').participant_id.tolist(); w = pd.read_csv(REL/'predictors_wide_gm70.csv', usecols=['participant_id', 'hemisphere', 'parcel', 'S_2400', 'S_2400_rc']); R = sorted(w.parcel.unique()); P = {k: v.to_numpy() for k, v in predictors(ids, R).items()}; rng = np.random.default_rng(8); rows = []; vis = np.isin(R, VIS)
u = rng.normal(0, .004, len(R)); e = rng.standard_normal((len(ids), len(R)))
for sig, c, f in (('S_rc', 'S_2400_rc', 1.), ('S', 'S_2400', .78)):
    x = np.log(w.pivot_table(index='participant_id', columns='parcel', values=c).loc[ids, R]).to_numpy(); D = -.04+.02*(x-x.mean())+f*(u+.026*e+{'none': 0, 'bump': .031*vis, 'thickness': -.05*(P['thick']-2.4), 'position': -.0004*P['frontback']}[kind])
    a = x-.5*2000/2200; L = {(18, 2200): x, (18, 4400): x-.5, (30, 4000): a+D+.015, (30, 8000): a+D+.015-.3}
    for (T, b), v in L.items():
        for h, sg in (('L', 1), ('R', -1)): rows.append(pd.DataFrame(dict(participant_id=np.repeat(ids, len(R)), hemisphere=h, parcel=np.tile(R, len(ids)), Delta_ms=T, b=b, measurement=sig, value=np.exp(v+sg*.01).ravel())))
pd.concat(rows).to_pickle(PRIV/f'synthetic_{kind}.pkl'); pd.DataFrame({'x': rng.normal(.02, .02, len(ids))-.1*(P['thick'][:, vis].mean(1)-2)}, index=ids).to_csv(PRIV/'synthetic_person.csv')
