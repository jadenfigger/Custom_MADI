"""Post-hoc: is the group change map a smooth function of position, and does task engagement add anything? Participant-level inference throughout."""
import sys, os, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_rois import HERE, R, MOTOR, CONTROL
P = np.load(HERE + "/work/parcels.npz"); t = pd.read_csv(R + "/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv"); xyz = t[["R", "A", "S"]].values / 10.; net = t["ROI Name"].str.replace("17Networks_", "")
F = pd.read_csv(HERE + "/work/functional_parcels.csv"); act = np.where(F.task_T > 1, 1., 0.)
inn = lambda d: np.array([any(n[3:].startswith(p) for v in d.values() for p in v) for n in net]); mot, con = inn(MOTOR), inn(CONTROL)
z = lambda a: (a - a.mean()) / a.std(); out = {}
def one(q): r = stats.ttest_1samp(q, 0); h = stats.t.ppf(.975, len(q) - 1) * q.std(ddof=1) / len(q) ** .5; return [float(q.mean()), float(q.mean() - h), float(q.mean() + h), float(r.pvalue)]
for mp in ("MD", "FNEURITE", "FSOMA"):
    X = P[mp].copy(); D = 100 * (X / X[:, :1] - 1) if mp == "MD" else 100 * (X - X[:, :1])
    for k, nm in ((1, "30min"), (2, "24h")):
        d = D[:, k]; ok = np.isfinite(d).all(0); A = np.column_stack([np.ones(ok.sum()), np.abs(xyz[ok, 0]), xyz[ok, 1], xyz[ok, 2]]); g = d[:, ok].mean(0)
        r2 = lambda M: 1 - ((g - M @ np.linalg.lstsq(M, g, rcond=None)[0]) ** 2).sum() / ((g - g.mean()) ** 2).sum()
        B0 = np.column_stack([A, act[ok]]); B1 = np.column_stack([A, mot[ok], con[ok]])
        co = np.linalg.lstsq(A, d[:, ok].T, rcond=None)[0].T; ca = np.linalg.lstsq(B0, d[:, ok].T, rcond=None)[0].T; cm = np.linalg.lstsq(B1, d[:, ok].T, rcond=None)[0].T
        raw = d[:, mot & ok].mean(1) - d[:, con & ok].mean(1)
        out[f"{mp} {nm}"] = dict(units="% of baseline" if mp == "MD" else "fraction points", R2_position_only=r2(A), R2_task_only=r2(np.column_stack([np.ones(ok.sum()), act[ok]])), R2_position_plus_task=r2(B0),
            slope_AP_per_cm=one(co[:, 2]), slope_IS_per_cm=one(co[:, 3]), task_effect_unadjusted=one(d[:, act.astype(bool) & ok].mean(1) - d[:, ~act.astype(bool) & ok].mean(1)), task_effect_given_position=one(ca[:, 4]),
            motor_minus_control_unadjusted=one(raw), motor_minus_control_given_position=one(cm[:, 4] - cm[:, 5]))
json.dump(out, open(HERE + "/results/gradient.json", "w"), indent=1)
for k, v in out.items(): print(k); [print("   ", a, np.round(b, 4) if not isinstance(b, str) else b) for a, b in v.items()]
