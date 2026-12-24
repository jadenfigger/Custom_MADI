"""Pre-freeze: choose the interpolator on SYNTHETIC powder-averaged decays only (no CDMD signal is read).

Families: biexponential, stick+isotropic ball(+dot), lognormal-like stretched exponential, diffusional kurtosis-free
three-compartment mixtures, with independent parameters at the two diffusion times. For each curve the signal is sampled at the
CDMD shells and interpolated to b=2500 and 5000 (ms/um2 units: 2.5, 5). Reports bias/RMSE of log S and of T.
"""
import numpy as np, pandas as pd
from pathlib import Path
from interp import METHODS, B19, B49, TARGETS
OUT = Path(__file__).resolve().parents[1] / "tables"
rng = np.random.default_rng(20261222)
from scipy.special import erf

def stick(b, D):
    x = np.sqrt(np.maximum(b * D, 1e-12)); return np.sqrt(np.pi) / 2 * erf(x) / x

def curve(kind, r):
    if kind == "biexp":
        f, d1, d2 = r.uniform(.4, .85), r.uniform(.8, 1.6), r.uniform(.05, .35)
        return lambda b: f*np.exp(-b*d1) + (1-f)*np.exp(-b*d2)
    if kind == "stickball":
        f, da, de, dot = r.uniform(.2, .6), r.uniform(1.5, 2.5), r.uniform(.6, 1.3), r.uniform(0, .05)
        return lambda b: f*stick(b, da) + dot + (1-f-dot)*np.exp(-b*de)
    if kind == "stretched":
        d, a = r.uniform(.6, 1.1), r.uniform(.6, .9)
        return lambda b: np.exp(-(b*d)**a)
    f1, f2 = r.uniform(.05, .2), r.uniform(.3, .6)      # CSF-contaminated, sphere-like + stick
    dc, da = r.uniform(.1, .5), r.uniform(1.5, 2.5)
    return lambda b: f1*np.exp(-3*b) + f2*np.exp(-b*dc)*.5 + f2*.5*stick(b, da) + (1-f1-f2)*np.exp(-b*r0)
r0 = 1.0
rows = []
for kind in ("biexp", "stickball", "stretched", "threecomp"):
    for i in range(400):
        c19, c49 = curve(kind, rng), curve(kind, rng)
        for m, f in METHODS.items():
            e19 = np.log(f(B19, c19(B19), TARGETS)) - np.log(c19(TARGETS))
            e49 = np.log(f(B49, c49(B49), TARGETS)) - np.log(c49(TARGETS))
            for k, t in enumerate(TARGETS):
                rows.append((kind, m, t*1000, e19[k], e49[k], e49[k]-e19[k]))
d = pd.DataFrame(rows, columns="family method b e19 e49 eT".split())
s = d.groupby(["method", "b", "family"]).agg(bias_T=("eT", "mean"), rmse_T=("eT", lambda x: np.sqrt((x**2).mean())),
     rmse19=("e19", lambda x: np.sqrt((x**2).mean())), rmse49=("e49", lambda x: np.sqrt((x**2).mean()))).reset_index()
s.to_csv(OUT / "interp_synthetic_benchmark.csv", index=False)
print(s.pivot_table(index=["method", "b"], columns="family", values="rmse_T").round(5).to_string())
print(s.pivot_table(index=["method", "b"], columns="family", values="bias_T").round(5).to_string())
