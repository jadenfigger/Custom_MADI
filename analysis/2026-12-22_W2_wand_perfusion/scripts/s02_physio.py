"""Global blood physiology per person (person-level covariates and validity checks only; CMRO2 is deliberately NOT computed).
Inversion recovery -> venous blood T1 in the superior sagittal sinus -> haematocrit (Lu 2004: 1/T1 = 0.52 Hct + 0.38 at 3 T).
TRUST -> venous blood T2 -> venous oxygenation Yv (Lu 2012 bovine calibration, tCPMG 10 ms) using that haematocrit."""
import json, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares, brentq
from w2common import *
def post_mid(shape, aff, fx=12., ypost=.33):
    ij = np.indices(shape[:2]).reshape(2, -1).T; w = apply(aff, np.c_[ij, np.zeros(len(ij))]); return ij, w
def irfit(y, t):
    y = y/y.max(); k = np.argmin(y); T0 = float(np.clip(t[k]/np.log(2), .6, 3.5))
    f = lambda p: np.abs(p[0]*(1-2*p[1]*np.exp(-t/p[2])))-y; r = min((least_squares(f, [1, e, T0], bounds=([.3, .5, .5], [3, 1.05, 4])) for e in (.95, .8)), key=lambda r: r.cost); return r.x, 1-2*r.cost/((y-y.mean())**2).sum()
def ir(s):
    p = DL/s/f'ses-03/perf/{s}_ses-03_acq-InvRec_cbf.nii.gz'; i = nib.load(p); x = np.squeeze(np.asarray(i.dataobj, dtype=np.float32)); n = x.shape[-1]//60; assert n >= 8, x.shape
    y = x[..., :n*60].reshape(*x.shape[:2], n, 60)[:, :, 1:].mean(2); t = .02+.15*np.arange(60); m = y.max(-1); head = m > .1*np.percentile(m, 99); ij = np.argwhere(head); lo, hi = np.percentile(ij, [1, 99], 0); cx = (lo[0]+hi[0])/2
    # posterior-midline search box: image axis 1 runs posterior->anterior in RAS-oriented NIfTI
    ax = nib.aff2axcodes(i.affine); assert ax[0] in 'LR' and ax[1] in 'PA', ax; post = (lambda j: j-lo[1]) if ax[1] == 'A' else (lambda j: hi[1]-j)
    J, K = np.indices(m.shape); box = (np.abs(J-cx) < 7)&(post(K) < .28*(hi[1]-lo[1]))&(post(K) > -4)
    rec = np.where(box, y[..., 40:].mean(-1)-y.min(-1), 0); c = np.argsort(rec.ravel())[::-1][:25]; F = []
    for q in c:
        a, b = np.unravel_index(q, m.shape); P, r2 = irfit(y[a, b], t); F.append((a, b, P[2], P[1], r2, rec[a, b]))
    F = pd.DataFrame(F, columns='i j T1 eff r2 amp'.split()); g = F[(F.r2 > .99)&(F.eff > .75)&(F.amp > .5*F.amp.max())].head(10)
    T1 = float(g['T1'].median()) if len(g) >= 3 else np.nan; return dict(T1b=T1, T1b_iqr=float(g['T1'].quantile(.75)-g['T1'].quantile(.25)) if len(g) >= 3 else np.nan, n_ir=len(g), ir_eff=float(g.eff.median()) if len(g) else np.nan, hct=(1/T1-.38)/.52 if T1 == T1 else np.nan)
def yv(T2, h):   # Lu 2012 (MRM 67:42): 1/T2 = A + B(1-Y) + C(1-Y)^2, tCPMG 10 ms
    A = -13.5+80.2*h-75.9*h*h; B = -.5*h+3.4*h*h; C = 247.4*h*(1-h); f = lambda d: A+B*d+C*d*d-1/T2
    try: return 1-brentq(f, 0.02, .95)
    except ValueError: return np.nan
def trust(s, hct):
    p = DL/s/f'ses-03/perf/{s}_ses-03_acq-TRUST_cbf.nii.gz'; i = nib.load(p); x = np.squeeze(np.asarray(i.dataobj, dtype=np.float32)); assert x.shape[-1] == 24, x.shape
    d = x[..., 1::2]-x[..., 0::2]; d = d.reshape(*d.shape[:2], 3, 4).mean(2); m = x.mean(-1); ij = np.argwhere(m > .15*np.percentile(m, 99)); lo, hi = np.percentile(ij, [1, 99], 0); cx = (lo[0]+hi[0])/2; J, K = np.indices(m.shape); ax = nib.aff2axcodes(i.affine); post = (K-lo[1]) if ax[1] == 'A' else (hi[1]-K)
    sg = np.sign(np.median(d[..., 0].ravel()[np.argsort(np.abs(d[..., 0]).ravel())[-20:]])); d = d*sg; box = (np.abs(J-cx) < 5)&(post < .28*(hi[1]-lo[1]))&(post > -3); q = np.argsort(np.where(box, d[..., 0], 0).ravel())[-4:]; v = d.reshape(-1, 4)[q].mean(0); te = np.array([0, 40, 80, 160.])/1000
    if (v <= 0).any(): return dict(T2b=np.nan, Yv=np.nan, trust_r2=np.nan)
    r = least_squares(lambda p_: p_[0]*np.exp(-te*p_[1])-v/v[0], [1, 15]); R = r.x[1]; r2 = 1-(r.fun**2).sum()/((v/v[0]-(v/v[0]).mean())**2).sum(); T1b = 1.62; T2 = 1/(R+0*1/T1b); return dict(T2b=float(T2), Yv=yv(T2, hct) if hct == hct else np.nan, Yv_h42=yv(T2, .42), trust_r2=float(r2))
def one(s):
    o = dict(participant_id=s)
    try: o.update(ir(s))
    except Exception as e: o['ir_error'] = repr(e)
    try: o.update(trust(s, o.get('hct', np.nan)))
    except Exception as e: o['trust_error'] = repr(e)
    return o
if __name__ == '__main__':
    ids = pd.read_csv(REL/'W2_eligibility.csv').participant_id
    if len(sys.argv) > 1: ids = ids[:int(sys.argv[1])]
    with ProcessPoolExecutor(4) as ex: R = pd.DataFrame(ex.map(one, ids))
    R.to_csv(P2/'physio.csv', index=False); print(R.describe().T.round(3).to_string()); print(R[[c for c in R if 'error' in c]].dropna(how='all') if any('error' in c for c in R) else 'no errors')
