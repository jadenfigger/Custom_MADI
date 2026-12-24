"""Gate 2a: effect expected in WAND's window from C2's measured curves. Reads C2/C3 saved tables only."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
ROOT = Path(__file__).resolve().parents[3]; VIS = ['pericalcarine', 'cuneus', 'lingual', 'lateraloccipital']
def c2():
    x = pd.read_csv(ROOT/'analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv'); x = x[x.subject < 8]
    return x.groupby(['subject', 'parcel', 'session', 'delta_ms', 'b']).lnE_median.mean().groupby(['subject', 'parcel', 'delta_ms', 'b']).mean().unstack(['delta_ms', 'b'])
def myelin():
    m = pd.read_csv(ROOT/'analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv'); return m.groupby('region').t1wt2w.mean()
KNOT = {0: None, 1000: (12, 27, 45), 2500: (12, 27, 45), 5000: (15, 27, 45), 7500: (20, 27, 45), 10000: (27, 45)}
def curve(g, D, b, how='log', small=0.):
    """lnE at diffusion time D and b for every row of g. how: interpolation axis in Delta (log / lin / pchip in log). small: shift added to D (delta/3 matching)."""
    D = D + small; f = np.log if how != 'lin' else (lambda z: np.asarray(z, float)); kb, L = [0.], [np.zeros(len(g))]
    for B, T in KNOT.items():
        if not B: continue
        Y = np.stack([g[(t, 7350 if (B == 7500 and t == 20) else B)].to_numpy() for t in T]); t_ = f(np.array(T, float))
        if B == 7500: Y[0] = Y[0] + (g[(27, 7500)] - np.interp(7350, [5000, 7500], [0, 1])*(g[(27, 7500)]-g[(27, 5000)]) - g[(27, 5000)]).to_numpy()  # 7350 -> 7500 using the 27 ms slope
        if D < T[0]: continue
        kb.append(B); L.append(PchipInterpolator(t_, Y, axis=0)(f(D)) if how == 'pchip' else np.array([np.interp(f(D), t_, Y[:, i]) for i in range(Y.shape[1])]))
    return PchipInterpolator(kb, np.stack(L), axis=0)(b)
def resid(D, X, vis):
    """person-level: fit D ~ 1 + X on non-visual regions; mean residual of the visual ones. D (n,p), X list of (n,p)."""
    out = np.empty(len(D)); each = np.empty((len(D), vis.sum()))
    for i in range(len(D)):
        A = np.stack([np.ones(D.shape[1])]+[x[i] for x in X], 1); c = np.linalg.lstsq(A[~vis], D[i][~vis], rcond=None)[0]; each[i] = D[i][vis]-A[vis] @ c; out[i] = each[i].mean()
    return out, each
def ci(v): from_ = v.std(ddof=1)/np.sqrt(len(v)); from scipy.stats import t; h = t.ppf(.975, len(v)-1)*from_; return f'{v.mean():+.4f} [{v.mean()-h:+.4f}, {v.mean()+h:+.4f}] sd {v.std(ddof=1):.4f}'
if __name__ == '__main__':
    g = c2(); S = g.index.get_level_values('subject').unique(); P = g.index.get_level_values('parcel').unique(); vis = P.isin(VIS); n = len(S); R = lambda v: np.asarray(v).reshape(n, len(P)); my = np.tile(myelin().reindex(P).to_numpy(), (n, 1)); assert np.isfinite(my).all()
    print('reproduce briefing: start b2500@12 same-visit-mean; myelin; both')
    for nm, d, s in (('12->27 b2500', R(g[(27, 2500)]-g[(12, 2500)]), R(g[(12, 2500)])), ('27->45 b5000', R(g[(45, 5000)]-g[(27, 5000)]), R(g[(27, 5000)]))):
        print(nm, 'gap', ci((d[:, vis].mean(1)-d[:, ~vis].mean(1))), '| start', ci(resid(d, [s], vis)[0]), '| myelin', ci(resid(d, [my], vis)[0]), '| both', ci(resid(d, [s, my], vis)[0]))
    for how in ('log', 'lin', 'pchip'):
        for nm, d0, sm in (('Delta 18', 18, 0), ('Delta 17.3', 17.3, 0), ('match t_d (C2 delta 5, WAND 7)', 18, -2/3)):
            E = lambda D, b: R(curve(g, D, b, how, sm)); d = E(30, 4200)-E(d0, 4200); s1, s2 = E(d0, 2200), E(24, 2400)
            print(f'{how:5s} {nm:32s} rest {d[:, ~vis].mean():+.4f} vis {d[:, vis].mean():+.4f} | gap {ci(d[:, vis].mean(1)-d[:, ~vis].mean(1))}\n      start2200 {ci(resid(d, [s1], vis)[0])} | CHARMED-like {ci(resid(d, [s2], vis)[0])}\n      myelin {ci(resid(d, [my], vis)[0])} | BOTH(2200) {ci(resid(d, [s1, my], vis)[0])} | BOTH(CHARMED-like) {ci(resid(d, [s2, my], vis)[0])} each {np.round(resid(d, [s2, my], vis)[1].mean(0), 3)} {list(P[vis])}')
