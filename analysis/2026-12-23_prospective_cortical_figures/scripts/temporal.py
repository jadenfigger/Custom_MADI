"""Competing temporal models A/B/C, a repeat-visit noise model scaled to C2, and properties of the determinant test.
Everything here is synthetic. Seeds are fixed once (SEED) and were not searched. Run to write outputs/sim.json."""
import json, numpy as np
from pathlib import Path
from physics import f_exp, increments, det, angle_deg, T3
H = Path(__file__).resolve().parents[1]; AN = json.load(open(H / "outputs/anchors.json")); SEED = 20261223
RG = ["V1", "S1", "M1"]
# E_r(t) = a_r + c_r f_r(t), f(12 ms) = 1. a and c are ROUNDED values near the C2 anchors, not fits.
a_ = dict(V1=.165, S1=.1485, M1=.1665); c_ = dict(V1=.0050, S1=.0155, M1=.0175); TAU0 = 11.
TAU_B = dict(V1=22., S1=11., M1=11.)                      # model B: V1 responds twice as slowly (arbitrary illustration)
T_FAST, T_SLOW = 4., 45.                                   # model C: two populations with the SAME kinetics everywhere
def _share(f): u, v = f[..., 0] - f[..., 1], f[..., 1] - f[..., 2]; return u / (u + v)
def slow_fraction(target):                                 # slow share of the mix that gives a requested early share
    F, S = f_exp(T3, T_FAST), f_exp(T3, T_SLOW); x = np.linspace(0, 1, 200001)[:, None]; return float(x[np.argmin(abs(_share((1 - x) * F + x * S) - target)), 0])
PHI = {r: slow_fraction(_share(f_exp(T3, TAU_B[r]))) for r in RG}     # so C mimics B exactly at 12, 27 and 45 ms
def shape(model, r, t):
    if model == "A": return f_exp(t, TAU0)
    if model == "B": return f_exp(t, TAU_B[r])
    return (1 - PHI[r]) * f_exp(t, T_FAST) + PHI[r] * f_exp(t, T_SLOW)
def curve(model, r, t):
    """Every model is given the same signal at 12 ms and at 45 ms, so models differ only in the path between and beyond."""
    t = np.asarray(t, float); g = shape(model, r, t); s0, s1 = shape(model, r, np.array([12., 45.])); tot = c_[r] * (1 - f_exp(45., TAU0))
    return a_[r] + c_[r] - tot * (s0 - g) / (s0 - s1)

# ------------------------------------------------------------------------------------------------------ noise (see ASSUMPTIONS.md)
SD_T = .00068        # visit x region x time error of E, from C2 visit-to-visit SDs of u and v (/sqrt 2)
SD_AMP = .0012       # between-person SD of response amplitude
SD_PT = .00045       # stable person x region x time deviation
SD_LEVEL, SD_GAIN = .006, .016
T2_GM, TE0 = 85., 66.
def te_factor(tmax): return float(np.exp((max(TE0, tmax + 21.) - TE0) / T2_GM))        # one TE for all times, long enough for the longest
def simulate(rng, n, times, truth, visits=2, orders=None, drift=0., mid=0., scale=True, noise=True):
    """-> E (person, visit, region, time). orders: per visit, acquisition position 0..1 of each time; drift: fractional signal
    gain from first to last position; mid: SD of an error common to all regions at 27 ms."""
    t = np.asarray(times, float); k = te_factor(t.max()) if scale else 1.; mu = np.array([curve(truth, r, t) for r in RG]); f = np.array([shape(truth, r, t) for r in RG])
    E = np.broadcast_to(mu, (n, visits, 3, t.size)).copy()
    if noise:
        E += rng.normal(0, SD_AMP, (n, 1, 3, 1)) * f[None, None] + rng.normal(0, SD_PT, (n, 1, 3, t.size)) + rng.normal(0, SD_LEVEL, (n, 1, 3, 1))
        E *= 1 + rng.normal(0, SD_GAIN, (n, visits, 3, 1)); E += rng.normal(0, SD_T * k, E.shape)
    if mid: E[..., np.flatnonzero(t == 27.)] *= 1 + rng.normal(0, mid, (n, visits, 1, 1))
    if drift: E *= 1 + drift * np.asarray(orders, float)[None, :, None, :]
    return E
def pos(times, descending=True):
    r = np.argsort(np.argsort(times)) / (len(times) - 1); return 1 - r if descending else r

def W_same(E): u, v = increments(E); return np.mean([det(u[:, k, 0], v[:, k, 0], u[:, k, 2], v[:, k, 2]) for k in (0, 1)], 0)        # V1 vs M1
def W_cross(E):
    u, v = increments(E); return .5 * (u[:, 0, 0] * v[:, 1, 2] - v[:, 0, 0] * u[:, 1, 2] + u[:, 1, 0] * v[:, 0, 2] - v[:, 1, 0] * u[:, 0, 2])

if __name__ == "__main__":
    rng = np.random.default_rng(SEED); out = {"phi_slow": PHI, "te_factor_70": te_factor(70.)}; np.set_printoptions(precision=5, suppress=True)
    print("curves", {m: {r: curve(m, r, [8, 12, 19, 27, 45, 70, 100]).round(5).tolist() for r in RG} for m in "ABC"})
    print("early share", {m: {r: round(float(_share(curve(m, r, T3))), 3) for r in RG} for m in "ABC"}, PHI)
    # noise model reproduces the C2 dispersion?
    E = simulate(rng, 20000, T3, "A"); u, v = increments(E); k = lambda z: float((((z[:, 0] - z[:, 1]) / 2 ** .5) ** 2).mean() ** .5)
    out["noise_check"] = dict(sim=dict(sd_u=k(u), sd_v=k(v), people_u=float(np.sqrt(np.mean(u.mean(1).std(0) ** 2))), people_v=float(np.sqrt(np.mean(v.mean(1).std(0) ** 2)))), c2=AN["pooled_noise"]); print(out["noise_check"])
    # bias of three statistics under error structures (truth = model A, so the correct determinant is exactly zero)
    n = 120000; S = {}; fixed = [pos(T3), pos(T3)]; cb = [pos(T3), pos(T3, False)]
    cases = {"independent": {}, "mid1": dict(mid=.01), "drift_fixed": dict(drift=.01, orders=fixed), "drift_balanced": dict(drift=.01, orders=cb)}
    for name, kw in cases.items():
        E = simulate(rng, n, T3, "A", **kw); u, v = increments(E); ub, vb = u.mean(1), v.mean(1); pmu, pmv = u.mean((0, 1)), v.mean((0, 1))
        S[name] = {w: dict(mean=float(x.mean()), sd=float(x.std())) for w, x in (("same", W_same(E)), ("cross", W_cross(E)))}
        S[name]["within_region_cov_uv_V1"] = float(np.cov(u[:, 0, 0], v[:, 0, 0])[0, 1]); S[name]["angles"] = dict(zip(RG, angle_deg(pmu, pmv).tolist()))
        S[name]["share_of_means"] = dict(zip(RG, (pmu / (pmu + pmv)).tolist()))
    # an error pattern that DOES bias the same-visit form: 27 ms error in V1 leaks into the 12 ms value of M1 (asymmetric in time)
    E = simulate(rng, n, T3, "A"); e = rng.normal(0, .0010, (n, 2)); E[:, :, 0, 1] += e; E[:, :, 2, 0] += e
    S["asymmetric"] = {w: dict(mean=float(x.mean()), sd=float(x.std())) for w, x in (("same", W_same(E)), ("cross", W_cross(E)))}
    out["W"] = S; WB = {m: float(det(*[z for r in ("V1", "M1") for z in increments(curve(m, r, T3))])) for m in "ABC"}; out["W_true"] = WB; print(json.dumps(S, indent=0), WB)
    # precision of the V1 direction: group-mean angle, two visits per person
    P = {}
    for nn in (7, 10, 14, 20, 24, 30, 40, 60):
        E = simulate(rng, nn * 2000, T3, "A").reshape(2000, nn, 2, 3, 3); u, v = increments(E.mean((1, 2))); th = angle_deg(u, v); P[nn] = {r: np.percentile(th[:, i], [2.5, 50, 97.5]).tolist() for i, r in enumerate(RG)}
    out["angle_ci"] = P; print(P)
    # which first time is needed? 24 people, second = midpoint-ish, last = 45 ms (and 65 ms)
    Q = {}
    for t1 in (12., 15., 18., 21., 24., 27., 30.):
        tt = np.array([t1, (t1 + 45) / 2, 45.]); E = simulate(rng, 24 * 2000, tt, "A").reshape(2000, 24, 2, 3, 3); th = angle_deg(*increments(E.mean((1, 2))))
        fA, fB = [angle_deg(*increments(curve(m, "V1", tt))) for m in "AB"]
        Q[t1] = {"t2": float(tt[1]), "true_A": float(fA), "true_B": float(fB), **{r: np.percentile(th[:, i], [2.5, 50, 97.5]).tolist() for i, r in enumerate(RG)}, "sd": dict(zip(RG, th.std(0).tolist())), "total": {r: float(curve("A", r, t1) - curve("A", r, 45.)) for r in RG}}
    out["first_time"] = Q; print(json.dumps(Q, indent=0)[:1800]); json.dump(out, open(H / "outputs/sim.json", "w"), indent=1)
