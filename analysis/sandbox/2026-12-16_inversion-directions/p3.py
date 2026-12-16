"""P3-P5 probes reusing edir.py: (a) rate contrast vs best single / pair nuisance direction in the noise metric,
(b) stability of rate-step reversals to step size (60->65, 65->70) and to the label neighbour (50->60, 70->80),
(c) generating-geometry conditioning and symmetric decomposition dK = sum dp*mu_bar + sum p_bar*dmu."""
import itertools, json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import edir as E

H = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "orig"
lib = E.Lib(E.ORIG if tag == "orig" else E.X2)
rows = [r for r in E.build_cases(lib, labels=(60.0,))]
out = {}
# (a)
GS = sorted(set(r["gi"] for r in rows))
res = []
for gi in GS:
    sub = {r["fam"]: r for r in rows if r["gi"] == gi}
    dr = sub["rate_step"]["d"]; s = sub["rate_step"]["s"]
    Ci = np.linalg.inv(E.noise_cov(s))
    nf = {f: sub[f]["d"] for f in sub if f not in ("rate_step", "uniform_gain")}
    meas = ["hiB_add+0.001", "denom_rel+0.01", "freewater_f0.01"]
    def resid(names):
        B = np.stack([nf[n] for n in names], 1); Lc = np.linalg.cholesky(Ci).T
        c = np.linalg.lstsq(Lc @ B, Lc @ dr, rcond=None)[0]; e = dr - B @ c
        return float(np.sqrt(e @ Ci @ e)), c.tolist()
    r = dict(gi=gi, vi=sub["rate_step"]["vi"], V=sub["rate_step"]["V"], md_rate=float(np.sqrt(dr @ Ci @ dr)))
    for n in nf:
        r["single_" + n] = resid([n])
    r["pair_meas_best"] = min((resid(list(p)) + (p,) for p in itertools.combinations([m for m in meas if m in nf], 2)), key=lambda t: t[0])
    geo = [n for n in nf if n not in meas]
    if geo:
        r["pair_geo+meas_best"] = min((resid([g, m]) + ((g, m),) for g in geo for m in meas), key=lambda t: t[0])
    res.append(r)
md = np.array([r["md_rate"] for r in res])
summ = {"md_rate_median_per_sigvol": float(np.median(md))}
for key in [k for k in res[0] if k.startswith("single_")] + ["pair_meas_best", "pair_geo+meas_best"]:
    v = np.array([r[key][0] for r in res if key in r]); m = np.array([r["md_rate"] for r in res if key in r])
    co = np.array([r[key][1][0] for r in res if key in r])
    summ[key] = dict(n=len(v), resid_over_rate_median=float(np.median(v / m)), q90=float(np.quantile(v / m, .9)),
                     resid_median_per_sigvol=float(np.median(v)), coef_median=float(np.median(co)))
out["a_nearest"] = summ
# (b) step-size / neighbour stability of rate-step signs (finite V0)
steps = [(60, 70), (60, 65), (65, 70), (50, 60), (70, 80)]
S = {}
for a, b in steps:
    Y0 = np.array([lib.y(lib.entry(g, float(a))) for g in GS]); Y1 = np.array([lib.y(lib.entry(g, float(b))) for g in GS])
    (k10, *_), (k20, *_) = E.K6(lib, Y0); (k11, *_), (k21, *_) = E.K6(lib, Y1)
    S[(a, b)] = (k11 - k10, k21 - k20)
base1, base2 = S[(60, 70)]
rev = (base1 < 0) & (base2 > 0) & (np.minimum(abs(base1), abs(base2)) >= 0.1)
stab = {}
for st, (d1, d2) in S.items():
    stab[f"{st[0]}-{st[1]}"] = dict(A1_pos=int((d1 > 0).sum()), A2_pos=int((d2 > 0).sum()),
                                   A1down_A2up_all=int(((d1 < 0) & (d2 > 0)).sum()),
                                   same_pattern_in_base_reversals=int(((d1 < 0) & (d2 > 0))[rev].sum()), n_base_rev=int(rev.sum()))
out["b_step_stability"] = stab
# (c) conditioning on generating geometry + decomposition, representative cases
d1, d2 = S[(60, 70)]
cats = {"reversal_A1down_A2up": np.flatnonzero(rev),
        "both_positive_strong": np.flatnonzero((d1 > 1) & (d2 > 1)),
        "weak_A1": np.flatnonzero(abs(d1) < 0.1)}
rng = np.random.default_rng(20261216)
dec = {}
for c, idx in cats.items():
    pick = [GS[j] for j in rng.choice(idx, min(8, len(idx)), replace=False)] if len(idx) else []
    L = []
    for g in pick:
        y0 = lib.y(lib.entry(g, 60.0)); y1 = lib.y(lib.entry(g, 70.0))
        rec = dict(gi=int(g), vi=float(lib.vi[lib.gix == g][0]), V=float(lib.V[lib.gix == g][0]))
        for arm, sl in (("A1", slice(0, 3)), ("A2", slice(3, 6))):
            K0, _, p0, m0 = E.post(lib, arm, y0[sl]); K1, _, p1, m1 = E.post(lib, arm, y1[sl])
            Kc0 = E.post(lib, arm, y0[sl], cond_geom=[g])[0]; Kc1 = E.post(lib, arm, y1[sl], cond_geom=[g])[0]
            m0 = np.nan_to_num(m0[0]); m1 = np.nan_to_num(m1[0]); p0 = p0[0]; p1 = p1[0]
            mass = float(((p1 - p0) * (m0 + m1) / 2).sum()); within = float(((p1 + p0) / 2 * (m1 - m0)).sum())
            rec[arm] = dict(dK=float(K1[0] - K0[0]), mass=mass, within=within, closure=float(K1[0] - K0[0] - mass - within),
                            dK_cond=float(Kc1[0] - Kc0[0]), p_true0=float(p0[g]), K0=float(K0[0]))
        L.append(rec)
    dec[c] = L
out["c_decomposition"] = dec
json.dump(out, open(H / f"out/p3_{tag}.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(json.dumps(out["a_nearest"], indent=1)); print(json.dumps(out["b_step_stability"], indent=1))
for c, L in dec.items():
    print(c)
    for r in L:
        print("  g%3d vi %.3f V %7.3g | A1 dK %+6.2f mass %+6.2f within %+6.2f cond %+6.2f pg %.2f | A2 dK %+6.2f mass %+6.2f within %+6.2f cond %+6.2f pg %.2f | clos %.1e" % (
            r["gi"], r["vi"], r["V"], r["A1"]["dK"], r["A1"]["mass"], r["A1"]["within"], r["A1"]["dK_cond"], r["A1"]["p_true0"],
            r["A2"]["dK"], r["A2"]["mass"], r["A2"]["within"], r["A2"]["dK_cond"], r["A2"]["p_true0"], max(abs(r["A1"]["closure"]), abs(r["A2"]["closure"]))))
