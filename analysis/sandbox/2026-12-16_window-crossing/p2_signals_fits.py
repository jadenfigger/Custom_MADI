"""P2: window-crossing bracket (tallies only), then shell signals, lattice-template fit and Voronoi V0 fits per pair."""
import csv
import sys
from pathlib import Path

import numpy as np

import wc

sys.path.insert(0, str(wc.REPO / "analysis/2026-12-14_cdmd_estimator_audit_v2/src"))
import core  # noqa: E402  (read-only import; sets torch threads to 8 -> reset below)
import torch  # noqa: E402

torch.set_num_threads(4)
ORIG = "data/libraries/madi_cdmd_d8_D19-49.npz"
SIG_M = 0.010934
PROXY = (896150.5019466049, 0.5090470614824192)   # fixed before fits (LAB_NOTES 16:48)

L = wc.load()
Q = {k: wc.comp_batch_quantities(L[k]) for k in wc.KS}
EV = {k: wc.EVAL for k in wc.KS}
chk = []

# ---- 1. bracket the window disagreement band for k10/k60 mixtures vs P30, tallies only ----------------
p30 = wc.physics(wc.specimen(Q, {30: 1.0}, EV))
fs = np.round(np.linspace(0.0, 1.0, 1001), 3)        # k60 share
ph = [wc.physics(wc.specimen(Q, {10: 1 - f, 60: f}, EV)) for f in fs]
d1 = np.array([p["w0_19"] - p30["w0_19"] for p in ph])
d2 = np.array([p["w19_49"] - p30["w19_49"] for p in ph])
dfl = np.array([p["flux"] - p30["flux"] for p in ph])
f1, f2, ff = fs[np.argmax(d1 > 0)], fs[np.argmax(d2 > 0)], fs[np.argmax(dfl > 0)]
print(f"k60 share where mixture exceeds P30: flux {ff:.3f}, r(0-19) {f1:.3f}, r(19-49) {f2:.3f}")
print("  -> band where r(0-19) says mixture faster but r(19-49) says P30 faster:", f"[{f1:.3f}, {f2:.3f})")
fx = round(float((f1 + f2) / 2), 2)
wc.SPECIMENS["Mx"] = {10: round(1 - fx, 2), 60: fx}
print(f"  chosen crossing specimen Mx = {wc.SPECIMENS['Mx']} (band midpoint, chosen before signals)")

SPEC_USE = ["P0", "P10", "P30", "P60", "Ma60", "Ma55", "Mb40", "Mc50", "Mx"]
PAIRS = [("P30", "Ma60"), ("P30", "Ma55"), ("P30", "Mb40"), ("P30", "Mx"), ("P30", "Mc50"),
         ("Ma60", "Mb40"), ("Ma60", "Mc50"), ("P30A", "P30B")]

# ---- conditions: (name, [(Delta, b), ...]) at delta 8 ---------------------------------------------------
PIDX = {19: 0, 49: 1}
A1 = [2400., 4750., 6000.]
A2 = [2300., 4250., 6750.]
CM = [1500., 4750., 6000.]
COND = [("T19_common", 19, CM), ("T49_common", 49, CM),          # timing first, same shells
        ("A1_D19", 19, A1), ("A2_D49", 49, A2),                  # actual arms
        ("X_A2list_D19", 19, A2), ("X_A1list_D49", 49, A1),      # crossed lists (numerical controls)
        ("N19_native", 19, [1500., 6000.]), ("N49_native", 49, [1500., 6000.])]  # bank-native columns only


def svec(agg, D, bl):
    return np.array([agg["S"][PIDX[D], wc.bcol(b)] for b in bl])


# ---- bootstrap index sets -------------------------------------------------------------------------------
rng = np.random.default_rng(20261216)
NB = 1000
HALF = {"P30A": np.arange(8, 12), "P30B": np.arange(12, 16)}


def idx_for(name, bi):
    if name in HALF:
        return {30: bi[name]}
    return bi["_"]


boots = []
for _ in range(NB):
    boots.append({"_": {k: rng.choice(wc.EVAL, 8, replace=True) for k in wc.KS},
                  "P30A": rng.choice(HALF["P30A"], 4, replace=True),
                  "P30B": rng.choice(HALF["P30B"], 4, replace=True)})
point_idx = {"_": EV, "P30A": HALF["P30A"], "P30B": HALF["P30B"]}
NAMES = SPEC_USE + ["P30A", "P30B"]


def spec_of(n):
    return {30: 1.0} if n in HALF else wc.SPECIMENS[n]


def aggs(bi):
    return {n: wc.specimen(Q, spec_of(n), idx_for(n, bi)) for n in NAMES}


A_pt = aggs(point_idx)
A_bt = [aggs(bi) for bi in boots]
PHYS = ["flux", "w0_19", "w19_49"]

# ---- templates (template batches only) -----------------------------------------------------------------
TPL = {k: wc.specimen(Q, {k: 1.0}, {k: wc.TEMPLATE}) for k in wc.KS}
chk.append(("template/eval disjoint", not (set(wc.TEMPLATE) & set(wc.EVAL))))

rows = []
for cname, D, bl in COND:
    trip = [(8.0, float(D), b) for b in bl]
    cand = core.Candidates(trip, lib_path=ORIG)
    # candidate support / column checks (once per condition)
    with np.load(wc.REPO / ORIG) as z:
        vec, bv, vis, fw, wts = z["vectors"], z["b_values"], z["vis"], z["is_free_water"], z["weights"]
    cols = [PIDX[D] * len(bv) + int(np.flatnonzero(np.isclose(bv, b))[0]) for b in bl]
    ok = (vis >= 0.40) & (vis <= 0.99) & ~fw
    chk.append((f"{cname}: candidate count == vi-window non-FW entries ({cand.n})", cand.n == int(ok.sum())))
    Lref = vec[ok][:, cols]
    # match by sorting rows (candidates were reordered geometry-major)
    a = np.lexsort(Lref.T[::-1]); b_ = np.lexsort(cand.L.T[::-1])
    chk.append((f"{cname}: candidate columns == library vectors[pair-major cols] ", bool(np.allclose(Lref[a], cand.L[b_]))))
    chk.append((f"{cname}: library b0 columns == 1", bool(np.allclose(vec[ok][:, [PIDX[D] * len(bv)]], 1.0))))
    chk.append((f"{cname}: q == stored weights (sum match)", bool(np.isclose(np.sort(wts[ok]).sum(), np.sort(cand.q).sum()))))
    # stored rho/V are realized (not nominal) values: take the nearest candidate geometry in log space
    gr, gV = cand.rho.reshape(cand.G, cand.nk)[:, 0], cand.V.reshape(cand.G, cand.nk)[:, 0]
    dist = np.hypot(np.log(gr / PROXY[0]), np.log(gV / PROXY[1]))
    g = int(dist.argmin())
    chk.append((f"{cname}: proxy node rho={gr[g]:.0f} V={gV[g]:.4f} vi={cand.geom_vi[g]:.3f} log-dist={dist[g]:.3f} < 0.05",
                dist[g] < 0.05))

    T = np.array([svec(TPL[k], D, bl) for k in wc.KS])
    mono = bool(np.all(np.diff(T, axis=0) < 0))          # pure signal decreases with k at every shell?
    mono_shell = [bool(np.all(np.diff(T[:, j]) < 0)) for j in range(len(bl))]

    def fits(Y):
        f = core.fit(Y, cand, geom=True)
        L2 = (cand.L ** 2).sum(1)
        Lg = cand.L.reshape(cand.G, cand.nk, -1)[g]
        bf, bp = np.empty(len(Y)), np.empty(len(Y))
        for s in range(0, len(Y), 500):           # chunked SSE (memory cap)
            y = Y[s:s + 500]
            sse = (y ** 2).sum(1)[:, None] + L2[None] - 2 * y @ cand.L.T
            bf[s:s + 500] = cand.k[sse.argmin(1)]
            bp[s:s + 500] = cand.kgrid[g][(((y[:, None, :] - Lg[None]) ** 2).sum(2)).argmin(1)]
        tl = ((Y[:, None, :] - T[None]) ** 2).sum(2)
        lab = np.array(wc.KS)[tl.argmin(1)]
        srt = np.sort(tl, 1)
        return dict(free=f["means"][:, 0], proxy=f["mu_g"][:, g], best_free=bf,
                    best_proxy=bp, lattice=lab.astype(float),
                    lat_margin=(srt[:, 1] - srt[:, 0]) / (2 * SIG_M ** 2))

    Ypt = np.array([svec(A_pt[n], D, bl) for n in NAMES])
    Fpt = fits(Ypt)
    # verify V0 shortcut (core.fit / mu_g) against a direct numpy posterior on a few rows
    for r_ in range(3):
        lw = np.log(cand.q) - ((Ypt[r_] - cand.L) ** 2).sum(1) / (2 * SIG_M ** 2)
        w = np.exp(lw - lw.max()); w /= w.sum()
        lwg = lw.reshape(cand.G, cand.nk)[g]; wg = np.exp(lwg - lwg.max()); wg /= wg.sum()
        chk.append((f"{cname}: direct V0 == core.fit row {r_}", abs(w @ cand.k - Fpt["free"][r_]) < 1e-8 and
                    abs(wg @ cand.kgrid[g] - Fpt["proxy"][r_]) < 1e-8))
    Ybt = np.array([[svec(Ab[n], D, bl) for n in NAMES] for Ab in A_bt])     # (NB, nspec, nb)
    Fbt = fits(Ybt.reshape(-1, len(bl)))
    Fbt = {k: v.reshape(NB, len(NAMES)) for k, v in Fbt.items()}
    ix = {n: i for i, n in enumerate(NAMES)}

    print(f"\n=== {cname} (delta 8, Delta {D}, b {bl}); pure lattice monotone in k per shell: {mono_shell}")
    print("   pure templates S:", "; ".join(f"k{k}: " + ",".join(f"{v:.4f}" for v in T[i]) for i, k in enumerate(wc.KS)))
    print("   pure eval fits (lattice/free/proxy/bestfree/bestproxy):",
          "; ".join(f"P{k}: {Fpt['lattice'][ix[f'P{k}']]:.0f}/{Fpt['free'][ix[f'P{k}']]:.1f}/{Fpt['proxy'][ix[f'P{k}']]:.1f}/"
                    f"{Fpt['best_free'][ix[f'P{k}']]:.0f}/{Fpt['best_proxy'][ix[f'P{k}']]:.0f}" for k in wc.KS))
    chk.append((f"{cname}: lattice template recovers all 4 pure eval components",
                all(Fpt["lattice"][ix[f"P{k}"]] == k for k in wc.KS)))
    for a_, b_n in PAIRS:
        i, j = ix[a_], ix[b_n]
        dS = Ypt[i] - Ypt[j]
        dSb = Ybt[:, i] - Ybt[:, j]
        zS = dS / dSb.std(0)
        line = {"cond": cname, "pair": f"{a_}-{b_n}"}
        for kk in PHYS:
            d = (wc.physics(A_pt[a_])[kk] - wc.physics(A_pt[b_n])[kk]) if cname == COND[0][0] or True else 0
            db = np.array([wc.physics(Ab[a_])[kk] - wc.physics(Ab[b_n])[kk] for Ab in A_bt[:200]])
            line[kk] = f"{d:+.2f}(z{d / db.std():+.0f})" if db.std() > 0 else f"{d:+.2f}"
        for jb, b in enumerate(bl):
            line[f"dS{int(b)}"] = f"{dS[jb]*1e3:+.2f}e-3(z{zS[jb]:+.1f})"
        for fk in ("lattice", "free", "proxy", "best_free", "best_proxy"):
            d = Fpt[fk][i] - Fpt[fk][j]
            db = Fbt[fk][:, i] - Fbt[fk][:, j]
            pos, neg = float((db > 0).mean()), float((db < 0).mean())
            line[fk] = f"{d:+.2f}[{pos:.2f}/{neg:.2f}]"
        line["lat_lab"] = f"{Fpt['lattice'][i]:.0f}/{Fpt['lattice'][j]:.0f}"
        line["lat_margin"] = f"{Fpt['lat_margin'][i]:.2f}/{Fpt['lat_margin'][j]:.2f}"
        line["free_abs"] = f"{Fpt['free'][i]:.2f}/{Fpt['free'][j]:.2f}"
        line["proxy_abs"] = f"{Fpt['proxy'][i]:.2f}/{Fpt['proxy'][j]:.2f}"
        rows.append(line)
        print("  ", "  ".join(f"{k}={v}" for k, v in line.items() if k != "cond"))

print("\nCHECKS")
okall = True
for n, v in chk:
    print(f"  {'PASS' if v else 'FAIL'}  {n}")
    okall &= bool(v)
print("ALL CHECKS", "PASS" if okall else "FAIL")
keys = sorted({k for r in rows for k in r}, key=lambda s: (s not in ("cond", "pair"), s))
with open(wc.HERE / "out" / "p2_pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
