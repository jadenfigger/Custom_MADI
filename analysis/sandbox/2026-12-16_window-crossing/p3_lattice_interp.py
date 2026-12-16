"""P3: pivot from P2's coarse nearest-of-4 lattice reference -> piecewise-linear interpolation of the pure
template signals in k (template batches only), min-SSE apparent k on a 0.1 s^-1 grid. Plus cumulative escape."""
import numpy as np

import wc

L = wc.load()
Q = {k: wc.comp_batch_quantities(L[k]) for k in wc.KS}
EV = {k: wc.EVAL for k in wc.KS}
wc.SPECIMENS["Mx"] = {10: 0.35, 60: 0.65}
PIDX = {19: 0, 49: 1}
COND = [("T19_common", 19, [1500., 4750., 6000.]), ("T49_common", 49, [1500., 4750., 6000.]),
        ("A1_D19", 19, [2400., 4750., 6000.]), ("A2_D49", 49, [2300., 4250., 6750.]),
        ("N19_native", 19, [1500., 6000.]), ("N49_native", 49, [1500., 6000.])]
PAIRS = [("P30", "Ma60"), ("P30", "Ma55"), ("P30", "Mb40"), ("P30", "Mx"), ("P30", "Mc50"),
         ("Ma60", "Mb40"), ("Ma60", "Mc50"), ("P30A", "P30B")]
HALF = {"P30A": np.arange(8, 12), "P30B": np.arange(12, 16)}
KG = np.round(np.arange(0, 60.0001, 0.1), 1)
TPL = {k: wc.specimen(Q, {k: 1.0}, {k: wc.TEMPLATE}) for k in wc.KS}
rng = np.random.default_rng(20261216)
NB = 1000
boots = [({k: rng.choice(wc.EVAL, 8) for k in wc.KS}, rng.choice(HALF["P30A"], 4), rng.choice(HALF["P30B"], 4))
         for _ in range(NB)]


def agg(n, b=None):
    if n in HALF:
        idx = HALF[n] if b is None else (b[1] if n == "P30A" else b[2])
        return wc.specimen(Q, {30: 1.0}, {30: idx})
    return wc.specimen(Q, wc.SPECIMENS[n], EV if b is None else b[0])


names = sorted({n for p in PAIRS for n in p})
print("cumulative escape -log P(t)/t (eval):",
      "; ".join(f"{n}: c19 {wc.physics(agg(n))['w0_19']:.2f} c49 {wc.physics(agg(n))['c0_49']:.2f}" for n in names))
ok = True
for cname, D, bl in COND:
    T = np.array([[TPL[k]["S"][PIDX[D], wc.bcol(b)] for b in bl] for k in wc.KS])
    Tg = np.array([np.interp(KG, wc.KS, T[:, j]) for j in range(len(bl))]).T      # (nk, nb)

    def kfit(y):
        return KG[((y - Tg) ** 2).sum(1).argmin()]

    def sv(a):
        return np.array([a["S"][PIDX[D], wc.bcol(b)] for b in bl])

    pure = {k: kfit(sv(wc.specimen(Q, {k: 1.0}, {k: wc.EVAL}))) for k in wc.KS}
    rec = all(abs(pure[k] - k) <= 1.0 for k in wc.KS)
    ok &= rec
    print(f"\n=== {cname}: pure eval recovery {pure} -> {'PASS' if rec else 'FAIL'} (|err|<=1)")
    pt = {n: kfit(sv(agg(n))) for n in names}
    bt = {n: np.array([kfit(sv(agg(n, b))) for b in boots]) for n in names}
    print("   apparent k:", ", ".join(f"{n} {pt[n]:.1f}" for n in names))
    for a, b in PAIRS:
        d = pt[a] - pt[b]
        db = bt[a] - bt[b]
        print(f"   {a}-{b}: lat_interp {d:+.1f} [{(db > 0).mean():.2f}/{(db < 0).mean():.2f}] sd {db.std():.2f}")
print("\nALL CHECKS", "PASS" if ok else "FAIL")
