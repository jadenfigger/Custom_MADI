"""P4: k10/k60 mixture sweep vs P30 (eval batches, point estimates): k60 share at which each quantity's order flips."""
import sys

import numpy as np

import wc

sys.path.insert(0, str(wc.REPO / "analysis/2026-12-14_cdmd_estimator_audit_v2/src"))
import core  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)
ORIG = "data/libraries/madi_cdmd_d8_D19-49.npz"
PROXY = (896150.5019466049, 0.5090470614824192)
L = wc.load()
Q = {k: wc.comp_batch_quantities(L[k]) for k in wc.KS}
EV = {k: wc.EVAL for k in wc.KS}
TPL = {k: wc.specimen(Q, {k: 1.0}, {k: wc.TEMPLATE}) for k in wc.KS}
PIDX = {19: 0, 49: 1}
ARMS = [("A1_D19", 19, [2400., 4750., 6000.]), ("A2_D49", 49, [2300., 4250., 6750.]),
        ("T49_common", 49, [1500., 4750., 6000.]), ("N49_native", 49, [1500., 6000.])]
fs = np.round(np.arange(0.40, 0.901, 0.01), 2)
specs = [{30: 1.0}] + [{10: 1 - f, 60: f} for f in fs]
aggs = [wc.specimen(Q, s, EV) for s in specs]
phys = [wc.physics(a) for a in aggs]
res = {q: np.array([p[q] for p in phys]) for q in ("flux", "w0_19", "w19_49", "c0_49")}
KG = np.round(np.arange(0, 60.0001, 0.1), 1)
for name, D, bl in ARMS:
    Y = np.array([[a["S"][PIDX[D], wc.bcol(b)] for b in bl] for a in aggs])
    T = np.array([[TPL[k]["S"][PIDX[D], wc.bcol(b)] for b in bl] for k in wc.KS])
    Tg = np.array([np.interp(KG, wc.KS, T[:, j]) for j in range(len(bl))]).T
    res[f"lat_{name}"] = np.array([KG[((y - Tg) ** 2).sum(1).argmin()] for y in Y])
    cand = core.Candidates([(8.0, float(D), b) for b in bl], lib_path=ORIG)
    gr, gV = cand.rho.reshape(cand.G, cand.nk)[:, 0], cand.V.reshape(cand.G, cand.nk)[:, 0]
    g = int(np.hypot(np.log(gr / PROXY[0]), np.log(gV / PROXY[1])).argmin())
    f = core.fit(Y, cand, geom=True)
    res[f"free_{name}"] = f["means"][:, 0]
    res[f"proxy_{name}"] = f["mu_g"][:, g]
    for j, b in enumerate(bl):
        res[f"S{int(b)}_{name}"] = -Y[:, j]          # oriented: larger = faster (pure response monotone, P2)
print("k60 share (k10 = 1 - share) at which the mixture first exceeds P30 (orientation: larger = faster):")
print(f"  {'quantity':24} {'P30':>8}  first share  value_before -> value_at")
for q, v in res.items():
    d = v[1:] - v[0]
    i = np.flatnonzero(d > 0)
    if len(i) == 0:
        print(f"  {q:24} {v[0]:8.3f}  none in [0.40, 0.90]")
        continue
    i = i[0]
    print(f"  {q:24} {v[0]:8.3f}  {fs[i]:.2f}       "
          f"{(d[i-1] if i > 0 else float('nan')):+.3f} -> {d[i]:+.3f}" + ("  (non-monotone after)" if np.any(d[i:] <= 0) else ""))
chk = abs(res["flux"][0] - 30) < 0.1 and np.all(np.diff(res["flux"][1:]) > 0)
print("CHECK P30 flux~30 and mixture flux increasing in share:", "PASS" if chk else "FAIL")
