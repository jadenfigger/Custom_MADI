"""P1: checks + flux / survival / disjoint-window escape for pure components, mixtures and pairs (eval batches)."""
import csv
import sys

import numpy as np

import wc

L = wc.load()
Q = {k: wc.comp_batch_quantities(L[k]) for k in wc.KS}
chk = []

# --- checks --------------------------------------------------------------------------------------------
for k in wc.KS:
    c = L[k]
    nin = c["lattice_tallies"][:, wc.LT.index("n_start_inside")]
    chk.append((f"hist total == n_start_inside k{k}", bool(np.all(c["first_exit_hist"].sum(1) == nin))))
    n = c["n_walkers"][:, None, None]
    rec = (nin[:, None, None] * c["S_powder_in0"] + (n - nin[:, None, None]) * c["S_powder_out0"]) / n
    chk.append((f"S = (n_in S_in0 + n_out S_out0)/n k{k} maxabs={np.abs(rec - c['S_powder']).max():.2e}",
                bool(np.abs(rec - c["S_powder"]).max() < 1e-12)))
    chk.append((f"b0 normalized k{k}", bool(np.allclose(c["S_powder"][:, :, wc.bcol(0)], 1.0))))
    surv = 1 - np.cumsum(c["first_exit_hist"][:, :-1].sum(0)) / nin.sum()
    chk.append((f"survival monotone k{k}", bool(np.all(np.diff(surv) <= 0))))
chk.append(("k0: zero outward crossings", int(L[0]["lattice_tallies"][:, 1].sum()) == 0))
chk.append(("k0: unit survival (never-bin == n_in)", bool(np.all(L[0]["first_exit_hist"][:, -1] ==
                                                                L[0]["lattice_tallies"][:, 9]))))
chk.append(("template/eval disjoint", len(set(wc.TEMPLATE) & set(wc.EVAL)) == 0))
for k in wc.KS:
    chk.append((f"batch seeds unique k{k}", len(set(L[k]["batch_seed"])) == 16))

# --- pure endpoints (all 16 batches and eval) with batch SE --------------------------------------------
rows = []
print("pure components: per-batch flux mean ± SE (s^-1); eval-batch survival/windows")
for k in wc.KS:
    q = Q[k]
    fb = q["out"] / q["expo"]
    e = wc.physics(wc.specimen(Q, {k: 1.0}, {k: wc.EVAL}))
    print(f"  k{k:>2}: flux {fb.mean():7.3f} ± {fb.std(ddof=1)/4:5.3f}  (+dbl {((q['out']+q['dbl'])/q['expo']).mean():7.3f})"
          f"  n_in/n {q['n_in'].mean():.4f} expo/n {q['expo'].mean()*1e3:.3f} ms (v_i*57={0.452*57:.2f})"
          f"  P19 {e['P19']:.4f} P49 {e['P49']:.4f} P57 {e['P57']:.4f}  r0-19 {e['w0_19']:.2f} r19-49 {e['w19_49']:.2f}"
          f" c0-49 {e['c0_49']:.2f}")
    if k > 0:
        chk.append((f"pure flux k{k} within 5% of k_true", abs(fb.mean() - k) / k < 0.05))

# --- specimens with batch bootstrap (shared resample per component per replicate) -----------------------
rng = np.random.default_rng(20261216)
NB = 2000
boot_idx = [{k: rng.choice(wc.EVAL, 8, replace=True) for k in wc.KS} for _ in range(NB)]
half = {"A": np.arange(8, 12), "B": np.arange(12, 16)}
keys = ["flux", "P19", "P49", "w0_19", "w19_49", "c0_49"]


def spec_stats(spec, idx_set):
    pt = wc.physics(wc.specimen(Q, spec, {k: idx_set for k in wc.KS}))
    return pt


point = {s: wc.physics(wc.specimen(Q, sp, {k: wc.EVAL for k in wc.KS})) for s, sp in wc.SPECIMENS.items()}
boots = {s: [wc.physics(wc.specimen(Q, sp, bi)) for bi in boot_idx] for s, sp in wc.SPECIMENS.items()}
print("\nspecimens (eval batches; ±bootstrap SD over batches):")
for s in wc.SPECIMENS:
    p = point[s]
    line = "  ".join(f"{kk} {p[kk]:.4f}±{np.std([b[kk] for b in boots[s]]):.4f}" for kk in keys)
    print(f"  {s:5} {wc.SPECIMENS[s]}  {line}")
    rows.append({"specimen": s, "weights": str(wc.SPECIMENS[s]),
                 **{kk: round(float(p[kk]), 6) for kk in keys},
                 **{kk + "_sd": round(float(np.std([b[kk] for b in boots[s]])), 6) for kk in keys}})

PAIRS = [("P30", "Ma60"), ("P30", "Ma55"), ("P30", "Ma65"), ("P30", "Mc50"), ("Ma60", "Mb40"),
         ("Ma60", "Mc50"), ("P10", "P30"), ("P30", "P60")]
prow = []
print("\npairs: diff = first - second; z = diff / bootstrap SD of the paired diff")
for a, b in PAIRS:
    out = []
    for kk in keys:
        d = point[a][kk] - point[b][kk]
        db = np.array([x[kk] - y[kk] for x, y in zip(boots[a], boots[b])])
        sd = db.std()
        out.append((kk, d, sd))
        prow.append({"pair": f"{a}-{b}", "qty": kk, "diff": round(float(d), 6), "sd": round(float(sd), 6),
                     "z": round(float(d / sd), 2) if sd > 0 else ""})
    print(f"  {a}-{b}: " + "  ".join(f"{kk} {d:+.3f} (z {d/sd:+.1f})" if sd > 0 else f"{kk} {d:+.3f}" for kk, d, sd in out))
# identical specimen: P30 eval half A vs half B
ia = wc.physics(wc.specimen(Q, {30: 1.0}, {30: half["A"]}))
ib = wc.physics(wc.specimen(Q, {30: 1.0}, {30: half["B"]}))
print("  P30[A]-P30[B] (identical, disjoint eval halves): " + "  ".join(f"{kk} {ia[kk]-ib[kk]:+.4f}" for kk in keys))
for kk in keys:
    prow.append({"pair": "P30A-P30B", "qty": kk, "diff": round(float(ia[kk] - ib[kk]), 6), "sd": "", "z": ""})

# matched-flux bracket from tallies alone: fraction f of k10 (rest k60) whose exposure-weighted flux = P30 flux
f30 = point["P30"]["flux"]
fs = np.linspace(0.4, 0.8, 401)
fl = [wc.physics(wc.specimen(Q, {10: f, 60: 1 - f}, {k: wc.EVAL for k in wc.KS}))["flux"] for f in fs]
fm = fs[np.argmin(np.abs(np.array(fl) - f30))]
fs2 = np.linspace(0.2, 0.8, 601)
fl2 = [wc.physics(wc.specimen(Q, {0: f, 60: 1 - f}, {k: wc.EVAL for k in wc.KS}))["flux"] for f in fs2]
fm2 = fs2[np.argmin(np.abs(np.array(fl2) - f30))]
print(f"\nflux-matching fraction (eval batches, tallies only): k10 share {fm:.3f} (k60 {1-fm:.3f}); "
      f"k0 share {fm2:.3f} (k60 {1-fm2:.3f}); P30 flux {f30:.3f}")

print("\nCHECKS")
ok = True
for name, v in chk:
    print(f"  {'PASS' if v else 'FAIL'}  {name}")
    ok &= bool(v)
print("ALL CHECKS", "PASS" if ok else "FAIL")

(wc.HERE / "out").mkdir(exist_ok=True)
for fn, rr in (("p1_specimens.csv", rows), ("p1_pairs.csv", prow)):
    with open(wc.HERE / "out" / fn, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rr[0].keys()))
        w.writeheader()
        w.writerows(rr)
sys.exit(0 if ok else 1)
