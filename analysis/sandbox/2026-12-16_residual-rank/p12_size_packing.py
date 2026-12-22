"""P1 constant-rate size pairs (k = 60) and P2 rate step vs supported lower-packing neighbour, plus warning references.
Usage: python p12_size_packing.py [R] [sigma]   (writes out/p12_*.csv / .json)"""
import json, sys, time
import numpy as np
import rr, evalpairs as EP

t0 = time.time()
R = int(sys.argv[1]) if len(sys.argv) > 1 else 25
SIG = float(sys.argv[2]) if len(sys.argv) > 2 else 0.06
tag = f"R{R}_s{SIG:g}"
B = rr.Bank()
ctx = EP.Ctx(B, SIG)
res = {"R": R, "sigma": SIG}

def node(g, k): return B.node(g, k)

# ---------------- noiseless clean step response per arm (tau) + V0 on union
steps = {}
for a in ("A1", "A2", "U6"):
    pass
Yl = EP.make_Y(B, [node(g, 60) for g in range(B.G)]); Yh = EP.make_Y(B, [node(g, 70) for g in range(B.G)])
ml, mh = EP.spec_metrics(ctx, Yl), EP.spec_metrics(ctx, Yh)
pc = EP.pair_metrics(ml, mh)
tau = {a: float(np.median(pc[f"G_{a}"])) for a in ("A1", "A2", "U6")}
res["tau_clean_60_70_median"] = tau
res["clean_60_70_Deq_median"] = {a: float(np.median(pc[f"Deq_{a}"])) for a in ("A1", "A2", "U6")}
res["clean_60_70_Deq_q10_q90"] = {a: np.quantile(pc[f"Deq_{a}"], [.1, .9]).tolist() for a in ("A1", "A2", "U6")}

# ---------------- P1 node selection: v_i in [0.64, 0.76], one per log-V bin, closest to 0.70
sel = np.flatnonzero((B.gvi >= 0.64) & (B.gvi <= 0.76))
lv = np.log(B.gV[sel]); bins = np.linspace(lv.min(), lv.max() + 1e-9, 13)
nodes1 = []
for i in range(12):
    m = sel[(lv >= bins[i]) & (lv < bins[i + 1])]
    if len(m): nodes1.append(int(m[np.argmin(abs(B.gvi[m] - 0.70))]))
nodes1 = sorted(nodes1, key=lambda g: B.gV[g])
K60 = {a: ml[f"K_{a}"][nodes1] for a in ("A1", "A2", "U6")}
res["P1_nodes"] = [dict(g=g, V_pL=round(float(B.gV[g]), 3), vi=round(float(B.gvi[g]), 3), rho=float(B.grho[g]),
                        K_A1=round(float(K60["A1"][i]), 2), K_A2=round(float(K60["A2"][i]), 2), K_U6=round(float(K60["U6"][i]), 2))
                   for i, g in enumerate(nodes1)]
# A1 binned size response over all v_i 0.60-0.80 geometries at k=60 (rough trough locator)
band = np.flatnonzero((B.gvi >= 0.60) & (B.gvi <= 0.80))
o = np.argsort(B.gV[band])
res["A1_size_response_band"] = [[round(float(B.gV[g]), 3), round(float(B.gvi[g]), 3), round(float(ml["K_A1"][g]), 2), round(float(ml["K_A2"][g]), 2)] for g in band[o]]
pairs1 = [(i, j) for i in range(len(nodes1)) for j in range(i + 1, len(nodes1))]

# ---------------- P2: start nodes v_i ~0.70 across V; lower/higher-packing neighbour with similar V (+-20 %)
def neighbour(g, lower=True):
    c = np.flatnonzero((abs(np.log(B.gV / B.gV[g])) < np.log(1.2)) & ((B.gvi < B.gvi[g] - 0.02) if lower else (B.gvi > B.gvi[g] + 0.02)))
    if not len(c): return None
    return int(c[np.argmin(abs(B.gvi[c] - B.gvi[g]))])
starts = nodes1[::2]
p2 = []
nsig = {a: SIG / np.sqrt(B.ndir[a]) for a in ("A1", "A2", "UN")}
for g in starts:
    for direction in ("fwd", "rev"):
        h = neighbour(g, lower=(direction == "fwd"))
        ka, kb = (60, 70) if direction == "fwd" else (70, 60)
        rec = dict(start=g, V=float(B.gV[g]), vi=float(B.gvi[g]), dir=direction)
        dr = {a: (B.S(a)[node(g, kb)] - B.S(a)[node(g, ka)]) / nsig[a] for a in ("A1", "A2", "UN")}
        if h is None:
            rec["neighbour"] = None; p2.append(rec); continue
        dp = {a: (B.S(a)[node(h, ka)] - B.S(a)[node(g, ka)]) / nsig[a] for a in ("A1", "A2", "UN")}
        r6, p6 = np.r_[dr["A1"], dr["A2"]], np.r_[dp["A1"], dp["A2"]]
        alpha = float(r6 @ p6 / (p6 @ p6))
        rec.update(neighbour=h, nV=float(B.gV[h]), nvi=float(B.gvi[h]), drho_rel=float(B.grho[h] / B.grho[g] - 1),
                   rate_norm6=float(np.linalg.norm(r6)), pack_norm6=float(np.linalg.norm(p6)),
                   cos6=float(r6 @ p6 / np.linalg.norm(r6) / np.linalg.norm(p6)), alpha=alpha,
                   resid_frac6=float(np.linalg.norm(r6 - alpha * p6) / np.linalg.norm(r6)),
                   rate_normUN=float(np.linalg.norm(dr["UN"])), pack_normUN=float(np.linalg.norm(dp["UN"])),
                   residUN_same_alpha=float(np.linalg.norm(dr["UN"] - alpha * dp["UN"])),
                   G_rate={a: float((mh if direction == "fwd" else ml)[f"K_{a}"][g] - (ml if direction == "fwd" else mh)[f"K_{a}"][g]) for a in ("A1", "A2", "U6")},
                   G_pack={a: float((ml if ka == 60 else mh)[f"K_{a}"][h] - (ml if ka == 60 else mh)[f"K_{a}"][g]) for a in ("A1", "A2", "U6")})
        p2.append(rec)
res["P2"] = p2

# ---------------- noisy evaluation: list of (node1, node2, truth_gap, family)
rng = np.random.default_rng(20261216)
fam = []
for (i, j) in pairs1:
    fam += [(node(nodes1[i], 60), node(nodes1[j], 60), 0.0, "P1_size")] * R
for g in nodes1:
    fam += [(node(g, 60), node(g, 60), 0.0, "pure_repeat")] * R
for r in p2:
    if r.get("neighbour") is None: continue
    ka, kb = (60, 70) if r["dir"] == "fwd" else (70, 60)
    fam += [(node(r["start"], ka), node(r["start"], kb), float(kb - ka), f"P2_rate_{r['dir']}")] * R
    fam += [(node(r["start"], ka), node(r["neighbour"], ka), 0.0, f"P2_pack_{r['dir']}")] * R
# fresh references: true 60->70 steps over all geometries (2 reps) and pure random-geometry equal-rate pairs
rr_ = np.random.default_rng(7)
for g in range(B.G):
    fam += [(node(g, 60), node(g, 70), 10.0, "ref_true_step")] * 2
for _ in range(600):
    g1, g2 = rr_.integers(B.G, size=2); kk = int(rr_.choice(B.kgrid[30:46]))
    fam += [(node(g1, kk), node(g2, kk), 0.0, "ref_pure_null")]
n1 = np.array([f[0] for f in fam]); n2 = np.array([f[1] for f in fam])
truth = np.array([f[2] for f in fam]); fname = np.array([f[3] for f in fam])
Y1 = rr.noisy(EP.make_Y(B, n1), SIG, rng); Y2 = rr.noisy(EP.make_Y(B, n2), SIG, rng)
m1, m2 = EP.spec_metrics(ctx, Y1), EP.spec_metrics(ctx, Y2)
pm = EP.pair_metrics(m1, m2)
cols = ["G_A1", "G_A2", "G_U6", "Deq_A1", "Deq_A2", "Deq_U6", "Dopp_A1", "Dopp_A2", "Dopp_U6", "DoppU6_vs_A1", "DoppU6_vs_A2",
        "pmin_A1", "pmin_A2", "pmin_U6", "p_pred_err", "p_min_9", "p_compat", "p_minsm_A1", "p_minsm_A2"]
import csv
with open(f"out/p12_pairs_{tag}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["family", "n1", "n2", "truth"] + cols)
    for i in range(len(fam)):
        w.writerow([fname[i], n1[i], n2[i], truth[i]] + [f"{pm[c][i]:.5g}" for c in cols])
res["n_pairs"] = len(fam)
res["wall_s"] = round(time.time() - t0, 1)
json.dump(res, open(f"out/p12_{tag}.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("tau_clean_60_70_median", "clean_60_70_Deq_median", "n_pairs", "wall_s")}, indent=1))
