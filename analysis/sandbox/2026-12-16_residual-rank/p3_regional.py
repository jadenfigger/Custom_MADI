"""P3 regional check. Groups centred at 0.7, 2, 6 pL; persons: log-centre ~ U(log c - 1, log c + 1); voxels: log V ~ N(person, 0.5),
v_i ~ N(0.70, 0.06); snapped to nearest supported geometry (standardized distance). Same voxels at two visits (independent noise).
Constant k = 60 for all groups; plus matched-geometry k = 70 copy of every group (true step). Regional value = median over voxels.
Usage: python p3_regional.py <n_person> <n_vox> <sigma> <seed> [nuis]   (writes out/p3_<tag>.json)"""
import json, sys, time
import numpy as np
import rr, evalpairs as EP

t0 = time.time()
NP, NV, SIG, SEED = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
NOISELESS = len(sys.argv) > 5 and sys.argv[5] == "noiseless"
tag = f"np{NP}_nv{NV}_s{SIG:g}_seed{SEED}" + ("_noiseless" if NOISELESS else "")
B = rr.Bank(); ctx = EP.Ctx(B, SIG)
rng = np.random.default_rng(SEED)
lgV, gvi = np.log(B.gV), B.gvi
CENT = [0.7, 2.0, 6.0]
groups = {}
for c in CENT:
    pc = rng.uniform(np.log(c) - 1, np.log(c) + 1, NP)
    G = np.empty((NP, NV), int)
    for p in range(NP):
        lv = rng.normal(pc[p], 0.5, NV); vi = np.clip(rng.normal(0.70, 0.06, NV), 0.40, 0.99)
        d = ((lgV[None] - lv[:, None]) / 0.5) ** 2 + ((gvi[None] - vi[:, None]) / 0.06) ** 2
        G[p] = d.argmin(1)
    groups[c] = G
res = {"tag": tag, "snapped": {}}
for c, G in groups.items():
    res["snapped"][str(c)] = dict(V_median=float(np.median(B.gV[G])), V_q10_q90=np.quantile(B.gV[G], [.1, .9]).tolist(),
                                  vi_median=float(np.median(gvi[G])), vi_sd=float(gvi[G].std()), rho_median=float(np.median(B.grho[G])),
                                  logV_sd_within_person=float(np.mean(np.log(B.gV[G]).std(1))), n_unique_geoms=int(len(np.unique(G))))
# specimens: (centre, k, visit, person, voxel)
spec = []
for c in CENT:
    for k in (60, 70):
        for v in (0, 1):
            spec.append((c, k, v))
nodes = np.concatenate([np.array([B.node(g, k) for g in groups[c].ravel()]) for c, k, v in spec])
Ytrue = EP.make_Y(B, nodes)
Y = Ytrue if NOISELESS else rr.noisy(Ytrue, SIG, rng)   # loss weights always use SIG
m = EP.spec_metrics(ctx, Y)
nper = NP * NV
def blk(c, k, v):
    i = spec.index((c, k, v)); return slice(i * nper, (i + 1) * nper)
summ = {}
for c in CENT:
    for k in (60, 70):
        for v in (0, 1):
            s = blk(c, k, v)
            d = {}
            for a in ("A1", "A2", "U6"):
                Kp = np.median(m[f"K_{a}"][s].reshape(NP, NV), 1)
                d[f"Kp_{a}"] = Kp
                d[f"P_{a}"] = m[f"P_{a}"][s].reshape(NP, NV, -1).sum(1)          # person pooled profile (summary, not a likelihood)
            for n in ("min_U6", "pred_err", "min_9", "compat", "min_A1", "min_A2"):
                d[n] = m[n][s].reshape(NP, NV).mean(1)
            summ[(c, k, v)] = d
out = {"groups": {}, "comparisons": {}}
for (c, k, v), d in summ.items():
    if v: continue
    d2 = summ[(c, k, 1)]
    g = {}
    for a in ("A1", "A2", "U6"):
        g[f"mean_K_{a}"] = round(float(d[f"Kp_{a}"].mean()), 2)
        g[f"repeat_err_{a}_medabs"] = round(float(np.median(abs(d2[f"Kp_{a}"] - d[f"Kp_{a}"]))), 2)
        P = d[f"P_{a}"].sum(0); g[f"pooled_argmin_k_{a}"] = float(B.kgrid[P.argmin()])
    for n in ("min_U6", "pred_err", "min_9", "compat"):
        g[f"mean_{n}"] = round(float(d[n].mean()), 3)
    out["groups"][f"c{c}_k{k}"] = g
def compare(key1, key2, label, truth):
    o = {"truth": truth}
    for v in (0, 1):
        for a in ("A1", "A2", "U6"):
            o[f"gap_{a}_v{v}"] = round(float(summ[key2[:2] + (v,)][f"Kp_{a}"].mean() - summ[key1[:2] + (v,)][f"Kp_{a}"].mean()), 2)
    for a in ("A1", "A2", "U6"):
        P1, P2 = summ[key1[:2] + (0,)][f"P_{a}"].sum(0)[None], summ[key2[:2] + (0,)][f"P_{a}"].sum(0)[None]
        De, Do, _ = rr.gap_costs(P1, P2, np.array([o[f"gap_{a}_v0"]]))
        o[f"pooled_Deq_{a}"], o[f"pooled_Dopp_{a}"] = round(float(De[0]), 3), round(float(Do[0]), 3)
        o[f"pooled_argmin_gap_{a}"] = float(B.kgrid[P2.argmin()] - B.kgrid[P1.argmin()])
    for n in ("min_U6", "pred_err"):
        o[f"max_group_mean_{n}"] = round(float(max(summ[key1[:2] + (0,)][n].mean(), summ[key2[:2] + (0,)][n].mean())), 3)
    out["comparisons"][label] = o
for i, c1 in enumerate(CENT):
    for c2 in CENT[i + 1:]:
        compare((c1, 60), (c2, 60), f"null_{c1}_vs_{c2}_k60", 0.0)
        compare((c1, 60), (c2, 70), f"step_{c1}k60_vs_{c2}k70", 10.0)
    compare((c1, 60), (c1, 70), f"matched_step_{c1}", 10.0)
out.update(res); out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open(f"out/p3_{tag}.json", "w"), indent=1, default=float)
print(json.dumps(out["groups"], indent=0)); print(json.dumps(out["comparisons"], indent=0)); print(out["snapped"], out["wall_s"])
