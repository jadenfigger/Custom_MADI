"""P4 short nuisance sweeps on regional groups (centre 2 pL k60, 2 pL k70 matched, 6 pL k60). Same geometry draw rule as P3.
Families (contamination applied to true signals before noise; noise draws paired across levels via a fixed seed):
 fw: (1-f) S + f S_fw (all 9 shells); mix: (1-w) S_g + w S_g' (same k, g' random supported geometry; w = b0 signal fraction);
 base: S / (1 + beta) (relative baseline error, all 9 shells); off6: +d on the six fitted shells only (unused untouched);
 offhi: +d on each arm's highest b only (A1 6000, A2 6750; unused untouched).
Patterns: unequal (group1 only), swapped (group2 only), equal (both). Usage: python p4_nuisance.py <np> <nv> <sigma> <seed>"""
import json, sys, time
import numpy as np
import rr, evalpairs as EP
t0 = time.time()
NP, NV, SIG, SEED = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
B = rr.Bank(); ctx = EP.Ctx(B, SIG)
rng = np.random.default_rng(SEED)
lgV, gvi = np.log(B.gV), B.gvi
def draw(c):
    pc = rng.uniform(np.log(c) - 1, np.log(c) + 1, NP); G = np.empty((NP, NV), int)
    for p in range(NP):
        lv = rng.normal(pc[p], 0.5, NV); vi = np.clip(rng.normal(0.70, 0.06, NV), 0.40, 0.99)
        G[p] = (((lgV[None] - lv[:, None]) / 0.5) ** 2 + ((gvi[None] - vi[:, None]) / 0.06) ** 2).argmin(1)
    return G.ravel()
G2, G6 = draw(2.0), draw(6.0)
partner = rng.integers(B.G, size=(2, NP * NV))               # mixture partner geometries (fixed across levels)
blocks = {"c2k60": (G2, 60, partner[0]), "c2k70": (G2, 70, partner[0]), "c6k60": (G6, 60, partner[1])}
fw = {a: B.fw[B.cols[a]] for a in ("A1", "A2", "UN")}
LEVELS = {"fw": [0.02, 0.05, 0.10], "mix": [0.10, 0.25, 0.50], "base": [0.005, 0.01, 0.02],
          "off6": [0.001, 0.002, 0.005], "offhi": [0.001, 0.002, 0.005]}
def contaminate(Y, fam, lev, G, k, part):
    Y = {a: v.copy() for a, v in Y.items()}
    if fam == "fw":
        for a in Y: Y[a] = (1 - lev) * Y[a] + lev * fw[a][None]
    elif fam == "mix":
        P = EP.make_Y(B, np.array([B.node(g, k) for g in part]))
        for a in Y: Y[a] = (1 - lev) * Y[a] + lev * P[a]
    elif fam == "base":
        for a in Y: Y[a] = Y[a] / (1 + lev)
    elif fam == "off6":
        Y["A1"] += lev; Y["A2"] += lev
    elif fam == "offhi":
        Y["A1"][:, 2] += lev; Y["A2"][:, 2] += lev
    return Y
def evaluate(fam, lev):
    out = {}
    for name, (G, k, part) in blocks.items():
        Yt = EP.make_Y(B, np.array([B.node(g, k) for g in G]))
        if fam != "sham": Yt = contaminate(Yt, fam, lev, G, k, part)
        Y = rr.noisy(Yt, SIG, np.random.default_rng(SEED * 1000 + {"c2k60": 1, "c2k70": 2, "c6k60": 3}[name]))   # paired across levels
        m = EP.spec_metrics(ctx, Y)
        out[name] = dict(Kp={a: np.median(m[f"K_{a}"].reshape(NP, NV), 1).mean() for a in ("A1", "A2", "U6")},
                         P={a: m[f"P_{a}"].sum(0) for a in ("A1", "A2", "U6")},
                         mis=float(m["min_U6"].mean()), pred=float(m["pred_err"].mean()), nine=float(m["min_9"].mean()), compat=float(m["compat"].mean()))
    return out
def cmp(b1, b2, truth):
    o = {"truth": truth}
    for a in ("A1", "A2", "U6"):
        o[f"G_{a}"] = round(float(b2["Kp"][a] - b1["Kp"][a]), 2)
    De, Do, _ = rr.gap_costs(b1["P"]["U6"][None], b2["P"]["U6"][None], np.array([o["G_U6"]]))
    o["pooled_gap_U6"] = float(B.kgrid[b2["P"]["U6"].argmin()] - B.kgrid[b1["P"]["U6"].argmin()])
    o["pooled_Deq_U6"] = round(float(De[0]), 2)
    o["mis"] = round(max(b1["mis"], b2["mis"]), 3); o["pred"] = round(max(b1["pred"], b2["pred"]), 3)
    o["nine"] = round(max(b1["nine"], b2["nine"]), 3); o["compat"] = round(max(b1["compat"], b2["compat"]), 3)
    return o
clean = evaluate("sham", 0.0)
res = {"sham": {"null_2v6": cmp(clean["c2k60"], clean["c6k60"], 0), "step_2": cmp(clean["c2k60"], clean["c2k70"], 10)},
       "pooled_argmin_k_sham": {n: float(B.kgrid[b["P"]["U6"].argmin()]) for n, b in clean.items()}}
for fam, levs in LEVELS.items():
    for lev in levs:
        cont = evaluate(fam, lev); r = {}
        for pat in ("unequal", "swapped", "equal"):
            for lab, (n1, n2, tr) in {"null_2v6": ("c2k60", "c6k60", 0), "step_2": ("c2k60", "c2k70", 10)}.items():
                b1 = cont[n1] if pat in ("unequal", "equal") else clean[n1]
                b2 = cont[n2] if pat in ("swapped", "equal") else clean[n2]
                r[f"{lab}/{pat}"] = cmp(b1, b2, tr)
        r["pooled_argmin_k"] = {n: float(B.kgrid[b["P"]["U6"].argmin()]) for n, b in cont.items()}
        res[f"{fam}@{lev}"] = r
        print(fam, lev, round(time.time() - t0), flush=True)
res["wall_s"] = round(time.time() - t0, 1)
json.dump(res, open(f"out/p4_np{NP}_nv{NV}_s{SIG:g}_seed{SEED}.json", "w"), indent=1, default=float)
