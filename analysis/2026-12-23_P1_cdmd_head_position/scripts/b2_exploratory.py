"""EXPLORATORY, written after the frozen result was seen. Where does the unexpected between-person scatter come from? Does not alter the outcome."""
from b1_stageB import *
O = json.load(open(RES/"stageB_primary.json")); se = np.array(json.load(open(RES/"precision.json"))["persons"]["ctx+wm 19ms"]["se_within"]); se49 = np.array(json.load(open(RES/"precision.json"))["persons"]["ctx+wm 49ms"]["se_within"]); b19, b49, w = np.array(O["primary"]["person"]), np.array(O["delta49"]["person"]), np.array(O["primary"]["raw_w"]); X = {}
X["excess_z = (slope - pooled)/within-scan SE, 19ms"] = ((b19 - O["primary"]["pooled"][0])/se).tolist(); X["same, 49ms"] = ((b49 - O["delta49"]["pooled"][0])/se49).tolist()
X["mean of 19 and 49 ms slopes: pooled"] = pool((b19 + b49)/2, w); X["mean of both: person"] = ((b19 + b49)/2).tolist(); X["19 minus 49 by person"] = (b19 - b49).tolist()
rows = []
for s in SUBS:
    d = dict(np.load(WORK/f"stageB_{s}_real.npz")); t = d["main|tissue"]; m = np.isin(t, ("ctx", "wm")); x = (d["main|lb1"] - d["main|lb0"])[m]; r = d["main|r0"][m]/10; r = r - r.mean(0); y = {k: 100*(lnmd(d, "main", 1, k) - lnmd(d, "main", 0, k))[m] for k in SH}; g = {k: np.linalg.lstsq(np.column_stack([np.ones(len(x)), r]), y[k] - 72*x, rcond=None)[0] for k in SH}; e = {k: y[k] - 72*x for k in SH}; R2 = {k: float(1 - ((e[k] - np.column_stack([np.ones(len(x)), r]) @ g[k])**2).sum()/((e[k] - e[k].mean())**2).sum()) for k in SH}
    rs = {f"{u[0]}_{u[1]}": 100*np.log((d[f"main|S1_{u[0]}_{u[1]}"]/d["main|S1_0_0"])/(d[f"main|S0_{u[0]}_{u[1]}"]/d["main|S0_0_0"]))[m] for u in ((19, 50), (19, 350), (19, 800), (49, 200), (49, 950))}
    rows.append(dict(subject=s, mean19=float(y["19"].mean()), mean49=float(y["49"].mean()), leftover_gradient_pct_per_cm_19=g["19"][1:].tolist(), leftover_gradient_pct_per_cm_49=g["49"][1:].tolist(), R2_linear=R2, median_dlnS_S0_pct={k: float(np.median(v)) for k, v in rs.items()}, dlnS_z_slope_pct_per_cm={k: float(np.polyfit(r[:, 2], v, 1)[0]) for k, v in rs.items()}, r_19_49_after_position=float(np.corrcoef(e["19"], e["49"])[0, 1])))
X["person"] = rows; json.dump(X, open(RES/"exploratory.json", "w"), indent=1)
for k, v in X.items():
    if k != "person": print(k, np.round(v, 2))
for q in rows: print(q["subject"], "mean19 %.2f mean49 %.2f" % (q["mean19"], q["mean49"]), "grad19 xyz", np.round(q["leftover_gradient_pct_per_cm_19"], 2), "grad49", np.round(q["leftover_gradient_pct_per_cm_49"], 2), "R2", {k: round(v, 2) for k, v in q["R2_linear"].items()}, "r", round(q["r_19_49_after_position"], 2)); print("     median dlnS/S0", {k: round(v, 2) for k, v in q["median_dlnS_S0_pct"].items()}, " z-slope", {k: round(v, 2) for k, v in q["dlnS_z_slope_pct_per_cm"].items()})
