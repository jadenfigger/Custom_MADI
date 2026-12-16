"""Continuous contrast: does D_opp / D_equal / misfit separate concordant P1 false gaps from correctly ordered true steps? AUC + fractions."""
import csv, json, sys
import numpy as np
tag = sys.argv[1]
meta = json.load(open(f"out/p12_{tag}.json")); tau = meta["tau_clean_60_70_median"]
rows = list(csv.DictReader(open(f"out/p12_pairs_{tag}.csv")))
fam = np.array([r["family"] for r in rows]); X = {c: np.array([float(r[c]) for r in rows]) for c in rows[0] if c not in ("family", "n1", "n2")}
def auc(a, b):  # P(score_a > score_b)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())
conc = (fam == "P1_size") & (abs(X["G_A1"]) > tau["A1"]) & (abs(X["G_A2"]) > tau["A2"]) & (np.sign(X["G_A1"]) == np.sign(X["G_A2"]))
good = (fam == "ref_true_step") & (X["G_A1"] > tau["A1"]) & (X["G_A2"] > tau["A2"])
out = {"n_conc_false": int(conc.sum()), "n_true_correct_both": int(good.sum())}
for c in ("Dopp_A1", "Dopp_A2", "Dopp_U6", "Deq_A1", "Deq_U6", "pmin_U6", "p_pred_err", "p_min_9", "p_compat"):
    out[f"AUC_truestep_gt_false[{c}]"] = round(auc(X[c][good], X[c][conc]), 3)
for c in ("Dopp_A1", "Dopp_A2", "Dopp_U6", "Deq_U6"):
    for t in (0.5, 1.0, 4.0):
        out[f"frac<{t}[{c}]"] = {"conc_false": round(float((X[c][conc] < t).mean()), 3), "true_correct": round(float((X[c][good] < t).mean()), 3)}
out["Dopp_eq_0_frac"] = {"conc_false_A1": round(float((X["Dopp_A1"][conc] == 0).mean()), 3), "true_correct_A1": round(float((X["Dopp_A1"][good] == 0).mean()), 3)}
json.dump(out, open(f"out/a12b_{tag}.json", "w"), indent=1); print(json.dumps(out, indent=0))
