"""Summarize out/p12_pairs_<tag>.csv: damage vs warnings per family. Usage: python a12_summarize.py <tag> <p12 json>"""
import csv, json, sys
import numpy as np

tag = sys.argv[1]
meta = json.load(open(f"out/p12_{tag}.json"))
tau = meta["tau_clean_60_70_median"]
rows = list(csv.DictReader(open(f"out/p12_pairs_{tag}.csv")))
fam = np.array([r["family"] for r in rows]); truth = np.array([float(r["truth"]) for r in rows])
X = {c: np.array([float(r[c]) for r in rows]) for c in rows[0] if c not in ("family", "n1", "n2", "truth")}
ref_null, ref_step = fam == "ref_pure_null", fam == "ref_true_step"
# misfit / prediction thresholds: 95th pct on fresh pure null pairs
thr = {c: float(np.quantile(X[c][ref_null], 0.95)) for c in ("pmin_A1", "pmin_A2", "pmin_U6", "p_pred_err", "p_min_9", "p_compat")}
# ambiguity thresholds: 10th pct of D_opp on fresh correctly-ordered true steps (per arm)
amb = {}
for a in ("A1", "A2", "U6"):
    ok = ref_step & (X[f"G_{a}"] > 0)
    amb[a] = float(np.quantile(X[f"Dopp_{a}"][ok], 0.10))
out = {"tau": tau, "misfit_thr_q95_pure": thr, "ambig_thr_q10_truesteps": amb, "families": {}}
for scale in (0.5, 1.0, 2.0):
    for f in sorted(set(fam)):
        m = fam == f
        d = {"n": int(m.sum())}
        for a in ("A1", "A2", "U6"):
            g = X[f"G_{a}"][m]; t = truth[m]; T = tau[a] * scale
            d[f"G_{a}_median"] = round(float(np.median(g)), 2)
            d[f"G_{a}_q10_q90"] = [round(float(v), 2) for v in np.quantile(g, [.1, .9])]
            if f.startswith("P2_rate") or f == "ref_true_step":
                d[f"wrong_or_tied_{a}"] = int(((np.sign(g) != np.sign(t)) | (abs(g) <= T)).sum())
                d[f"reversed_{a}"] = int(((np.sign(g) == -np.sign(t)) & (abs(g) > T)).sum())
            else:
                d[f"falsegap_{a}"] = int((abs(g) > T).sum())
            d[f"Deq_{a}_median"] = round(float(np.median(X[f"Deq_{a}"][m])), 4)
            do = X[f"Dopp_{a}"][m]
            d[f"Dopp_{a}_median"] = round(float(np.nanmedian(do)), 4) if np.isfinite(do).any() else None
        g1, g2 = X["G_A1"][m], X["G_A2"][m]
        T1, T2 = tau["A1"] * scale, tau["A2"] * scale
        both = (abs(g1) > T1) & (abs(g2) > T2)
        if not (f.startswith("P2_rate") or f == "ref_true_step"):
            d["concordant_false"] = int((both & (np.sign(g1) == np.sign(g2))).sum())
            d["discordant_false"] = int((both & (np.sign(g1) != np.sign(g2))).sum())
            damaged = both & (np.sign(g1) == np.sign(g2))   # agreeing, repeatable-looking false gap
        else:
            t = truth[m]
            damaged = ((np.sign(g1) == -np.sign(t)) & (abs(g1) > T1)) & ((np.sign(g2) == -np.sign(t)) & (abs(g2) > T2))
            d["concordant_reversal"] = int(damaged.sum())
        warn = {}
        for c in thr:
            warn[c] = X[c][m] > thr[c]
        for a in ("A1", "A2"):
            warn[f"ambig_{a}"] = X[f"Dopp_{a}"][m] < amb[a]
        warn["ambig_U6_vs_A1"] = X["DoppU6_vs_A1"][m] < amb["U6"]
        for c, wv in warn.items():
            d[f"W_{c}"] = f"miss {int((damaged & ~wv).sum())}/{int(damaged.sum())}; alarm {int((~damaged & wv).sum())}/{int((~damaged).sum())}"
        out["families"][f"{f}@tau x{scale}"] = d
json.dump(out, open(f"out/a12_{tag}.json", "w"), indent=1)
for k in ("tau", "misfit_thr_q95_pure", "ambig_thr_q10_truesteps"):
    print(k, out[k])
for f, d in out["families"].items():
    if "x1.0" in f:
        print("\n==", f); print({k: v for k, v in d.items()})
