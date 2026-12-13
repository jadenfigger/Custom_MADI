"""Reproduce the prior record's dictionary controls (R section 2) before extending them.

Two independent implementations are compared:
  * ours: common.posterior_mean on the flattened candidate matrix;
  * reference: the read-only `fit` function of
    _board/4_lit_synthesis/astra_campaign/reports/check_decision.py
    (imported, not copied), which itself mirrors prior_explainer.posterior.
No human data are read.
Outputs: results/controls_reproduction.json
"""
from __future__ import annotations

import sys
import time

import numpy as np

import common as c

sys.path.insert(0, str(c.ROOT / "_board/4_lit_synthesis/astra_campaign/reports"))
import check_decision as CD  # noqa: E402  (read-only reference implementation)

A1 = c.P3("A1", (2400, 4750, 6000), ())
A2 = c.P3("A2", (), (2300, 4250, 6750), 64, nmap={(49, 2300): 32})


def ref_fit(D, cols, Y):
    s = D.S[:, :, cols]
    outs = [CD.fit(b, s, D.q, D.K, c.SIGMA_WORK) for b in np.array_split(Y, max(1, len(Y) // 24))]
    return (np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs]),
            np.concatenate([o[2] for o in outs]))


def main():
    t0 = time.time()
    D = c.load_dictionary(c.LIB_ORIG)
    out = {"dictionary": str(c.LIB_ORIG.relative_to(c.ROOT)), "n_geometries": D.G}
    i60, i70 = D.kidx(60), D.kidx(70)
    steps = {}
    for P in (A1, A2):
        Lc, lq, kv = c.candidates(D, P.cols)
        ours = {k: c.posterior_mean(D.S[:, D.kidx(k), P.cols], Lc, lq, kv, c.SIGMA_WORK)
                for k in (20, 25, 50, 60, 70, 80)}
        rec = {}
        for lo, hi in [(20, 25), (50, 60), (60, 70), (70, 80)]:
            st = ours[hi] - ours[lo]
            rec[f"{lo}->{hi}"] = dict(positive=int((st > 0).sum()), ties=int((st == 0).sum()),
                                     n=len(st), median=float(np.median(st)))
        # independent reference on the 60/70 step
        r60 = ref_fit(D, P.cols, D.S[:, i60, P.cols])[2]
        r70 = ref_fit(D, P.cols, D.S[:, i70, P.cols])[2]
        rec["max_abs_diff_vs_reference_60_70"] = float(max(np.abs(r60 - ours[60]).max(),
                                                           np.abs(r70 - ours[70]).max()))
        steps[P.name] = rec
    out["positive_step_all_geometries"] = steps

    # Adverse common-weight control: 8 geometries at nominal V nearest 1 pL, constant rate.
    Vrow = np.unique(D.V_nom)[np.argmin(np.abs(np.unique(D.V_nom) - 1))]
    rows = np.flatnonzero(D.V_nom == Vrow)
    rows = rows[np.argsort(D.vi[rows])]
    adv = {"nominal_V_pL": float(Vrow), "geometries": rows.tolist(),
           "realized_vi": D.vi[rows].round(5).tolist()}
    i, j = np.triu_indices(len(rows), 1)
    for rate in (60, 70):
        res = [ref_fit(D, P.cols, D.S[rows, D.kidx(rate)][:, P.cols]) for P in (A1, A2)]
        pbar = (res[0][0] + res[1][0]) / 2
        ref = (pbar.sum(0) - pbar[i] - pbar[j]) / (len(rows) - 2)
        prior = D.q.sum(1) / D.q.sum()
        dv = D.vi[rows][i] - D.vi[rows][j]
        block = {}
        for tag, d in [("ordinary", [r[2][i] - r[2][j] for r in res]),
                       ("fixed_prior", [r[1] @ prior for r in res]),
                       ("common_out_of_pair", [np.sum(ref * (r[1][i] - r[1][j]), 1) for r in res])]:
            if tag == "fixed_prior":
                d = [x[i] - x[j] for x in d]
            block[tag] = dict(discordant=int(np.sum(d[0] * d[1] < 0)), pairs=len(i),
                              ties=int(np.sum(d[0] * d[1] == 0)),
                              median_abs_false_gap=[float(np.median(np.abs(a))) for a in d],
                              opposed_to_packing=[int(np.sum(a * dv < 0)) for a in d])
        adv[f"rate_{rate}"] = block
    out["adverse_common_weight_control"] = adv
    out["runtime_s"] = time.time() - t0
    expected = {"A1 60->70 positive": (steps["A1"]["60->70"]["positive"], 301),
                "A2 60->70 positive": (steps["A2"]["60->70"]["positive"], 344),
                "A1 median": (round(steps["A1"]["60->70"]["median"], 2), 1.25),
                "A2 median": (round(steps["A2"]["60->70"]["median"], 2), 1.84),
                "common discordant": (adv["rate_60"]["common_out_of_pair"]["discordant"], 0),
                "common A1 median |F|": (round(adv["rate_60"]["common_out_of_pair"]["median_abs_false_gap"][0], 2), 19.87),
                "common A2 median |F|": (round(adv["rate_60"]["common_out_of_pair"]["median_abs_false_gap"][1], 2), 22.92)}
    out["comparison_with_prior_record"] = {k: dict(observed=v[0], expected=v[1], match=bool(v[0] == v[1]))
                                           for k, v in expected.items()}
    c.dump(out, c.RESULTS / "controls_reproduction.json")
    for k, v in out["comparison_with_prior_record"].items():
        print(f"{k:26s} observed {v['observed']}  expected {v['expected']}  {'OK' if v['match'] else 'DIFF'}")
    print(steps, "\n", {k: adv['rate_60'][k] for k in adv['rate_60']})


if __name__ == "__main__":
    main()
