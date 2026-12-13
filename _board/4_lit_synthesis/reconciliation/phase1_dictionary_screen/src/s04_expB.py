"""Experiment B (noiseless): what does the existing estimator recover?

Fits the production MADI posterior mean (and labelled variants) to the noiseless
dictionary signals of every panel entry, then scores signed responses to label steps,
false gaps at equal labels, directions, boundary occupancy and Q_P.  Also scores the
direct signal contrast C and (MATCH only) same-b timing differences, and the
held-out full-geometry-freezing control per protocol.

Outputs (results/expB/): fits_<variant>.npz, strata_noiseless.csv, cases_noiseless.pkl,
contrast_noiseless.csv, freezing_control.csv, secondary_noiseless.csv
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import common as c
import s02_panel as P

OUT = c.RESULTS / "expB"
RATES = (20, 21, 22, 23, 24, 50, 55, 60, 65, 70, 100, 105, 110, 115, 120)
CW = {(49, 4250): 1.0, (19, 4750): -1.4, (19, 6000): 0.4}


def variant_width(variant, proto):
    if variant in ("ORD", "REF"):
        return c.SIGMA_WORK
    if variant == "DW":
        return c.SIGMA_WORK * np.sqrt(64.0 / proto.ndirs)
    if variant == "TW":
        return 0.005 * np.sqrt(64.0 / proto.ndirs)
    raise KeyError(variant)


def variants_for(proto):
    v = ["ORD", "TW", "REF"]
    if np.any(proto.ndirs != 64):
        v.insert(1, "DW")
    return v


def fit_table(D, Dc, proto, variant, rates=RATES):
    """Posterior summaries for every geometry of D at the given labels, candidates from Dc."""
    cols = proto.cols
    Lc, lq, kv = c.candidates(Dc, cols)
    ks = [D.kidx(k) for k in rates]
    Y = D.S[:, ks][:, :, cols].reshape(-1, len(cols))
    sig = variant_width(variant, proto)
    m, sd, neff, amax = c.posterior_mean(Y, Lc, lq, kv, sig, extras=True)
    sh = (D.G, len(ks))
    return dict(K=m.reshape(sh), sd=sd.reshape(sh), neff=neff.reshape(sh), kmap=kv[amax].reshape(sh))


def contrast(D, Delta_b_w=CW):
    return sum(w * D.S[:, :, c.col(Dl, b)] for (Dl, b), w in Delta_b_w.items())   # (G, 51)


def case_values(D, table, cases):
    """gap = value(g2,k2) - value(g1,k1) from a (G, 51) table."""
    i1 = [D.kidx(k) for k in cases.k1]; i2 = [D.kidx(k) for k in cases.k2]
    return table[cases.g2.to_numpy(), i2] - table[cases.g1.to_numpy(), i1]


def wquant(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


def score(cases, gap, families, unit_threshold=5.0):
    sub = cases[cases.family.isin(families)].copy()
    sub["gap"] = gap[cases.family.isin(families).to_numpy()]
    sub["w"] = sub.w / sub.groupby("stratum").w.transform("sum")
    recs = []
    nullpk = sub[sub.stratum.str.startswith("null") & ~sub.stratum.str.endswith("same")]
    q95F = wquant(np.abs(nullpk.gap.to_numpy()), nullpk.w.to_numpy() / nullpk.w.sum(), 0.95) if len(nullpk) else np.nan
    for s, g in sub.groupby("stratum"):
        w = g.w.to_numpy(); x = g.gap.to_numpy()
        rec = dict(stratum=s, n=len(g))
        if s.startswith("step"):
            o = x * np.sign(g.step.to_numpy())
            rec.update(median_signed=wquant(x, w, .5), median_oriented=wquant(o, w, .5),
                       frac_recovered=wquant(o, w, .5) / np.abs(g.step.to_numpy()).mean(),
                       correct=float(w[o > 0].sum()), reversed=float(w[o < 0].sum()), tied=float(w[o == 0].sum()),
                       correct_at_t=float(w[o > unit_threshold].sum()), wrong_at_t=float(w[o < -unit_threshold].sum()),
                       barely_responds=float(w[np.abs(o) < 0.1 * np.abs(g.step.to_numpy())].sum()),
                       q05_oriented=wquant(o, w, .05), q95_oriented=wquant(o, w, .95))
            med = rec["median_oriented"]
            rec["Q_P"] = (q95F / med) if med > 0 else np.inf
        else:
            rec.update(median_signed=wquant(x, w, .5), median_abs=wquant(np.abs(x), w, .5),
                       q95_abs=wquant(np.abs(x), w, .95), max_abs=float(np.abs(x).max()),
                       false_at_t=float(w[np.abs(x) > unit_threshold].sum()),
                       opposed_to_packing=float(w[(x * np.sign(g.dvi.to_numpy())) < 0].sum()))
        recs.append(rec)
    return pd.DataFrame(recs)


def freezing_control(D, proto, rate=60):
    """Held-out row, constant label: out-of-pair common geometry weights (single protocol)."""
    from scipy.special import softmax
    rows = P.assign_families(P.rows_and_edges(D))
    g = [r for r in rows if r["family"] == "ADVERSE"][0]["geoms"]
    s = D.S[:, :, proto.cols]
    y = D.S[g, D.kidx(rate)][:, proto.cols]
    ll = np.log(D.q)[None] - 0.5 * (((y[:, None, None, :] - s[None]) / c.SIGMA_WORK) ** 2).sum(-1)
    w = softmax(ll, axis=(1, 2)); p = w.sum(2)
    mu = (softmax(ll, axis=2) * D.K[None]).sum(2)
    K = (p * mu).sum(1)
    i, j = np.triu_indices(len(g), 1)
    ref = (p.sum(0) - p[i] - p[j]) / (len(g) - 2)
    common = np.sum(ref * (mu[i] - mu[j]), 1)
    ordinary = K[i] - K[j]
    dv = D.vi[g][i] - D.vi[g][j]
    return dict(protocol=proto.name, pairs=len(i),
                ordinary_median_abs=float(np.median(np.abs(ordinary))),
                ordinary_opposed_to_packing=int(np.sum(ordinary * dv < 0)),
                common_median_abs=float(np.median(np.abs(common))),
                common_opposed_to_packing=int(np.sum(common * dv < 0)),
                common_false_at_5=int(np.sum(np.abs(common) > 5)), ordinary_false_at_5=int(np.sum(np.abs(ordinary) > 5)))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    D = c.load_dictionary(c.LIB_ORIG)
    R = c.load_dictionary(c.LIB_REF)
    rows = P.assign_families(P.rows_and_edges(D))
    prim = P.build_cases(D, rows, 60, 70)
    adv = P.adverse_cases(D, rows)
    sec = pd.concat([P.build_cases(D, rows, lo, hi, tag="secondary") for lo, hi in P.SECONDARY_POINTS])
    strata, secr, casetabs, fr = [], [], [], []
    for proto in c.all_protocols():
        for var in variants_for(proto):
            if var == "REF" and proto.name.startswith("T_"):
                continue        # refined-candidate sensitivity for main and replay protocols only
            tab = fit_table(D, R if var == "REF" else D, proto, var)
            full = np.full((D.G, 51), np.nan)
            full[:, [D.kidx(k) for k in RATES]] = tab["K"]
            np.savez_compressed(OUT / f"fit_{proto.name}_{var}.npz", K=full, **{k: v for k, v in tab.items() if k != "K"})
            gap = case_values(D, full, prim)
            for fams, tag in ((P.FAMILIES, "DEV"), (("CAL",), "CAL"), (("SEL",), "SEL"), (("EVAL",), "EVAL")):
                sc = score(prim, gap, fams); sc["protocol"] = proto.name; sc["variant"] = var; sc["rows"] = tag
                strata.append(sc)
            ga = case_values(D, full, adv)
            sc = score(adv, ga, ("ADVERSE",)); sc["protocol"] = proto.name; sc["variant"] = var; sc["rows"] = "ADVERSE"
            strata.append(sc)
            ct = prim[["stratum", "family", "w", "g1", "k1", "g2", "k2", "dvi", "step"]].copy()
            ct["gap"] = gap; ct["protocol"] = proto.name; ct["variant"] = var
            ct["boundary1"] = ((full[ct.g1, [D.kidx(k) for k in ct.k1]] < 5) | (full[ct.g1, [D.kidx(k) for k in ct.k1]] > 125))
            ct["boundary2"] = ((full[ct.g2, [D.kidx(k) for k in ct.k2]] < 5) | (full[ct.g2, [D.kidx(k) for k in ct.k2]] > 125))
            casetabs.append(ct)
            if var == "ORD" and not proto.name.startswith("T_"):
                for op, g in sec.groupby("operating_point"):
                    sc = score(g.reset_index(drop=True), case_values(D, full, g.reset_index(drop=True)), P.FAMILIES,
                               unit_threshold=0.5 * float(np.abs(g.step).max()))
                    sc["protocol"] = proto.name; sc["operating_point"] = op
                    secr.append(sc)
                fr.append(freezing_control(D, proto))
        print(proto.name, f"{time.time() - t0:.0f}s", flush=True)
    pd.concat(strata).to_csv(OUT / "strata_noiseless.csv", index=False)
    pd.concat(secr).to_csv(OUT / "secondary_noiseless.csv", index=False)
    pd.concat(casetabs).to_pickle(OUT / "cases_noiseless.pkl")
    pd.DataFrame(fr).to_csv(OUT / "freezing_control.csv", index=False)
    # direct contrast and matched-timing differences (signal units)
    Ct = contrast(D)
    gap = case_values(D, Ct, prim)
    cal = prim[(prim.family == "CAL") & (prim.stratum == "step+_same")]
    orient = np.sign(wquant(case_values(D, Ct, cal), cal.w.to_numpy(), .5))
    recs = []
    for name, tab, ori in [("C", Ct, orient)] + [
            (f"T{b}", D.S[:, :, c.col(49, b)] - D.S[:, :, c.col(19, b)],
             np.sign(wquant(case_values(D, D.S[:, :, c.col(49, b)] - D.S[:, :, c.col(19, b)], cal), cal.w.to_numpy(), .5)))
            for b in (2400, 4250, 6000)]:
        gg = case_values(D, tab, prim) * ori
        for fams, tag in ((P.FAMILIES, "DEV"), (("CAL",), "CAL"), (("SEL",), "SEL"), (("EVAL",), "EVAL")):
            sc = score(prim, gg, fams, unit_threshold=np.inf); sc["endpoint"] = name; sc["orientation"] = ori
            sc["rows"] = tag
            recs.append(sc)
        sc = score(adv, case_values(D, tab, adv) * ori, ("ADVERSE",), unit_threshold=np.inf)
        sc["endpoint"] = name; sc["orientation"] = ori; sc["rows"] = "ADVERSE"; recs.append(sc)
    pd.concat(recs).to_csv(OUT / "contrast_noiseless.csv", index=False)
    np.save(OUT / "contrast_C.npy", Ct)
    c.dump({"contrast_orientation": float(orient), "runtime_s": time.time() - t0}, OUT / "expB_meta.json")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
