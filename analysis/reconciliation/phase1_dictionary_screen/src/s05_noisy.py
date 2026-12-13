"""Experiment B (noisy) and development selection of the triplet comparators.

Noise: standard normals z[g, k, r, column] (seed 20261212) shared by every method that
uses the same observations; y = S + z_cols @ chol(Sigma)^T with the per-sample
covariance of the scenario (s03_expA.scenarios).  Sample 1 of a case uses draw r and
sample 2 draw (r + 100) mod 200, so the two samples are always independent.

Stages
  fit      : posterior means for every (geometry, label 60/65/70, draw)  -> results/noisy/K_*.npz
  score    : stratum-level calls (sign, 5 s^-1, CAL-calibrated), curves, conventional error
  select   : freeze the triplet comparators on SEL rows (results/noisy/selection.json)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import common as c
import s02_panel as P
import s03_expA as A
import s04_expB as B

OUT = c.RESULTS / "noisy"
R = 200
SHIFT = 100
LABELS = (60, 65, 70)
SEED = 20261212
THRESH_GRID = np.r_[0.0, np.arange(0.25, 40.01, 0.25)]


def base_normals(D):
    rng = np.random.default_rng(SEED)
    return rng.standard_normal((D.G, len(LABELS), R, 20))


def observations(D, proto, scen, z, ref20):
    kw = A.scenarios()[scen]
    C = c.sample_cov(proto, ref20[proto.cols], **kw)
    L = np.linalg.cholesky(C)
    S = D.S[:, [D.kidx(k) for k in LABELS]][:, :, None, proto.cols]      # (G, 3, 1, m)
    return S + z[..., proto.cols] @ L.T                                   # (G, 3, R, m)


def fit(proto, scen, variant, D, Dc, z, ref20):
    Y = observations(D, proto, scen, z, ref20)
    Lc, lq, kv = c.candidates(Dc, proto.cols)
    K = c.posterior_mean(Y.reshape(-1, len(proto.cols)), Lc, lq, kv, B.variant_width(variant, proto))
    K = K.reshape(D.G, len(LABELS), R)
    out = dict(K=K.astype(np.float64))
    if proto.name == "DC":
        y = {(Dl, b): Y[..., j] for j, (Dl, b, _) in enumerate(proto.shells)}
        out["C"] = sum(w * y[k] for k, w in B.CW.items())
    if proto.name == "MATCH":
        y = {(Dl, b): Y[..., j] for j, (Dl, b, _) in enumerate(proto.shells)}
        for b in (2400, 4250, 6000):
            out[f"T{b}"] = y[(49, b)] - y[(19, b)]
    out["meta"] = np.array(json.dumps(dict(protocol=proto.name, variant=variant, scenario=scen)))
    np.savez_compressed(OUT / f"K_{proto.name}_{variant}_{scen}.npz", **out)


def gaps(D, tab, cases):
    li = {k: i for i, k in enumerate(LABELS)}
    a = tab[cases.g1.to_numpy(), [li[k] for k in cases.k1]]               # (n, R)
    b = tab[cases.g2.to_numpy(), [li[k] for k in cases.k2]]
    return b[:, (np.arange(R) + SHIFT) % R] - a


def stratum_rates(cases, G, t, families):
    """Weighted call rates per stratum at threshold t (strict exceedance)."""
    m = cases.family.isin(families).to_numpy()
    sub = cases[m]; g = G[m]
    w = (sub.w / sub.groupby("stratum").w.transform("sum")).to_numpy()
    o = g * np.sign(sub.step.to_numpy())[:, None]
    recs = {}
    for s in sub.stratum.unique():
        k = (sub.stratum == s).to_numpy()
        ww = w[k][:, None] / R
        if s.startswith("step"):
            recs[s] = dict(correct=float((ww * (o[k] > t)).sum()), wrong=float((ww * (o[k] < -t)).sum()),
                           abstain=float((ww * (np.abs(o[k]) <= t)).sum()), tie=float((ww * (g[k] == 0)).sum()),
                           failed=float((ww * ~np.isfinite(g[k])).sum()))
        else:
            recs[s] = dict(false_call=float((ww * ((np.abs(g[k]) > t) | ~np.isfinite(g[k]))).sum()),
                           tie=float((ww * (g[k] == 0)).sum()))
    return recs


def calibrate(cases, G):
    m = (cases.family == "CAL").to_numpy() & cases.stratum.str.startswith("null").to_numpy()
    sub = cases[m]; g = np.abs(G[m])
    w = (sub.w / sub.groupby("stratum").w.transform("sum")).to_numpy()
    best = 0.0
    for s in sub.stratum.unique():
        k = (sub.stratum == s).to_numpy()
        x = g[k].ravel(); ww = np.repeat(w[k], R) / R
        best = max(best, B.wquant(x, ww, 0.975))
    return best


def score_one(D, cases, tab, true_tab=None):
    G = gaps(D, tab, cases)
    tcal = calibrate(cases, G)
    recs, curves = [], []
    for fams, tag in ((("CAL",), "CAL"), (("SEL",), "SEL"), (("EVAL",), "EVAL"), (P.FAMILIES, "DEV")):
        for tname, t in (("sign", 0.0), ("fixed5", 5.0), ("calibrated", tcal)):
            for s, v in stratum_rates(cases, G, t, fams).items():
                recs.append(dict(rows=tag, threshold=tname, t=t, stratum=s, **v))
        if tag in ("SEL", "EVAL"):
            m = cases.family.isin(fams).to_numpy()
            sub = cases[m]; g = G[m]
            w = (sub.w / sub.groupby("stratum").w.transform("sum")).to_numpy()
            o = g * np.sign(sub.step.to_numpy())[:, None]
            strata = sub.stratum.to_numpy()
            for t in THRESH_GRID:
                cor = [float((w[strata == s][:, None] / R * (o[strata == s] > t)).sum()) for s in A.STEP_STRATA]
                fal = [float((w[strata == s][:, None] / R * (np.abs(g[strata == s]) > t)).sum())
                       for s in np.unique(strata) if s.startswith("null")]
                curves.append(dict(rows=tag, t=t, worst_correct=min(cor), mean_correct=float(np.mean(cor)),
                                   worst_false=max(fal), mean_false=float(np.mean(fal))))
    # conventional average fitted error over panel sample entries
    conv = {}
    if true_tab is not None:
        li = {k: i for i, k in enumerate(LABELS)}
        for tag in ("SEL", "EVAL", "DEV"):
            fams = P.FAMILIES if tag == "DEV" else (tag,)
            sub = cases[cases.family.isin(fams)]
            w = (sub.w / sub.groupby("stratum").w.transform("sum")).to_numpy()
            e1 = np.abs(tab[sub.g1.to_numpy(), [li[k] for k in sub.k1]] - sub.k1.to_numpy()[:, None]).mean(1)
            e2 = np.abs(tab[sub.g2.to_numpy(), [li[k] for k in sub.k2]] - sub.k2.to_numpy()[:, None]).mean(1)
            per = pd.Series(w * (e1 + e2) / 2).groupby(sub.stratum.to_numpy()).sum()
            conv[tag] = float(per.mean())
    return pd.DataFrame(recs), pd.DataFrame(curves), tcal, conv


def score_all():
    D = c.load_dictionary(c.LIB_ORIG)
    rows = P.assign_families(P.rows_and_edges(D))
    prim = P.build_cases(D, rows, 60, 70)
    adv = P.adverse_cases(D, rows)
    strata, curves, meta = [], [], []
    for f in sorted(OUT.glob("K_*.npz")):
        z = np.load(f)
        md = json.loads(str(z["meta"]))
        proto, variant, scen = md["protocol"], md["variant"], md["scenario"]
        for key in [k for k in z.files if k != "meta"]:
            endpoint = "K" if key == "K" else key
            tab = z[key]
            if endpoint != "K":
                # signal endpoints: orient with the noiseless CAL direction (s04)
                if endpoint == "C":
                    ori = json.loads((c.RESULTS / "expB" / "expB_meta.json").read_text())["contrast_orientation"]
                else:
                    ct = pd.read_csv(c.RESULTS / "expB" / "contrast_noiseless.csv")
                    ori = float(ct[ct.endpoint == endpoint].orientation.iloc[0])
                tab = tab * ori
            st, cu, tcal, conv = score_one(D, prim, tab, z["K"] if endpoint == "K" else None)
            # adverse held-out row with the frozen calibrated cutoff
            Ga = gaps(D, tab, adv)
            for tname, t in (("sign", 0.0), ("fixed5", 5.0), ("calibrated", tcal)):
                for s, v in stratum_rates(adv, Ga, t, ("ADVERSE",)).items():
                    st = pd.concat([st, pd.DataFrame([dict(rows="ADVERSE", threshold=tname, t=t, stratum=s, **v)])])
            for d in (st, cu):
                d["protocol"] = proto; d["variant"] = variant; d["scenario"] = scen; d["endpoint"] = endpoint
            strata.append(st); curves.append(cu)
            meta.append(dict(protocol=proto, variant=variant, scenario=scen, endpoint=endpoint, t_cal=tcal,
                             **{f"mean_abs_err_{k}": v for k, v in conv.items()}))
    pd.concat(strata).to_csv(OUT / "noisy_strata.csv", index=False)
    pd.concat(curves).to_csv(OUT / "noisy_curves.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "noisy_meta.csv", index=False)


def select():
    st = pd.read_csv(OUT / "noisy_strata.csv")
    meta = pd.read_csv(OUT / "noisy_meta.csv")
    ea = pd.read_csv(c.RESULTS / "expA" / "strata_scan.csv")
    trip = [p.name for p in c.mixed_triplets()]
    # information triplet (Experiment A, SEL rows, primary precision, ADJ)
    a = ea[(ea.rows == "SEL") & (ea.scenario == A.PRIMARY) & (ea.operating_point == "60->70")
           & ea.protocol.isin(trip) & ea.stratum.isin(A.STEP_STRATA)]
    g = a.groupby("protocol").ADJ_frac_ge_dcrit.agg(["min", "mean"]).reset_index()
    g = g.sort_values(["min", "mean", "protocol"], ascending=[False, False, True])
    info = g.iloc[0].to_dict()
    # practical triplet (ORD, primary noisy scenario, calibrated cutoff, SEL rows)
    s = st[(st.rows == "SEL") & (st.threshold == "calibrated") & (st.variant == "ORD") & (st.endpoint == "K")
           & (st.scenario == A.PRIMARY) & st.protocol.isin(trip)]
    rec = []
    for p, d in s.groupby("protocol"):
        rec.append(dict(protocol=p, worst_correct=d[d.stratum.str.startswith("step")].correct.min(),
                        worst_false=d[d.stratum.str.startswith("null")].false_call.max()))
    pr = pd.DataFrame(rec)
    ok = pr[pr.worst_false <= 0.05]
    pool = ok if len(ok) else pr
    pool = pool.sort_values(["worst_correct", "worst_false", "protocol"], ascending=[False, True, True])
    practical = dict(pool.iloc[0].to_dict(), qualified=bool(len(ok)))
    # conventional triplet: minimum mean |K - k| on SEL rows
    m = meta[(meta.variant == "ORD") & (meta.endpoint == "K") & (meta.scenario == A.PRIMARY) & meta.protocol.isin(trip)]
    m = m.sort_values(["mean_abs_err_SEL", "protocol"])
    conventional = m.iloc[0][["protocol", "mean_abs_err_SEL"]].to_dict()
    sel = dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               information_triplet=info, practical_triplet=practical, conventional_triplet=conventional,
               n_triplets_meeting_false_call_budget=int(len(ok)),
               information_ranking=g.head(10).to_dict("records"),
               practical_ranking=pool.head(10).to_dict("records"),
               conventional_ranking=m.head(10)[["protocol", "mean_abs_err_SEL"]].to_dict("records"),
               note="Selected on SEL rows only; EVAL rows and the held-out row were not consulted.")
    c.dump(sel, OUT / "selection.json")
    print(json.dumps({k: sel[k] for k in ("information_triplet", "practical_triplet", "conventional_triplet",
                                          "n_triplets_meeting_false_call_budget")}, indent=1, default=str))


def run_fits(names, scen, variant):
    OUT.mkdir(parents=True, exist_ok=True)
    D = c.load_dictionary(c.LIB_ORIG)
    Dc = c.load_dictionary(c.LIB_REF) if variant == "REF" else D
    rows = P.assign_families(P.rows_and_edges(D))
    ref20 = A.reference_signal(D, rows)
    z = base_normals(D)
    for n in names:
        proto = c.protocol_by_name(n)
        f = OUT / f"K_{proto.name}_{variant}_{scen}.npz"
        if f.exists():
            continue
        t = time.time()
        fit(proto, scen, variant, D, Dc, z, ref20)
        print(f"{n} {variant} {scen}: {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "score", "select"])
    ap.add_argument("--protocols", default="")
    ap.add_argument("--scenario", default=A.PRIMARY)
    ap.add_argument("--variant", default="ORD")
    a = ap.parse_args()
    if a.stage == "fit":
        names = [p.name for p in c.all_protocols()] if a.protocols == "all" else \
            [p.name for p in c.mixed_triplets()] if a.protocols == "triplets" else \
            [p.name for p in c.MAIN_PROTOCOLS + c.REPLAY_PROTOCOLS] if a.protocols == "main" else a.protocols.split(",")
        run_fits(names, a.scenario, a.variant)
    elif a.stage == "score":
        score_all()
    else:
        select()


if __name__ == "__main__":
    main()
