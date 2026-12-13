"""Amendment A1 (post-freeze, exploratory): b1500 acquisition sensitivity.

Reuses the original machinery unchanged; outputs go to results/amendment/ so original
and amended results stay distinguishable.

Stages
  scanA     : Experiment A (all scenarios) + thermal ceilings for amended designs
  noiseless : production estimator variants on the noiseless panel
  adc       : the cohort ADC(19 ms, b1500) inclusion rule on dictionary entries
  contrib   : shell contributions to squared whitened separation for influential rivals
  select    : exploratory challengers on SEL rows (original information / practical rules)
Noisy fits:  python -B s08_amendment.py fit --protocols <names|amended> [--scenario --variant]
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
import s05_noisy as N

OUT = c.RESULTS / "amendment"
ADC_MAX = 1.5e-3      # mm^2/s, analysis/cdmd_cohort/scripts/common.py


def amended(final=True):
    sel = c._selected_triplets() if final else []
    return c.amended_protocols(sel)


def stage_scanA(protos):
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"batch{len(protos)}_" + "_".join(sorted(p.name for p in protos))[:30].replace("+", "p")
    A.OUT = OUT / "expA" / tag
    A.OUT.mkdir(parents=True, exist_ok=True)
    st, _, sing = A.run(protos, list(A.scenarios()), False, True, False)
    st.to_csv(A.OUT / f"strata_scan_{len(protos)}_{tag}.csv", index=False)
    st, ce, _ = A.run(protos, ["th_s1_n16", "th_s1_n64", "th_s1_n1"], True, False, False)
    ce.to_csv(A.OUT / f"ceilings_thermal_{len(protos)}_{tag}.csv", index=False)


def stage_noiseless(protos):
    D = c.load_dictionary(c.LIB_ORIG)
    R = c.load_dictionary(c.LIB_REF)
    rows = P.assign_families(P.rows_and_edges(D))
    prim = P.build_cases(D, rows, 60, 70)
    adv = P.adverse_cases(D, rows)
    o = OUT / "expB"; o.mkdir(parents=True, exist_ok=True)
    strata, cases = [], []
    for proto in protos:
        for var in B.variants_for(proto):
            tab = B.fit_table(D, R if var == "REF" else D, proto, var, rates=(60, 65, 70))
            full = np.full((D.G, 51), np.nan)
            full[:, [D.kidx(k) for k in (60, 65, 70)]] = tab["K"]
            gap = B.case_values(D, full, prim)
            for fams, t in ((P.FAMILIES, "DEV"), (("CAL",), "CAL"), (("SEL",), "SEL"), (("EVAL",), "EVAL")):
                sc = B.score(prim, gap, fams); sc["protocol"] = proto.name; sc["variant"] = var; sc["rows"] = t
                strata.append(sc)
            sc = B.score(adv, B.case_values(D, full, adv), ("ADVERSE",))
            sc["protocol"] = proto.name; sc["variant"] = var; sc["rows"] = "ADVERSE"; strata.append(sc)
            ct = prim[["stratum", "family", "w", "g1", "k1", "g2", "k2", "dvi", "step"]].copy()
            ct["gap"] = gap; ct["protocol"] = proto.name; ct["variant"] = var
            cases.append(ct)
        print(proto.name, flush=True)
    tag = len(protos)
    pd.concat(strata).to_csv(o / f"strata_noiseless_{tag}.csv", index=False)
    pd.concat(cases).to_pickle(o / f"cases_noiseless_{tag}.pkl")


def adc_table(D):
    s = D.S[:, :, c.col(19, 1500)]
    with np.errstate(divide="ignore", invalid="ignore"):
        adc = np.log(1.0 / s) / 1500.0
    keep = (s > 0) & np.isfinite(adc) & (adc <= ADC_MAX)
    return adc, keep


def stage_adc():
    """Noiseless ADC inclusion on dictionary entries and paired panel cases (diagnostic only)."""
    o = OUT / "adc"; o.mkdir(parents=True, exist_ok=True)
    D = c.load_dictionary(c.LIB_ORIG)
    rows = P.assign_families(P.rows_and_edges(D))
    adc, keep = adc_table(D)
    prim = P.build_cases(D, rows, 60, 70)
    i1 = [D.kidx(k) for k in prim.k1]; i2 = [D.kidx(k) for k in prim.k2]
    k1 = keep[prim.g1.to_numpy(), i1]; k2 = keep[prim.g2.to_numpy(), i2]
    prim = prim.assign(keep1=k1, keep2=k2, both=k1 & k2, changes=k1 != k2)
    by_stratum = []
    for fams, t in ((P.FAMILIES, "DEV"), (("EVAL",), "EVAL")):
        sub = prim[prim.family.isin(fams)].copy()
        sub["w"] = sub.w / sub.groupby("stratum").w.transform("sum")
        for s, g in sub.groupby("stratum"):
            by_stratum.append(dict(rows=t, stratum=s, retained_both=float(g.w[g.both].sum()),
                                   inclusion_changes_between_samples=float(g.w[g.changes].sum()),
                                   excluded_both=float(g.w[~g.keep1 & ~g.keep2].sum())))
    pd.DataFrame(by_stratum).to_csv(o / "adc_panel_strata.csv", index=False)
    # retention by rate, packing and volume (prior-free: equal weight per geometry)
    g_ok = np.isin(np.arange(D.G), P.dev_geometries(rows))
    by_rate = pd.DataFrame(dict(k=D.kgrid, retained=keep[g_ok].mean(0),
                                adc_median_um2_ms=np.median(adc[g_ok], 0) * 1e3))
    by_rate.to_csv(o / "adc_by_rate.csv", index=False)
    i60 = D.kidx(60)
    geo = pd.DataFrame(dict(g=np.arange(D.G), vi=D.vi, V=D.V_nom, rho=D.rho_nom,
                            adc60=adc[:, i60] * 1e3, keep60=keep[:, i60], keep65=keep[:, D.kidx(65)],
                            keep70=keep[:, D.kidx(70)], dev=g_ok))
    geo.to_csv(o / "adc_by_geometry.csv", index=False)
    vb = pd.cut(geo.vi, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99], include_lowest=True)
    summ = dict(
        rule="ADC = ln(S0/S1500)/1500 <= 1.5e-3 mm^2/s and S1500 > 0 (analysis/cdmd_cohort/scripts/common.py Geom)",
        threshold_signal=float(np.exp(-1500 * ADC_MAX)),
        retained_entries_all=float(keep.mean()),
        retained_dev_geometries_at_60_65_70=[float(geo[geo.dev][f"keep{k}"].mean()) for k in (60, 65, 70)],
        retained_by_vi_band_at_65=geo[geo.dev].groupby(vb[geo.dev], observed=True).keep65.mean().round(3).to_dict(),
        retained_by_V_tercile_at_65=geo[geo.dev].groupby(pd.qcut(geo.V[geo.dev], 3), observed=True).keep65.mean().round(3).to_dict(),
        paired_strata="see adc_panel_strata.csv",
        noisy_note="Noisy screening not run: the screen in the cohort uses the shell-average b1500 and the "
                   "acquired b0 average per voxel; a faithful noisy analysis needs the per-voxel b0 count and "
                   "baseline noise, which the illustrative shell-noise model does not specify.")
    c.dump({k: {str(a): b for a, b in v.items()} if isinstance(v, dict) else v for k, v in summ.items()},
           o / "adc_summary.json")
    print(json.dumps({k: ({str(a): b for a, b in v.items()} if isinstance(v, dict) else v) for k, v in summ.items()}, indent=1, default=str))


def stage_contrib(pairs):
    """For each (reference, challenger) pair of protocols: the reference's primary ADJ/BROAD rival,
    re-scored under the challenger, with per-shell contributions, plus the challenger's own rival."""
    o = OUT / "contrib"; o.mkdir(parents=True, exist_ok=True)
    D = c.load_dictionary(c.LIB_ORIG)
    rows = P.assign_families(P.rows_and_edges(D))
    ref20 = A.reference_signal(D, rows)
    def cases_for(name):
        for f in [c.RESULTS / "expA" / "cases_th_s1_n16.pkl"] + sorted((OUT / "expA").glob("*/cases_th_s1_n16.pkl")):
            if f.exists():
                x = pd.read_pickle(f)
                x = x[x.protocol == name]
                if len(x):
                    return x.reset_index(drop=True)
        raise KeyError(name)
    recs = []
    for ref_name, ch_name in pairs:
        pr, pc = c.protocol_by_name(ref_name), c.protocol_by_name(ch_name)
        cr, cc = cases_for(ref_name), cases_for(ch_name)
        mc = A.Metric(pc, ref20, **A.scenarios()[A.PRIMARY])
        mr = A.Metric(pr, ref20, **A.scenarios()[A.PRIMARY])
        sig2 = np.diag(mc.C)            # thermal-only primary scenario: diagonal
        for fam in ("ADJ", "BROAD"):
            for i, r in cr.iterrows():
                d = []
                for g, k, rg, rk in ((r.g1, r.k1, r[fam + "_r1g"], r[fam + "_r1k"]), (r.g2, r.k2, r[fam + "_r2g"], r[fam + "_r2k"])):
                    d.append(D.S[g, D.kidx(k), pc.cols] - D.S[rg, D.kidx(rk), pc.cols])
                contrib = (np.array(d) ** 2 / sig2).sum(0)       # per challenger shell, summed over samples
                rec = dict(reference=ref_name, challenger=ch_name, family=fam, stratum=r.stratum,
                           sample_family=r.family, w=r.w, d_ref=r[fam], d_ref_rival_under_challenger=float(np.sqrt(contrib.sum())),
                           d_challenger_own=float(cc.loc[i, fam]))
                for (Dl, b, n), v in zip(pc.shells, contrib):
                    rec[f"c_{Dl}_{b}_{n}"] = float(v)
                # contributions of the reference's own shells under the reference metric
                dr = [D.S[g, D.kidx(k), pr.cols] - D.S[rg, D.kidx(rk), pr.cols]
                      for g, k, rg, rk in ((r.g1, r.k1, r[fam + "_r1g"], r[fam + "_r1k"]), (r.g2, r.k2, r[fam + "_r2g"], r[fam + "_r2k"]))]
                cref = (np.array(dr) ** 2 / np.diag(mr.C)).sum(0)
                for (Dl, b, n), v in zip(pr.shells, cref):
                    rec[f"r_{Dl}_{b}_{n}"] = float(v)
                rec["challenger_rival_same_as_reference"] = bool(
                    (cc.loc[i, fam + "_r1g"], cc.loc[i, fam + "_r2g"], cc.loc[i, fam + "_r1k"]) ==
                    (r[fam + "_r1g"], r[fam + "_r2g"], r[fam + "_r1k"]))
                recs.append(rec)
    pd.DataFrame(recs).to_csv(o / "contributions.csv", index=False)


def local_sensitivity():
    """Supporting local diagnostic: per-shell whitened response to +10 s^-1 at fixed geometry
    and to one adjacent packing step at fixed label (k = 65), median over development edges."""
    D = c.load_dictionary(c.LIB_ORIG)
    rows = P.assign_families(P.rows_and_edges(D))
    recs = []
    for r in rows:
        if r["family"] not in P.FAMILIES:
            continue
        g = r["geoms"]
        for a, b in zip(g[:-1], g[1:]):
            for Dl in c.DELTAS:
                for bv in c.B_VALUES[1:]:
                    j = c.col(Dl, bv)
                    recs.append(dict(Delta=Dl, b=bv, rate=D.S[a, D.kidx(70), j] - D.S[a, D.kidx(60), j],
                                     packing=D.S[b, D.kidx(65), j] - D.S[a, D.kidx(65), j]))
    df = pd.DataFrame(recs)
    df["ratio_rate_over_packing"] = df.rate / df.packing
    out = df.groupby(["Delta", "b"]).agg(rate_med=("rate", "median"), packing_med=("packing", "median"),
                                         ratio_med=("ratio_rate_over_packing", "median")).reset_index()
    out.to_csv(OUT / "local_sensitivity.csv", index=False)
    return out


def stage_select():
    """Exploratory challengers on SEL rows with the original information and practical rules."""
    names = [p.name for p, _ in amended()]
    ea = pd.concat(pd.read_csv(f) for f in (OUT / "expA").glob("*/strata_scan_*.csv"))
    a = ea[(ea.rows == "SEL") & (ea.scenario == A.PRIMARY) & (ea.operating_point == "60->70")
           & ea.protocol.isin(names) & ea.stratum.isin(A.STEP_STRATA)]
    g = a.groupby("protocol").ADJ_frac_ge_dcrit.agg(["min", "mean"]).reset_index() \
        .sort_values(["min", "mean", "protocol"], ascending=[False, False, True])
    out = dict(information_challenger=g.iloc[0].to_dict(), information_ranking=g.to_dict("records"))
    f = OUT / "noisy" / "noisy_strata.csv"
    if f.exists():
        st = pd.read_csv(f)
        s = st[(st.rows == "SEL") & (st.threshold == "calibrated") & (st.variant == "ORD") & (st.endpoint == "K")
               & (st.scenario == A.PRIMARY) & st.protocol.isin(names)]
        rec = [dict(protocol=p, worst_correct=d[d.stratum.str.startswith("step")].correct.min(),
                    worst_false=d[d.stratum.str.startswith("null")].false_call.max()) for p, d in s.groupby("protocol")]
        pr = pd.DataFrame(rec)
        ok = pr[pr.worst_false <= 0.05]
        pool = (ok if len(ok) else pr).sort_values(["worst_correct", "worst_false", "protocol"], ascending=[False, True, True])
        out.update(practical_challenger=dict(pool.iloc[0].to_dict(), qualified=bool(len(ok))),
                   practical_ranking=pool.to_dict("records"))
    out["frozen_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["note"] = "SEL rows only. Not an independent evaluation: pooled noiseless tables incl. EVAL rows were seen before the amendment."
    out["aliases"] = {p.name: al for p, al in amended()}
    c.dump(out, OUT / "selection_amendment.json")
    print(json.dumps({k: out[k] for k in out if k.endswith("challenger")}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scanA", "noiseless", "adc", "contrib", "select", "fit", "local", "score"])
    ap.add_argument("--protocols", default="early")
    ap.add_argument("--scenario", default=A.PRIMARY)
    ap.add_argument("--variant", default="ORD")
    ap.add_argument("--pairs", default="")
    a = ap.parse_args()
    if a.protocols == "early":
        protos = [p for p, _ in c.amended_protocols([])]
    elif a.protocols == "late":
        early = {p.name for p, _ in c.amended_protocols([])}
        protos = [p for p, _ in amended() if p.name not in early]
    elif a.protocols == "amended":
        protos = [p for p, _ in amended()]
    else:
        protos = [c.protocol_by_name(n) for n in a.protocols.split(",")]
    if a.stage == "scanA":
        stage_scanA(protos)
    elif a.stage == "noiseless":
        stage_noiseless(protos)
    elif a.stage == "adc":
        stage_adc()
    elif a.stage == "local":
        print(local_sensitivity().round(5).to_string())
    elif a.stage == "contrib":
        stage_contrib([tuple(x.split(":")) for x in a.pairs.split(",")])
    elif a.stage == "score":
        N.OUT = OUT / "noisy"
        N.score_all()
    elif a.stage == "select":
        stage_select()
    else:
        N.OUT = OUT / "noisy"
        N.run_fits([p.name for p in protos], a.scenario, a.variant)


if __name__ == "__main__":
    main()
