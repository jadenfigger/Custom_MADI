"""Numerical sensitivities of Experiment A (no new forward simulation).

1. MC_INJECT: add independent Gaussian noise with each entry's own Monte Carlo SE
   (from signal_variance of the source library, interpolated in b) to every dictionary
   signal, rerun the full rival search, 5 replicates.  This doubles the Monte Carlo
   variance; if a conclusion moves, it is not resolved by the stored signals.
2. MC_PAIR: for the primary-scenario ADJ rival of every step case, the separation of
   alternative and rival in units of their Monte Carlo SE (CRN-free bound and a
   CRN proxy), and the expected squared-distance inflation from MC noise.
3. REFINED: BROAD rivals drawn from the refined (interpolated) dictionary.
4. BINTERP: protocol columns rebuilt by PCHIP on S instead of PCHIP on log S.
Outputs: results/numerics/*.csv
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd

import common as c
import s02_panel as P
import s03_expA as A

OUT = c.RESULTS / "numerics"
SCEN = ["th_s1_n16", "th_s1_n64", "th_s1_n1"]


def entry_index_map():
    """(geometry, k) of load_dictionary -> row index of the original npz."""
    z = np.load(c.LIB_ORIG)
    ok = (z["vis"] >= c.VI_MIN) & (z["vis"] <= c.VI_MAX) & ~z["is_free_water"]
    idx = np.flatnonzero(ok)
    geo = np.c_[z["nominal_rhos"][ok], z["nominal_Vs"][ok]]
    _, inv = np.unique(geo, axis=0, return_inverse=True)
    order = np.lexsort((z["kios"][ok], inv.ravel()))
    return idx[order].reshape(-1, 51)


def mc_se(D):
    """Monte Carlo SE (G, 51, 20) at the protocol columns (b-interpolated from the grid SE)."""
    em = entry_index_map()
    se = np.zeros(D.S.shape)
    for Dl in c.DELTAS:
        a = np.load(c.RESULTS / f"source_aux_{Dl}.npz")["se_prot"]          # (18820, 10)
        se[:, :, 10 * c.DELTAS.index(Dl):10 * c.DELTAS.index(Dl) + 10] = a[em]
    return se


def summarize_all(D, rows, protocols, scen_names, tag, Dq=None):
    rival = P.dev_geometries(rows); adj = P.adjacent_null_pairs(rows)
    prim = P.build_cases(D, rows, 60, 70)
    ref20 = A.reference_signal(c.load_dictionary(c.LIB_ORIG), rows)
    out = []
    for s in scen_names:
        for proto in protocols:
            met = A.Metric(proto, ref20, **A.scenarios()[s])
            res, _ = A.search(D, met, prim, rival, adj, 60, 70)
            for fams, rt in ((P.FAMILIES, "DEV"), (("EVAL",), "EVAL")):
                sm = A.summarize(res, fams); sm["protocol"] = proto.name; sm["scenario"] = s
                sm["rows"] = rt; sm["sensitivity"] = tag
                out.append(sm)
    return pd.concat(out)


def refined_broad(D, rows, protocols, scen_names):
    """BROAD and ANYRATE rivals from the refined grid; alternatives from original nodes."""
    R = c.load_dictionary(c.LIB_REF)
    keep = ~np.isclose(R.V_nom, P.HIGHLIGHT_V)
    rivals = np.flatnonzero(keep)
    prim = P.build_cases(D, rows, 60, 70)
    st = prim[prim.stratum.str.startswith("step")]
    ref20 = A.reference_signal(D, rows)
    out = []
    for s in scen_names:
        for proto in protocols:
            met = A.Metric(proto, ref20, **A.scenarios()[s])
            T = R.S[rivals][:, :, proto.cols]
            m = {}
            for k in (60, 70):
                d2 = met.d2(D.S[:, D.kidx(k), proto.cols], T.reshape(-1, len(proto.cols))).reshape(D.G, len(rivals), 51)
                m[k] = d2.min(1)
            ci = [D.kidx(k) for k in (60, 65, 70)]
            A1 = np.stack([m[k][g] for k, g in zip(st.k1, st.g1)])
            A2 = np.stack([m[k][g] for k, g in zip(st.k2, st.g2)])
            res = st[["stratum", "family", "w"]].copy()
            res["BROAD"] = np.sqrt((A1[:, ci] + A2[:, ci]).min(1))
            res["ANYRATE"] = np.sqrt((A1 + A2).min(1))
            for fam in ("ADJ", "OPP", "OPP_ANY"):
                res[fam] = np.nan
            for fams, rt in ((P.FAMILIES, "DEV"), (("EVAL",), "EVAL")):
                sub = res[res.family.isin(fams)].copy()
                sub["w"] = sub.w / sub.groupby("stratum").w.transform("sum")
                for stratum, g in sub.groupby("stratum"):
                    out.append(dict(protocol=proto.name, scenario=s, rows=rt, stratum=stratum, sensitivity="REFINED",
                                    BROAD_frac_ge_dcrit=float(g.w[g.BROAD >= A.D_CRIT].sum()),
                                    ANYRATE_frac_ge_dcrit=float(g.w[g.ANYRATE >= A.D_CRIT].sum()),
                                    BROAD_min=float(g.BROAD.min())))
    return pd.DataFrame(out)


def mc_pair(D, rows, protocols):
    se = mc_se(D)
    out = []
    ref20 = A.reference_signal(D, rows)
    cases = pd.read_pickle(c.RESULTS / "expA" / "cases_th_s1_n16.pkl")
    for proto in protocols:
        cs = cases[cases.protocol == proto.name]
        met = A.Metric(proto, ref20, **A.scenarios()["th_s1_n16"])
        sig2 = np.diag(met.C)
        cols = proto.cols
        for fam in ("ADJ", "BROAD"):
            rec = []
            for _, r in cs.iterrows():
                d, v_ind, v_crn = [], [], []
                for (g, k, rg, rk) in ((r.g1, r.k1, r[fam + "_r1g"], r[fam + "_r1k"]),
                                       (r.g2, r.k2, r[fam + "_r2g"], r[fam + "_r2k"])):
                    a = D.S[g, D.kidx(k), cols] - D.S[rg, D.kidx(rk), cols]
                    va = se[g, D.kidx(k), cols] ** 2 + se[rg, D.kidx(rk), cols] ** 2
                    rho = 0.6 if g == rg else 0.9          # CRN proxy ratios (results/data_contract.json)
                    d.append(a); v_ind.append(va); v_crn.append(rho ** 2 * va)
                d, v_ind, v_crn = map(np.concatenate, (d, v_ind, v_crn))
                infl = float(np.sum(v_ind / np.r_[sig2, sig2]))
                rec.append(dict(z_mc_indep=float(np.sqrt(np.sum(d ** 2 / v_ind))),
                                z_mc_crn=float(np.sqrt(np.sum(d ** 2 / v_crn))),
                                d=float(r[fam]), d2_inflation_indep=infl,
                                d_corrected=float(np.sqrt(max(0.0, r[fam] ** 2 - infl)))))
            rr = pd.DataFrame(rec)
            rr["stratum"] = cs.stratum.to_numpy(); rr["family"] = cs.family.to_numpy(); rr["w"] = cs.w.to_numpy()
            rr["protocol"] = proto.name; rr["rival_family"] = fam
            out.append(rr)
    return pd.concat(out)


def binterp_dictionary(D):
    """Protocol columns rebuilt with PCHIP on S (alternative to the stored PCHIP on log S)."""
    em = entry_index_map()
    D2 = copy.deepcopy(D)
    interp_b = [2300, 2400, 3450, 4250, 4750, 6750, 9850]
    for Dl in c.DELTAS:
        lin = np.load(c.RESULTS / f"source_aux_{Dl}.npz")["prot_pchip_lin"]   # (18820, 10)
        for b in interp_b:
            D2.S[:, :, c.col(Dl, b)] = lin[em, c.B_VALUES.index(b)]
    return D2


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    D = c.load_dictionary(c.LIB_ORIG)
    rows = P.assign_families(P.rows_and_edges(D))
    protos = c.MAIN_PROTOCOLS + c.REPLAY_PROTOCOLS
    try:
        sel = c.json.load(open(c.RESULTS / "noisy" / "selection.json"))
        names = {sel[k]["protocol"] for k in ("information_triplet", "practical_triplet", "conventional_triplet")}
        protos = protos + [c.protocol_by_name(n) for n in sorted(names)]
    except FileNotFoundError:
        print("selection.json not found: triplet finalists omitted")
    # 1. MC noise injection
    se = mc_se(D)
    rng = np.random.default_rng(777)
    inj = []
    for rep in range(5):
        D2 = copy.deepcopy(D)
        D2.S = D.S + rng.standard_normal(D.S.shape) * se
        inj.append(summarize_all(D2, rows, protos, SCEN, f"MC_INJECT_{rep}"))
        print("inject", rep, f"{time.time() - t0:.0f}s", flush=True)
    pd.concat(inj).to_csv(OUT / "mc_inject.csv", index=False)
    # 2. MC separation of identified rivals
    mc_pair(D, rows, protos).to_csv(OUT / "mc_pair.csv", index=False)
    # 3. refined rivals
    refined_broad(D, rows, protos, SCEN).to_csv(OUT / "refined_rivals.csv", index=False)
    # 4. b-interpolation alternative
    summarize_all(binterp_dictionary(D), rows, protos, SCEN, "BINTERP_PCHIP_LINEAR").to_csv(OUT / "binterp.csv", index=False)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
