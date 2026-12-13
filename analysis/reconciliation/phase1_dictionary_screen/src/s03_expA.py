"""Experiment A: is the information in the measurements?

For every step case (two samples, different labels, geometry free) find the closest
equal-label (or opposite-order) explanation in each rival family, in the whitened
stacked-measurement metric d = ||Sigma^-1/2 (mu1 - mu0)||, with Sigma block-diagonal
(samples independent, same per-sample covariance for both hypotheses).
Then compute the matching-bound ceiling on average correct-call probability.

Outputs (results/expA/):
  cases_<scenario>.parquet   per case x protocol: distances per family, rival identities
                             and signed shell differences (saved for key scenarios only)
  strata.csv                 per protocol x scenario x row set x stratum summaries
  ceilings.csv               matching-bound ceilings
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.stats import norm

import common as c
import s02_panel as P

D_CRIT = norm.ppf(0.95) + norm.ppf(0.80)
CUTOFFS = (0.5, 1.0, 1.5, 2.0, D_CRIT)
STEP_STRATA = ["step+_same", "step+_up", "step+_down", "step-_same", "step-_up", "step-_down"]
OUT = c.RESULTS / "expA"


def scenarios():
    sc = {}
    for s in (0.5, 1.0, 2.0):
        for n in (1, 16, 64):
            sc[f"th_s{s:g}_n{n}"] = dict(scale=s, n_eff=n)
    for lvl in (0.01, 0.02):
        for n in (1, 16, 64, np.inf):
            tag = "inf" if not np.isfinite(n) else str(n)
            sc[f"base{lvl*100:g}_n{tag}"] = dict(scale=1.0, n_eff=n, baseline=lvl)
            sc[f"shell{lvl*100:g}_n{tag}"] = dict(scale=1.0, n_eff=n, coherent=lvl)
    for a in (0.005, 0.01):
        for n in (1, 16, 64):
            sc[f"ang{a*100:g}_n{n}"] = dict(scale=1.0, n_eff=n, angular=a)
    return sc


PRIMARY = "th_s1_n16"
KEY_SCENARIOS = ["th_s1_n1", "th_s1_n16", "th_s1_n64", "th_s0.5_n16", "th_s2_n16",
                 "base1_n16", "shell1_n16", "ang1_n16", "base1_n64", "ang1_n64"]


def reference_signal(D, rows):
    """Development median signal over rows' geometries at labels 60, 65, 70 (all 20 columns)."""
    g = np.concatenate([r["geoms"] for r in rows if r["family"] in P.FAMILIES])
    ks = [D.kidx(k) for k in (60, 65, 70)]
    return np.median(D.S[g][:, ks].reshape(-1, D.S.shape[2]), axis=0)


class Metric:
    """Per-sample whitening for one protocol and scenario, with explicit null space."""

    def __init__(self, proto, ref20, **kw):
        self.proto = proto
        self.cols = proto.cols
        C = c.sample_cov(proto, ref20[self.cols], **kw)
        self.C = C
        self.W, self.U0 = c.whitener(C)
        self.singular = self.U0.shape[1] > 0

    def d2(self, Q, T, chunk=64):
        """Squared per-sample distances between rows of Q (nq,m) and T (nt,m); inf if unsupported."""
        Qw, Tw = Q @ self.W.T, T @ self.W.T
        out = np.empty((len(Q), len(T)))
        for s in range(0, len(Q), chunk):
            diff = Qw[s:s + chunk, None, :] - Tw[None, :, :]
            out[s:s + chunk] = np.einsum("ijk,ijk->ij", diff, diff)
        if self.singular:
            Qn, Tn = Q @ self.U0, T @ self.U0
            tol = 1e-9
            for s in range(0, len(Q), chunk):
                dn = np.abs(Qn[s:s + chunk, None, :] - Tn[None, :, :]).max(-1)
                out[s:s + chunk][dn > tol] = np.inf
        return out


def search(D, metric, cases, rival_geoms, adj_pairs, lo, hi):
    """Exhaustive rival search for all step cases of one operating point."""
    cols = metric.cols
    kq = [lo, hi]
    c_in = [k for k in D.kgrid if lo <= k <= hi]
    ci = [D.kidx(k) for k in c_in]
    allk = np.arange(len(D.kgrid))
    rpos = -np.ones(D.G, int); rpos[rival_geoms] = np.arange(len(rival_geoms))
    T = D.S[rival_geoms][:, :, cols]                          # (Gr, 51, m)
    # per-sample tables: dist[qk][g, g', c] for all 51 c (needed for ANYRATE / OPP_ANY)
    full = {}
    for k in kq:
        Q = D.S[:, D.kidx(k), cols]
        d2 = metric.d2(Q, T.reshape(-1, len(cols))).reshape(D.G, len(rival_geoms), 51)
        full[k] = d2
    st = cases[cases.stratum.str.startswith("step")].copy()
    g1, g2 = st.g1.to_numpy(), st.g2.to_numpy()
    k1, k2 = st.k1.to_numpy(), st.k2.to_numpy()
    n = len(st)
    up = (k2 > k1)
    res = {}
    # per-sample minima over rival geometries for every rate
    m = {k: (full[k].min(1), full[k].argmin(1)) for k in kq}  # (G, 51)
    A1 = np.stack([m[k][0][g] for k, g in zip(k1, g1)])      # (n, 51)
    A2 = np.stack([m[k][0][g] for k, g in zip(k2, g2)])
    I1 = np.stack([m[k][1][g] for k, g in zip(k1, g1)])
    I2 = np.stack([m[k][1][g] for k, g in zip(k2, g2)])

    def pack(name, d2, r1g, r1k, r2g, r2k):
        res[name] = np.sqrt(d2)
        res[name + "_r1g"] = r1g; res[name + "_r1k"] = r1k
        res[name + "_r2g"] = r2g; res[name + "_r2k"] = r2k

    # BROAD and ANYRATE (common label)
    for name, cset in (("BROAD", ci), ("ANYRATE", allk)):
        tot = A1[:, cset] + A2[:, cset]
        j = tot.argmin(1); cc = np.asarray(cset)[j]
        pack(name, tot[np.arange(n), j], rival_geoms[I1[np.arange(n), cc]], D.kgrid[cc],
             rival_geoms[I2[np.arange(n), cc]], D.kgrid[cc])
    # OPP and OPP_ANY (opposite order)
    for name, cset in (("OPP", ci), ("OPP_ANY", allk)):
        cset = np.asarray(cset)
        a, b = np.meshgrid(cset, cset, indexing="ij")            # a = rival rate 1, b = rival rate 2
        best = np.full(n, np.inf); bi = np.zeros(n, int); bj = np.zeros(n, int)
        for sgn in (True, False):
            mask = (b < a) if sgn else (b > a)                   # opposite to an increasing / decreasing step
            if not mask.any():
                continue
            aa, bb = a[mask], b[mask]
            sel = up == sgn
            tot = A1[sel][:, aa] + A2[sel][:, bb]
            j = tot.argmin(1)
            best[sel] = tot[np.arange(sel.sum()), j]; bi[sel] = aa[j]; bj[sel] = bb[j]
        pack(name, best, rival_geoms[I1[np.arange(n), bi]], D.kgrid[bi], rival_geoms[I2[np.arange(n), bj]], D.kgrid[bj])
    # ADJ: identical or adjacent-edge pairs, common label in [lo, hi]
    pa, pb = rpos[adj_pairs[:, 0]], rpos[adj_pairs[:, 1]]
    assert (pa >= 0).all() and (pb >= 0).all()
    best = np.full(n, np.inf); arg = np.zeros((n, 2), int)
    F1 = np.stack([full[k][g][:, ci] for k, g in zip(k1, g1)])     # (n, Gr, nc)
    F2 = np.stack([full[k][g][:, ci] for k, g in zip(k2, g2)])
    for jc, cc in enumerate(ci):
        tot = F1[:, pa, jc] + F2[:, pb, jc]                   # (n, npairs)
        j = tot.argmin(1); v = tot[np.arange(n), j]
        better = v < best
        best[better] = v[better]; arg[better] = np.c_[j[better], np.full(better.sum(), cc)]
    pack("ADJ", best, adj_pairs[arg[:, 0], 0], D.kgrid[arg[:, 1]], adj_pairs[arg[:, 0], 1], D.kgrid[arg[:, 1]])
    out = st[["stratum", "family", "row_V", "edge", "w", "g1", "k1", "g2", "k2", "dvi", "operating_point"]].copy()
    for k, v in res.items():
        out[k] = v
    # signed shell differences (alternative minus rival) for ADJ and BROAD rivals
    for fam in ("ADJ", "BROAD", "OPP"):
        s1 = D.S[g1, [D.kidx(x) for x in k1]][:, cols] - D.S[out[fam + "_r1g"], [D.kidx(x) for x in out[fam + "_r1k"]]][:, cols]
        s2 = D.S[g2, [D.kidx(x) for x in k2]][:, cols] - D.S[out[fam + "_r2g"], [D.kidx(x) for x in out[fam + "_r2k"]]][:, cols]
        out[fam + "_diff"] = list(np.c_[s1, s2])
    return out, full


def ceiling(p, r, alpha=0.05):
    if p <= alpha:
        return 1.0
    return float(1 - p + p * norm.cdf(r + norm.ppf(min(1.0, alpha / p))))


def matched_mass(walt, wnull, adj, scale=10 ** 9):
    """Maximum flow on the bipartite graph adj (bool, nA x nN) with node capacities = weights."""
    nA, nN = adj.shape
    if not adj.any():
        return 0.0
    if adj.all():
        return float(min(walt.sum(), wnull.sum()))
    ca = np.floor(walt * scale).astype(np.int64)
    cn = np.floor(wnull * scale).astype(np.int64)
    src, snk = 0, 1 + nA + nN
    ii, jj = np.nonzero(adj)
    rows = np.r_[np.zeros(nA, int), 1 + ii, 1 + nA + np.arange(nN)]
    cols_ = np.r_[1 + np.arange(nA), 1 + nA + jj, np.full(nN, snk)]
    cap = np.r_[ca, np.minimum(ca[ii], cn[jj]), cn]
    G = csr_matrix((cap.astype(np.int32), (rows, cols_)), shape=(snk + 1, snk + 1))
    return maximum_flow(G, src, snk).flow_value / scale


def pair_distance_matrix(full, cases_alt, cases_null, rival_geoms, D):
    """Stacked distances between alternatives (step cases) and null cases."""
    rpos = -np.ones(D.G, int); rpos[rival_geoms] = np.arange(len(rival_geoms))
    a = cases_alt; z = cases_null
    j1, j2 = rpos[z.g1.to_numpy()], rpos[z.g2.to_numpy()]
    cz = np.array([D.kidx(k) for k in z.k1])
    d1 = np.stack([full[k][g][j1, cz] for k, g in zip(a.k1, a.g1)])
    d2 = np.stack([full[k][g][j2, cz] for k, g in zip(a.k2, a.g2)])
    return np.sqrt(d1 + d2)


def ceilings_for(full, cases, rival_geoms, D, families):
    sub = cases[cases.family.isin(families)].copy()
    sub["w"] = sub.w / sub.groupby("stratum").w.transform("sum")
    out = []
    nulls = sorted(s for s in sub.stratum.unique() if s.startswith("null"))
    for s in STEP_STRATA:
        A = sub[sub.stratum == s]
        best = (1.0, None, None, 0.0)
        for ns in nulls:
            Z = sub[sub.stratum == ns]
            dm = pair_distance_matrix(full, A, Z, rival_geoms, D)
            for r in CUTOFFS:
                p = matched_mass(A.w.to_numpy(), Z.w.to_numpy(), dm <= r)
                cval = ceiling(p, r)
                out.append(dict(step_stratum=s, null_stratum=ns, r=r, matched=p, ceiling=cval))
    return pd.DataFrame(out)


def summarize(cases, families):
    sub = cases[cases.family.isin(families)].copy()
    sub["w"] = sub.w / sub.groupby("stratum").w.transform("sum")
    recs = []
    for s, g in sub.groupby("stratum"):
        rec = dict(stratum=s, n=len(g))
        for fam in ("ADJ", "BROAD", "ANYRATE", "OPP", "OPP_ANY"):
            d = g[fam].to_numpy(); w = g.w.to_numpy()
            rec[f"{fam}_frac_ge_dcrit"] = float(w[d >= D_CRIT].sum())
            o = np.argsort(d); cw = np.cumsum(w[o])
            rec[f"{fam}_wmedian"] = float(d[o][np.searchsorted(cw, 0.5)])
            rec[f"{fam}_min"] = float(d.min())
        recs.append(rec)
    return pd.DataFrame(recs)


def run(protocols, scen_names, do_ceilings, save_cases, secondary):
    OUT.mkdir(parents=True, exist_ok=True)
    D = c.load_dictionary(c.LIB_ORIG)
    rows = P.assign_families(P.rows_and_edges(D))
    ref20 = reference_signal(D, rows)
    np.save(OUT / "reference_signal.npy", ref20)
    rival = P.dev_geometries(rows)
    adj = P.adjacent_null_pairs(rows)
    prim = P.build_cases(D, rows, 60, 70)
    adv = P.adverse_cases(D, rows)
    sec = [P.build_cases(D, rows, lo, hi, tag="secondary") for lo, hi in P.SECONDARY_POINTS] if secondary else []
    allsc = scenarios()
    strata, ceils, singular = [], [], []
    t0 = time.time()
    for sname in scen_names:
        kw = allsc[sname]
        keep = []
        for proto in protocols:
            met = Metric(proto, ref20, **kw)
            if met.singular:
                singular.append(dict(protocol=proto.name, scenario=sname, null_dim=met.U0.shape[1]))
            res, full = search(D, met, prim, rival, adj, 60, 70)
            res["protocol"] = proto.name; res["scenario"] = sname
            for fams, tag in ((P.FAMILIES, "DEV"), (("SEL",), "SEL"), (("EVAL",), "EVAL"), (("CAL",), "CAL")):
                sm = summarize(res, fams); sm["protocol"] = proto.name; sm["scenario"] = sname; sm["rows"] = tag
                sm["operating_point"] = "60->70"
                strata.append(sm)
            if do_ceilings:
                for fams, tag in ((P.FAMILIES, "DEV"), (("EVAL",), "EVAL")):
                    ce = ceilings_for(full, prim, rival, D, fams)
                    ce["protocol"] = proto.name; ce["scenario"] = sname; ce["rows"] = tag
                    ceils.append(ce)
            if save_cases:
                keep.append(res)
            # adverse held-out row: searched against development rivals only (post-freeze check)
            ra, _ = search(D, met, adv, rival, adj, 60, 70)
            sm = summarize(ra, ("ADVERSE",)); sm["protocol"] = proto.name; sm["scenario"] = sname
            sm["rows"] = "ADVERSE"; sm["operating_point"] = "60->70"
            strata.append(sm)
            for sc_cases in sec:
                lo, hi = (float(x) for x in sc_cases.operating_point.iloc[0].split("->"))
                rs, _ = search(D, met, sc_cases, rival, adj, lo, hi)
                sm = summarize(rs, P.FAMILIES); sm["protocol"] = proto.name; sm["scenario"] = sname
                sm["rows"] = "DEV"; sm["operating_point"] = sc_cases.operating_point.iloc[0]
                strata.append(sm)
        if keep:
            pd.concat(keep).to_pickle(OUT / f"cases_{sname}.pkl")
        print(f"{sname}: {len(protocols)} protocols, {time.time() - t0:.0f} s", flush=True)
    tag = "_".join(sorted({p.name[:2] for p in protocols}))
    return pd.concat(strata), (pd.concat(ceils) if ceils else None), pd.DataFrame(singular)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "scan", "ceil", "secondary"])
    a = ap.parse_args()
    protos = c.all_protocols()
    if a.stage in ("all", "scan"):
        st, _, sing = run(protos, list(scenarios()), False, True, False)
        st.to_csv(OUT / "strata_scan.csv", index=False)
        sing.to_csv(OUT / "singular_scenarios.csv", index=False)
    if a.stage in ("all", "ceil"):
        st, ce, _ = run(protos, ["th_s1_n16", "th_s1_n64", "th_s1_n1"], True, False, False)
        ce.to_csv(OUT / "ceilings_thermal.csv", index=False)
        main5 = c.MAIN_PROTOCOLS + c.REPLAY_PROTOCOLS
        st, ce, _ = run(main5, ["th_s0.5_n16", "th_s2_n16", "base1_n16", "shell1_n16", "ang1_n16",
                                "base1_n64", "ang1_n64"], True, False, False)
        ce.to_csv(OUT / "ceilings_sensitivity_main.csv", index=False)
    if a.stage in ("all", "secondary"):
        st, _, _ = run(c.MAIN_PROTOCOLS + c.REPLAY_PROTOCOLS, ["th_s1_n16", "th_s1_n64"], False, False, True)
        st.to_csv(OUT / "strata_secondary.csv", index=False)


if __name__ == "__main__":
    main()
