"""Construct the physical challenge panel (design distribution, not a cortical prevalence).

Rows: nominal cell volume V.  Within a row, supported geometries sorted by realized
intracellular fraction vi.  Adjacent geometries (g, h) with vi_h > vi_g form edges.
Rows with a single geometry have no edges and are ineligible.  The highlighted row
(nominal V = 0.95464 pL, 8 geometries) is held out of development entirely,
including as a rival, and returned as a named adverse check.

Weights (decision record, first-experiment step 2): equal weight per eligible row;
within a row equal weight per edge; for unchanged-geometry strata each edge's weight
is split equally between its two endpoints.  Every stratum's weights sum to 1 over
the rows in the requested set.

A case is (g1, k1, g2, k2): sample 1 then sample 2.  Step = k2 - k1.
Packing direction refers to vi(g2) - vi(g1): 'up', 'down' or 'same'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as c

HIGHLIGHT_V = 0.9546390696098913
FAMILIES = ("CAL", "SEL", "EVAL")


def rows_and_edges(D: c.Dictionary):
    rows = []
    for v in np.unique(D.V_nom):
        g = np.flatnonzero(D.V_nom == v)
        g = g[np.argsort(D.vi[g])]
        rows.append(dict(V=float(v), geoms=g))
    return rows


def assign_families(rows):
    """Deterministic family split of development rows in V order: index mod 3."""
    dev = [r for r in rows if len(r["geoms"]) >= 2 and not np.isclose(r["V"], HIGHLIGHT_V)]
    for i, r in enumerate(dev):
        r["family"] = FAMILIES[i % 3]
    for r in rows:
        r.setdefault("family", "ADVERSE" if np.isclose(r["V"], HIGHLIGHT_V) else "INELIGIBLE")
    return rows


def build_cases(D, rows, lo, hi, families=("CAL", "SEL", "EVAL"), tag="primary"):
    """Step and null strata for an operating point (lo -> hi) with all common nulls in [lo, hi]."""
    sel = [r for r in rows if r["family"] in families]
    R = len(sel)
    common = [k for k in D.kgrid if lo <= k <= hi]
    recs = []
    for ri, r in enumerate(sel):
        g = r["geoms"]
        E = len(g) - 1
        we = 1.0 / (R * E)
        # endpoint weights for unchanged-geometry strata
        wnode = np.zeros(len(g))
        wnode[:-1] += we / 2
        wnode[1:] += we / 2
        for e in range(E):
            a, b = g[e], g[e + 1]
            base = dict(row_V=r["V"], family=r["family"], edge=f"{r['V']:.5g}:{e}",
                        dvi=float(D.vi[b] - D.vi[a]), w=we)
            for sign, (k1, k2) in (("+", (lo, hi)), ("-", (hi, lo))):
                recs.append(dict(base, stratum=f"step{sign}_up", g1=a, k1=k1, g2=b, k2=k2))
                recs.append(dict(base, stratum=f"step{sign}_down", g1=b, k1=k1, g2=a, k2=k2, dvi=-base["dvi"]))
            for k in common:
                recs.append(dict(base, stratum=f"null{k:g}_up", g1=a, k1=k, g2=b, k2=k))
                recs.append(dict(base, stratum=f"null{k:g}_down", g1=b, k1=k, g2=a, k2=k, dvi=-base["dvi"]))
        for j, gg in enumerate(g):
            base = dict(row_V=r["V"], family=r["family"], edge=f"{r['V']:.5g}:node{j}", dvi=0.0, w=wnode[j])
            recs.append(dict(base, stratum="step+_same", g1=gg, k1=lo, g2=gg, k2=hi))
            recs.append(dict(base, stratum="step-_same", g1=gg, k1=hi, g2=gg, k2=lo))
            for k in common:
                recs.append(dict(base, stratum=f"null{k:g}_same", g1=gg, k1=k, g2=gg, k2=k))
    df = pd.DataFrame(recs)
    df["operating_point"] = f"{lo:g}->{hi:g}"
    df["tag"] = tag
    df["step"] = df.k2 - df.k1
    df["vi1"] = D.vi[df.g1]; df["vi2"] = D.vi[df.g2]
    df["V1"] = D.V_nom[df.g1]; df["V2"] = D.V_nom[df.g2]
    df["rho1"] = D.rho_nom[df.g1]; df["rho2"] = D.rho_nom[df.g2]
    # renormalise per stratum so each sums to one over the selected rows
    df["w"] = df.w / df.groupby("stratum").w.transform("sum")
    return df


def build_broad(D, rows, lo, hi, families=("CAL", "SEL", "EVAL")):
    """Secondary broader-geometry challenges (equal weight per row / row pair).

    wide: lowest- vs highest-packing geometry of a row (both orders);
    size: each geometry vs the nearest-vi geometry of the next-larger-V eligible row.
    """
    sel = [r for r in rows if r["family"] in families]
    recs = []
    for r in sel:
        a, b = r["geoms"][0], r["geoms"][-1]
        for (g1, g2, d) in ((a, b, "up"), (b, a, "down")):
            for sign, (k1, k2) in (("+", (lo, hi)), ("-", (hi, lo))):
                recs.append(dict(stratum=f"wide_step{sign}_{d}", g1=g1, k1=k1, g2=g2, k2=k2, unit=r["V"], family=r["family"]))
            for k in (lo, (lo + hi) / 2, hi):
                if k in D.kgrid:
                    recs.append(dict(stratum=f"wide_null{k:g}_{d}", g1=g1, k1=k, g2=g2, k2=k, unit=r["V"], family=r["family"]))
    for r, r2 in zip(sel[:-1], sel[1:]):
        for g in r["geoms"]:
            h = r2["geoms"][np.argmin(np.abs(D.vi[r2["geoms"]] - D.vi[g]))]
            for (g1, g2, d) in ((g, h, "larger"), (h, g, "smaller")):
                for sign, (k1, k2) in (("+", (lo, hi)), ("-", (hi, lo))):
                    recs.append(dict(stratum=f"size_step{sign}_{d}", g1=g1, k1=k1, g2=g2, k2=k2, unit=r["V"], family=r["family"]))
                for k in (lo, (lo + hi) / 2, hi):
                    if k in D.kgrid:
                        recs.append(dict(stratum=f"size_null{k:g}_{d}", g1=g1, k1=k, g2=g2, k2=k, unit=r["V"], family=r["family"]))
    df = pd.DataFrame(recs)
    df["w"] = 1.0
    df["w"] = df.w / df.groupby(["stratum", "unit"]).w.transform("sum")
    df["w"] = df.w / df.groupby("stratum").w.transform("sum")
    df["step"] = df.k2 - df.k1
    df["dvi"] = D.vi[df.g2] - D.vi[df.g1]
    df["dlogV"] = np.log(D.V_nom[df.g2] / D.V_nom[df.g1])
    df["operating_point"] = f"{lo:g}->{hi:g}"
    return df


def adverse_cases(D, rows, lo=60, hi=70):
    r = [r for r in rows if r["family"] == "ADVERSE"][0]
    rr = dict(r, family="ADVERSE")
    return build_cases(D, [rr], lo, hi, families=("ADVERSE",), tag="adverse_row")


def dev_geometries(rows, families=("CAL", "SEL", "EVAL")):
    """Geometries usable as rivals: every supported geometry outside the held-out row.

    Single-geometry rows are not eligible for panel edges but remain valid rivals.
    """
    return np.sort(np.concatenate([r["geoms"] for r in rows if r["family"] != "ADVERSE"]))


def adjacent_null_pairs(rows):
    """Adjacent-family null geometry pairs (both orders) plus identical geometry, all non-adverse rows."""
    pairs = []
    for r in rows:
        if r["family"] == "ADVERSE":
            continue
        g = r["geoms"]
        for a in g:
            pairs.append((a, a))
        for a, b in zip(g[:-1], g[1:]):
            pairs.append((a, b)); pairs.append((b, a))
    return np.array(pairs, int)


SECONDARY_POINTS = [(20, 21), (20, 22), (20, 24), (60, 65), (100, 105), (100, 110), (100, 120)]


def main():
    D = c.load_dictionary(c.LIB_ORIG)
    rows = assign_families(rows_and_edges(D))
    prim = build_cases(D, rows, 60, 70)
    adv = adverse_cases(D, rows)
    broad = build_broad(D, rows, 60, 70)
    sec = pd.concat([build_cases(D, rows, lo, hi, tag="secondary") for lo, hi in SECONDARY_POINTS])
    c.RESULTS.mkdir(exist_ok=True)
    prim.to_csv(c.RESULTS / "panel_primary.csv", index=False)
    adv.to_csv(c.RESULTS / "panel_adverse_row.csv", index=False)
    broad.to_csv(c.RESULTS / "panel_broad.csv", index=False)
    sec.to_csv(c.RESULTS / "panel_secondary.csv", index=False)
    summ = {
        "rows_total": len(rows),
        "rows_by_family": {f: sum(r["family"] == f for r in rows) for f in FAMILIES + ("ADVERSE", "INELIGIBLE")},
        "geometries_by_family": {f: int(sum(len(r["geoms"]) for r in rows if r["family"] == f))
                                 for f in FAMILIES + ("ADVERSE", "INELIGIBLE")},
        "edges_by_family": {f: int(sum(len(r["geoms"]) - 1 for r in rows if r["family"] == f)) for f in FAMILIES},
        "rival_geometries": int(len(dev_geometries(rows))),
        "adjacent_null_geometry_pairs": int(len(adjacent_null_pairs(rows))),
        "primary_cases_by_stratum": prim.stratum.value_counts().sort_index().to_dict(),
        "packing_gap_dvi_edges": {q: float(np.quantile(prim[prim.stratum == "step+_up"].dvi, p))
                                  for q, p in (("min", 0), ("median", .5), ("max", 1))},
        "secondary_points": [f"{a}->{b}" for a, b in SECONDARY_POINTS],
        "secondary_common_null_rates": {f"{a}->{b}": [float(k) for k in D.kgrid if a <= k <= b] for a, b in SECONDARY_POINTS},
        "row_family": [dict(V=r["V"], n=len(r["geoms"]), family=r["family"]) for r in rows],
    }
    c.dump(summ, c.RESULTS / "panel_summary.json")
    print({k: v for k, v in summ.items() if k != "row_family"})


if __name__ == "__main__":
    main()
