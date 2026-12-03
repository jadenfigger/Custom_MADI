"""Library with twice the rho and V resolution, by interpolation of the simulated signals (no new Monte Carlo runs).

The cellular library lies on a regular nominal grid: k_io (51 values), rho = geomspace(1e4, 1e7, 64) cells/uL and
V = geomspace(0.01, 200, 64) pL, kept where 0.40 <= rho V <= 0.99. Here the rho and V axes are refined to 127 log-spaced
nodes each (original nodes plus log-midpoints); k_io is unchanged.

Interpolation, separately for each k_io: the log signal (and the entry's realised/nominal rho and V ratios, p_p and k_io eq. 5) is
interpolated in the coordinates (log V, log(1 - v_i)), v_i = rho V, with a piecewise-cubic C1 Clough-Tocher interpolant;
new nodes outside the convex hull of the original nodes (the v_i band edges) use a thin-plate-spline RBF. These
coordinates were chosen by leave-one-out tests: near v_i -> 1 the signal follows the extracellular fraction 1 - v_i,
so interpolating along rho or V at fixed other coordinate is much less accurate (see validation_rhoV2x.txt).
Prior weights are recomputed for the finer cells with madi.library.LogGridDefinition (uniform prior in physical
k_io, rho, V; it reproduces the original library's weights exactly on the original grid).

Validation (leave-one-out at twice the refined spacing, i.e. conservative): the odd original rho/V nodes are rebuilt
from the even ones with the same interpolant and compared with the simulated signals, in units of the fit noise
sigma_m = 0.0037 (the implied direction-averaged noise of this scan; used only as the unit of this report), worst of the eight fitted (Delta, b) columns per node.

Writes data/libraries/madi_fse_d5_D15-40_rhoV2x.npz (same schema as the source; extra boolean key 'interpolated')
and analysis/fse_v184_testE/validation_rhoV2x.txt.
Run from the repo root:  PYTHONUTF8=1 python analysis/fse_v184_testE/build_interp_library.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, RBFInterpolator

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from madi.library import LogGridDefinition, _entry_key  # noqa: E402

SRC = REPO / "data/libraries/madi_fse_d5_D15-40.npz"
DST = REPO / "data/libraries/madi_fse_d5_D15-40_rhoV2x.npz"
SIGMA_M = 0.0037
FIT_COLS = [(15, 1000), (15, 2500), (15, 4000), (15, 6000), (40, 1000), (40, 2500), (40, 4000), (40, 6000)]
FLOOR = 1e-6
N0, N1 = 64, 127
GM_BOX = dict(V=(0.3, 2.0), rho=(0.4, 3.0))     # 1e6 cells/uL; the region carrying grey-matter posterior mass


def fit_columns(z):
    b, nb, pairs = list(z["b_values"]), int(z["n_b"]), list(z["pair_Deltas"])
    return [pairs.index(D) * nb + b.index(bb) for D, bb in FIT_COLS]


def coords(rho, V):
    """(log V, log(1 - v_i)) with rho in cells/uL and V in pL."""
    return np.c_[np.log(V), np.log(1.0 - rho * V * 1e-6)]


def scattered(Xtr, Ytr, Xte):
    """Clough-Tocher (C1 cubic) inside the convex hull, thin-plate-spline RBF outside. Returns (values, used_rbf)."""
    out = CloughTocher2DInterpolator(Xtr, Ytr)(Xte)
    miss = ~np.isfinite(out).all(axis=1)
    if miss.any():
        out[miss] = RBFInterpolator(Xtr, Ytr, kernel="thin_plate_spline")(Xte[miss])
    return out, miss


def source_tables(z):
    cell = ~z["is_free_water"]
    ku = np.unique(z["nominal_kios"][cell])
    nk, nr, nv = z["nominal_kios"][cell], z["nominal_rhos"][cell], z["nominal_Vs"][cell]
    # realised rho and V enter as log(realised / nominal) (about +-1%), so new entries stay next to their nominal node
    vals = np.c_[np.log(np.clip(z["vectors"][cell], FLOOR, None)), np.log(z["rhos"][cell] / nr), np.log(z["Vs"][cell] / nv),
                 z["pps"][cell], z["kio_analytic_eq5"][cell]]
    return cell, ku, nk, nr, nv, vals


def validate(z):
    cell, ku, nk, nr, nv, vals = source_tables(z)
    cols = fit_columns(z)
    step_r = np.log(np.geomspace(1e4, 1e7, N0)[1] / 1e4)
    step_v = np.log(np.geomspace(0.01, 200, N0)[1] / 0.01)
    ir = np.rint(np.log(nr / 1e4) / step_r).astype(int)
    iv = np.rint(np.log(nv / 0.01) / step_v).astype(int)
    even = (ir % 2 == 0) & (iv % 2 == 0)
    X = coords(nr, nv)
    err = np.full(len(nk), np.nan)
    rbf = np.zeros(len(nk), bool)
    for k in ku:
        tr, te = (nk == k) & even, (nk == k) & ~even
        p, miss = scattered(X[tr], vals[tr][:, cols], X[te])
        err[te] = np.abs(np.exp(p) - np.exp(vals[te][:, cols])).max(axis=1) / SIGMA_M
        rbf[np.flatnonzero(te)[miss]] = True
    r6, t = nr / 1e6, ~even
    gm = t & (nv >= GM_BOX["V"][0]) & (nv <= GM_BOX["V"][1]) & (r6 >= GM_BOX["rho"][0]) & (r6 <= GM_BOX["rho"][1])
    lines = ["Leave-one-out at TWICE the refined spacing (conservative): odd rho/V nodes rebuilt from even ones; "
             "error = worst of the eight fitted columns, in units of sigma_m = 0.0037."]
    for name, m in (("all rebuilt nodes", t), ("grey-matter box (V 0.3-2 pL, rho 0.4-3e6/uL)", gm)):
        for sub, mm in (("Clough-Tocher", m & ~rbf), ("RBF (hull edge)", m & rbf), ("both", m)):
            e = err[mm]
            if e.size:
                lines.append(f"  {name:46s} {sub:15s} n={e.size:5d}  median {np.median(e):.3f}  95th "
                             f"{np.percentile(e, 95):.2f}  99th {np.percentile(e, 99):.2f}  >1 sigma {np.mean(e > 1):.1%}")
    lines.append("  Interpolation error scales at least with spacing^2, so the refined library's errors are expected to "
                 "be about 4x smaller than these.")
    return lines


def main():
    z = np.load(SRC)
    report = validate(z)
    cell, ku, nk, nr, nv, vals = source_tables(z)
    r1, v1 = np.geomspace(1e4, 1e7, N1), np.geomspace(0.01, 200, N1)
    trip, wts = LogGridDefinition(kios=ku, rhos=r1, Vs=v1, vi_min=0.40, vi_max=0.99).triplets_and_weights()
    trip = np.array(trip[1:])                                   # drop the free-water atom (kept from the source)
    n = len(trip)
    key_src = {(round(a, 4), round(b, 1), round(c, 6)): j for j, (a, b, c) in enumerate(zip(nk, nr, nv))}
    src_row = np.array([key_src.get((round(a, 4), round(b, 1), round(c, 6)), -1) for a, b, c in trip])
    is_node = src_row >= 0
    new = np.full((n, vals.shape[1]), np.nan)
    new[is_node] = vals[src_row[is_node]]
    used_rbf = np.zeros(n, bool)
    Xs, Xt = coords(nr, nv), coords(trip[:, 1], trip[:, 2])
    for k in ku:
        tr = nk == k
        te = np.flatnonzero((trip[:, 0] == k) & ~is_node)
        if te.size:
            p, miss = scattered(Xs[tr], vals[tr], Xt[te])
            new[te] = p
            used_rbf[te[miss]] = True
    assert np.isfinite(new).all()
    nf = z["vectors"].shape[1]
    vec = np.exp(new[:, :nf])
    vec[vec <= FLOOR * 1.0001] = 0.0                           # at/below the source's log floor
    vec[is_node] = z["vectors"][cell][src_row[is_node]]        # original entries keep their simulated vectors exactly
    rho, V = trip[:, 1] * np.exp(new[:, nf]), trip[:, 2] * np.exp(new[:, nf + 1])
    w = np.array([wts[_entry_key(*t)] for t in trip])
    fw = np.flatnonzero(z["is_free_water"])

    def cat(a, b):
        return np.concatenate([a, b])
    out = {
        "kios": cat(z["kios"][fw], trip[:, 0]), "rhos": cat(z["rhos"][fw], rho), "Vs": cat(z["Vs"][fw], V),
        "vis": cat(z["vis"][fw], rho * V * 1e-6),
        "nominal_kios": cat(z["nominal_kios"][fw], trip[:, 0]), "nominal_rhos": cat(z["nominal_rhos"][fw], trip[:, 1]),
        "nominal_Vs": cat(z["nominal_Vs"][fw], trip[:, 2]), "weights": cat(z["weights"][fw], w),
        "pps": cat(z["pps"][fw], new[:, nf + 2]), "kio_analytic_eq5": cat(z["kio_analytic_eq5"][fw], new[:, nf + 3]),
        "is_free_water": cat(np.ones(len(fw), bool), np.zeros(n, bool)),
        "interpolated": cat(np.zeros(len(fw), bool), ~is_node),
        "vectors": np.concatenate([z["vectors"][fw], vec]),
    }
    for k in ("library_schema", "has_weights", "h_ms", "pair_deltas", "pair_Deltas", "b_values", "n_b"):
        out[k] = z[k]
    meta = json.loads(str(z["build_metadata_json"]))
    meta["rhoV_refinement"] = {"source": SRC.name, "rho_nodes": N1, "V_nodes": N1,
                               "method": "per-k_io Clough-Tocher interpolation of log signal in (log V, log(1 - v_i)); "
                                         "thin-plate RBF outside the hull (analysis/fse_v184_testE/)",
                               "n_cellular": int(n), "n_interpolated": int((~is_node).sum()),
                               "n_rbf": int(used_rbf.sum())}
    out["build_metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(DST, **out)
    vi = rho * V * 1e-6
    report += [f"wrote {DST.relative_to(REPO)}: {n} cellular entries ({int(is_node.sum())} original, "
               f"{int((~is_node).sum())} interpolated, of which {int(used_rbf.sum())} by RBF) + {len(fw)} free-water atom",
               f"prior weight sum {w.sum():.6g} (source {z['weights'][cell].sum():.6g}); realised v_i of new entries "
               f"{vi[~is_node].min():.4f}-{vi[~is_node].max():.4f}; entries outside the 0.40-0.99 candidate band by "
               f"realised v_i: {int(((vi < 0.40) | (vi > 0.99)).sum())} (source: "
               f"{int(((z['vis'][cell] < 0.40) | (z['vis'][cell] > 0.99)).sum())}); b = 0 signal range "
               f"{np.ptp(vec[:, 0]):.2e}"]
    (HERE / "validation_rhoV2x.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
