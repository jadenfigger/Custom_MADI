"""Build libraries/madi_cdmd_d8_D19-49_lowb.npz: the production CDMD library plus low-b columns.

The production library (data/libraries/madi_cdmd_d8_D19-49.npz) has b = 0, 1500, 2300, ..., 9850 per (8,19) and
(8,49) pair.  The CDMD data also have Delta19 b = 50, 350, 800 and Delta49 b = 200, 950.  These columns are
interpolated per entry and per pair from the universal source library (b grid 0, 500, ..., 12000).

Kernel.  scripts/prepare_protocol_library.py's PCHIP on log(S) was validated only for b >= 1000; at low b,
leave-one-out (LOO) on the source grid gives p99 |error| 0.017 at b = 500 (a 1000 gap), 1.5 sigma_m.  A not-a-knot
cubic spline on log(S) from the nodes b <= 2000 (0, 500, 1000, 1500, 2000) gives p99 0.0055 there, and no entry
needs the linear fallback (S <= 1e-3).  --method cspline_log (default) writes the main library;
--method pchip_log writes ..._lowb_pchip.npz (PCHIP from b <= 3000) for an interpolation-sensitivity check only.

Gate (cspline_log): LOO at grid b = 500 and 1000, p99 |error| over fit candidates (v_i 0.40-0.99, cellular)
< 0.6 sigma_m (sigma_m = 0.010934).  The LOO gap (1000) is twice the real one, so the real error is smaller.
The gate was set after seeing the PCHIP numbers; it is a documented tolerance, not a pre-registered one.
Every original column is copied bit-for-bit from the production library; per-entry arrays are copied unchanged.

    python analysis/cdmd_cohort/springer_discrepancy/build_lowb_library.py [--method pchip_log]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import prepare_protocol_library as P  # noqa: E402

SRC = REPO / P.DEFAULT_INPUT
BASE = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
LOW_B = [50.0, 200.0, 350.0, 800.0, 950.0]
SIGMA_M = 0.010934
# method -> (output file, grid b max, kernel).  cspline_log is the main library; pchip_log (the
# prepare_protocol_library kernel) is kept only as an interpolation-sensitivity variant.
METHODS = {"cspline_log": ("libraries/madi_cdmd_d8_D19-49_lowb.npz", 2000.0),
           "pchip_log": ("libraries/madi_cdmd_d8_D19-49_lowb_pchip.npz", 3000.0)}
GATE_P99 = {"cspline_log": 0.6 * SIGMA_M, "pchip_log": None}   # pchip variant is not gated (diagnostic only)
SPLINE_LOG_FLOOR = 1e-3


def interpolate(method, g, block, targets):
    """Interpolate block (n, len(g)) to targets along b; returns (values, n_linear_fallback_rows)."""
    if method == "pchip_log":
        return P.interpolate_along_b(g, block, targets, "log")
    from scipy.interpolate import CubicSpline
    safe = np.all(block > SPLINE_LOG_FLOOR, axis=1)
    out = np.empty((block.shape[0], len(targets)))
    if safe.any():
        out[safe] = np.exp(CubicSpline(g, np.log(block[safe]), axis=1)(targets))
    if (~safe).any():
        out[~safe] = CubicSpline(g, block[~safe], axis=1)(targets)
    return out, int((~safe).sum())
PAIRS = [(8.0, 19.0), (8.0, 49.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), default="cspline_log")
    method = ap.parse_args().method
    OUT = HERE / METHODS[method][0]
    LOWB_GRID_MAX = METHODS[method][1]
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    base = dict(np.load(BASE, allow_pickle=False))
    src = np.load(SRC, mmap_mode="r", allow_pickle=False)
    grid_b = np.asarray(src["b_values"], float)
    n_b_src = int(src["n_b"])
    pidx = P.locate_pairs(PAIRS, np.asarray(src["pair_deltas"], float), np.asarray(src["pair_Deltas"], float))
    for k in P.PER_ENTRY_ARRAYS:
        assert np.array_equal(np.asarray(src[k]), base[k], equal_nan=True), k
    vis = base["vis"].astype(float)
    cand = (vis >= 0.40) & (vis <= 0.99) & ~base["is_free_water"].astype(bool)
    vectors = P.member_memmap(SRC, "vectors")
    gsel = grid_b <= LOWB_GRID_MAX
    gb = grid_b[gsel]

    old_b = [float(b) for b in base["b_values"]]
    new_b = sorted(set(old_b) | set(LOW_B))
    n_old, n_new = len(old_b), len(new_b)
    vec_old = base["vectors"]
    vec_new = np.empty((vec_old.shape[0], 2 * n_new), dtype=vec_old.dtype)
    loo, fallback = [], {}
    for p, pi in enumerate(pidx):
        block = np.asarray(vectors[:, pi * n_b_src:(pi + 1) * n_b_src], dtype=float)[:, gsel]
        # exact grid columns of the restricted block must equal the production library's b=0 and 1500 columns
        for b in (0.0, 1500.0):
            assert np.array_equal(block[:, list(gb).index(b)].astype(vec_old.dtype),
                                  vec_old[:, p * n_old + old_b.index(b)]), (p, b)
        low, nfb = interpolate(method, gb, block, LOW_B)
        fallback[f"pair{p}"] = nfb
        fallback[f"pair{p}_candidates"] = int(np.sum(~np.all(
            block[cand] > (P.LOG_FLOOR if method == "pchip_log" else SPLINE_LOG_FLOOR), axis=1)))
        for j, b in enumerate(new_b):
            dst = p * n_new + j
            if b in old_b:
                vec_new[:, dst] = vec_old[:, p * n_old + old_b.index(b)]
            else:
                vec_new[:, dst] = low[:, LOW_B.index(b)]
        for b in (500.0, 1000.0):
            j = list(gb).index(b)
            keep = np.arange(len(gb)) != j
            pred, _ = interpolate(method, gb[keep], block[:, keep], [b])
            err = np.abs(pred[cand, 0] - block[cand, j])
            loo.append(dict(Delta=PAIRS[p][1], b=b, n=int(err.size), median_abs=float(np.median(err)),
                            p99_abs=float(np.percentile(err, 99)), max_abs=float(err.max())))
    worst = max(r["p99_abs"] for r in loo)
    gate = GATE_P99[method]
    print(json.dumps(dict(method=method, loo=loo, fallback=fallback, worst_p99=worst, gate=gate), indent=1))
    if gate is not None and not worst < gate:
        raise SystemExit(f"LOO gate failed: worst p99 {worst:.4g} >= {gate:.4g}")
    assert np.all(np.isfinite(vec_new[cand]))

    payload = dict(base)
    payload["vectors"] = vec_new
    payload["b_values"] = np.asarray(new_b, float)
    payload["n_b"] = np.asarray(n_new)
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, **payload)
    side = dict(created_utc=datetime.now(timezone.utc).isoformat(), base_library=str(BASE.relative_to(REPO)),
                source=str(SRC.relative_to(REPO)), pairs=PAIRS, b_values=new_b, low_b_interpolated=LOW_B,
                interpolation=dict(method=(method + (" (scripts/prepare_protocol_library.interpolate_along_b)"
                                                     if method == "pchip_log" else
                                                     " (scipy CubicSpline not-a-knot on log S; linear-S spline "
                                                     f"for rows <= {SPLINE_LOG_FLOOR:g})")),
                                   grid_b_used=gb.tolist(), log_floor=P.LOG_FLOOR, log_fallback_rows=fallback,
                                   extrapolation=False),
                loo_validation=dict(rows=loo, candidates="v_i 0.40-0.99, cellular", gate_p99_abs=gate,
                                    worst_p99_abs=worst,
                                    note="LOO gap 1000 s/mm^2 = 2x the real gap; conservative"),
                other_columns="copied bit-for-bit from base_library")
    Path(str(OUT) + ".json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), b = {new_b}")


if __name__ == "__main__":
    main()
