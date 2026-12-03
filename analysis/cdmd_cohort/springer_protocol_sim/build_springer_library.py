"""Protocol sub-library for the Springer MADI II simulation: libraries/springer_protocols.npz.

Springer et al. 2023 (MADI II, NMR Biomed 36:e4782, Methods): Prisma 3 T, twice-refocused (bipolar) SE-EPI,
three orthogonal directions (trace), TE 92 ms, 16 evenly spaced b from 0 to 5000 s/mm^2, "Delta_ap = 36 ms",
with the vendor b = gamma^2 M_enc^2 Delta_ap, M_enc = delta G.  For PGSE that definition gives
Delta_ap = Delta - delta/3, the effective diffusion time; his library is "constant t_D" with b = q^2 t_D.

The universal library is PGSE only, so the twice-refocused encoding is approximated by PGSE pairs:
  * 'eff' pairs, Delta - delta/3 = 36 ms (same b AND same M_enc as his vendor definition):
        (10, 39), (20, 43), (30, 46).  (30, 46) is the primary choice: a twice-refocused waveform is
        effectively one long +G block and one long -G block separated only by the second refocusing pulse
        (long delta, Delta close to delta); with TE 92 ms the effective lobes are about 25-30 ms long, and
        delta = 30 is the library maximum.  The others test delta sensitivity.
  * 'lit' pairs, Delta = 36 literally: (10, 36), (20, 36), (30, 36).
  * 'narrow' pair (1, 36): his own simulations (constant t_D = 36 ms, b = q^2 t_D) are narrow-pulse;
        this is the closest library analogue of the model his matcher used.
Each pair's 16 target b values are interpolated per entry from the 500-spaced source grid by a not-a-knot
cubic spline on log S over the nodes b <= 6500 (linear-S spline for rows with any S <= 1e-3).
b = 0, 1000, ..., 5000 are grid nodes and are copied exactly (the spline interpolates its nodes).

Validation (written to the .json sidecar): leave-one-out at every source node b = 500 ... 5000 (a 1000 gap,
twice the real 500 gap), per pair, over the fit candidates (v_i 0.40-0.99, cellular).
Also writes the CDMD A8 control columns, copied unchanged from data/libraries/madi_cdmd_d8_D19-49.npz
(the library the production fits used).

    python analysis/cdmd_cohort/springer_protocol_sim/build_springer_library.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import prepare_protocol_library as P  # noqa: E402

SRC = REPO / P.DEFAULT_INPUT
CDMD = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
OUT = HERE / "libraries/springer_protocols.npz"
PAIRS = {"eff_d10": (10.0, 39.0), "eff_d20": (20.0, 43.0), "eff_d30": (30.0, 46.0),
         "lit_d10": (10.0, 36.0), "lit_d20": (20.0, 36.0), "lit_d30": (30.0, 36.0),
         "narrow_d1": (1.0, 36.0)}
TARGET_B = np.linspace(0.0, 5000.0, 16)
GRID_B_MAX = 6500.0
LOG_FLOOR = 5e-3
LOO_B = np.arange(500.0, 5001.0, 500.0)
# a row whose leading run above LOG_FLOOR is cut by the left-out node is scored too (LOO is harsher there)
# CDMD A8_all columns, (delta, Delta, b), as in A8_all_bayes_sigopt (b = 0 is not a feature)
CDMD_A8 = [(8.0, 19.0, b) for b in (1500, 2400, 3450, 4750, 6000)] + \
          [(8.0, 49.0, b) for b in (2300, 4250, 6750, 9850)]


def interp(g, block, targets):
    """Per-row log-S cubic spline over the row's leading nodes with S > LOG_FLOOR; piecewise log-linear beyond them.

    Fast decays reach the Monte-Carlo floor (sd about 0.002) before b = 6500.  A whole-row linear-S fallback
    for those rows is poor at low b (LOO p99 0.067 at b = 500), so each row uses log S on its own prefix
    of nodes above the floor (>= 3 nodes) and, past it, piecewise log-linear S between neighbouring nodes
    (piecewise linear S where a node is <= 1e-4, i.e. pure MC noise), where S < ~0.005 anyway.
    Returns (values, n_rows_with_a_piecewise_tail)."""
    targets = np.asarray(targets, float)
    above = block > LOG_FLOOR
    k = np.where(above.all(1), len(g), np.argmin(above, 1))        # length of the leading run above floor
    out = np.empty((block.shape[0], len(targets)))
    # piecewise log-linear (or linear) everywhere first, then overwrite the prefix part with the log spline
    for j, t in enumerate(targets):
        i = min(int(np.searchsorted(g, t, side="right")) - 1, len(g) - 2)
        f = (t - g[i]) / (g[i + 1] - g[i])
        lo, hi = block[:, i], block[:, i + 1]
        pos = (lo > 1e-4) & (hi > 1e-4)
        out[:, j] = np.where(pos, np.exp((1 - f) * np.log(np.where(pos, lo, 1)) + f * np.log(np.where(pos, hi, 1))),
                             (1 - f) * lo + f * hi)
    for kk in np.unique(k):
        if kk < 3:
            continue
        rows = k == kk
        tsel = targets <= g[kk - 1]
        if tsel.any():
            out[np.ix_(rows, tsel)] = np.exp(CubicSpline(g[:kk], np.log(block[rows, :kk]), axis=1)(targets[tsel]))
    return out, int((k < len(g)).sum())


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    t0 = time.time()
    src = np.load(SRC, mmap_mode="r", allow_pickle=False)
    grid_b = np.asarray(src["b_values"], float)
    n_b_src = int(src["n_b"])
    cdmd = dict(np.load(CDMD, allow_pickle=False))
    per_entry = {k: np.asarray(src[k]) for k in P.PER_ENTRY_ARRAYS}
    for k in P.PER_ENTRY_ARRAYS:   # same entries, same order as the production CDMD library
        assert np.array_equal(per_entry[k], cdmd[k], equal_nan=True), k
    vis = per_entry["vis"].astype(float)
    cand = (vis >= 0.40) & (vis <= 0.99) & ~per_entry["is_free_water"].astype(bool)
    names = list(PAIRS)
    pidx = P.locate_pairs([PAIRS[n] for n in names], np.asarray(src["pair_deltas"], float),
                          np.asarray(src["pair_Deltas"], float))
    vectors = P.member_memmap(SRC, "vectors")
    variance = P.member_memmap(SRC, "signal_variance")
    gsel = grid_b <= GRID_B_MAX
    gb = grid_b[gsel]
    S = np.empty((len(names), vectors.shape[0], len(TARGET_B)))
    S_grid = np.empty((len(names), vectors.shape[0], len(gb)))
    mc_sd = np.empty((len(names), len(gb)))
    loo, fallback = [], {}
    for p, (name, pi) in enumerate(zip(names, pidx)):
        block = np.asarray(vectors[:, pi * n_b_src:(pi + 1) * n_b_src], dtype=float)[:, gsel]
        var = np.asarray(variance[:, pi * n_b_src:(pi + 1) * n_b_src], dtype=float)[:, gsel]
        mc_sd[p] = np.median(np.sqrt(np.maximum(var[cand], 0)), axis=0)
        S_grid[p] = block
        S[p], fallback[name] = interp(gb, block, TARGET_B)
        for b in TARGET_B:            # nodes must be reproduced exactly (spline interpolates its nodes)
            if b in gb:
                j = list(TARGET_B).index(b)
                assert np.allclose(S[p][:, j], block[:, list(gb).index(b)], rtol=1e-10, atol=1e-12), (name, b)
        for b in LOO_B:
            j = list(gb).index(b)
            keep = np.arange(len(gb)) != j
            pred, _ = interp(gb[keep], block[:, keep], [b])
            err = pred[cand, 0] - block[cand, j]
            loo.append(dict(pair=name, delta=PAIRS[name][0], Delta=PAIRS[name][1], b=float(b), n=int(err.size),
                            median_abs=float(np.median(np.abs(err))),
                            p99_abs=float(np.percentile(np.abs(err), 99)), max_abs=float(np.abs(err).max()),
                            p99_rel=float(np.percentile(np.abs(err) / block[cand, j], 99))))
        print(f"[lib] {name} (delta {PAIRS[name][0]:g}, Delta {PAIRS[name][1]:g}) pair index {pi}: "
              f"worst LOO p99 {max(r['p99_abs'] for r in loo if r['pair'] == name):.2e}, "
              f"fallback rows {fallback[name]}, {time.time() - t0:.0f}s", flush=True)
    assert np.all(np.isfinite(S[:, cand]))

    # CDMD A8 control columns, straight from the production library
    old_b = [float(x) for x in cdmd["b_values"]]
    pairs_c = list(zip(cdmd["pair_deltas"].astype(float), cdmd["pair_Deltas"].astype(float)))
    n_old = len(old_b)
    cols = [pairs_c.index((d, D)) * n_old + old_b.index(float(b)) for d, D, b in CDMD_A8]
    S_cdmd = cdmd["vectors"][:, cols].astype(float)

    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, S=S, S_grid=S_grid, grid_b=gb, target_b=TARGET_B, pair_names=np.array(names),
             pair_delta=np.array([PAIRS[n][0] for n in names]), pair_Delta=np.array([PAIRS[n][1] for n in names]),
             S_cdmd_A8=S_cdmd, cdmd_A8_triples=np.array(CDMD_A8, float), mc_sd_median=mc_sd,
             **per_entry)
    worst = {n: max(r["p99_abs"] for r in loo if r["pair"] == n) for n in names}
    side = dict(created_utc=datetime.now(timezone.utc).isoformat(), source=str(SRC.relative_to(REPO)),
                pairs={n: PAIRS[n] for n in names}, target_b=TARGET_B.tolist(), grid_b_used=gb.tolist(),
                interpolation=f"scipy CubicSpline not-a-knot on log S over grid b <= {GRID_B_MAX:g}; "
                              f"linear-S spline for rows with any S <= {LOG_FLOOR:g}",
                fallback_rows=fallback, loo_validation=loo, loo_worst_p99_abs=worst,
                loo_note="LOO gap 1000 s/mm^2 = 2x the real gap; conservative upper bound",
                mc_sd_median_per_grid_b={n: mc_sd[i].tolist() for i, n in enumerate(names)},
                cdmd_A8_columns=dict(source=str(CDMD.relative_to(REPO)), triples=CDMD_A8),
                n_entries=int(vectors.shape[0]), n_candidates_vi040_099=int(cand.sum()))
    Path(str(OUT) + ".json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    print(f"[lib] wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s; "
          f"worst LOO p99 per pair {json.dumps({k: round(v, 5) for k, v in worst.items()})}", flush=True)


if __name__ == "__main__":
    main()
