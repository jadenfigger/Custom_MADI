"""Window-crossing sprint helpers (Track 0, Class 2). Read-only use of saved lattice runs; no side effects on import."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NPZ = REPO / "analysis/connected_cell_validation/sol_returns/unpacked/out/ccv_v1_merged.npz"
KS = (0, 10, 30, 60)
TS_S = 1e-6                      # 1 us step (run meta ts_us = 1.0)
LT = ("proposals", "cross_out_accepted", "cross_in_accepted", "double_cross_accepted",
      "attempt_out_rejected", "attempt_in_rejected", "double_cross_rejected",
      "steps_inside", "steps_outside", "n_start_inside")   # ccv/schema.py LATTICE_TALLIES
B_COLUMNS = np.array(sorted(set(np.arange(0.0, 12001.0, 500.0)) | {1500., 2400., 3450., 4750., 6000.,
                                                                      2300., 4250., 6750., 9850.}))
TEMPLATE = np.arange(0, 8)
EVAL = np.arange(8, 16)

# specimens: name -> {k: weight by initial sample (walker / b0) contribution}
SPECIMENS = {
    "P0": {0: 1.0}, "P10": {10: 1.0}, "P30": {30: 1.0}, "P60": {60: 1.0},
    "Ma60": {10: 0.60, 60: 0.40},     # nominal flux 30 (matched to P30)
    "Ma55": {10: 0.55, 60: 0.45},     # nominal 32.5 (neighbour)
    "Ma65": {10: 0.65, 60: 0.35},     # nominal 27.5 (neighbour)
    "Mb40": {10: 0.40, 60: 0.60},     # shared components, other weights (nominal 40)
    "Mc50": {0: 0.50, 60: 0.50},      # impermeable + fast, nominal 30
}


def bcol(b):
    return int(np.flatnonzero(np.isclose(B_COLUMNS, b))[0])


def load():
    out = {}
    with np.load(NPZ) as z:
        for k in KS:
            r = f"lat_k{k}_D3__"
            out[k] = {f: np.asarray(z[r + f]) for f in
                      ("n_walkers", "batch_seed", "lattice_tallies", "first_exit_hist", "S_powder",
                       "S_powder_in0", "S_powder_out0")}
    assert len(B_COLUMNS) == out[0]["S_powder"].shape[2] == 32
    return out


def comp_batch_quantities(c):
    """Per-batch, per-walker-normalized quantities of one component c (dict from load())."""
    t = c["lattice_tallies"].astype(np.float64)
    n = c["n_walkers"].astype(np.float64)
    T = {name: t[:, i] for i, name in enumerate(LT)}
    return dict(
        n=n,
        n_in=T["n_start_inside"] / n,                       # intracellular starts per walker
        out=T["cross_out_accepted"] / n,                     # outward single crossings per walker
        dbl=T["double_cross_accepted"] / n,
        expo=T["steps_inside"] * TS_S / n,                   # intracellular exposure [s] per walker
        hist=c["first_exit_hist"].astype(np.float64) / n[:, None],   # per walker, intracellular starts only
        S=c["S_powder"], Sin=c["S_powder_in0"], Sout=c["S_powder_out0"],
    )


def specimen(Q, spec, idx):
    """Mix components (weights by initial sample contribution) over batch index arrays idx[k]."""
    agg = {}
    for k, w in spec.items():
        q = Q[k]
        ii = idx[k]
        for f in ("n_in", "out", "dbl", "expo"):
            agg[f] = agg.get(f, 0.0) + w * q[f][ii].mean()
        agg["hist"] = agg.get("hist", 0.0) + w * q["hist"][ii].mean(0)
        agg["S"] = agg.get("S", 0.0) + w * q["S"][ii].mean(0)
    return agg


def physics(agg):
    """Flux, survival and window rates from an aggregated specimen."""
    h = agg["hist"]
    n_in = agg["n_in"]
    P = lambda t: 1.0 - h[:t].sum() / n_in                       # bins [j, j+1) ms, j < t
    P19, P49, P57 = P(19), P(49), P(57)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = dict(
            flux=agg["out"] / agg["expo"], flux_dbl=(agg["out"] + agg["dbl"]) / agg["expo"],
            P19=P19, P49=P49, P57=P57,
            w0_19=-np.log(P19) / 0.019, w19_49=(np.log(P19) - np.log(P49)) / 0.030,
            c0_49=-np.log(P49) / 0.049,
            never=h[-1] / n_in,
        )
    return r
