"""Refine the k_io axis of the 2x rho/V library: 35-130 s^-1 from 5 to 2.5 s^-1 steps (adds 32.5, 37.5, ..., 127.5).

For each (rho, V) node of data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz, the log signal is interpolated along k_io with
PCHIP through that node's entries at 30, 35, ..., 130 s^-1 (the realised/nominal rho and V ratios, p_p and k_io eq. 5
likewise; PCHIP is monotone between nodes). Leave-one-out at twice this spacing (interp_error_comparison.py): PCHIP
error median 0.02, 99th percentile 0.05 sigma_m, so k_io is far smoother than rho and V. Prior weights are recomputed
for the finer k_io cells with madi.library.LogGridDefinition (uniform prior in physical k_io, rho, V).

Writes data/libraries/madi_cdmd_d8_D19-49_rhoV2x_k2x.npz (same schema; 'interpolated' marks every non-simulated entry).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/build_kio_refine.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from madi.library import LogGridDefinition, _entry_key  # noqa: E402

SRC = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
DST = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x_k2x.npz"
FLOOR = 1e-6


def main():
    z = np.load(SRC)
    cell = ~z["is_free_water"]
    nk, nr, nv = z["nominal_kios"][cell], z["nominal_rhos"][cell], z["nominal_Vs"][cell]
    ku = np.unique(nk)
    k_new = np.arange(32.5, 130, 5.0)
    k_all = np.unique(np.r_[ku, k_new])
    nf = z["vectors"].shape[1]
    vals = np.c_[np.log(np.clip(z["vectors"][cell], FLOOR, None)), np.log(z["rhos"][cell] / nr),
                 np.log(z["Vs"][cell] / nv), z["pps"][cell], z["kio_analytic_eq5"][cell]]
    r1, v1 = np.unique(nr), np.unique(nv)
    rgrid = np.geomspace(1e4, 1e7, 127)
    vgrid = np.geomspace(0.01, 200, 127)
    trip, wts = LogGridDefinition(kios=k_all, rhos=rgrid, Vs=vgrid, vi_min=0.40, vi_max=0.99).triplets_and_weights()
    trip = np.array(trip[1:])
    src = {(round(a, 4), round(b, 1), round(c, 6)): j for j, (a, b, c) in enumerate(zip(nk, nr, nv))}
    row = np.array([src.get((round(a, 4), round(b, 1), round(c, 6)), -1) for a, b, c in trip])
    new = np.full((len(trip), vals.shape[1]), np.nan)
    have = row >= 0
    new[have] = vals[row[have]]
    k_hi = ku[ku >= 30]
    groups = {}
    for j in np.flatnonzero(~have):
        groups.setdefault((round(trip[j, 1], 1), round(trip[j, 2], 6)), []).append(j)
    missing = 0
    for (r, v), js in groups.items():
        srcj = [src.get((round(k, 4), r, v)) for k in k_hi]
        if any(s is None for s in srcj):
            missing += len(js)
            continue
        f = PchipInterpolator(k_hi, vals[srcj], axis=0)
        new[js] = f(trip[js, 0])
    assert missing == 0, f"{missing} new entries lack a complete k_io series"
    vec = np.exp(new[:, :nf])
    vec[vec <= FLOOR * 1.0001] = 0.0
    vec[have] = z["vectors"][cell][row[have]]
    rho, V = trip[:, 1] * np.exp(new[:, nf]), trip[:, 2] * np.exp(new[:, nf + 1])
    interp_src = z["interpolated"][cell] if "interpolated" in z.files else np.zeros(cell.sum(), bool)
    interpolated = np.ones(len(trip), bool)
    interpolated[have] = interp_src[row[have]]
    w = np.array([wts[_entry_key(*t)] for t in trip])
    fw = np.flatnonzero(z["is_free_water"])

    def cat(a, b):
        return np.concatenate([a, b])
    out = {"kios": cat(z["kios"][fw], trip[:, 0]), "rhos": cat(z["rhos"][fw], rho), "Vs": cat(z["Vs"][fw], V),
           "vis": cat(z["vis"][fw], rho * V * 1e-6), "nominal_kios": cat(z["nominal_kios"][fw], trip[:, 0]),
           "nominal_rhos": cat(z["nominal_rhos"][fw], trip[:, 1]), "nominal_Vs": cat(z["nominal_Vs"][fw], trip[:, 2]),
           "weights": cat(z["weights"][fw], w), "pps": cat(z["pps"][fw], new[:, nf + 2]),
           "kio_analytic_eq5": cat(z["kio_analytic_eq5"][fw], new[:, nf + 3]),
           "is_free_water": cat(np.ones(len(fw), bool), np.zeros(len(trip), bool)),
           "interpolated": cat(np.zeros(len(fw), bool), interpolated),
           "vectors": np.concatenate([z["vectors"][fw], vec])}
    for k in ("library_schema", "has_weights", "h_ms", "pair_deltas", "pair_Deltas", "b_values", "n_b"):
        out[k] = z[k]
    meta = json.loads(str(z["build_metadata_json"]))
    meta["kio_refinement"] = {"source": SRC.name, "added_kios": k_new.tolist(), "method": "PCHIP of log signal along "
                              "k_io per (rho, V) node (analysis/cdmd_cohort/finegrid/build_kio_refine.py)"}
    out["build_metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(DST, **out)
    vi = rho * V * 1e-6
    print(f"wrote {DST.relative_to(REPO)}: {len(trip)} cellular entries ({int((~interpolated).sum())} simulated, "
          f"{int(interpolated.sum())} interpolated); k_io values {len(k_all)}; prior weight sum {w.sum():.6g} "
          f"(source {z['weights'][cell].sum():.6g}); outside the v_i candidate band: {int(((vi < .4) | (vi > .99)).sum())}")


if __name__ == "__main__":
    main()
