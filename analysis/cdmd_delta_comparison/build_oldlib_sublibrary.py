"""Build the CDMD (8,19)+(8,49) sub-library from the OLD universal library.

Same pairs / b-targets / interpolation / acceptance window as
data/libraries/madi_cdmd_d8_D19-49.npz (built from the remediated library), plus Bayes
quadrature weights giving the same prior (uniform in physical rho, V, k_io): w = d_rho*dV*dk
where each d_ is the midpoint-cell width on the FULL original axis (madi.library._cell_widths
with bounds = first/last node).  The old library has no weights / vis / is_free_water members;
they are added here.  library_schema is NOT set (the file is not a v5 library).

Output: data/libraries/madi_cdmd_d8_D19-49_oldlib.npz + .json  (refuses to overwrite).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_delta_comparison/build_oldlib_sublibrary.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import prepare_protocol_library as ppl  # noqa: E402
from madi.library import _cell_widths, load_library, load_library_meta  # noqa: E402

SOURCE = REPO / "data/libraries/madi_dense_universal.npz"
OUTPUT = REPO / "data/libraries/madi_cdmd_d8_D19-49_oldlib.npz"
CURRENT_SIDECAR = REPO / "data/libraries/madi_cdmd_d8_D19-49.json"
PAIRS = [(8.0, 19.0), (8.0, 49.0)]
TARGET_B = [0, 1500, 2300, 2400, 3450, 4250, 4750, 6000, 6750, 9850]
ACCEPT_B_MIN = 2500.0

WEIGHT_RECIPE = (
    "weights = d_rho * dV * dk_io per entry; each d_ is the midpoint-cell width from "
    "madi.library._cell_widths(axis, lower_bound=axis[0], upper_bound=axis[-1]) on the FULL "
    "original axes rho=linspace(1e5,3e6,100), V=linspace(0.1,9.0,100), "
    "k_io=[1..50 step 1, 60,70,80,90,100] (first V node masked out of the library but kept in "
    "the axis).  Gives the same prior as the remediated library (uniform in physical rho, V, "
    "k_io).  vis = rho*V*1e-6; is_free_water = all False; has_weights = True; "
    "library_schema NOT set (old library is not v5)."
)


def node_index(axis, values, name):
    idx = np.searchsorted(axis, values)
    idx = np.clip(idx, 0, len(axis) - 1)
    near = np.where(np.abs(axis[np.maximum(idx - 1, 0)] - values) < np.abs(axis[idx] - values),
                    np.maximum(idx - 1, 0), idx)
    err = np.abs(axis[near] - values) / np.maximum(np.abs(axis[near]), 1e-300)
    assert err.max() < 1e-9, f"{name}: entries not exactly on a node (max rel err {err.max():.3g})"
    return near


def main():
    t0 = time.time()
    for p in (OUTPUT, ppl.sidecar_path(OUTPUT)):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    cur = json.loads(CURRENT_SIDECAR.read_text(encoding="utf-8"))
    note = cur["note"] + " Built from the OLD library (madi_dense_universal.npz), not the remediated one."

    payload, sidecar = ppl.build_sublibrary(
        SOURCE, PAIRS, TARGET_B, method="log", validate=True,
        accept_b_min=ACCEPT_B_MIN, note=note)
    t_extract = time.time() - t0

    kio, rho, V = payload["kios"], payload["rhos"], payload["Vs"]
    n = kio.size
    ax_rho = np.linspace(1e5, 3e6, 100)
    ax_V = np.linspace(0.1, 9.0, 100)
    ax_k = np.array(list(range(1, 51)) + [60, 70, 80, 90, 100], float)
    d_rho = _cell_widths(ax_rho, lower_bound=float(ax_rho[0]), upper_bound=float(ax_rho[-1]))
    d_V = _cell_widths(ax_V, lower_bound=float(ax_V[0]), upper_bound=float(ax_V[-1]))
    d_k = _cell_widths(ax_k, lower_bound=float(ax_k[0]), upper_bound=float(ax_k[-1]))
    ek = dict(zip(ax_k.tolist(), d_k.tolist()))
    expected = {1.0: 0.5, 50.0: 5.5, 100.0: 5.0}
    expected.update({float(k): 1.0 for k in range(2, 50)})
    expected.update({float(k): 10.0 for k in (60, 70, 80, 90)})
    for k, v in expected.items():
        assert abs(ek[k] - v) < 1e-12, (k, ek[k], v)
    ir = node_index(ax_rho, rho, "rho")
    iv = node_index(ax_V, V, "V")
    ik = node_index(ax_k, kio, "kio")
    w = d_rho[ir] * d_V[iv] * d_k[ik]
    assert np.all(np.isfinite(w)) and np.all(w > 0)
    print(f"weights: n={n} min={w.min():.4g} max={w.max():.4g}; d_rho={d_rho[0]:.1f}/{d_rho[1]:.1f}/{d_rho[-1]:.1f} "
          f"d_V(first,second,mid,last)={d_V[0]:.4f}/{d_V[1]:.4f}/{d_V[50]:.4f}/{d_V[-1]:.4f}; d_k={d_k.tolist()}")

    payload["weights"] = w
    payload["has_weights"] = np.array(True)
    payload["is_free_water"] = np.zeros(n, dtype=np.bool_)
    payload["vis"] = rho * V * 1e-6
    meta = json.loads(str(payload["build_metadata_json"]))
    meta["oldlib_weights"] = {"recipe": WEIGHT_RECIPE, "d_rho_first_last": [float(d_rho[0]), float(d_rho[-1])],
                              "d_V_first_second_last": [float(d_V[0]), float(d_V[1]), float(d_V[-1])],
                              "d_k_io": d_k.tolist()}
    payload["build_metadata_json"] = np.array(json.dumps(meta, sort_keys=True))
    sidecar["oldlib_weights"] = meta["oldlib_weights"]
    sidecar["oldlib_library_notes"] = (
        "Source madi_dense_universal.npz has members kios, rhos, Vs, vectors, pair_deltas, pair_Deltas, "
        "b_values, n_b, h_ms only.  Known defect: above v_i ~ 0.78-0.83 the geometry was clamped "
        "(see docs/provenance/physics_fidelity_audit.md).")
    ppl.write_outputs(OUTPUT, payload, sidecar)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB), extraction {t_extract:.1f}s, total {time.time() - t0:.1f}s")

    # -------- verification
    # (a) exact grid columns vs memmap of the old file, 50 random entries
    src = ppl.member_memmap(SOURCE, "vectors")
    with np.load(SOURCE) as d:
        pdl, pDl = d["pair_deltas"], d["pair_Deltas"]
        gb = d["b_values"]
        nb = int(d["n_b"])
    pidx = ppl.locate_pairs(PAIRS, pdl, pDl)
    with np.load(OUTPUT) as o:
        out_vec = o["vectors"]
        out_k, out_r, out_V = o["kios"], o["rhos"], o["Vs"]
    rng = np.random.default_rng(0)
    ent = np.sort(rng.choice(n, 50, replace=False))
    tb = np.array(TARGET_B, float)
    maxdiff = 0.0
    for pi, pair in enumerate(pidx):
        for b in (0.0, 1500.0, 6000.0):
            src_col = pair * nb + int(np.flatnonzero(gb == b)[0])
            out_col = pi * len(tb) + int(np.flatnonzero(tb == b)[0])
            a = np.asarray(src[ent, src_col])
            c = out_vec[ent, out_col]
            maxdiff = max(maxdiff, float(np.max(np.abs(a - c))))
            assert np.array_equal(a, c), (pair, b)
    print(f"(a) exact-grid columns b=0,1500,6000 x 2 pairs x 50 random entries: bit-identical (max |diff| = {maxdiff})")
    # entry order preserved
    with np.load(SOURCE) as d:
        assert np.array_equal(d["kios"], out_k) and np.array_equal(d["rhos"], out_r) and np.array_equal(d["Vs"], out_V)
    print("    kios/rhos/Vs identical to source order")
    # (b) loaders
    lib = load_library(str(OUTPUT))
    meta_l = load_library_meta(str(OUTPUT))
    print(f"(b) load_library: {len(lib)} entries, vector len {len(lib[0].vector)}, weight[0]={lib[0].weight:.4g}, "
          f"vi[0]={lib[0].vi:.4g}, free={lib[0].is_free_water}")
    print(f"    load_library_meta: format={meta_l['format']} pairs={meta_l['delta_pairs']} n_b={meta_l['n_b']} "
          f"b={meta_l['b_values']} has_weights={meta_l['has_weights']} schema={meta_l.get('library_schema')}")
    # (c) LOO numbers
    val = sidecar["validation"]
    print("(c) leave-one-out summary (acceptance b in [2500, 10000], p99|err| < 1e-3):")
    print(json.dumps(val["summary"], indent=2))
    print("    interpolation:", json.dumps(sidecar["interpolation"]))
    cu = cur["validation"]["summary"]
    print("    current (remediated) sub-library LOO summary for comparison:", json.dumps(cu))
    # per-pair worst p99 by method inside window
    for pair in pidx:
        for m in ppl.METHODS:
            rows = [r for r in val["leave_one_out"] if r["pair_index"] == pair and r["method"] == m
                    and ACCEPT_B_MIN <= r["b"] <= 10000]
            print(f"    pair {pair} {m}: worst p99 {max(r['abs_error']['p99'] for r in rows):.3e}, "
                  f"worst max {max(r['abs_error']['max'] for r in rows):.3e}")
    print("    n log->linear fallbacks:", sidecar["interpolation"]["n_entry_pair_log_fallbacks_to_linear"],
          "(current:", cur["interpolation"]["n_entry_pair_log_fallbacks_to_linear"], ")")


if __name__ == "__main__":
    main()
