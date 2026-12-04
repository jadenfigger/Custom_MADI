"""Deterministic parameter manifest for the exchanging-neuropil x clinical-waveform pilot.

Spec: analysis/neuropil_waveform_pilot/SPEC.md sections 1 and 4.

Point layout (point_id 0..1087):
  * 0..1023    1024 scrambled Sobol points (d=5, seed SEED, base-2 m=10) scaled to RANGES.
  * 1024..1087 64 benchmark points, in this fixed order:
      - 4  free water      (v_i=0 outside range, phi 0, R_s 6, kappa 0, D_i in {1.5,2,2.5,3}), label "free_water"
      - 12 SMEX stick      (phi 0, v_i in {0.55,0.70,0.85} x kappa in {0,0.01,0.03,0.06}, R_s 6, D_i 2.2), "smex_stick"
      - 12 SANDI           (kappa 0, phi in {0.25,0.5,0.75} x R_s in {3,5,7.5,10}, v_i 0.7, D_i 2.0), "sandi_noexchange"
      - 12 MADI soma       (phi 1, R_s in {3,6,10} x kappa in {0,0.01,0.03,0.06}, v_i 0.75, D_i 2.0), "madi_soma"
      - 4  archetypes at nominal (v_i, phi, R_s, kappa, D_i), labels as named
      - 16 archetype variants: kappa in {0, 0.5x, 2x} nominal and R_s + 2 um,
        labels "<archetype>_kappa0", "_kappaHalf", "_kappa2x", "_Rplus2"
      - 4  cube corners, label "corner"
    Shard k gets point ids {k, k+16, ...}; each shard therefore holds 68 points.
  * Explicit-3D cross-check set: 16 entries (x3d_id k in shard k). Eligible = v_i <= 0.72 and f_s <= 0.30.
    The eligible nominal archetypes are taken first in archetype order, the remainder are Sobol points
    sorted by phi_soma (ties by point_id) and sampled at evenly spaced ranks.

Run as a script to write sim/manifest/manifest.csv and sim/manifest/manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os

import numpy as np
from scipy.stats import qmc

SEED = 20261204
R_N = 0.5  # neurite radius, um
D_0 = 3.0  # free diffusivity, um^2/ms
N_SOBOL = 1024
N_BENCH = 64
N_TOTAL = N_SOBOL + N_BENCH
N_SHARDS = 16
N_X3D = 16
X3D_V_MAX = 0.72
X3D_FS_MAX = 0.30

PARAM_NAMES = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i")
RANGES = {
    "v_i": (0.45, 0.88),
    "phi_soma": (0.0, 1.0),
    "R_s": (3.0, 10.0),
    "kappa_m": (0.0, 0.06),
    "D_i": (1.5, 3.0),
}
_LO = np.array([RANGES[p][0] for p in PARAM_NAMES], dtype=np.float64)
_HI = np.array([RANGES[p][1] for p in PARAM_NAMES], dtype=np.float64)

DERIVED_NAMES = ("f_s", "f_n", "f_e", "D_e", "k_se_per_s", "k_ne_per_s")

# Nominal archetypes: (v_i, phi_soma, R_s, kappa_m, D_i)
ARCHETYPES = {
    "cortical_GM": (0.70, 0.25, 6.0, 0.020, 2.0),
    "deep_WM": (0.80, 0.03, 4.0, 0.010, 2.3),
    "glioma_core": (0.85, 0.90, 7.0, 0.030, 1.8),
    "infiltrated_edema": (0.50, 0.35, 6.0, 0.020, 2.2),
}


def derived(theta) -> dict:
    """Derived quantities for one state vector theta = (v_i, phi_soma, R_s, kappa_m, D_i).

    Rates are returned in s^-1 (ms^-1 x 1000). k_se uses the sphere A/V = 3/R_s,
    k_ne uses the neurite A/V = 2/R_N.
    """
    v, phi, R_s, kappa, _D_i = (float(x) for x in theta)
    f_s = v * phi
    f_n = v * (1.0 - phi)
    f_e = 1.0 - v
    return {
        "f_s": f_s,
        "f_n": f_n,
        "f_e": f_e,
        "D_e": D_0 / (1.0 + 0.8 * v),
        "k_se_per_s": 1000.0 * kappa * 3.0 / R_s,
        "k_ne_per_s": 1000.0 * kappa * 2.0 / R_N,
    }


def _scale(u01: np.ndarray) -> np.ndarray:
    return _LO + u01 * (_HI - _LO)


def sobol_thetas() -> np.ndarray:
    """1024 scrambled Sobol points scaled linearly to RANGES, shape (1024, 5)."""
    u = qmc.Sobol(d=5, scramble=True, seed=SEED).random_base2(10)
    assert u.shape == (N_SOBOL, 5)
    return _scale(u)


def benchmark_points() -> list[tuple[tuple, str, str]]:
    """64 benchmark entries as (theta, kind, label) in fixed order."""
    out: list[tuple[tuple, str, str]] = []
    bench = "benchmark"

    # 4 free water (v_i = 0 is outside the range; allowed for benchmarks)
    for d_i in (1.5, 2.0, 2.5, 3.0):
        out.append(((0.0, 0.0, 6.0, 0.0, d_i), bench, "free_water"))

    # 12 SMEX stick
    for v in (0.55, 0.70, 0.85):
        for kappa in (0.0, 0.01, 0.03, 0.06):
            out.append(((v, 0.0, 6.0, kappa, 2.2), bench, "smex_stick"))

    # 12 SANDI (no exchange)
    for phi in (0.25, 0.5, 0.75):
        for r_s in (3.0, 5.0, 7.5, 10.0):
            out.append(((0.7, phi, r_s, 0.0, 2.0), bench, "sandi_noexchange"))

    # 12 MADI pure soma
    for r_s in (3.0, 6.0, 10.0):
        for kappa in (0.0, 0.01, 0.03, 0.06):
            out.append(((0.75, 1.0, r_s, kappa, 2.0), bench, "madi_soma"))

    # 4 archetypes at nominal
    for name, th in ARCHETYPES.items():
        out.append((th, bench, name))

    # 16 archetype variants
    for name, (v, phi, r_s, kappa, d_i) in ARCHETYPES.items():
        out.append(((v, phi, r_s, 0.0, d_i), bench, f"{name}_kappa0"))
        out.append(((v, phi, r_s, 0.5 * kappa, d_i), bench, f"{name}_kappaHalf"))
        out.append(((v, phi, r_s, 2.0 * kappa, d_i), bench, f"{name}_kappa2x"))
        out.append(((v, phi, r_s + 2.0, kappa, d_i), bench, f"{name}_Rplus2"))

    # 4 cube corners
    for th in (
        (0.45, 0.0, 3.0, 0.0, 1.5),
        (0.88, 1.0, 10.0, 0.06, 3.0),
        (0.88, 0.0, 3.0, 0.06, 1.5),
        (0.45, 1.0, 10.0, 0.0, 3.0),
    ):
        out.append((th, bench, "corner"))

    assert len(out) == N_BENCH, len(out)
    return out


def _eligible_x3d(theta) -> bool:
    v, phi = float(theta[0]), float(theta[1])
    return v <= X3D_V_MAX and v * phi <= X3D_FS_MAX


def x3d_selection(sobol: np.ndarray, bench: list) -> list[dict]:
    """Deterministic 16-point explicit-3D cross-check table.

    Nominal archetypes that satisfy the constraint are taken first (in ARCHETYPES order); the rest
    are Sobol points sorted by (phi_soma, point_id) and picked at evenly spaced ranks.
    """
    chosen: list[dict] = []
    arch_offset = N_SOBOL + 4 + 12 + 12 + 12  # nominal archetypes follow free water, SMEX, SANDI, MADI soma
    for j, name in enumerate(ARCHETYPES):
        pid = arch_offset + j
        assert bench[pid - N_SOBOL][2] == name
        th = bench[pid - N_SOBOL][0]
        if _eligible_x3d(th):
            chosen.append({"source_point_id": pid, "theta": th, "source": name})

    n_sobol_needed = N_X3D - len(chosen)
    eligible = [i for i in range(N_SOBOL) if _eligible_x3d(sobol[i])]
    eligible.sort(key=lambda i: (float(sobol[i, 1]), i))
    if len(eligible) < n_sobol_needed:
        raise RuntimeError("not enough eligible Sobol points for the 3-D cross-check")
    ranks = np.round(np.linspace(0, len(eligible) - 1, n_sobol_needed)).astype(int)
    idx = [eligible[r] for r in ranks]
    if len(set(idx)) != n_sobol_needed:
        raise RuntimeError("evenly spaced ranks collided")
    for i in idx:
        chosen.append({"source_point_id": int(i), "theta": tuple(float(x) for x in sobol[i]), "source": "sobol"})

    assert len(chosen) == N_X3D
    table = []
    for k, c in enumerate(chosen):
        table.append(
            {
                "x3d_id": k,
                "shard": k,
                "source_point_id": int(c["source_point_id"]),
                "source": c["source"],
                "theta": [float(x) for x in c["theta"]],
            }
        )
    return table


def build_manifest() -> dict:
    sobol = sobol_thetas()
    bench = benchmark_points()
    thetas = np.vstack([sobol, np.array([b[0] for b in bench], dtype=np.float64)])
    kinds = ["sobol"] * N_SOBOL + [b[1] for b in bench]
    labels = ["sobol"] * N_SOBOL + [b[2] for b in bench]
    point_id = np.arange(N_TOTAL, dtype=np.int64)
    shard = point_id % N_SHARDS

    x3d = x3d_selection(sobol, bench)
    x3d_of_point = {row["source_point_id"]: row["x3d_id"] for row in x3d}
    x3d_id = np.array([x3d_of_point.get(int(p), -1) for p in point_id], dtype=np.int64)

    derived_rows = [derived(th) for th in thetas]
    derived_arr = {name: np.array([d[name] for d in derived_rows], dtype=np.float64) for name in DERIVED_NAMES}

    return {
        "seed": SEED,
        "param_names": list(PARAM_NAMES),
        "ranges": {k: list(v) for k, v in RANGES.items()},
        "R_N": R_N,
        "D_0": D_0,
        "n_sobol": N_SOBOL,
        "n_benchmark": N_BENCH,
        "n_total": N_TOTAL,
        "n_shards": N_SHARDS,
        "point_id": point_id,
        "kind": kinds,
        "label": labels,
        "shard": shard,
        "x3d_id": x3d_id,
        "theta": thetas,
        "derived": derived_arr,
        "x3d": x3d,
    }


def shard_points(k: int) -> np.ndarray:
    """Point ids belonging to shard k: {k, k+16, ...} over 0..N_TOTAL-1."""
    if not 0 <= k < N_SHARDS:
        raise ValueError(f"shard must be in [0, {N_SHARDS})")
    return np.arange(k, N_TOTAL, N_SHARDS, dtype=np.int64)


def manifest_csv_text(m: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    header = (
        ["point_id", "kind", "label", "shard", "x3d_id"]
        + list(PARAM_NAMES)
        + list(DERIVED_NAMES)
    )
    w.writerow(header)
    for i in range(N_TOTAL):
        row = [
            int(m["point_id"][i]),
            m["kind"][i],
            m["label"][i],
            int(m["shard"][i]),
            int(m["x3d_id"][i]),
        ]
        row += [repr(float(x)) for x in m["theta"][i]]
        row += [repr(float(m["derived"][name][i])) for name in DERIVED_NAMES]
        w.writerow(row)
    return buf.getvalue()


def manifest_json_obj(m: dict, csv_sha256: str) -> dict:
    return {
        "seed": m["seed"],
        "param_names": m["param_names"],
        "ranges": m["ranges"],
        "R_N": m["R_N"],
        "D_0": m["D_0"],
        "counts": {
            "sobol": m["n_sobol"],
            "benchmark": m["n_benchmark"],
            "total": m["n_total"],
            "x3d": len(m["x3d"]),
        },
        "n_shards": m["n_shards"],
        "shard_map": {str(k): [int(p) for p in shard_points(k)] for k in range(m["n_shards"])},
        "x3d": m["x3d"],
        "csv_sha256": csv_sha256,
    }


def main() -> None:
    m = build_manifest()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest")
    os.makedirs(out_dir, exist_ok=True)

    csv_text = manifest_csv_text(m)
    csv_bytes = csv_text.encode("utf-8")
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()
    csv_path = os.path.join(out_dir, "manifest.csv")
    with open(csv_path, "wb") as fh:
        fh.write(csv_bytes)

    json_path = os.path.join(out_dir, "manifest.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest_json_obj(m, csv_sha), fh, indent=2)
        fh.write("\n")

    print(f"wrote {csv_path} ({m['n_total']} rows, sha256 {csv_sha})")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
