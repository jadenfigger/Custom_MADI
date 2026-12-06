"""simulate_run: one manifest run -> schema arrays (lead-owned integration of Roles 1 and 2).

    arrays, info = simulate_run(run, device, scale=1.0, log=print)

Morphology spec (manifest): {"builder": name, "kwargs": {...}} with name in morphologies; "capped_twin" takes
"of": <spec>; "lattice" (kind lattice) takes kwargs R, a. Walker starts are drawn with numpy's PCG64 from
seed sequence [run_seed, batch, 1] (uniform in the union, or in the locality window, or in the periodic cube).
Walk increments use the engine's per-walker xoshiro256** streams from (run_seed, batch, walker).
`scale` multiplies walkers_per_batch only (n_batches and all shapes stay as in the manifest).
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np

from . import engine, geometry as G, morphologies as M, schema as S, signals, units as U

_GEOM_CACHE: dict = {}
_MASK63 = (1 << 63) - 1


batch_seed = S.batch_seed   # defined in schema (shared with the merger)


def run_seed_for(run_id: str) -> int:
    """DESIGN §6: int(sha256("ccv-v1:" + run_id)[:16], 16) & (2^63 - 1)."""
    return int(hashlib.sha256(("ccv-v1:" + run_id).encode()).hexdigest()[:16], 16) & _MASK63


def build_geometry(spec: dict):
    key = json.dumps(spec, sort_keys=True)
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]
    name = spec["builder"]
    kw = dict(spec.get("kwargs", {}))
    if name == "capped_twin":
        g = M.capped_twin(build_geometry(spec["of"]), **kw)
    elif name == "rotated":
        g = _rotated(build_geometry(spec["of"]), int(kw["seed"]))
    elif name == "locality_pair":
        g = M.locality_pair(**kw)
    elif name in ("sphere", "radial", "branched", "branched_matched", "isolated_capsules"):
        g = getattr(M, name)(**kw)
    else:
        raise ValueError(f"unknown builder {name!r}")
    _GEOM_CACHE[key] = g
    return g


def rotation_matrix(seed: int) -> np.ndarray:
    """Deterministic proper rotation (QR of a Gaussian matrix, sign-fixed, det +1)."""
    A = np.random.default_rng(seed).normal(size=(3, 3))
    Q, Rm = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(Rm))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _rotated(g, seed: int):
    """G7: rotate every primitive about the origin. Overlaps, ids and volumes are unchanged."""
    Q = rotation_matrix(seed)
    rows = g.prims.copy()
    for c in (1, 4):
        rows[:, c:c + 3] = rows[:, c:c + 3] @ Q.T
    sf = np.arange(g.n_prim) == g.soma_idx
    h = G.Geometry.from_primitives(rows, sf, g.flag, {})
    G.validate(h)
    if not (np.array_equal(h.nbr_ptr, g.nbr_ptr) and np.array_equal(h.nbr_idx, g.nbr_idx)):
        raise RuntimeError("rotation changed the overlap graph")
    meta = dict(g.meta)
    meta.update(rotation_seed=seed, rotation_matrix=Q.tolist(), prims_sha256=h.meta["prims_sha256"])
    h.meta = meta
    return h


def _geom_args(g):
    return (g.prims, g.nbr_ptr, g.nbr_idx, g.cell_id, g.soma_idx, g.flag)


def _gpu_name(device):
    if device != "gpu":
        return None
    try:
        from numba import cuda
        n = cuda.get_current_device().name
        return n.decode() if isinstance(n, bytes) else str(n)
    except Exception as e:  # pragma: no cover
        return f"unknown ({e})"


def _alloc(kind: str, nb: int) -> dict:
    out = {}
    for name, (dt, shape) in S.SCHEMA[kind].items():
        out[name] = np.zeros(tuple(nb if d == "nb" else d for d in shape), dtype=dt)
    return out


def _fill_signal(arrs, b, red, res, suffix=""):
    arrs["S_powder" + suffix][b] = red["S_powder"]
    arrs["S_dir_cos" + suffix][b] = red["S_dir_cos"]
    arrs["S_dir_sin" + suffix][b] = red["S_dir_sin"]
    arrs["M2" + suffix][b] = red["M2"]
    arrs["soma_occ" + suffix][b] = res.soma_occ
    arrs["counters" + suffix][b] = res.counters_arr


def _tau_hist(steps, ts_ms):
    h = np.zeros(S.N_TAU_BINS, np.int64)
    ok = steps >= 0
    bins = np.minimum(np.floor(steps[ok] * ts_ms).astype(np.int64), S.N_TAU_BINS - 2)
    h[:S.N_TAU_BINS - 1] = np.bincount(bins, minlength=S.N_TAU_BINS - 1)[:S.N_TAU_BINS - 1]
    h[-1] = int((~ok).sum())
    return h


def descriptors(g, X, D):
    """DESIGN §7 descriptors not already in geometry meta (audit m4). X = uniform sample in the union."""
    P = g.prims
    ends = np.vstack([P[:, 1:4], P[:, 4:7]])
    rad = np.concatenate([P[:, 7], P[:, 7]])
    c = X.mean(0)
    out = {
        "max_extent_from_origin_um": float((np.linalg.norm(ends, axis=1) + rad).max()),
        "radius_of_gyration_um": float(np.sqrt(((X - c) ** 2).sum(1).mean())),
        "n_overlap_junctions": int(len(g.nbr_idx) // 2),
        "n_cells": int(g.cell_id.max() + 1) if g.n_prim else 0,
        "rg_sample_n": int(X.shape[0]),
    }
    topo = str(g.meta.get("topology", ""))
    out["n_branch_points"] = int(g.meta.get("n_primary", 0) or 0) * 3 if topo.startswith("branched") else 0
    ell, Rs = g.meta.get("ell_p"), g.meta.get("R_s")
    pairs = [(float(d), float(Dl)) for d, Dl in U.TIMING_PAIRS]
    if ell:
        out["ell2_over_6D_tdiff"] = [float(ell) ** 2 / (6.0 * D * (Dl + d)) for d, Dl in pairs]
    if Rs:
        out["Rs2_over_D_delta"] = [float(Rs) ** 2 / (D * d) for d, _ in pairs]
    return out


def _meta_public(meta: dict) -> dict:
    return json.loads(json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def simulate_run(run: dict, device: str, scale: float = 1.0, log=print):
    kind = run["kind"]
    nb = int(run["n_batches"])
    n = S.expected_walkers(run["walkers_per_batch"], scale)
    D = float(run["D"])
    ts = float(run["ts_us"]) * 1e-3
    seed = int(run["seed"])
    if seed != run_seed_for(run["run_id"]):
        raise ValueError(f"{run['run_id']}: seed does not follow DESIGN §6")
    arrs = _alloc(kind, nb)
    info = {"walkers_per_batch_used": n, "ts_ms": ts, "gpu_name": _gpu_name(device), "batch_seconds": []}
    walker_steps = 0
    t_all = time.perf_counter()

    if kind == "locality_pair":
        gA, gB, region = build_geometry(run["morphology"])
        info["geometry_A"] = _meta_public(gA.meta)
        info["geometry_B"] = _meta_public(gB.meta)
        info["region"] = _meta_public(region)
        n_shared = int(gA.meta.get("locality", {}).get("n_shared", -1))
    elif kind == "lattice":
        from . import theory  # scipy needed only for the lattice calibration (INTERFACES: scipy only in theory)
        kw = run["morphology"]["kwargs"]
        R, a = float(kw["R"]), float(kw["a"])
        k_ms = float(run["k_true_s"]) * 1e-3
        kappa = k_ms * R / 3.0
        p = float(theory.p_exact(kappa, R, D, ts)) if kappa > 0 else 0.0
        info.update(R=R, a=a, kappa_um_ms=kappa, p_cross=p, k_true_s=float(run["k_true_s"]),
                    # MADI I Eq. 5 label for the transmission actually used: p sqrt(D/(6 ts)) <A/V>, <A/V> = 3/R
                    k_eq5_label_s=p * math.sqrt(D / (6.0 * ts)) * (3.0 / R) * 1e3,
                    p_eq5_inverse=float(theory.p_eq5(kappa, R, D, ts)) if kappa > 0 else 0.0,
                    vi_lattice=4.0 / 3.0 * math.pi * R ** 3 / a ** 3)
    else:
        g = build_geometry(run["morphology"])
        info["geometry"] = _meta_public(g.meta)

    for b in range(nb):
        tb = time.perf_counter()
        rng = np.random.default_rng([seed, b, 1])
        arrs["batch_seed"][b] = batch_seed(seed, b)
        arrs["n_walkers"][b] = n
        if kind == "locality_pair":
            x0, p0 = G.sample_uniform_in_region(gA, region, n, rng)
            if n_shared >= 0 and (p0 >= n_shared).any():
                raise RuntimeError("locality start outside the shared prefix")
            rA = engine.run_batch(*_geom_args(gA), x0, p0, D, ts, seed, b, device, record_tau=True)
            rB = engine.run_batch(*_geom_args(gB), x0, p0, D, ts, seed, b, device, record_tau=True)
            _fill_signal(arrs, b, signals.reduce(rA.Y), rA, "_A")
            _fill_signal(arrs, b, signals.reduce(rB.Y), rB, "_B")
            st = signals.pair_stats(rA.Y, rB.Y, rA.tau_step, ts)
            for k in ("enc_count", "diverged", "dS_powder", "absdS_powder", "dS_dir_cos", "dS_dir_sin",
                      "absdS_dir", "tau_hist"):
                arrs[k][b] = st[k]
            # tau must be identical in A and B (shared prefix, identical increments until tau)
            arrs["identity_violations"][b] = st["identity_violations"] + int((rA.tau_step != rB.tau_step).sum())
            walker_steps += 2 * n * rA.n_steps
        elif kind == "lattice":
            x0 = rng.random((n, 3)) * a
            r = engine.run_batch(None, None, None, None, None, None, x0, np.zeros(n, np.int64), D, ts, seed, b,
                                 device, mode="lattice", lattice=(R, a), p_cross=p)
            _fill_signal(arrs, b, signals.reduce(r.Y), r)
            arrs["lattice_tallies"][b] = r.lattice_tallies
            fe = np.where(r.start_inside, r.first_exit_step, -2)
            arrs["first_exit_hist"][b] = _tau_hist(fe[fe != -2], ts)
            arrs["S_powder_in0"][b] = signals.reduce(r.Y, mask=r.start_inside, want_dirs=False)["S_powder"]
            arrs["S_powder_out0"][b] = signals.reduce(r.Y, mask=~r.start_inside, want_dirs=False)["S_powder"]
            walker_steps += n * r.n_steps
        else:
            x0, p0 = G.sample_uniform_in_union(g, n, rng)
            if b == 0:
                info["descriptors"] = descriptors(g, x0, D)
            r = engine.run_batch(*_geom_args(g), x0, p0, D, ts, seed, b, device)
            _fill_signal(arrs, b, signals.reduce(r.Y), r)
            walker_steps += n * r.n_steps
        info["batch_seconds"].append(time.perf_counter() - tb)
        if log:
            log(f"{run['run_id']} batch {b + 1}/{nb} n={n} {info['batch_seconds'][-1]:.1f}s")
    info["walker_steps"] = int(walker_steps)
    info["seconds"] = time.perf_counter() - t_all
    return arrs, info
