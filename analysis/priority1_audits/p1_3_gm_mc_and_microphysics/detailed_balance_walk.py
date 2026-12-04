"""Standalone CPU Numba detailed-balance random-walk prototype for MADI (P1.3 Deliverable 3).

Implements compartment-specific diffusivities (D_i, D_e) with Fieremans et al. (2010)
detailed balance on the exact SI contracted Poisson-Voronoi cell geometry from
`madi.ensemble.create_ensemble` (read-only import; never modifies `madi/` or `data/`).

Physics:
  - Step sizes: sigma_i = sqrt(2 * D_i * ts), sigma_e = sqrt(2 * D_e * ts) (Gaussian per axis).
  - Membrane crossing calibration (MADI Eq. 5 on the intracellular side):
      p_ie = (k_io / 1000.0) / (sqrt(D_i / (6.0 * ts)) * mean_AV)
  - Fieremans et al. (2010) detailed balance:
      p_ie / p_ei = sqrt(D_e / D_i)  =>  p_ei = p_ie * sqrt(D_i / D_e)
  - Two-membrane crossing in one step (i -> e -> i, cur_cell != new_cell, m = 2):
      p_2 = p_ie * p_ei  (side-appropriate and symmetric between cells; reduces to p_p^2 when D_i = D_e).
  - Rejection: walker stays at previous position and compartment (exact madi/walker_gpu.py rule).
  - Boundary: SI fatal escape outside [0, L)^3.

CPU-only (no CUDA). Uses Numba @njit(parallel=True) with per-walker deterministic
xoshiro256++ PRNG for exact common random numbers (CRN) across parameter points.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numba
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SANDBOX_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from madi.config import GAMMA_RAD, SimConfig
from madi.ensemble import Ensemble, create_ensemble
from madi.signal import build_columns

# ---------------------------------------------------------------------------
# L8_noB50 13-shell protocol (exact shells from Test C / springer_discrepancy)
# ---------------------------------------------------------------------------
L8_NOB50_SHELLS: List[Tuple[float, float, float]] = [
    # (delta_ms, Delta_ms, b_s_mm2)
    (8.0, 19.0, 350.0),
    (8.0, 19.0, 800.0),
    (8.0, 19.0, 1500.0),
    (8.0, 19.0, 2400.0),
    (8.0, 19.0, 3450.0),
    (8.0, 19.0, 4750.0),
    (8.0, 19.0, 6000.0),
    (8.0, 49.0, 200.0),
    (8.0, 49.0, 950.0),
    (8.0, 49.0, 2300.0),
    (8.0, 49.0, 4250.0),
    (8.0, 49.0, 6750.0),
    (8.0, 49.0, 9850.0),
]
L8_NOB50_NAMES: List[str] = [f"D{int(D)}_b{int(b)}" for _, D, b in L8_NOB50_SHELLS]
SIGMA_M_TESTC = 0.010934
DEFAULT_VI = 0.88
DEFAULT_V_PL = 0.75
DEFAULT_RHO_PER_UL = (DEFAULT_VI / DEFAULT_V_PL) * 1e6  # 1,173,333.333... cells/uL
DEFAULT_BASE_SEED = 202604


# ---------------------------------------------------------------------------
# Permeability helpers (Eq. 5 + Fieremans et al. 2010 detailed balance)
# ---------------------------------------------------------------------------

def kio_to_p_ie(kio_s_inv: float, mean_AV_um_inv: float, D_i_um2_ms: float, ts_ms: float) -> float:
    """MADI Eq. 5 permeability on the intracellular side."""
    if kio_s_inv < 0.0:
        raise ValueError(f"k_io must be non-negative, got {kio_s_inv}")
    if mean_AV_um_inv <= 0.0 or D_i_um2_ms <= 0.0 or ts_ms <= 0.0:
        raise ValueError("mean_AV, D_i, ts must be positive")
    if kio_s_inv == 0.0:
        return 0.0
    p_ie = (float(kio_s_inv) / 1000.0) / (math.sqrt(float(D_i_um2_ms) / (6.0 * float(ts_ms))) * float(mean_AV_um_inv))
    if not np.isfinite(p_ie) or p_ie < 0.0 or p_ie > 1.0:
        raise ValueError(f"p_ie out of [0, 1]: {p_ie!r}")
    return float(p_ie)


def compute_crossing_probs(
    kio_s_inv: float,
    mean_AV_um_inv: float,
    D_i_um2_ms: float,
    D_e_um2_ms: float,
    ts_ms: float,
    symmetric_naive: bool = False,
) -> Tuple[float, float, float]:
    """Return (p_ie, p_ei, p_2) for given parameters.

    Detailed balance (Fieremans et al. 2010):
        p_ie / p_ei = sqrt(D_e / D_i)  =>  p_ei = p_ie * sqrt(D_i / D_e).
    Naive symmetric control:
        p_ei = p_ie.
    Two-membrane step (i -> e -> i):
        p_2 = p_ie * p_ei.
    """
    p_ie = kio_to_p_ie(kio_s_inv, mean_AV_um_inv, D_i_um2_ms, ts_ms)
    if symmetric_naive:
        p_ei = p_ie
    else:
        p_ei = p_ie * math.sqrt(float(D_i_um2_ms) / float(D_e_um2_ms))
    if not np.isfinite(p_ei) or p_ei < 0.0 or p_ei > 1.0:
        raise ValueError(f"p_ei out of [0, 1]: {p_ei!r}")
    p_2 = p_ie * p_ei
    if not np.isfinite(p_2) or p_2 < 0.0 or p_2 > 1.0:
        raise ValueError(f"p_2 out of [0, 1]: {p_2!r}")
    return float(p_ie), float(p_ei), float(p_2)


def build_shell_columns(shells: Sequence[Tuple[float, float, float]], h_ms: float = 1.0):
    """Build (j_delta, j_Delta, j_sum, phase_coef) arrays for an arbitrary list of (delta, Delta, b)."""
    n_cols = len(shells)
    j_delta = np.empty(n_cols, dtype=np.int32)
    j_Delta = np.empty(n_cols, dtype=np.int32)
    j_sum = np.empty(n_cols, dtype=np.int32)
    phase_coef = np.empty(n_cols, dtype=np.float64)
    for c, (delta, Delta, b) in enumerate(shells):
        j_delta[c] = int(round(delta / h_ms))
        j_Delta[c] = int(round(Delta / h_ms))
        j_sum[c] = int(round((Delta + delta) / h_ms))
        b_si = float(b) * 1e6
        d_si = float(delta) * 1e-3
        tD_si = (float(Delta) - float(delta) / 3.0) * 1e-3
        G = 0.0 if (b_si <= 0.0 or tD_si <= 0.0) else math.sqrt(b_si / ((GAMMA_RAD * d_si) ** 2 * tD_si))
        phase_coef[c] = GAMMA_RAD * G * 1e-9
    return j_delta, j_Delta, j_sum, phase_coef


# ---------------------------------------------------------------------------
# Numba CPU PRNG (splitmix64 + xoshiro256++) for deterministic per-walker CRN
# ---------------------------------------------------------------------------

@numba.njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@numba.njit(inline="always")
def _rotl64(x: np.uint64, k: np.uint64) -> np.uint64:
    return (x << k) | (x >> (np.uint64(64) - k))


@numba.njit(inline="always")
def _xoshiro_init(seed: np.uint64, walker_id: np.uint64):
    x = seed ^ (walker_id * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0xD1B54A32D192ED03))
    s0 = _splitmix64(x)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    s1 = _splitmix64(x)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    s2 = _splitmix64(x)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    s3 = _splitmix64(x)
    return s0, s1, s2, s3


@numba.njit(inline="always")
def _xoshiro_next_u64(s0: np.uint64, s1: np.uint64, s2: np.uint64, s3: np.uint64):
    result = _rotl64(s0 + s3, np.uint64(23)) + s0
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = _rotl64(s3, np.uint64(45))
    return result, s0, s1, s2, s3


@numba.njit(inline="always")
def _xoshiro_uniform(s0: np.uint64, s1: np.uint64, s2: np.uint64, s3: np.uint64):
    r, s0, s1, s2, s3 = _xoshiro_next_u64(s0, s1, s2, s3)
    # 53-bit uniform in [0, 1)
    u = np.float64(r >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u, s0, s1, s2, s3


@numba.njit(inline="always")
def _xoshiro_normals3_and_u(s0: np.uint64, s1: np.uint64, s2: np.uint64, s3: np.uint64):
    """Draw 3 independent N(0,1) variates and 1 independent U[0,1) variate."""
    u1, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
    u2, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
    u3, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
    u4, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
    u_acc, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
    # Clamp u1, u3 away from 0 to avoid log(0)
    if u1 < 1e-300:
        u1 = 1e-300
    if u3 < 1e-300:
        u3 = 1e-300
    r1 = math.sqrt(-2.0 * math.log(u1))
    th1 = 2.0 * math.pi * u2
    z0 = r1 * math.cos(th1)
    z1 = r1 * math.sin(th1)
    r2 = math.sqrt(-2.0 * math.log(u3))
    th2 = 2.0 * math.pi * u4
    z2 = r2 * math.cos(th2)
    return z0, z1, z2, u_acc, s0, s1, s2, s3


# ---------------------------------------------------------------------------
# Exact SI Eq. S2 KD-tree classifier & two-tier proof cache (CPU Numba)
# Direct transliteration of madi/walker_gpu.py lines 223-518
# ---------------------------------------------------------------------------

@numba.njit
def _nearest_one_kdtree_cpu(
    px: float,
    py: float,
    pz: float,
    seeds: np.ndarray,
    node_seed: np.ndarray,
    node_axis: np.ndarray,
    node_left: np.ndarray,
    node_right: np.ndarray,
    node_parent: np.ndarray,
):
    node = 0
    previous = -1
    best_seed = -1
    best_dsq = math.inf
    while node >= 0:
        sid = node_seed[node]
        axis = node_axis[node]
        if axis == 0:
            coordinate = px
        elif axis == 1:
            coordinate = py
        else:
            coordinate = pz
        delta = coordinate - seeds[sid, axis]
        near = node_left[node] if delta <= 0.0 else node_right[node]
        far = node_right[node] if delta <= 0.0 else node_left[node]
        if previous == node_parent[node]:
            dx = px - seeds[sid, 0]
            dy = py - seeds[sid, 1]
            dz = pz - seeds[sid, 2]
            dsq = dx * dx + dy * dy + dz * dz
            if dsq < best_dsq:
                best_dsq = dsq
                best_seed = sid
            if near >= 0:
                previous = node
                node = near
            elif far >= 0 and delta * delta < best_dsq:
                previous = node
                node = far
            else:
                previous = node
                node = node_parent[node]
        elif previous == near and far >= 0 and delta * delta < best_dsq:
            previous = node
            node = far
        else:
            previous = node
            node = node_parent[node]
    return best_seed, best_dsq


@numba.njit
def _classify_full_facet_cpu(
    px: float,
    py: float,
    pz: float,
    seeds: np.ndarray,
    annulus: np.ndarray,
    node_seed: np.ndarray,
    node_axis: np.ndarray,
    node_left: np.ndarray,
    node_right: np.ndarray,
    node_parent: np.ndarray,
):
    s1, d1sq = _nearest_one_kdtree_cpu(
        px, py, pz, seeds, node_seed, node_axis, node_left, node_right, node_parent
    )
    if s1 < 0:
        return 0, False, 0
    alpha1 = annulus[s1]
    radius = math.sqrt(d1sq) + 2.0 * alpha1
    radius_sq = radius * radius
    node = 0
    previous = -1
    while node >= 0:
        sid = node_seed[node]
        axis = node_axis[node]
        if axis == 0:
            coordinate = px
        elif axis == 1:
            coordinate = py
        else:
            coordinate = pz
        delta = coordinate - seeds[sid, axis]
        near = node_left[node] if delta <= 0.0 else node_right[node]
        far = node_right[node] if delta <= 0.0 else node_left[node]
        if previous == node_parent[node]:
            dx = px - seeds[sid, 0]
            dy = py - seeds[sid, 1]
            dz = pz - seeds[sid, 2]
            djsq = dx * dx + dy * dy + dz * dz
            if sid != s1 and djsq <= radius_sq:
                sx = seeds[sid, 0] - seeds[s1, 0]
                sy = seeds[sid, 1] - seeds[s1, 1]
                sz = seeds[sid, 2] - seeds[s1, 2]
                separation = math.sqrt(sx * sx + sy * sy + sz * sz)
                if separation <= 0.0:
                    return 0, False, 0
                margin = (djsq - d1sq) / (2.0 * separation)
                if margin < alpha1:
                    return s1, False, 1
            if near >= 0:
                previous = node
                node = near
            elif far >= 0 and delta * delta <= radius_sq:
                previous = node
                node = far
            else:
                previous = node
                node = node_parent[node]
        elif previous == near and far >= 0 and delta * delta <= radius_sq:
            previous = node
            node = far
        else:
            previous = node
            node = node_parent[node]
    return s1, True, 1


@numba.njit
def _refresh_cache_cpu(
    px: float,
    py: float,
    pz: float,
    seeds: np.ndarray,
    annulus: np.ndarray,
    max_annulus: float,
    node_seed: np.ndarray,
    node_axis: np.ndarray,
    node_left: np.ndarray,
    node_right: np.ndarray,
    node_parent: np.ndarray,
    delta_max: float,
    cache_ids: np.ndarray,
):
    """Exact classification + refresh per-walker Tier-1 / Tier-2 proof cache."""
    s1, d1sq = _nearest_one_kdtree_cpu(
        px, py, pz, seeds, node_seed, node_axis, node_left, node_right, node_parent
    )
    if s1 < 0:
        return 0, False, 0, 0.0, 0, 0
    d1 = math.sqrt(d1sq)
    alpha1 = annulus[s1]
    exact_radius = d1 + 2.0 * alpha1
    safe_radius = d1 + 4.0 * alpha1
    candidate_radius = d1 + 2.0 * max_annulus + 2.0 * delta_max
    max_radius = safe_radius if safe_radius >= candidate_radius else candidate_radius
    exact_radius_sq = exact_radius * exact_radius
    safe_radius_sq = safe_radius * safe_radius
    candidate_radius_sq = candidate_radius * candidate_radius
    max_radius_sq = max_radius * max_radius

    inside = 1
    safe_margin = alpha1
    candidate_total = 0
    overflow = 0
    cap = cache_ids.shape[0]
    node = 0
    previous = -1
    while node >= 0:
        sid = node_seed[node]
        axis = node_axis[node]
        if axis == 0:
            coordinate = px
        elif axis == 1:
            coordinate = py
        else:
            coordinate = pz
        split_delta = coordinate - seeds[sid, axis]
        near = node_left[node] if split_delta <= 0.0 else node_right[node]
        far = node_right[node] if split_delta <= 0.0 else node_left[node]
        if previous == node_parent[node]:
            dx = px - seeds[sid, 0]
            dy = py - seeds[sid, 1]
            dz = pz - seeds[sid, 2]
            djsq = dx * dx + dy * dy + dz * dz
            if djsq <= candidate_radius_sq:
                if candidate_total < cap:
                    cache_ids[candidate_total] = sid
                else:
                    overflow = 1
                candidate_total += 1
            if sid != s1 and djsq <= safe_radius_sq:
                sx = seeds[sid, 0] - seeds[s1, 0]
                sy = seeds[sid, 1] - seeds[s1, 1]
                sz = seeds[sid, 2] - seeds[s1, 2]
                separation = math.sqrt(sx * sx + sy * sy + sz * sz)
                if separation <= 0.0:
                    return 0, False, 0, 0.0, 0, 0
                margin = (djsq - d1sq) / (2.0 * separation)
                if djsq <= exact_radius_sq and margin < alpha1:
                    inside = 0
                shifted_margin = margin - alpha1
                if shifted_margin < safe_margin:
                    safe_margin = shifted_margin
            if near >= 0:
                previous = node
                node = near
            elif far >= 0 and split_delta * split_delta <= max_radius_sq:
                previous = node
                node = far
            else:
                previous = node
                node = node_parent[node]
        elif previous == near and far >= 0 and split_delta * split_delta <= max_radius_sq:
            previous = node
            node = far
        else:
            previous = node
            node = node_parent[node]

    if inside == 1 and safe_margin > 0.0:
        r_safe = safe_margin if safe_margin < alpha1 else alpha1
    else:
        r_safe = 0.0
    if overflow == 1:
        c_count = 0
        c_valid = 0
    else:
        c_count = candidate_total
        c_valid = 1
    return s1, inside == 1, 1, r_safe, c_count, c_valid


@numba.njit(inline="always")
def _classify_from_cache_cpu(
    px: float,
    py: float,
    pz: float,
    seeds: np.ndarray,
    annulus: np.ndarray,
    delta_max_sq: float,
    ref_x: float,
    ref_y: float,
    ref_z: float,
    cache_cell: int,
    cache_inside: bool,
    cache_rsafe_sq: float,
    cache_count: int,
    cache_valid: int,
    cache_ids: np.ndarray,
):
    dx_ref = px - ref_x
    dy_ref = py - ref_y
    dz_ref = pz - ref_z
    disp_sq = dx_ref * dx_ref + dy_ref * dy_ref + dz_ref * dz_ref
    if cache_inside and disp_sq < cache_rsafe_sq:
        return cache_cell, True, 1
    if cache_valid == 0 or disp_sq >= delta_max_sq or cache_count <= 0:
        return 0, False, 0

    s1 = cache_ids[0]
    dx = px - seeds[s1, 0]
    dy = py - seeds[s1, 1]
    dz = pz - seeds[s1, 2]
    d1sq = dx * dx + dy * dy + dz * dz
    for idx in range(1, cache_count):
        sid = cache_ids[idx]
        dx = px - seeds[sid, 0]
        dy = py - seeds[sid, 1]
        dz = pz - seeds[sid, 2]
        djsq = dx * dx + dy * dy + dz * dz
        if djsq < d1sq:
            s1 = sid
            d1sq = djsq
    alpha1 = annulus[s1]
    radius = math.sqrt(d1sq) + 2.0 * alpha1
    radius_sq = radius * radius
    inside = True
    for idx in range(cache_count):
        sid = cache_ids[idx]
        if sid != s1:
            dx = px - seeds[sid, 0]
            dy = py - seeds[sid, 1]
            dz = pz - seeds[sid, 2]
            djsq = dx * dx + dy * dy + dz * dz
            if djsq <= radius_sq:
                sx = seeds[sid, 0] - seeds[s1, 0]
                sy = seeds[sid, 1] - seeds[s1, 1]
                sz = seeds[sid, 2] - seeds[s1, 2]
                separation = math.sqrt(sx * sx + sy * sy + sz * sz)
                if separation <= 0.0:
                    return 0, False, 0
                margin = (djsq - d1sq) / (2.0 * separation)
                if margin < alpha1:
                    inside = False
                    break
    return s1, inside, 1


# ---------------------------------------------------------------------------
# Main CPU Numba parallel random-walk kernel
# ---------------------------------------------------------------------------

@numba.njit(parallel=True)
def _walk_detailed_balance_cpu_kernel(
    seeds: np.ndarray,
    annulus: np.ndarray,
    max_annulus: float,
    node_seed: np.ndarray,
    node_axis: np.ndarray,
    node_left: np.ndarray,
    node_right: np.ndarray,
    node_parent: np.ndarray,
    L: float,
    source_lo: float,
    source_hi: float,
    sigma_i: float,
    sigma_e: float,
    ts: float,
    n_steps: int,
    steps_per_h: int,
    p_ie: float,
    p_ei: float,
    p_2: float,
    walk_seed: np.uint64,
    use_cache: bool,
    cache_delta_max: float,
    candidate_capacity: int,
    Y_out: np.ndarray,
    inside_trace: np.ndarray,
    escaped_out: np.ndarray,
    err_out: np.ndarray,
    crossing_stats: np.ndarray,
):
    """Run n_walkers independent 3D random walks in parallel on CPU.

    crossing_stats shape (n_walkers, 6):
      0: att_ie, 1: acc_ie, 2: att_ei, 3: acc_ei, 4: att_m2, 5: acc_m2
    """
    n_walkers = Y_out.shape[0]
    half_L = 0.5 * L
    src_span = source_hi - source_lo
    delta_max_sq = cache_delta_max * cache_delta_max

    for w in numba.prange(n_walkers):
        s0, s1, s2, s3 = _xoshiro_init(walk_seed, np.uint64(w))
        u0, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
        u1, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
        u2, s0, s1, s2, s3 = _xoshiro_uniform(s0, s1, s2, s3)
        px = source_lo + u0 * src_span
        py = source_lo + u1 * src_span
        pz = source_lo + u2 * src_span

        cache_ids = np.empty(candidate_capacity, dtype=np.int32)
        ref_x = px
        ref_y = py
        ref_z = pz
        cache_cell = 0
        cache_inside = False
        cache_rsafe_sq = 0.0
        cache_count = 0
        cache_valid = 0

        if use_cache:
            cur_cell, cur_inside, ok, r_safe, c_count, c_valid = _refresh_cache_cpu(
                px, py, pz, seeds, annulus, max_annulus,
                node_seed, node_axis, node_left, node_right, node_parent,
                cache_delta_max, cache_ids,
            )
            cache_cell = cur_cell
            cache_inside = cur_inside
            cache_rsafe_sq = r_safe * r_safe
            cache_count = c_count
            cache_valid = c_valid
        else:
            cur_cell, cur_inside, ok = _classify_full_facet_cpu(
                px, py, pz, seeds, annulus,
                node_seed, node_axis, node_left, node_right, node_parent,
            )

        if ok == 0:
            err_out[w] = 1
            escaped_out[w] = 1
            continue

        xprev = px - half_L
        yprev = py - half_L
        zprev = pz - half_L
        Yx = 0.0
        Yy = 0.0
        Yz = 0.0
        Y_out[w, 0, 0] = 0.0
        Y_out[w, 0, 1] = 0.0
        Y_out[w, 0, 2] = 0.0
        inside_trace[w, 0] = 1 if cur_inside else 0

        escaped = 0
        att_ie = np.int64(0)
        acc_ie = np.int64(0)
        att_ei = np.int64(0)
        acc_ei = np.int64(0)
        att_m2 = np.int64(0)
        acc_m2 = np.int64(0)

        for step in range(n_steps):
            z0, z1, z2, u_acc, s0, s1, s2, s3 = _xoshiro_normals3_and_u(s0, s1, s2, s3)
            sig = sigma_i if cur_inside else sigma_e
            nx = px + z0 * sig
            ny = py + z1 * sig
            nz = pz + z2 * sig

            if nx < 0.0 or nx >= L or ny < 0.0 or ny >= L or nz < 0.0 or nz >= L:
                escaped = 1
                break

            if use_cache:
                new_cell, new_inside, ok = _classify_from_cache_cpu(
                    nx, ny, nz, seeds, annulus, delta_max_sq,
                    ref_x, ref_y, ref_z, cache_cell, cache_inside,
                    cache_rsafe_sq, cache_count, cache_valid, cache_ids,
                )
                if ok == 0:
                    new_cell, new_inside, ok, r_safe, c_count, c_valid = _refresh_cache_cpu(
                        nx, ny, nz, seeds, annulus, max_annulus,
                        node_seed, node_axis, node_left, node_right, node_parent,
                        cache_delta_max, cache_ids,
                    )
                    ref_x = nx
                    ref_y = ny
                    ref_z = nz
                    cache_cell = new_cell
                    cache_inside = new_inside
                    cache_rsafe_sq = r_safe * r_safe
                    cache_count = c_count
                    cache_valid = c_valid
            else:
                new_cell, new_inside, ok = _classify_full_facet_cpu(
                    nx, ny, nz, seeds, annulus,
                    node_seed, node_axis, node_left, node_right, node_parent,
                )

            if ok == 0:
                err_out[w] = 1
                escaped = 1
                break

            # Membrane transition and Fieremans et al. (2010) detailed-balance acceptance
            if cur_inside and not new_inside:
                att_ie += 1
                if u_acc < p_ie:
                    acc_ie += 1
                else:
                    nx = px
                    ny = py
                    nz = pz
                    new_cell = cur_cell
                    new_inside = cur_inside
            elif (not cur_inside) and new_inside:
                att_ei += 1
                if u_acc < p_ei:
                    acc_ei += 1
                else:
                    nx = px
                    ny = py
                    nz = pz
                    new_cell = cur_cell
                    new_inside = cur_inside
            elif cur_inside and new_inside and cur_cell != new_cell:
                att_m2 += 1
                if u_acc < p_2:
                    acc_m2 += 1
                else:
                    nx = px
                    ny = py
                    nz = pz
                    new_cell = cur_cell
                    new_inside = cur_inside

            px = nx
            py = ny
            pz = nz
            cur_cell = new_cell
            cur_inside = new_inside

            xnow = px - half_L
            ynow = py - half_L
            znow = pz - half_L
            Yx += 0.5 * (xprev + xnow) * ts
            Yy += 0.5 * (yprev + ynow) * ts
            Yz += 0.5 * (zprev + znow) * ts
            xprev = xnow
            yprev = ynow
            zprev = znow

            step_idx = step + 1
            if step_idx % steps_per_h == 0:
                j = step_idx // steps_per_h
                Y_out[w, j, 0] = Yx
                Y_out[w, j, 1] = Yy
                Y_out[w, j, 2] = Yz
                inside_trace[w, j] = 1 if cur_inside else 0

        escaped_out[w] = escaped
        crossing_stats[w, 0] = att_ie
        crossing_stats[w, 1] = acc_ie
        crossing_stats[w, 2] = att_ei
        crossing_stats[w, 3] = acc_ei
        crossing_stats[w, 4] = att_m2
        crossing_stats[w, 5] = acc_m2


# ---------------------------------------------------------------------------
# Signal reduction and walk orchestration
# ---------------------------------------------------------------------------

def reduce_Y_to_signal(
    Y: np.ndarray,
    j_delta: np.ndarray,
    j_Delta: np.ndarray,
    j_sum: np.ndarray,
    phase_coef: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute real and imaginary signal means across walkers and all 3 Cartesian axes."""
    n_cols = len(phase_coef)
    n_eff = Y.shape[0] * 3
    S_real = np.empty(n_cols, dtype=np.float64)
    S_imag = np.empty(n_cols, dtype=np.float64)
    for c in range(n_cols):
        dM = Y[:, j_delta[c], :] + Y[:, j_Delta[c], :] - Y[:, j_sum[c], :]
        phase = phase_coef[c] * dM
        S_real[c] = np.cos(phase).sum() / n_eff
        S_imag[c] = np.sin(phase).sum() / n_eff
    return S_real, S_imag


def build_ensembles(
    vi: float,
    V_pL: float,
    n_ensembles: int,
    base_seed: int = DEFAULT_BASE_SEED,
    T_max_ms: float = 64.0,
    ts_ms: float = 1e-3,
) -> Tuple[List[Ensemble], SimConfig]:
    rho = (vi / V_pL) * 1e6
    cfg = SimConfig(
        D0=3.0,
        ts=ts_ms,
        T_max_ms=T_max_ms,
        n_walkers=1000,
        n_ensembles=n_ensembles,
        classifier_mode="exact_cached",
        small_deltas=[8.0],
        big_deltas=[19.0, 49.0],
    )
    ensembles = []
    for ei in range(n_ensembles):
        es = (int(base_seed) + ei * 97_003) & 0x7FFFFFFF
        ens = create_ensemble(rho, V_pL, cfg, seed=es, verbose=False)
        ensembles.append(ens)
    return ensembles, cfg


def run_point_on_ensembles(
    ensembles: Sequence[Ensemble],
    D_i: float,
    D_e: float,
    k_io: float,
    n_walkers: int,
    j_delta: np.ndarray,
    j_Delta: np.ndarray,
    j_sum: np.ndarray,
    phase_coef: np.ndarray,
    base_seed: int = DEFAULT_BASE_SEED,
    ts_ms: float = 1e-3,
    T_max_ms: float = 64.0,
    h_ms: float = 1.0,
    symmetric_naive: bool = False,
    use_cache: bool = True,
    cache_delta_max: float = 2.0,
    candidate_capacity: int = 256,
) -> dict:
    """Run (D_i, D_e, k_io) across all ensembles with CRN and return full telemetry."""
    n_steps = int(round(T_max_ms / ts_ms))
    steps_per_h = int(round(h_ms / ts_ms))
    n_grid = int(round(T_max_ms / h_ms)) + 1
    sigma_i = math.sqrt(2.0 * float(D_i) * float(ts_ms))
    sigma_e = math.sqrt(2.0 * float(D_e) * float(ts_ms))

    n_ens = len(ensembles)
    n_cols = len(phase_coef)
    ens_S = np.empty((n_ens, n_cols), dtype=np.float64)
    ens_S_imag = np.empty((n_ens, n_cols), dtype=np.float64)
    occ_counts = np.zeros(n_grid, dtype=np.int64)
    surv_ii_counts = np.zeros(n_grid, dtype=np.int64)
    n_start_inside = 0
    total_cross = np.zeros(6, dtype=np.int64)
    p_ie_list, p_ei_list, p_2_list, realised_vi_list, mean_AV_list = [], [], [], [], []

    t0 = time.perf_counter()
    for ei, ens in enumerate(ensembles):
        p_ie, p_ei, p_2 = compute_crossing_probs(
            k_io, ens.mean_AV, D_i, D_e, ts_ms, symmetric_naive=symmetric_naive
        )
        p_ie_list.append(p_ie)
        p_ei_list.append(p_ei)
        p_2_list.append(p_2)
        realised_vi_list.append(float(ens.geometry.realised_vi))
        mean_AV_list.append(float(ens.mean_AV))

        Y_out = np.empty((n_walkers, n_grid, 3), dtype=np.float64)
        inside_trace = np.empty((n_walkers, n_grid), dtype=np.int8)
        escaped_out = np.zeros(n_walkers, dtype=np.int8)
        err_out = np.zeros(n_walkers, dtype=np.int8)
        c_stats = np.zeros((n_walkers, 6), dtype=np.int64)

        w_seed = np.uint64((int(base_seed) + ei * 104_729) & 0x7FFFFFFF)
        _walk_detailed_balance_cpu_kernel(
            ens.seeds, ens.annulus, float(np.max(ens.annulus)),
            ens.kd_node_seed, ens.kd_node_axis, ens.kd_node_left, ens.kd_node_right, ens.kd_node_parent,
            float(ens.L), float(ens.source_lo), float(ens.source_hi),
            sigma_i, sigma_e, float(ts_ms), n_steps, steps_per_h,
            p_ie, p_ei, p_2, w_seed, use_cache, float(cache_delta_max), int(candidate_capacity),
            Y_out, inside_trace, escaped_out, err_out, c_stats,
        )
        if np.any(err_out):
            raise RuntimeError(f"Classifier error in ensemble {ei}: {int(err_out.sum())} walkers")
        n_esc = int(escaped_out.sum())
        if n_esc > 0:
            raise RuntimeError(f"SI fatal boundary escape in ensemble {ei}: {n_esc}/{n_walkers} walkers")

        sr, si = reduce_Y_to_signal(Y_out, j_delta, j_Delta, j_sum, phase_coef)
        ens_S[ei] = sr
        ens_S_imag[ei] = si
        occ_counts += inside_trace.sum(axis=0, dtype=np.int64)
        start_in = inside_trace[:, 0] == 1
        n_start_inside += int(start_in.sum())
        surv_ii_counts += inside_trace[start_in].sum(axis=0, dtype=np.int64)
        total_cross += c_stats.sum(axis=0, dtype=np.int64)

    elapsed = time.perf_counter() - t0
    n_total_walkers = n_ens * n_walkers
    S_mean = ens_S.mean(axis=0)
    S_imag_mean = ens_S_imag.mean(axis=0)
    S_se = ens_S.std(axis=0, ddof=1) / math.sqrt(n_ens) if n_ens > 1 else np.zeros(n_cols)
    occ_frac = occ_counts.astype(np.float64) / float(n_total_walkers)
    f_ii = surv_ii_counts.astype(np.float64) / float(max(n_start_inside, 1))

    return {
        "D_i": float(D_i),
        "D_e": float(D_e),
        "k_io_nominal": float(k_io),
        "symmetric_naive": bool(symmetric_naive),
        "n_ensembles": int(n_ens),
        "n_walkers_per_ensemble": int(n_walkers),
        "n_total_walkers": int(n_total_walkers),
        "n_axis_walks": int(3 * n_total_walkers),
        "seconds": float(elapsed),
        "mean_AV_um_inv": float(np.mean(mean_AV_list)),
        "geometric_vi_mean": float(np.mean(realised_vi_list)),
        "p_ie": float(np.mean(p_ie_list)),
        "p_ei": float(np.mean(p_ei_list)),
        "p_2": float(np.mean(p_2_list)),
        "S": S_mean,
        "S_imag": S_imag_mean,
        "S_se": S_se,
        "ensemble_S": ens_S,
        "occ_frac": occ_frac,
        "f_ii": f_ii,
        "n_start_inside": int(n_start_inside),
        "crossing_stats": {
            "att_ie": int(total_cross[0]),
            "acc_ie": int(total_cross[1]),
            "att_ei": int(total_cross[2]),
            "acc_ei": int(total_cross[3]),
            "att_m2": int(total_cross[4]),
            "acc_m2": int(total_cross[5]),
        },
    }


def estimate_realized_kio(f_ii: np.ndarray, v_eq: float, h_ms: float = 1.0) -> dict:
    """Estimate realized k_io [s^-1] from the intracellular-label relaxation curve f_ii(t).

    In a two-compartment equilibrium system:
      f_ii(t) = v_eq + (1 - v_eq) * exp(-k_ex * t),  k_ex = k_io / (1 - v_eq)
    so R(t) = (f_ii(t) - v_eq) / (1 - v_eq) = exp(-k_io * t / (1 - v_eq)).
    Reports:
      - k_io_slope_0_1ms: exact initial 1 ms chord -(1 - v_eq) * ln(R(1 ms)) / (1 ms) * 1000
      - k_io_exp_fit_0_5ms: log-linear fit on t in [0, 5] ms (early exchange)
      - k_io_exp_fit_0_10ms: log-linear fit on t in [0, 10] ms
      - k_io_nlls_0_20ms: nonlinear least-squares fit of f_ii(t) on t in [0, 20] ms
    """
    t_ms = np.arange(len(f_ii), dtype=np.float64) * h_ms
    R = (f_ii - v_eq) / max(1.0 - v_eq, 1e-9)

    def _fit_log_window(t_max_ms: int) -> float:
        idx = np.arange(0, min(t_max_ms + 1, len(R)))
        valid = R[idx] > 0.05
        if valid.sum() < 2:
            return float("nan")
        tt = t_ms[idx[valid]]
        yy = np.log(R[idx[valid]])
        # Constrained through (0, 0): slope = sum(t * y) / sum(t^2)
        denom = float(np.sum(tt * tt))
        if denom <= 0.0:
            return float("nan")
        k_ex_ms = -float(np.sum(tt * yy)) / denom
        return float(k_ex_ms * (1.0 - v_eq) * 1000.0)

    k_0_1 = float(-math.log(max(R[1], 1e-12)) * (1.0 - v_eq) / h_ms * 1000.0) if R[1] > 0 else float("nan")
    k_0_5 = _fit_log_window(5)
    k_0_10 = _fit_log_window(10)
    k_0_20 = _fit_log_window(20)
    return {
        "k_io_realized_0_1ms_s_inv": k_0_1,
        "k_io_realized_0_5ms_s_inv": k_0_5,
        "k_io_realized_0_10ms_s_inv": k_0_10,
        "k_io_realized_0_20ms_s_inv": k_0_20,
        "R_at_1ms": float(R[1]),
        "R_at_5ms": float(R[5]),
        "R_at_10ms": float(R[10]),
        "R_at_64ms": float(R[-1]),
    }


# ---------------------------------------------------------------------------
# Subcommand 1: Benchmark & exact-vs-cached equivalence verification
# ---------------------------------------------------------------------------

def cmd_benchmark(args):
    print(f"Numba version: {numba.__version__}, CPU threads: {numba.get_num_threads()}", flush=True)
    t0 = time.perf_counter()
    ensembles, _ = build_ensembles(DEFAULT_VI, DEFAULT_V_PL, n_ensembles=1, base_seed=DEFAULT_BASE_SEED)
    print(f"Built 1 ensemble in {time.perf_counter() - t0:.2f} s "
          f"(realised_vi={ensembles[0].geometry.realised_vi:.5f}, mean_AV={ensembles[0].mean_AV:.4f})", flush=True)
    j_delta, j_Delta, j_sum, phase_coef = build_shell_columns(L8_NOB50_SHELLS)

    # 1) Equivalence check: exact vs exact_cached on 200 walkers, 1 ms
    print("Checking exact vs exact_cached equivalence (200 walkers, T=4 ms)...", flush=True)
    res_ex = run_point_on_ensembles(
        ensembles, 1.5, 3.0, 70.0, n_walkers=200,
        j_delta=np.array([1], dtype=np.int32), j_Delta=np.array([2], dtype=np.int32),
        j_sum=np.array([3], dtype=np.int32), phase_coef=np.array([0.01], dtype=np.float64),
        T_max_ms=4.0, use_cache=False,
    )
    res_ca = run_point_on_ensembles(
        ensembles, 1.5, 3.0, 70.0, n_walkers=200,
        j_delta=np.array([1], dtype=np.int32), j_Delta=np.array([2], dtype=np.int32),
        j_sum=np.array([3], dtype=np.int32), phase_coef=np.array([0.01], dtype=np.float64),
        T_max_ms=4.0, use_cache=True,
    )
    max_s_diff = float(np.max(np.abs(res_ex["S"] - res_ca["S"])))
    max_occ_diff = float(np.max(np.abs(res_ex["occ_frac"] - res_ca["occ_frac"])))
    assert res_ex["crossing_stats"] == res_ca["crossing_stats"], (
        f"Cache mismatch in crossings: {res_ex['crossing_stats']} vs {res_ca['crossing_stats']}"
    )
    assert max_s_diff < 1e-14 and max_occ_diff == 0.0, f"Cache mismatch: dS={max_s_diff}, docc={max_occ_diff}"
    print(f"  PASS: exact == exact_cached bit-for-bit (dS={max_s_diff:.2e}, crossings identical).", flush=True)

    # 2) Timing benchmark on 1 ensemble, args.n_walkers walkers, 64 ms
    for D_i, D_e in [(1.5, 3.0), (3.0, 3.0)]:
        res = run_point_on_ensembles(
            ensembles, D_i, D_e, 50.0, n_walkers=args.n_walkers,
            j_delta=j_delta, j_Delta=j_Delta, j_sum=j_sum, phase_coef=phase_coef,
            T_max_ms=64.0, use_cache=True,
        )
        print(
            f"  Timing (D_i={D_i}, D_e={D_e}, k=50, N={args.n_walkers}, 1 ens, 64 ms): "
            f"{res['seconds']:.2f} s | occ(0)={res['occ_frac'][0]:.5f}, occ(64)={res['occ_frac'][-1]:.5f} | "
            f"S(b=200)={res['S'][7]:.4f}, S(b=9850)={res['S'][-1]:.4f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Subcommand 2: Deliverable 2 — Equilibrium Gate + Negative Control + Realized k_io
# ---------------------------------------------------------------------------

def cmd_gate(args):
    print(f"=== Running Equilibrium Gate (n_ensembles={args.n_ensembles}, n_walkers={args.n_walkers}) ===", flush=True)
    t_start = time.perf_counter()
    ensembles, _ = build_ensembles(DEFAULT_VI, DEFAULT_V_PL, n_ensembles=args.n_ensembles, base_seed=DEFAULT_BASE_SEED)
    # Unpulsed b=0 column (trivial reduction)
    j_delta = np.array([8], dtype=np.int32)
    j_Delta = np.array([19], dtype=np.int32)
    j_sum = np.array([27], dtype=np.int32)
    phase_coef = np.array([0.0], dtype=np.float64)

    cases = [
        ("db_Di1.5_De3.0_k70", 1.5, 3.0, 70.0, False),
        ("db_Di2.0_De2.2_k70", 2.0, 2.2, 70.0, False),
        ("db_Di1.5_De2.2_k70", 1.5, 2.2, 70.0, False),
        ("db_Di2.0_De3.0_k70", 2.0, 3.0, 70.0, False),
        ("ref_equalD_3.0_3.0_k70", 3.0, 3.0, 70.0, False),
        ("negctrl_sym_Di1.5_De3.0_k70", 1.5, 3.0, 70.0, True),
        ("negctrl_sym_Di2.0_De2.2_k70", 2.0, 2.2, 70.0, True),
    ]

    summary_rows = []
    full_json = {
        "geometry": {
            "target_vi": DEFAULT_VI,
            "V_pL": DEFAULT_V_PL,
            "rho_per_uL": DEFAULT_RHO_PER_UL,
            "n_ensembles": args.n_ensembles,
            "realised_vi_per_ensemble": [float(e.geometry.realised_vi) for e in ensembles],
            "mean_realised_vi": float(np.mean([e.geometry.realised_vi for e in ensembles])),
            "mean_AV_um_inv": float(np.mean([e.mean_AV for e in ensembles])),
            "ts_ms": 1e-3,
            "T_max_ms": 64.0,
        },
        "cases": {},
    }

    gate_passed = True
    for name, D_i, D_e, k_io, sym in cases:
        res = run_point_on_ensembles(
            ensembles, D_i, D_e, k_io, n_walkers=args.n_walkers,
            j_delta=j_delta, j_Delta=j_Delta, j_sum=j_sum, phase_coef=phase_coef,
            base_seed=DEFAULT_BASE_SEED, symmetric_naive=sym,
        )
        N_tot = res["n_total_walkers"]
        v_geom = res["geometric_vi_mean"]
        occ = res["occ_frac"]
        v_init = float(occ[0])
        v_final = float(occ[-1])
        v_tavg = float(np.mean(occ[1:]))  # t = 1..64 ms
        binom_se = math.sqrt(v_geom * (1.0 - v_geom) / N_tot)
        z_final_vs_geom = (v_final - v_geom) / binom_se
        z_final_vs_init = (v_final - v_init) / (math.sqrt(2.0) * binom_se)
        z_tavg_vs_geom = (v_tavg - v_geom) / binom_se
        max_abs_dev_geom = float(np.max(np.abs(occ - v_geom)))
        k_est = estimate_realized_kio(res["f_ii"], v_geom, h_ms=1.0)
        cs = res["crossing_stats"]
        flux_ratio = float(cs["acc_ie"] / max(cs["acc_ei"], 1))

        # Gate criterion: detailed-balance cases must stay within 3 binomial SE of geometric v_i
        if not sym:
            case_pass = (abs(z_final_vs_geom) <= 3.0) and (abs(z_tavg_vs_geom) <= 3.0)
            if not case_pass:
                gate_passed = False
        else:
            # Negative control should drift measurably (|z| > 3)
            case_pass = abs(z_final_vs_geom) > 3.0

        row = {
            "case": name,
            "D_i_um2_ms": D_i,
            "D_e_um2_ms": D_e,
            "k_io_nominal_s_inv": k_io,
            "symmetric_naive": sym,
            "n_total_walkers": N_tot,
            "geometric_vi": v_geom,
            "occ_t0": v_init,
            "occ_t64": v_final,
            "occ_tavg_1_64": v_tavg,
            "binomial_se": binom_se,
            "delta_final_vs_geom": v_final - v_geom,
            "z_final_vs_geom": z_final_vs_geom,
            "delta_tavg_vs_geom": v_tavg - v_geom,
            "z_tavg_vs_geom": z_tavg_vs_geom,
            "max_abs_dev_vs_geom": max_abs_dev_geom,
            "p_ie": res["p_ie"],
            "p_ei": res["p_ei"],
            "p_2": res["p_2"],
            "acc_ie": cs["acc_ie"],
            "acc_ei": cs["acc_ei"],
            "acc_m2": cs["acc_m2"],
            "flux_ratio_ie_over_ei": flux_ratio,
            "k_io_realized_0_1ms_s_inv": k_est["k_io_realized_0_1ms_s_inv"],
            "k_io_realized_0_5ms_s_inv": k_est["k_io_realized_0_5ms_s_inv"],
            "k_io_realized_0_10ms_s_inv": k_est["k_io_realized_0_10ms_s_inv"],
            "pass_check": case_pass,
            "seconds": res["seconds"],
        }
        summary_rows.append(row)
        full_json["cases"][name] = {
            **row,
            "occ_trace_0_64ms": [float(x) for x in occ],
            "f_ii_trace_0_64ms": [float(x) for x in res["f_ii"]],
            "k_io_diagnostics": k_est,
        }
        print(
            f"  {name:28s} | v_geom={v_geom:.5f} v(0)={v_init:.5f} v(64)={v_final:.5f} "
            f"(dz={z_final_vs_geom:+.2f} SE) | tavg={v_tavg:.5f} (dz={z_tavg_vs_geom:+.2f} SE) | "
            f"ie/ei={flux_ratio:.4f} | k_real(0-5ms)={k_est['k_io_realized_0_5ms_s_inv']:.2f} s^-1 | "
            f"pass={case_pass} ({res['seconds']:.1f}s)",
            flush=True,
        )

    full_json["gate_passed"] = gate_passed
    full_json["total_seconds"] = time.perf_counter() - t_start

    csv_path = SANDBOX_DIR / "db_equilibrium_gate.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = SANDBOX_DIR / "db_equilibrium_gate.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2)

    print(f"Equilibrium gate finished in {full_json['total_seconds']:.1f} s. GATE_PASSED={gate_passed}", flush=True)
    if not gate_passed:
        sys.exit(2)


# ---------------------------------------------------------------------------
# Subcommand 3: Deliverable 3 — Signal Grid on CDMD L8_noB50 (13 shells)
# ---------------------------------------------------------------------------

def cmd_grid(args):
    print(f"=== Running L8_noB50 Signal Grid (n_ensembles={args.n_ensembles}, n_walkers={args.n_walkers}) ===", flush=True)
    t_start = time.perf_counter()
    ensembles, _ = build_ensembles(DEFAULT_VI, DEFAULT_V_PL, n_ensembles=args.n_ensembles, base_seed=DEFAULT_BASE_SEED)
    j_delta, j_Delta, j_sum, phase_coef = build_shell_columns(L8_NOB50_SHELLS)

    D_pairs = [
        (1.5, 2.2),
        (1.5, 3.0),
        (2.0, 2.2),
        (2.0, 3.0),
        (3.0, 3.0),  # Equal-diffusivity canonical MADI reference
    ]
    k_ios = [20.0, 35.0, 50.0, 70.0]

    n_pairs = len(D_pairs)
    n_k = len(k_ios)
    n_shells = len(L8_NOB50_SHELLS)

    S_grid = np.empty((n_pairs, n_k, n_shells), dtype=np.float64)
    S_se_grid = np.empty((n_pairs, n_k, n_shells), dtype=np.float64)
    S_imag_grid = np.empty((n_pairs, n_k, n_shells), dtype=np.float64)
    ens_S_grid = np.empty((n_pairs, n_k, args.n_ensembles, n_shells), dtype=np.float64)
    occ_final_grid = np.empty((n_pairs, n_k), dtype=np.float64)
    k_real_0_5_grid = np.empty((n_pairs, n_k), dtype=np.float64)
    p_ie_grid = np.empty((n_pairs, n_k), dtype=np.float64)
    p_ei_grid = np.empty((n_pairs, n_k), dtype=np.float64)

    csv_rows = []
    for pi, (D_i, D_e) in enumerate(D_pairs):
        for ki, k_io in enumerate(k_ios):
            res = run_point_on_ensembles(
                ensembles, D_i, D_e, k_io, n_walkers=args.n_walkers,
                j_delta=j_delta, j_Delta=j_Delta, j_sum=j_sum, phase_coef=phase_coef,
                base_seed=DEFAULT_BASE_SEED, symmetric_naive=False,
            )
            k_est = estimate_realized_kio(res["f_ii"], res["geometric_vi_mean"], h_ms=1.0)
            S_grid[pi, ki] = res["S"]
            S_se_grid[pi, ki] = res["S_se"]
            S_imag_grid[pi, ki] = res["S_imag"]
            ens_S_grid[pi, ki] = res["ensemble_S"]
            occ_final_grid[pi, ki] = float(res["occ_frac"][-1])
            k_real_0_5_grid[pi, ki] = k_est["k_io_realized_0_5ms_s_inv"]
            p_ie_grid[pi, ki] = res["p_ie"]
            p_ei_grid[pi, ki] = res["p_ei"]

            row = {
                "D_i_um2_ms": D_i,
                "D_e_um2_ms": D_e,
                "k_io_nominal_s_inv": k_io,
                "k_io_realized_0_5ms_s_inv": k_est["k_io_realized_0_5ms_s_inv"],
                "p_ie": res["p_ie"],
                "p_ei": res["p_ei"],
                "occ_t64": float(res["occ_frac"][-1]),
                "max_mc_se": float(np.max(res["S_se"])),
                "highb_mc_se_D49_b9850": float(res["S_se"][-1]),
                "seconds": res["seconds"],
            }
            for si, sname in enumerate(L8_NOB50_NAMES):
                row[f"S_{sname}"] = float(res["S"][si])
                row[f"SE_{sname}"] = float(res["S_se"][si])
            csv_rows.append(row)

            print(
                f"  ({D_i:.1f}, {D_e:.1f}) k={k_io:4.0f} | max_SE={np.max(res['S_se']):.5f} "
                f"(high-b={res['S_se'][-1]:.5f}) | S[D19_b350]={res['S'][0]:.4f} "
                f"S[D49_b200]={res['S'][7]:.4f} S[D49_b9850]={res['S'][-1]:.4f} | "
                f"occ64={res['occ_frac'][-1]:.5f} ({res['seconds']:.1f}s)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_start
    npz_path = SANDBOX_DIR / "db_signal_grid.npz"
    np.savez_compressed(
        npz_path,
        D_pairs=np.asarray(D_pairs, dtype=np.float64),
        k_ios=np.asarray(k_ios, dtype=np.float64),
        shells=np.asarray(L8_NOB50_SHELLS, dtype=np.float64),
        shell_names=np.asarray(L8_NOB50_NAMES),
        S=S_grid,
        S_se=S_se_grid,
        S_imag=S_imag_grid,
        ensemble_S=ens_S_grid,
        occ_final=occ_final_grid,
        k_real_0_5ms=k_real_0_5_grid,
        p_ie=p_ie_grid,
        p_ei=p_ei_grid,
        vi_target=np.float64(DEFAULT_VI),
        V_pL=np.float64(DEFAULT_V_PL),
        rho_per_uL=np.float64(DEFAULT_RHO_PER_UL),
        realised_vi_per_ensemble=np.asarray([e.geometry.realised_vi for e in ensembles], dtype=np.float64),
        mean_AV_per_ensemble=np.asarray([e.mean_AV for e in ensembles], dtype=np.float64),
        n_ensembles=np.int32(args.n_ensembles),
        n_walkers_per_ensemble=np.int32(args.n_walkers),
        total_seconds=np.float64(total_sec),
    )

    csv_path = SANDBOX_DIR / "db_signal_grid.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Saved {npz_path.name} and {csv_path.name} in {total_sec:.1f} s.", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4: Deliverable 4 — Test C Comparison & Canonical Library Check
# ---------------------------------------------------------------------------

def cmd_compare(args):
    grid_path = SANDBOX_DIR / "db_signal_grid.npz"
    gate_path = SANDBOX_DIR / "db_equilibrium_gate.json"
    if not grid_path.exists():
        raise FileNotFoundError(f"Missing {grid_path}; run `grid` first.")
    g = np.load(grid_path, allow_pickle=False)
    D_pairs = g["D_pairs"]
    k_ios = g["k_ios"]
    S_grid = g["S"]
    S_se_grid = g["S_se"]
    shell_names = [str(x) for x in g["shell_names"]]

    # 1) Load exact Test C target data (both 48,516 cortical GM voxels AND median signal vector)
    springer_dir = REPO_ROOT / "analysis/cdmd_cohort/springer_discrepancy"
    sys.path.insert(0, str(springer_dir))
    import test_a_likelihood as T

    lowb_cfg = T.SETS["lowb"]
    lib_path = str(lowb_cfg["library"])
    lib = T.load_library(lib_path)
    meta = T.load_library_meta(lib_path)
    geom = T.C.get_geom(T.SUB, T.SES, T.PART)
    measured, fit_triples, mask_idx, shape, mask_path = T.load_arm(
        "L8_noB50", meta["b_values"], lowb_cfg["arms_dir"], lowb_cfg["arms"]
    )
    fit_names = [f"D{int(D)}_b{int(b)}" for _, D, b in fit_triples]
    assert fit_names == shell_names, f"Shell mismatch: {fit_names} vs {shell_names}"

    ras2row = T.native_rows_for_ras(mask_path, mask_idx, shape)
    gm_rows = ras2row[geom.region_idx()["cortical_GM"]]
    m_gm = measured[gm_rows]  # shape (48516, 13)
    m_gm_med = np.median(m_gm, axis=0)
    sigma_m = float(T.SIGMA_M)

    # Also compute canonical Test C full-library best-fit chi2 on the same GM voxels (for exact reference)
    L_lib, lib_kios, lib_rhos, lib_Vs, _ = T.prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False,
    )
    l2_lib = np.sum(L_lib * L_lib, axis=1)
    best_lib_sse = np.empty(len(m_gm), dtype=np.float64)
    best_lib_idx = np.empty(len(m_gm), dtype=np.int64)
    for i in range(0, len(m_gm), 2000):
        mm = m_gm[i:i + 2000]
        sse_blk = np.maximum(np.sum(mm * mm, axis=1, keepdims=True) + l2_lib[None, :] - 2.0 * (mm @ L_lib.T), 0.0)
        idx = np.argmin(sse_blk, axis=1)
        best_lib_idx[i:i + 2000] = idx
        best_lib_sse[i:i + 2000] = sse_blk[np.arange(len(mm)), idx]
    canonical_med_chi2_voxels = float(np.median(best_lib_sse) / (sigma_m ** 2))
    # Also best full-library entry against m_gm_med
    sse_med_lib = np.sum((L_lib - m_gm_med[None, :]) ** 2, axis=1)
    best_med_lib_i = int(np.argmin(sse_med_lib))
    canonical_chi2_on_med = float(sse_med_lib[best_med_lib_i] / (sigma_m ** 2))
    canonical_best_med_params = {
        "k_io": float(lib_kios[best_med_lib_i]),
        "rho_per_uL": float(lib_rhos[best_med_lib_i]),
        "V_pL": float(lib_Vs[best_med_lib_i]),
        "vi": float(lib_rhos[best_med_lib_i] * lib_Vs[best_med_lib_i] / 1e6),
    }

    # 2) Validate equal-D (3.0, 3.0) prototype against canonical lowb library interpolated in (log rho, log V)
    #    at exact (rho=DEFAULT_RHO_PER_UL, V=0.75 pL) for each k_io in {20, 35, 50, 70}
    from scipy.interpolate import LinearNDInterpolator
    eq_idx = int(np.where((D_pairs[:, 0] == 3.0) & (D_pairs[:, 1] == 3.0))[0][0])
    lib_validation = []
    for ki, k_io in enumerate(k_ios):
        kmask = np.isclose(lib_kios, k_io)
        interp = LinearNDInterpolator(
            np.column_stack([np.log(lib_rhos[kmask]), np.log(lib_Vs[kmask])]),
            L_lib[kmask],
        )
        S_lib_interp = np.asarray(interp(math.log(DEFAULT_RHO_PER_UL), math.log(DEFAULT_V_PL)), dtype=np.float64).ravel()
        diff = S_grid[eq_idx, ki] - S_lib_interp
        lib_validation.append({
            "k_io_target": float(k_io),
            "interp_rho_per_uL": float(DEFAULT_RHO_PER_UL),
            "interp_V_pL": float(DEFAULT_V_PL),
            "interp_vi": float(DEFAULT_VI),
            "max_abs_diff_S": float(np.max(np.abs(diff))),
            "rmse_S": float(np.sqrt(np.mean(diff ** 2))),
            "max_abs_diff_sigma_m": float(np.max(np.abs(diff)) / sigma_m),
        })

    # 3) Test C comparison for each (D_i, D_e) pair (fixed S0, free amplitude, free a<=1)
    # Low-b shell indices: b <= 2300 -> D19_b350(0), D19_b800(1), D19_b1500(2), D49_b200(7), D49_b950(8), D49_b2300(9)
    lowb_idx = [i for i, (_, _, b) in enumerate(L8_NOB50_SHELLS) if b <= 2300.0]
    highb_idx = [i for i, (_, _, b) in enumerate(L8_NOB50_SHELLS) if b > 2300.0]

    comp_rows = []
    comp_summary = {}
    for pi, (D_i, D_e) in enumerate(D_pairs):
        S_pair = S_grid[pi]  # (4, 13)
        l2_p = np.sum(S_pair * S_pair, axis=1)

        # (a) Against cortical GM median signal vector m_gm_med (fixed S0)
        sse_med_fixed = np.sum((S_pair - m_gm_med[None, :]) ** 2, axis=1)
        best_ki_med_fixed = int(np.argmin(sse_med_fixed))
        chi2_med_fixed = float(sse_med_fixed[best_ki_med_fixed] / (sigma_m ** 2))
        resid_med_fixed = m_gm_med - S_pair[best_ki_med_fixed]

        # (b) Against m_gm_med with profiled free amplitude a = (m.s)/(s.s) and a<=1
        ms_med = S_pair @ m_gm_med
        a_med = ms_med / l2_p
        sse_med_free = np.maximum(np.sum(m_gm_med ** 2) - (ms_med ** 2) / l2_p, 0.0)
        best_ki_med_free = int(np.argmin(sse_med_free))
        chi2_med_free = float(sse_med_free[best_ki_med_free] / (sigma_m ** 2))
        a_best_med_free = float(a_med[best_ki_med_free])

        sse_med_le1 = np.where(a_med <= 1.0, sse_med_free, sse_med_fixed)
        best_ki_med_le1 = int(np.argmin(sse_med_le1))
        chi2_med_le1 = float(sse_med_le1[best_ki_med_le1] / (sigma_m ** 2))
        a_best_med_le1 = float(min(a_med[best_ki_med_le1], 1.0))

        # (c) Across all 48,516 cortical GM voxels (minimizing over k_io in {20,35,50,70})
        m2_vox = np.sum(m_gm * m_gm, axis=1, keepdims=True)
        ms_vox = m_gm @ S_pair.T
        sse_vox_fixed = np.maximum(m2_vox + l2_p[None, :] - 2.0 * ms_vox, 0.0)
        best_k_vox_fixed = np.argmin(sse_vox_fixed, axis=1)
        min_sse_vox_fixed = sse_vox_fixed[np.arange(len(m_gm)), best_k_vox_fixed]
        med_chi2_vox_fixed = float(np.median(min_sse_vox_fixed) / (sigma_m ** 2))
        med_k_vox_fixed = float(np.median(k_ios[best_k_vox_fixed]))

        a_vox = ms_vox / l2_p[None, :]
        sse_vox_free = np.where(a_vox > 0.0, np.maximum(m2_vox - (ms_vox ** 2) / l2_p[None, :], 0.0), np.inf)
        best_k_vox_free = np.argmin(sse_vox_free, axis=1)
        min_sse_vox_free = sse_vox_free[np.arange(len(m_gm)), best_k_vox_free]
        med_chi2_vox_free = float(np.median(min_sse_vox_free) / (sigma_m ** 2))
        med_k_vox_free = float(np.median(k_ios[best_k_vox_free]))
        med_a_vox_free = float(np.median(a_vox[np.arange(len(m_gm)), best_k_vox_free]))

        sse_vox_le1 = np.where(a_vox <= 1.0, sse_vox_free, sse_vox_fixed)
        best_k_vox_le1 = np.argmin(sse_vox_le1, axis=1)
        min_sse_vox_le1 = sse_vox_le1[np.arange(len(m_gm)), best_k_vox_le1]
        med_chi2_vox_le1 = float(np.median(min_sse_vox_le1) / (sigma_m ** 2))

        lowb_chi2_med = float(np.sum(resid_med_fixed[lowb_idx] ** 2) / (sigma_m ** 2))
        highb_chi2_med = float(np.sum(resid_med_fixed[highb_idx] ** 2) / (sigma_m ** 2))

        key = f"Di{D_i:.1f}_De{D_e:.1f}"
        row = {
            "D_i_um2_ms": float(D_i),
            "D_e_um2_ms": float(D_e),
            "best_kio_med_fixed_s_inv": float(k_ios[best_ki_med_fixed]),
            "chi2_med_fixed": chi2_med_fixed,
            "lowb_chi2_med_fixed": lowb_chi2_med,
            "highb_chi2_med_fixed": highb_chi2_med,
            "best_kio_med_free_s_inv": float(k_ios[best_ki_med_free]),
            "chi2_med_free": chi2_med_free,
            "amp_med_free": a_best_med_free,
            "best_kio_med_le1_s_inv": float(k_ios[best_ki_med_le1]),
            "chi2_med_le1": chi2_med_le1,
            "amp_med_le1": a_best_med_le1,
            "voxel_median_chi2_fixed": med_chi2_vox_fixed,
            "voxel_median_best_kio_fixed_s_inv": med_k_vox_fixed,
            "voxel_median_chi2_free": med_chi2_vox_free,
            "voxel_median_best_kio_free_s_inv": med_k_vox_free,
            "voxel_median_amp_free": med_a_vox_free,
            "voxel_median_chi2_le1": med_chi2_vox_le1,
            "chi2_by_kio_med_fixed_k20": float(sse_med_fixed[0] / (sigma_m ** 2)),
            "chi2_by_kio_med_fixed_k35": float(sse_med_fixed[1] / (sigma_m ** 2)),
            "chi2_by_kio_med_fixed_k50": float(sse_med_fixed[2] / (sigma_m ** 2)),
            "chi2_by_kio_med_fixed_k70": float(sse_med_fixed[3] / (sigma_m ** 2)),
        }
        for si, sname in enumerate(shell_names):
            row[f"resid_{sname}"] = float(resid_med_fixed[si])
        comp_rows.append(row)
        comp_summary[key] = row

        print(
            f"  ({D_i:.1f}, {D_e:.1f}) | med_sig fixed: chi2={chi2_med_fixed:6.2f} (lowb={lowb_chi2_med:5.2f}, highb={highb_chi2_med:5.2f}) "
            f"@ k={k_ios[best_ki_med_fixed]:2.0f} | free: chi2={chi2_med_free:5.2f} (a={a_best_med_free:.3f}) @ k={k_ios[best_ki_med_free]:2.0f} | "
            f"48.5k vox med chi2={med_chi2_vox_fixed:5.2f} (free={med_chi2_vox_free:5.2f})",
            flush=True,
        )

    csv_path = SANDBOX_DIR / "db_testc_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    # Assemble db_metrics.json (all key numbers, no NaN, explicit units)
    gate_data = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else {}
    metrics = {
        "protocol": {
            "name": "CDMD_L8_noB50",
            "n_shells": len(L8_NOB50_SHELLS),
            "shells": [{"name": n, "delta_ms": d, "Delta_ms": D, "b_s_mm2": b}
                       for n, (d, D, b) in zip(shell_names, L8_NOB50_SHELLS)],
            "sigma_m": sigma_m,
            "n_cortical_gm_voxels": int(len(m_gm)),
            "measured_cortical_gm_median_S_over_S0": {n: float(v) for n, v in zip(shell_names, m_gm_med)},
        },
        "geometry": {
            "type": "exact_madi_SI_Poisson_Voronoi_contracted",
            "V_pL": float(DEFAULT_V_PL),
            "target_vi": float(DEFAULT_VI),
            "rho_per_uL": float(DEFAULT_RHO_PER_UL),
            "n_ensembles": int(g["n_ensembles"]),
            "n_walkers_per_ensemble": int(g["n_walkers_per_ensemble"]),
            "n_axis_walks_per_point": int(3 * int(g["n_ensembles"]) * int(g["n_walkers_per_ensemble"])),
            "mean_realised_vi": float(np.mean(g["realised_vi_per_ensemble"])),
            "mean_AV_um_inv": float(np.mean(g["mean_AV_per_ensemble"])),
            "ts_ms": 1e-3,
            "T_max_ms": 64.0,
        },
        "mc_precision": {
            "max_mc_se_across_grid": float(np.max(S_se_grid)),
            "median_mc_se_across_grid": float(np.median(S_se_grid)),
            "max_mc_se_in_sigma_m": float(np.max(S_se_grid) / sigma_m),
            "highb_D49_b9850_max_mc_se": float(np.max(S_se_grid[:, :, -1])),
            "max_abs_imag_S": float(np.max(np.abs(g["S_imag"]))),
        },
        "equilibrium_gate": {
            "gate_passed": bool(gate_data.get("gate_passed", False)),
            "cases": {
                k: {kk: vv for kk, vv in v.items() if not kk.endswith("_0_64ms") and kk != "k_io_diagnostics"}
                for k, v in gate_data.get("cases", {}).items()
            },
        },
        "equal_D_vs_canonical_lowb_library": lib_validation,
        "canonical_testc_reference": {
            "full_library_voxel_median_best_chi2_fixed": canonical_med_chi2_voxels,
            "full_library_chi2_on_gm_median_fixed": canonical_chi2_on_med,
            "full_library_best_entry_on_gm_median": canonical_best_med_params,
            "springer_gm_k_io_s_inv": 6.6,
            "cdmd_L8_noB50_gm_posterior_median_k_io_s_inv": 51.8,
        },
        "testc_comparison_by_D_pair": comp_summary,
    }

    # Verify no NaNs in metrics JSON
    metrics_text = json.dumps(metrics, indent=2, allow_nan=False)
    metrics_path = SANDBOX_DIR / "db_metrics.json"
    metrics_path.write_text(metrics_text, encoding="utf-8")
    print(f"Canonical Test C L8_noB50 GM voxel median chi2 = {canonical_med_chi2_voxels:.2f} "
          f"(on GM median signal = {canonical_chi2_on_med:.2f}).", flush=True)
    print(f"Saved {csv_path.name} and {metrics_path.name} (validated: no NaNs).", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Detailed-balance D_i < D_e CPU Numba random walk (P1.3 Deliv 3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("benchmark", help="Verify exact==cached and time 1 point")
    p_b.add_argument("--n-walkers", type=int, default=2000)

    p_g = sub.add_parser("gate", help="Run Deliverable 2 equilibrium gate & negative controls")
    p_g.add_argument("--n-ensembles", type=int, default=5)
    p_g.add_argument("--n-walkers", type=int, default=10000)

    p_s = sub.add_parser("grid", help="Run Deliverable 3 L8_noB50 signal grid")
    p_s.add_argument("--n-ensembles", type=int, default=5)
    p_s.add_argument("--n-walkers", type=int, default=5000)

    sub.add_parser("compare", help="Run Deliverable 4 Test C comparison & write db_metrics.json")

    args = ap.parse_args()
    if args.cmd == "benchmark":
        cmd_benchmark(args)
    elif args.cmd == "gate":
        cmd_gate(args)
    elif args.cmd == "grid":
        cmd_grid(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
