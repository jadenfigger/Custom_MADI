"""A-optimal exact-N protocol design at fixed delta (opt-in mode; core.py untouched).

Model (all in units of S0, parameters theta = (ln rho, ln V, k_io)):

  * N distinct (b, Delta) columns, delta fixed, each acquired once, no b=0 column.
  * Shared TE(P) = max_i(Delta_i) + delta + TE_offset_after_delta (10 ms).
  * sigma(TE) = exp((TE - TE_ref)/T2)/SNR_ref.
  * y_i = S_i/S0ref_i with its own b0 reference averaged over 4 acquisitions at
    the same TE; first-order propagation with independent references:
        Var_i = sigma(TE)^2 (1 + f_i(theta)^2/4).
  * S0 is not a parameter: fixed-S0 FIM,
        F(theta,P) = sum_{i in P} w_i (J_i J_i^T - diag Var(J_i)) / Var_i,
    w_i = 1 and a hard mask f_i >= rician_min*sigma (noise_floor = hard_rician_mask), or
    w_i = a_i^2 = f_i^2/(f_i^2 + 2 sigma^2) (noise_floor = magnitude_smooth, rician_min = 0): the
    expected magnitude is m = sqrt(f^2 + 2 sigma^2), dm/dtheta = a J with a = f/m, and the MC
    debias scales by a^2 (same scaled derivative).
  * L(P) = sum over Theta of tr(F^-1) (native units); +inf if ANY node of Theta
    is non-finite / non-PD under the framework criteria (core.diagnostics).

The per-column quantity G_c = (J J^T - debias)/(1 + f^2/4) and f_c are precomputed
once; F = sum_c mask_c(TE) G_c / sigma(TE)^2.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
from numba import njit, prange

from .core import PARAMS, REPO, diagnostics
from madi.fisher_crlb import gradient_strength_t_per_m, nondimensionalized_fisher, pack_fisher


# ---------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------

def check_noise(noise):
    for key in ("SNR_ref", "TE_ref_s", "T2_s", "TE_offset_after_delta_s", "b0_reference_averages"):
        if key not in noise or not np.isfinite(noise[key]):
            raise ValueError(f"noise.{key} must be finite")
    if noise["T2_s"] != 0.040:
        raise ValueError("This workflow requires T2_s=0.040")
    if noise["SNR_ref"] <= 0 or noise["TE_offset_after_delta_s"] < 0 or noise["b0_reference_averages"] <= 0:
        raise ValueError("SNR_ref>0, TE offset >= 0 and b0_reference_averages>0 required")


def te_sigma(max_Delta_ms, delta_ms, noise):
    """TE = (max Delta + delta)/1000 + offset_after_delta;  sigma = exp((TE-TE_ref)/T2)/SNR_ref."""
    te = (float(max_Delta_ms) + float(delta_ms)) / 1000.0 + noise["TE_offset_after_delta_s"]
    return te, math.exp((te - noise["TE_ref_s"]) / noise["T2_s"]) / noise["SNR_ref"]


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

@njit(parallel=True)
def _node_pass(G, f, kref, cols, inv_s2, thr, two_s2, smooth, obj, rtol, F_out, status, trace):
    """G is (column, node, 6), f is (column, node).  Per node: weighted sum of G over `cols`, the
    framework PD test and the trace of F^-1.  Node blocks stream contiguous G[col, block, :] slabs.

    status: 0 invalid, 1 valid, 2 valid by minors but the scaled-eigenvalue test is borderline
    (resolved exactly by the caller with eigvalsh).
    """
    n = G.shape[1]
    B = 256
    nblocks = (n + B - 1) // B
    for blk in prange(nblocks):
        lo = blk * B
        hi = min(n, lo + B)
        acc = np.zeros((hi - lo, 6))
        for k in range(cols.shape[0]):
            cc = cols[k]
            for i in range(lo, hi):
                fv = f[cc, i]
                if fv >= thr:
                    w = 1.0
                    if smooth:   # a^2 = f^2/(f^2 + 2 sigma^2): magnitude noise-floor information attenuation
                        w = fv * fv / (fv * fv + two_s2)
                    for q in range(6):
                        acc[i - lo, q] += w * G[cc, i, q]
        for i in range(lo, hi):
            a = acc[i - lo, 0] * inv_s2; b = acc[i - lo, 1] * inv_s2; c = acc[i - lo, 2] * inv_s2
            d = acc[i - lo, 3] * inv_s2; e = acc[i - lo, 4] * inv_s2; g = acc[i - lo, 5] * inv_s2
            F_out[i, 0] = a; F_out[i, 1] = b; F_out[i, 2] = c
            F_out[i, 3] = d; F_out[i, 4] = e; F_out[i, 5] = g
            cof_a = d * g - e * e
            cof_d = a * g - c * c
            cof_f = a * d - b * b
            det = a * cof_a - b * (b * g - c * e) + c * (b * e - c * d)
            ok = (a > 0) and (cof_a > 0) and (cof_d > 0) and (cof_f > 0) and (det > 0)
            if ok and np.isfinite(a + b + c + d + e + g) and np.isfinite(det):
                k2 = kref[i] * kref[i]
                T = a + d + g * k2
                st = 1
                # sufficient test: lambda_min(DFD) >= 4 det(DFD)/T^2 > rtol*T >= rtol*lambda_max
                if not (4.0 * det * k2 / (T * T) > rtol * T):
                    st = 2
                status[i] = st
                if obj == 0:      # native: tr F^-1
                    trace[i] = (cof_a + cof_d + cof_f) / det
                elif obj == 1:    # relative: var(ln rho) + var(ln V) + var(k_io)/max(k_io,5)^2
                    trace[i] = (cof_a + cof_d + cof_f / k2) / det
                else:             # D-optimal: log det F^-1 = -log det F
                    trace[i] = -np.log(det)
            else:
                status[i] = 0
                trace[i] = np.nan


# ---------------------------------------------------------------------------
# Problem: precomputed G_c / f_c on Theta, evaluator, candidate sets
# ---------------------------------------------------------------------------

def _G_block(J, varj, f):
    """(C, n, 3) J/varj, (C, n) f  ->  (C, n, 6): (J J^T - diag varj) / (1 + f^2/4)."""
    J = J.astype(np.float64)
    raw = pack_fisher(J[..., :, None] * J[..., None, :])           # (C, n, 6)
    raw[..., [0, 3, 5]] -= varj
    raw /= (1.0 + f.astype(np.float64) ** 2 / 4.0)[..., None]
    return np.ascontiguousarray(raw)


class AoptProblem:
    """Precomputed per-node/per-column arrays for one fixed-delta candidate library."""

    def __init__(self, cache, config, log=print):
        self.config = config
        # candidate b filter (config list and optional b_min); the cache is a superset
        cand = config["candidates"]
        bcol = cache["columns"][:, 2]
        keep_b = np.isin(bcol, list(cand["b_values_s_mm2"]))
        if cand.get("b_min_s_mm2") is not None:
            keep_b &= bcol >= float(cand["b_min_s_mm2"])
        self.cache_index = np.flatnonzero(keep_b)
        if len(self.cache_index) != len(bcol):
            sel = self.cache_index
            cache = dict(cache, columns=cache["columns"][sel], gradient=cache["gradient"][sel],
                         J=cache["J"][sel], varj=cache["varj"][sel], signal=cache["signal"][sel])
        self.noise = config["noise"]
        check_noise(self.noise)
        ev = config["evaluation"]
        self.rician_min = float(ev["rician_min"])
        self.trust_floor = float(ev["trust_floor"])
        self.noise_floor = ev.get("noise_floor", "hard_rician_mask")
        if self.noise_floor not in ("hard_rician_mask", "magnitude_smooth"):
            raise ValueError("evaluation.noise_floor must be hard_rician_mask or magnitude_smooth")
        if self.noise_floor == "magnitude_smooth" and self.rician_min != 0:
            raise ValueError("magnitude_smooth noise floor requires rician_min = 0 (no hard mask)")
        self.rtol = float(ev["pd_rtol"])
        self.objective = ev.get("objective", "native")
        if not ev.get("debias", True):
            raise ValueError("This mode keeps the existing MC debias convention (debias=true)")
        self.columns = cache["columns"].astype(float)              # (C,3): delta, Delta, b
        self.delta_ms = float(config["candidates"]["delta_ms"])
        if not np.all(self.columns[:, 0] == self.delta_ms) or np.any(self.columns[:, 2] <= 0):
            raise ValueError("Cache must hold only b>0 columns at the fixed delta")
        self.gradient = gradient_strength_t_per_m(*self.columns.T)
        if not np.allclose(self.gradient, cache["gradient"]):
            raise ValueError("Cache gradient disagrees with gradient_strength_t_per_m")
        self.n_all_nodes = cache["J"].shape[1]
        self.all_node_params = cache["node_params"]
        self.kref_all = cache["kref"].astype(float)
        self._cache = cache
        # --- Theta: nodes with PD FIM when ALL candidate columns are used (no SNR mask) ---
        C = len(self.columns)
        F_all = np.zeros((self.n_all_nodes, 6))
        step = 500
        for s in range(0, self.n_all_nodes, step):
            sl = slice(s, s + step)
            F_all[sl] = _G_block(cache["J"][:, sl], cache["varj"][:, sl], cache["signal"][:, sl]).sum(axis=0)
        d = diagnostics(F_all, self.kref_all, self.rtol, np.ones(self.n_all_nodes))
        self.theta_mask = d["positive"].copy()
        self.excluded = np.flatnonzero(~self.theta_mask)
        self.region_mask = np.ones(self.n_all_nodes, bool)
        self.region_info = None
        region = config.get("node_region")
        if region:
            self.region_mask, self.region_info = self._load_region(region)
        self.n_theta_structural_all_nodes = int(self.theta_mask.sum())
        self.theta = np.flatnonzero(self.theta_mask & self.region_mask)
        self.n_theta = len(self.theta)
        self.theta_params = self.all_node_params[self.theta]
        self.kref = np.ascontiguousarray(self.kref_all[self.theta])
        self.f = np.ascontiguousarray(cache["signal"][:, self.theta].astype(np.float64))  # (C, n)
        self.G = np.empty((C, self.n_theta, 6))
        for s in range(0, self.n_theta, step):
            ids = self.theta[s:s + step]
            self.G[:, s:s + step] = _G_block(cache["J"][:, ids], cache["varj"][:, ids], cache["signal"][:, ids])
        log(f"[problem] {C} candidates, {self.n_all_nodes} nodes, Theta={self.n_theta}, "
            f"excluded(unidentifiable with all columns)={len(self.excluded)}", flush=True)
        self.theta_star_info = None
        self._alloc()
        self.evals = 0
        self.eval_time = 0.0
        extra = config.get("theta_extra_exclusion")
        if extra:
            self._apply_extra_exclusion(extra, log)

    OBJECTIVES = ("native", "relative", "logdet")

    @property
    def objective(self):
        return self._objective

    @objective.setter
    def objective(self, name):
        if name not in self.OBJECTIVES:
            raise ValueError(f"objective must be one of {self.OBJECTIVES}")
        self._objective = name

    def objective_scale(self, L):
        """Scale for the annealing acceptance rule: |L| for native/relative, node count for log det."""
        return float(self.n_theta) if self._objective == "logdet" else max(abs(L), 1e-12)

    def _load_region(self, region):
        path = Path(region["file"]); path = path if path.is_absolute() else REPO / path
        data = json.loads(path.read_text())
        idx = np.asarray(data[region.get("key", "in_region_node_indices")], dtype=np.int64)
        if idx.min() < 0 or idx.max() >= self.n_all_nodes or len(np.unique(idx)) != len(idx):
            raise ValueError("node_region indices invalid for the complete-stencil node table")
        b = region.get("bounds") or data["bounds"]
        prm = self.all_node_params[idx]
        for j, name in enumerate(("rho", "V", "k_io")):
            lo, hi = b[name]
            if prm[:, j].min() < lo * (1 - 1e-9) or prm[:, j].max() > hi * (1 + 1e-9):
                raise ValueError(f"node_region index outside the declared {name} bounds")
        mask = np.zeros(self.n_all_nodes, bool); mask[idx] = True
        # completeness: every node inside the bounds must be listed
        allp = self.all_node_params
        inside = np.ones(self.n_all_nodes, bool)
        for j, name in enumerate(("rho", "V", "k_io")):
            inside &= (allp[:, j] >= b[name][0] * (1 - 1e-9)) & (allp[:, j] <= b[name][1] * (1 + 1e-9))
        if not np.array_equal(inside, mask):
            raise ValueError("node_region index list does not equal the nodes inside the declared bounds")
        return mask, dict(file=str(path), n_region_nodes=int(mask.sum()), bounds=b)

    def _alloc(self):
        self._F = np.empty((self.n_theta, 6))
        self._status = np.empty(self.n_theta, np.int8)
        self._trace = np.empty(self.n_theta)

    def protocol_ids(self, pairs):
        """Candidate ids for [[b, Delta], ...] (delta fixed)."""
        return [int(np.flatnonzero((self.columns[:, 2] == float(b)) & (self.columns[:, 1] == float(D)))[0])
                for b, D in pairs]

    def _apply_extra_exclusion(self, extra, log):
        """Theta* = Theta minus the union of nodes that are non-PD at the listed (pilot) protocols."""
        bad_union = np.zeros(self.n_theta, bool)
        per = []
        for pairs in extra["protocols"]:
            ids = self.protocol_ids(pairs)
            self._resolve(ids)
            bad = self._status == 0
            per.append(int(bad.sum())); bad_union |= bad
        keep = ~bad_union
        self.theta_star_info = dict(
            rationale=extra["rationale"], protocols=extra["protocols"], invalid_nodes_per_protocol=per,
            theta_before=int(self.n_theta), excluded=int(bad_union.sum()),
            excluded_cache_node_indices=self.theta[bad_union].tolist(),
            excluded_params=self.theta_params[bad_union].tolist(),
            excluded_ranges={n: [float(self.theta_params[bad_union, j].min()), float(self.theta_params[bad_union, j].max())]
                             for j, n in enumerate(("rho", "V", "k_io"))} if bad_union.any() else {})
        self.theta, self.theta_params, self.kref = self.theta[keep], self.theta_params[keep], np.ascontiguousarray(self.kref[keep])
        self.f = np.ascontiguousarray(self.f[:, keep])
        self.G = np.ascontiguousarray(self.G[:, keep])
        self.n_theta = len(self.theta)
        self.theta_star_info["theta_star"] = int(self.n_theta)
        self._alloc()
        log(f"[problem] Theta* = {self.n_theta} (excluded {int(bad_union.sum())} more; per-protocol invalid {per})", flush=True)

    # -- candidate sets -----------------------------------------------------
    def candidates(self, G_max=None):
        if G_max is None:
            return np.arange(len(self.columns))
        if not np.isfinite(G_max) or G_max <= 0:
            raise ValueError("G_max must be positive or null")
        return np.flatnonzero(self.gradient <= G_max)

    # -- evaluation ---------------------------------------------------------
    def te_sigma(self, cols):
        return te_sigma(self.columns[list(cols), 1].max(), self.delta_ms, self.noise)

    def _resolve(self, cols):
        cols = np.asarray(sorted(int(c) for c in cols), dtype=np.int64)
        te, sigma = self.te_sigma(cols)
        thr = max(self.trust_floor, self.rician_min * sigma)
        _node_pass(self.G, self.f, self.kref, cols, 1.0 / sigma ** 2, thr, 2.0 * sigma ** 2,
                   self.noise_floor == "magnitude_smooth", self.OBJECTIVES.index(self._objective), self.rtol,
                   self._F, self._status, self._trace)
        status = self._status
        border = np.flatnonzero(status == 2)
        if len(border):  # exact framework eigenvalue criterion on the few borderline nodes
            scaled = nondimensionalized_fisher(self._F[border], self.kref[border])
            eig = np.linalg.eigvalsh(scaled)[..., ::-1]
            good = eig[:, -1] > self.rtol * np.max(np.abs(eig), axis=-1)
            status[border] = np.where(good, 1, 0)
        return te, sigma, status

    def evaluate(self, cols):
        """(L, n_invalid).  L = +inf when any node of Theta is invalid."""
        t = time.perf_counter()
        te, sigma, status = self._resolve(cols)
        bad = int(np.count_nonzero(status == 0))
        L = math.inf if bad else float(self._trace.sum())
        self.evals += 1
        self.eval_time += time.perf_counter() - t
        return L, bad

    def details(self, cols):
        """Full diagnostics for reporting: uses core.diagnostics on the explicit F."""
        cols = np.asarray(sorted(int(c) for c in cols))
        te, sigma = self.te_sigma(cols)
        thr = max(self.trust_floor, self.rician_min * sigma)
        fc = self.f[cols].T                                            # (n, N)
        keep = fc >= thr
        weights = keep * (fc ** 2 / (fc ** 2 + 2.0 * sigma ** 2) if self.noise_floor == "magnitude_smooth" else 1.0)
        F = np.einsum("nc,cnp->np", weights, self.G[cols]) / sigma ** 2
        used = keep.sum(axis=1)
        d = diagnostics(F, self.kref, self.rtol, used)
        pos = d["positive"]
        out = dict(TE_s=te, sigma=sigma, n_invalid=int((~pos).sum()), keep=keep, weights=weights, F=F, diag=d, positive=pos)
        allpos = bool(pos.all())
        det_ = d["native_determinant"]
        values = dict(native=float(d["native_trace_crlb"].sum()) if allpos else math.inf,
                      relative=float(d["scaled_trace_crlb"].sum()) if allpos else math.inf,
                      logdet=float(-np.log(det_).sum()) if allpos else math.inf)
        out["objectives"] = values
        out["L"] = values[self._objective]
        out["sum_var"] = {p: (float(d["crlb_variance"][:, j].sum()) if pos.all() else math.inf)
                          for j, p in enumerate(PARAMS)}
        out["mean_unmasked_columns_per_node"] = float(used.mean())
        return out


# ---------------------------------------------------------------------------
# Search (swap-only simulated annealing + exhaustive 1-swap local search)
# ---------------------------------------------------------------------------

class Scorer:
    """Memoised (L, n_invalid) per sorted tuple of candidate ids."""

    def __init__(self, problem):
        self.problem, self.memo = problem, {}
        self.calls = self.hits = 0

    def __call__(self, cols):
        key = tuple(sorted(int(c) for c in cols))
        self.calls += 1
        r = self.memo.get(key)
        if r is None:
            r = self.memo[key] = self.problem.evaluate(key)
        else:
            self.hits += 1
        return r


def order_key(score):
    L, bad = score
    return (bad, L if bad == 0 else 0.0)


def better(a, b, rel=1e-12):
    """Strictly better under (n_invalid, L)."""
    if a[1] != b[1]:
        return a[1] < b[1]
    return a[1] == 0 and a[0] < b[0] - rel * abs(b[0])


class Space:
    """A candidate set with (b, Delta) grid lookup for nearby swaps."""

    def __init__(self, problem, allowed):
        self.problem = problem
        self.allowed = np.asarray(allowed, dtype=np.int64)
        cols = problem.columns
        self.b_vals = np.unique(cols[self.allowed, 2])
        self.D_vals = np.unique(cols[self.allowed, 1])
        self.grid = -np.ones((len(self.b_vals), len(self.D_vals)), dtype=np.int64)
        ib = np.searchsorted(self.b_vals, cols[self.allowed, 2])
        iD = np.searchsorted(self.D_vals, cols[self.allowed, 1])
        self.grid[ib, iD] = self.allowed
        self.pos = {int(c): (int(i), int(j)) for c, i, j in zip(self.allowed, ib, iD)}
        if len(set(map(tuple, cols[self.allowed][:, 1:]))) != len(self.allowed):
            raise ValueError("Duplicate (b, Delta) candidates")

    def unused(self, cols):
        used = set(cols)
        return [int(c) for c in self.allowed if int(c) not in used]

    def swap_random(self, cols, rng):
        cols = list(cols)
        k = int(rng.integers(len(cols)))
        used = set(cols)
        while True:
            c = int(self.allowed[rng.integers(len(self.allowed))])
            if c not in used:
                break
        cols[k] = c
        return tuple(sorted(cols))

    def swap_nearby(self, cols, rng, nb, nD):
        cols = list(cols)
        used = set(cols)
        k = int(rng.integers(len(cols)))
        i, j = self.pos[cols[k]]
        for _ in range(20):
            di, dj = int(rng.integers(-nb, nb + 1)), int(rng.integers(-nD, nD + 1))
            ii, jj = i + di, j + dj
            if (di or dj) and 0 <= ii < self.grid.shape[0] and 0 <= jj < self.grid.shape[1]:
                c = int(self.grid[ii, jj])
                if c >= 0 and c not in used:
                    cols[k] = c
                    return tuple(sorted(cols))
        return self.swap_random(cols, rng)


def local_search(space, score, cols, max_passes=50, rng=None, log=None):
    """Exhaustive single-swap descent: every column x every unused candidate, to a 1-swap optimum."""
    cols = tuple(sorted(cols))
    cur = score(cols)
    n_passes = 0
    for n_passes in range(1, max_passes + 1):
        improved = False
        positions = list(range(len(cols)))
        if rng is not None:
            rng.shuffle(positions)
        for pos in positions:
            victim = cols[pos]
            best_c, best_s = None, cur
            others = [c for c in cols if c != victim]
            used = set(cols)
            for c in space.allowed:
                c = int(c)
                if c in used:
                    continue
                s = score(others + [c])
                if better(s, best_s):
                    best_c, best_s = c, s
            if best_c is not None:
                cols = tuple(sorted(others + [best_c])); cur = best_s; improved = True
        if log:
            log(f"      local pass {n_passes}: L={cur[0]:.6g} invalid={cur[1]}")
        if not improved:
            return cols, cur, n_passes, True
    return cols, cur, n_passes, False


def verify_one_swap_optimum(space, score, cols):
    """True when no single swap strictly improves (independent re-check of local_search)."""
    cols = tuple(sorted(cols)); cur = score(cols)
    for victim in cols:
        others = [c for c in cols if c != victim]
        for c in space.unused(cols):
            if better(score(others + [c]), cur):
                return False
    return True


def seed_spread(space, n):
    """Spread b evenly over its range while cycling Deltas through short-to-mid values."""
    cols = space.problem.columns
    targets_D = [10.0, 20.0, 30.0, 40.0]
    targets_b = np.linspace(space.b_vals[0], space.b_vals[-1], n)
    chosen = []
    for k in range(n):
        free = np.array([c for c in space.allowed if int(c) not in set(chosen)])
        cost = ((cols[free, 2] - targets_b[k]) / 500.0) ** 2 + ((cols[free, 1] - targets_D[k % 4]) / 5.0) ** 2
        chosen.append(int(free[np.argmin(cost)]))
    return tuple(sorted(chosen))


def seed_greedy(space, score, rng, n, pool, start, keep=3):
    """Forward greedy under (n_invalid, L) from the first `keep` columns of `start` (a partial set
    needs >= 3 columns before any node can be valid); candidates are a random pool per step.
    With a warm base (keep=len(base)) this adds columns to an existing best N/2 protocol."""
    cols = list(start[:min(keep, n)])
    while len(cols) < n:
        free = space.unused(cols)
        cand = free if len(free) <= pool else [free[i] for i in rng.choice(len(free), pool, replace=False)]
        best_c, best_s = None, None
        for c in cand:
            s = score(cols + [c])
            if best_s is None or better(s, best_s):
                best_c, best_s = c, s
        cols.append(best_c)
    return tuple(sorted(cols))


def seed_random_extend(space, rng, n, base):
    """Warm start with RANDOM additions to a base protocol."""
    free = space.unused(base)
    add = rng.choice(free, n - len(base), replace=False)
    return tuple(sorted(list(map(int, base)) + list(map(int, add))))


def seed_random(space, score, rng, n, tries=200):
    best = None
    for _ in range(tries):
        cols = tuple(sorted(int(c) for c in rng.choice(space.allowed, n, replace=False)))
        s = score(cols)
        if best is None or better(s, best[1]):
            best = (cols, s)
        if s[1] == 0:
            break
    return best[0]


def anneal(space, score, start, rng, iterations, opt, n_theta):
    cur = tuple(sorted(start)); cur_s = score(cur)
    best, best_s = cur, cur_s
    accepted = 0
    T0, T1 = opt["initial_temperature"], opt["final_temperature"]
    for it in range(iterations):
        if rng.random() < opt["p_nearby_swap"]:
            prop = space.swap_nearby(cur, rng, opt["nearby_b_steps"], opt["nearby_Delta_steps"])
        else:
            prop = space.swap_random(cur, rng)
        s = score(prop)
        T = T0 * (T1 / T0) ** (it / max(1, iterations - 1))
        acc = better(s, cur_s)
        if not acc and s[1] == 0 and cur_s[1] == 0:
            prob = getattr(score, "problem", None)
            rel = (s[0] - cur_s[0]) / (prob.objective_scale(cur_s[0]) if prob is not None else max(abs(cur_s[0]), 1e-12))
            acc = rng.random() < math.exp(-min(700.0, max(0.0, rel) / T))
        elif not acc and s[1] > 0 and cur_s[1] > 0:
            acc = rng.random() < math.exp(-min(700.0, max(0.0, (s[1] - cur_s[1]) / n_theta) / T))
        if acc:
            cur, cur_s = prop, s; accepted += 1
        if better(cur_s, best_s):
            best, best_s = cur, cur_s
    return best, best_s, accepted


def run_search(problem, space, n, opt, seed, log=print, restarts=None, iterations=None, label="", warm_base=None):
    """Independent restarts (spread, greedy, then random seeds), anneal, then 1-swap local search."""
    restarts = opt["restarts"] if restarts is None else restarts
    iterations = opt["iterations_per_restart"] if iterations is None else iterations
    score = Scorer(problem)
    rng = np.random.default_rng(seed + 1000 * n)
    spread = seed_spread(space, n)
    rows, best = [], None
    for r in range(restarts):
        t = time.perf_counter()
        if r == 0:
            kind, start = "spread", spread
        elif r == 1:
            kind, start = "greedy", seed_greedy(space, score, rng, n, opt["greedy_pool"], spread)
        elif warm_base is not None and r == 2:
            kind, start = "warm_greedy", seed_greedy(space, score, rng, n, opt["greedy_pool"], tuple(warm_base), len(warm_base))
        elif warm_base is not None and r < 2 + opt.get("warm_random_restarts", 4):
            kind, start = "warm_random_add", seed_random_extend(space, rng, n, tuple(warm_base))
        else:
            kind, start = "random", seed_random(space, score, rng, n)
        s0 = score(start)
        a_cols, a_s, acc = anneal(space, score, start, rng, iterations, opt, problem.n_theta)
        l_cols, l_s, passes, converged = local_search(space, score, a_cols, opt["max_local_passes"], rng)
        te, sigma = problem.te_sigma(l_cols)
        row = dict(restart=r, seed_kind=kind, start_L=s0[0], start_invalid=s0[1],
                   anneal_L=a_s[0], anneal_invalid=a_s[1], final_L=l_s[0], final_invalid=l_s[1],
                   accepted=acc, local_passes=passes, local_converged=converged, TE_s=te,
                   seconds=time.perf_counter() - t, columns=list(map(int, l_cols)))
        rows.append(row)
        log(f"  {label}N={n} restart {r+1}/{restarts} [{kind}] start L={s0[0]:.5g}/{s0[1]} -> anneal "
            f"{a_s[0]:.5g}/{a_s[1]} -> local {l_s[0]:.5g}/{l_s[1]} ({passes} passes) {row['seconds']:.0f}s", flush=True)
        if best is None or better(l_s, best[1]):
            best = (l_cols, l_s)
    return dict(best=best, rows=rows, score=score)
