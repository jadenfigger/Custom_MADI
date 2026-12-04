"""Gradient-waveform / encoding module for the neuropil waveform pilot (SPEC section 3).

Grid: N_STRIDES = 680 cells of H_MS = 0.5 ms; every cell holds the cell-average effective gradient [T/m].
b-values and B-tensors are computed exactly from the piecewise-constant cell waveform
(q piecewise linear, Simpson exact per cell).  Internal units: g [T/m], t [s]; reported b in s/mm^2.

EncodingSet: shapes (n_shapes,640) unit time functions; columns reference (shape, G[T/m], unit direction n) terms.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

GAMMA = 2.6752218744e8          # rad s^-1 T^-1
H_MS = 0.5                      # stride / cell [ms]
N_STRIDES = 680
T_MAX_MS = 340.0
H_S = H_MS * 1e-3

G_CLIN = 0.080                  # T/m
G_CONN = 0.300
G_FEXI = 0.076
SLEW_CLIN = 180.0               # T/m/s
JUMP_CLIN = SLEW_CLIN * H_S     # 0.090 T/m per cell
START_MS = 1.0                  # sim-clock start of the first gradient lobe
START_CELL = int(round(START_MS / H_MS))

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "encodings"


@dataclass(frozen=True)
class Timing:
    t_exc_dead: float = 3.0     # no gradient within [0, 3] ms after excitation
    half_gap: float = 4.0       # no gradient within +-4 ms of TE/2
    t_epi: float = 13.0         # no gradient after TE - 13 ms


TIMING = Timing()
TIMING_NOEPI = Timing(t_epi=0.0)

# ----------------------------------------------------------------------------------------------
# exact b / B-tensor from cell waveform
# ----------------------------------------------------------------------------------------------


def q_nodes(g: np.ndarray) -> np.ndarray:
    """g (N,3) [T/m] cell averages -> q at cell boundaries (N+1,3) [rad/m]."""
    g = np.asarray(g, dtype=np.float64)
    q = np.zeros((g.shape[0] + 1, 3))
    q[1:] = GAMMA * H_S * np.cumsum(g, axis=0)
    return q


def btensor_cells(g: np.ndarray) -> np.ndarray:
    """B = gamma^2 int q q^T dt, exact (Simpson per cell), returned in s/mm^2."""
    q = q_nodes(g)
    q0, q1 = q[:-1], q[1:]
    qm = 0.5 * (q0 + q1)
    # Simpson: h/6 (f0 + 4 fm + f1)
    B = (H_S / 6.0) * (q0.T @ q0 + 4.0 * qm.T @ qm + q1.T @ q1)
    return B / 1e6


def b_of_unit_shape(shape: np.ndarray) -> float:
    """b [s/mm^2] for gradient G=1 T/m along one axis with this unit shape."""
    g = np.zeros((len(shape), 3))
    g[:, 0] = shape
    return float(btensor_cells(g)[0, 0])


def pair_shape(delta: float, Delta: float, start_ms: float = START_MS, n: int = N_STRIDES) -> np.ndarray:
    """Effective-gradient PGSE pair: lobe (cells [.5, 1.., .5]) at start, negated lobe at start+Delta."""
    nl = delta / H_MS
    if abs(nl - round(nl)) > 1e-9 or round(nl) < 2:
        raise ValueError("delta must be a multiple of H with delta>=2h")
    nl = int(round(nl))
    lobe = np.concatenate([[0.5], np.ones(nl - 1), [0.5]])
    i0 = int(round(start_ms / H_MS))
    i1 = i0 + int(round(Delta / H_MS))
    s = np.zeros(n)
    if i1 + len(lobe) > n:
        raise ValueError("waveform exceeds grid")
    s[i0:i0 + len(lobe)] += lobe
    s[i1:i1 + len(lobe)] -= lobe
    return s


def lobe_len_ms(delta: float) -> float:
    return delta + H_MS


# ----------------------------------------------------------------------------------------------
# spin-echo timing model
# ----------------------------------------------------------------------------------------------


def min_te(delta: float, Delta: float, timing: Timing = TIMING):
    """Minimal TE (0.5-ms grid) and lobe-1 start [ms] for a PGSE pair under the timing model."""
    L = lobe_len_ms(delta)
    te = 2 * (timing.t_exc_dead + L + timing.half_gap)  # lower bound guess
    te = math.floor(te / H_MS) * H_MS
    if Delta < L + 2 * timing.half_gap:   # lobes cannot straddle the refocusing gap: no TE exists
        return None, None
    while te < 1000:
        half = te / 2
        lo = max(timing.t_exc_dead, half + timing.half_gap - Delta)
        hi = min(half - timing.half_gap - L, te - timing.t_epi - Delta - L)
        s = math.ceil(lo / H_MS - 1e-9) * H_MS
        if s <= hi + 1e-9:
            return te, s
        te += H_MS
    raise RuntimeError("no TE found")


# ----------------------------------------------------------------------------------------------
# spectral summary
# ----------------------------------------------------------------------------------------------


def spectral_centroid_hz(g: np.ndarray) -> float:
    """Centroid of the encoding power spectrum sum_axes |q(f)|^2 (DC included, up to 1/(2h) = 1 kHz)."""
    q = q_nodes(g)
    Q = np.fft.rfft(q, n=1 << 15, axis=0)
    f = np.fft.rfftfreq(1 << 15, d=H_S)
    P = (np.abs(Q) ** 2).sum(axis=1)
    return float((f * P).sum() / P.sum())


# ----------------------------------------------------------------------------------------------
# STE design
# ----------------------------------------------------------------------------------------------


def _ste_windows(TE: float):
    """Window cell ranges as (first, last+1) relative to scanner-clock cell 0 (t=0)."""
    w1 = (TIMING.t_exc_dead, TE / 2 - TIMING.half_gap)
    w2 = (TE / 2 + TIMING.half_gap, TE - TIMING.t_epi)
    c = lambda a, b: (int(round(a / H_MS)), int(round(b / H_MS)))
    return c(*w1), c(*w2)


def _whiten(g: np.ndarray, b_target: float) -> np.ndarray:
    """g' = B^{-1/2} g, scaled so that B' = (b_target/3) I exactly."""
    B = btensor_cells(g)
    w, V = np.linalg.eigh(B)
    M = (V * (w ** -0.5)) @ V.T
    return (g @ M) * math.sqrt(b_target / 3.0)


def _limits(g: np.ndarray):
    gn = np.linalg.norm(g, axis=1).max()
    gp = np.pad(g, ((1, 1), (0, 0)))
    jmp = np.abs(np.diff(gp, axis=0)).max()
    return gn, jmp


def design_ste(TE: float, n_starts: int = 2, maxiter: int = 120, seed: int = 7, verbose: bool = False):
    """Maximise b of an isotropic (spherical) B-tensor waveform within the two windows (SPEC 3, family 3)."""
    (a1, e1), (a2, e2) = _ste_windows(TE)
    n1, n2 = e1 - a1, e2 - a2
    N = n1 + n2
    nfull = e2 - a1
    idx = np.concatenate([np.arange(0, n1), np.arange(a2 - a1, a2 - a1 + n2)])  # window cells in full vector
    # K such that b-tensor_ij [1000 s/mm^2] = x_i^T K x_j for x in units U = 0.08 T/m
    U = G_CLIN
    L = np.tril(np.ones((nfull + 1, nfull)), -1)
    S = np.zeros((nfull + 1, nfull + 1))
    for k in range(nfull):
        S[k:k + 2, k:k + 2] += (H_S / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
    P = np.zeros((nfull, N))
    P[idx, np.arange(N)] = 1.0
    Lp = (GAMMA * H_S * U) * (L @ P)
    K = (Lp.T @ S @ Lp) / 1e9
    # jump matrix (per axis)
    D = np.zeros((n1 + 1 + n2 + 1, N))
    r = 0
    for off, n in ((0, n1), (n1, n2)):
        for j in range(n + 1):
            if j > 0:
                D[r, off + j - 1] = -1.0
            if j < n:
                D[r, off + j] = 1.0
            r += 1
    J = JUMP_CLIN / U
    nd = D.shape[0]
    Msum = np.zeros((3, 3 * N))
    for i in range(3):
        Msum[i, i * N:(i + 1) * N] = 1.0

    def X(z):
        return z.reshape(3, N)

    def Bm(z):
        x = X(z)
        return x @ K @ x.T

    def obj(z):
        x = X(z)
        Kx = x @ K
        return -float((Kx * x).sum()), (-2.0 * Kx).ravel()

    def eqf(z):
        B = Bm(z)
        return np.concatenate([Msum @ z * 1.0, [B[0, 1], B[0, 2], B[1, 2], B[0, 0] - B[1, 1], B[1, 1] - B[2, 2]]])

    def eqj(z):
        x = X(z)
        Kx = x @ K  # rows K x_i
        jac = np.zeros((8, 3 * N))
        jac[:3] = Msum
        pairs = [(0, 1), (0, 2), (1, 2)]
        for r_, (i, j) in enumerate(pairs):
            jac[3 + r_, i * N:(i + 1) * N] = Kx[j]
            jac[3 + r_, j * N:(j + 1) * N] = Kx[i]
        jac[6, 0:N] = 2 * Kx[0]
        jac[6, N:2 * N] = -2 * Kx[1]
        jac[7, N:2 * N] = 2 * Kx[1]
        jac[7, 2 * N:] = -2 * Kx[2]
        return jac

    def inf(z):
        x = X(z)
        nrm = 1.0 - (x ** 2).sum(axis=0)
        dx = x @ D.T
        return np.concatenate([nrm, (J - dx).ravel(), (J + dx).ravel()])

    def inj(z):
        x = X(z)
        jac = np.zeros((N + 6 * nd, 3 * N))
        for i in range(3):
            jac[np.arange(N), i * N + np.arange(N)] = -2 * x[i]
            jac[N + i * nd:N + (i + 1) * nd, i * N:(i + 1) * N] = -D
            jac[N + 3 * nd + i * nd:N + 3 * nd + (i + 1) * nd, i * N:(i + 1) * N] = D
        return jac

    rng = np.random.default_rng(seed)
    best = None
    for st in range(n_starts):
        # sine-basis start in each window, zero total moment, whitened, scaled into the feasible set
        g0 = np.zeros((N, 3))
        for off, n in ((0, n1), (n1, n2)):
            tt = (np.arange(n) + 0.5) / n
            for ax in range(3):
                for k in range(1, 4):
                    g0[off:off + n, ax] += rng.normal() / k * np.sin(k * np.pi * tt + rng.uniform(0, np.pi))
        g0 -= g0.mean(axis=0)
        g0 = _whiten_cells(g0, K)
        x0 = g0.T
        sc = min(1.0, 1.0 / np.linalg.norm(x0, axis=0).max(), J / np.abs(x0 @ D.T).max())
        z0 = (x0 * sc * 0.95).ravel()
        res = minimize(obj, z0, jac=True, method="SLSQP",
                       constraints=[{"type": "eq", "fun": eqf, "jac": eqj}, {"type": "ineq", "fun": inf, "jac": inj}],
                       options={"maxiter": maxiter, "ftol": 1e-9})
        x = X(res.x)
        g = _full_g(x.T * U, idx, nfull)
        # exact moment projection, exact whitening, then enforce limits by scaling
        for ax in range(3):
            g[idx, ax] -= g[idx, ax].mean()
        B = btensor_cells(g)
        b0 = float(np.trace(B))
        gw = _whiten(g, b0)
        gn, jmp = _limits(gw)
        s = min(1.0, G_CLIN / gn, JUMP_CLIN / jmp) * (1 - 1e-9)
        gw = gw * s
        bfin = float(np.trace(btensor_cells(gw)))
        if verbose:
            print(f"  TE={TE} start {st}: status={res.status} nit={res.nit} b={bfin:.1f}")
        if best is None or bfin > best[0]:
            best = (bfin, gw, a1, nfull)
    bfin, gw, a1, nfull = best
    # place on the sim clock: first window starts at START_MS
    g640 = np.zeros((N_STRIDES, 3))
    g640[START_CELL:START_CELL + nfull] = gw
    return {"b_max": bfin, "g": g640, "TE": TE, "windows_cells": [(a1, e1), (a2, e2)],
            "shift_ms": START_MS - a1 * H_MS}


def _whiten_cells(g, K):
    """Whiten a window-cell vector g (N,3) using K (units arbitrary) so that x K x^T ~ I; return unit-trace-ish scale."""
    x = g.T
    B = x @ K @ x.T
    w, V = np.linalg.eigh(B)
    M = (V * (w ** -0.5)) @ V.T
    return (M @ x).T * 1.0


def _full_g(xg, idx, nfull):
    g = np.zeros((nfull, 3))
    g[idx] = xg
    return g


# ----------------------------------------------------------------------------------------------
# EncodingSet
# ----------------------------------------------------------------------------------------------


@dataclass
class EncodingSet:
    shapes: np.ndarray                 # (n_shapes, 640)
    col_ngroups: np.ndarray            # (C,)
    term_shape: np.ndarray             # (C,2,3) int, -1 unused
    term_G: np.ndarray                 # (C,2,3) [T/m]
    term_n: np.ndarray                 # (C,2,3,3)
    columns: list = field(default_factory=list)
    infeasible: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def n_cols(self) -> int:
        return len(self.col_ngroups)

    def to_npz(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, shapes=self.shapes, col_ngroups=self.col_ngroups, term_shape=self.term_shape,
                 term_G=self.term_G, term_n=self.term_n,
                 meta_json=np.array(json.dumps(_jsonable({"columns": self.columns, "infeasible": self.infeasible,
                                                          "info": self.info}))))

    @classmethod
    def from_npz(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
        return cls(shapes=z["shapes"], col_ngroups=z["col_ngroups"], term_shape=z["term_shape"],
                   term_G=z["term_G"], term_n=z["term_n"], columns=meta.get("columns", []),
                   infeasible=meta.get("infeasible", []), info=meta.get("info", {}))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if (isinstance(o, float) and not math.isfinite(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def reconstruct_waveform(enc: EncodingSet, col: int) -> np.ndarray:
    """Effective gradient per phase group: (ngroups, 640, 3) [T/m]."""
    ng = int(enc.col_ngroups[col])
    out = np.zeros((ng, enc.shapes.shape[1], 3))
    for g in range(ng):
        for t in range(3):
            s = int(enc.term_shape[col, g, t])
            if s < 0:
                continue
            out[g] += enc.term_G[col, g, t] * enc.shapes[s][:, None] * enc.term_n[col, g, t][None, :]
    return out


def btensor_of_column(enc: EncodingSet, col: int) -> np.ndarray:
    """Per-group B-tensors (ngroups,3,3) [s/mm^2]."""
    w = reconstruct_waveform(enc, col)
    return np.stack([btensor_cells(w[g]) for g in range(w.shape[0])])


class _Builder:
    def __init__(self):
        self.shapes: list = []
        self._keys: dict = {}
        self.cols: list = []      # (meta, groups)
        self.infeasible: list = []

    def shape_index(self, s: np.ndarray) -> int:
        m = np.abs(s).max()
        assert abs(m - 1.0) < 1e-12, "shapes must have max |value| = 1"
        key = np.round(s, 12).tobytes()
        if key not in self._keys:
            self._keys[key] = len(self.shapes)
            self.shapes.append(np.array(s, dtype=np.float64))
        return self._keys[key]

    def add(self, meta: dict, groups: list | None):
        if meta.get("feasible", True) and groups is not None:
            meta["feasible"] = True
            self.cols.append((meta, groups))
        else:
            meta["feasible"] = False
            self.infeasible.append(meta)


EX, EY, EZ = np.eye(3)


def _pgse_meta(delta, Delta, b, G, shape, timing_te=None):
    return dict(delta=delta, Delta=Delta, b_nominal=float(b), G_peak_mT=G * 1e3, slew_T_per_m_s=G / H_S,
                shape_type="PGSE", TE_min=timing_te)


def _unit_norm(s):
    return s / np.abs(s).max()


def build_encoding_set(verbose: bool = False) -> EncodingSet:
    bld = _Builder()
    info: dict = {"timing": dict(t_exc_dead=TIMING.t_exc_dead, half_gap=TIMING.half_gap, t_epi=TIMING.t_epi),
                  "GAMMA": GAMMA, "H_MS": H_MS, "N_STRIDES": N_STRIDES, "T_MAX_MS": T_MAX_MS,
                  "sim_clock_start_ms": START_MS}

    # --- b = 0 column (index 0): references the first registered shape with G = 0
    first = _unit_norm(pair_shape(8.0, 19.0))
    s0 = bld.shape_index(first)
    bld.add(dict(family="B0", label="b0", b_nominal=0.0, G_peak_mT=0.0, slew_T_per_m_s=0.0, shape_type="NONE",
                 delta=None, Delta=None, TE_min=None), [[(s0, 0.0, EX)]])

    # --- 1. connectome PGSE
    b_list = [350, 800, 1500, 2400, 3450, 4750, 6000, 6750, 9850]
    a8_shells = {19: {1500, 2400, 3450, 4750, 6000}, 49: {2300, 4250, 6750, 9850}}
    for scanner, delta, Deltas in (("A8", 8.0, (19.0, 49.0)), ("C2", 6.0, (13.0, 30.0))):
        for Delta in Deltas:
            bl = list(b_list)
            if scanner == "A8" and Delta == 49.0:
                bl = sorted(bl + [2300, 4250])
            shape = pair_shape(delta, Delta)
            bu = b_of_unit_shape(shape)
            te_min, _ = min_te(delta, Delta)
            for b in bl:
                G = math.sqrt(b / bu)
                meta = _pgse_meta(delta, Delta, b, G, shape, te_min)
                meta.update(family="PGSE_Connectome", scanner=scanner,
                            label=f"{scanner}_d{delta:g}_D{Delta:g}_b{b}",
                            cdmd_a8_shell=bool(scanner == "A8" and b in a8_shells[int(Delta)]))
                if G <= G_CONN * (1 + 1e-12):
                    si = bld.shape_index(_unit_norm(shape))
                    bld.add(meta, [[(si, G, EX)]])
                else:
                    meta["reason"] = f"G={G*1e3:.1f} mT/m > 300"
                    bld.add(meta, None)

    # --- 2. clinical PGSE
    te_table = []
    for delta, Delta in ((18.0, 28.0), (18.0, 50.0), (18.0, 75.0), (24.0, 36.0), (24.0, 65.0)):
        shape = pair_shape(delta, Delta)
        bu = b_of_unit_shape(shape)
        te_min, s1 = min_te(delta, Delta)
        te_noepi, _ = min_te(delta, Delta, TIMING_NOEPI)
        te_table.append(dict(delta=delta, Delta=Delta, TE_min=te_min, lobe1_start_scanner_ms=s1,
                             TE_min_noEPI=te_noepi))
        for b in (300, 700, 1200, 1800, 2500, 3000):
            G = math.sqrt(b / bu)
            meta = _pgse_meta(delta, Delta, b, G, shape, te_min)
            meta.update(family="PGSE_Clinical80", label=f"clin_d{delta:g}_D{Delta:g}_b{b}")
            reasons = []
            if G > G_CLIN * (1 + 1e-12):
                reasons.append(f"G={G*1e3:.1f} mT/m > 80")
            if G / H_S > SLEW_CLIN * (1 + 1e-12):
                reasons.append(f"slew={G/H_S:.0f} T/m/s > 180")
            if reasons:
                meta["reason"] = "; ".join(reasons)
                bld.add(meta, None)
            else:
                bld.add(meta, [[(bld.shape_index(_unit_norm(shape)), G, EX)]])
    info["pgse_clinical80_te_table"] = te_table

    # --- 3. B-tensor clinical
    bt_info = {}
    for TE in (88.0, 104.0):
        (a1, e1), (a2, e2) = _ste_windows(TE)
        w1 = (e1 - a1) * H_MS
        w2 = (e2 - a2) * H_MS
        dl = min(w1, w2) - H_MS
        # LTE: lobe 1 ends at TE/2-4; lobe 2 starts at TE/2+4
        lobe_len = dl + H_MS
        start1_scanner = TE / 2 - TIMING.half_gap - lobe_len
        start2_scanner = TE / 2 + TIMING.half_gap
        Delta = start2_scanner - start1_scanner
        lte_shape = pair_shape(dl, Delta)
        bu = b_of_unit_shape(lte_shape)
        t0 = time.time()
        ste = design_ste(TE, verbose=verbose)
        gste = ste["g"]
        bmax = ste["b_max"]
        gl = np.array([_unit_norm(gste[:, i]) if np.abs(gste[:, i]).max() > 0 else gste[:, i] for i in range(3)])
        Gax = np.abs(gste).max(axis=0)
        sh_ids = [bld.shape_index(gl[i]) for i in range(3)]
        lte_cent = spectral_centroid_hz(lte_shape[:, None] * np.array([1.0, 0, 0]))
        ste_cent = spectral_centroid_hz(gste)
        gn, jmp = _limits(gste)
        bt_info[f"TE{TE:g}"] = dict(b_max_STE=bmax, design_seconds=time.time() - t0, LTE_delta=dl, LTE_Delta=Delta,
                                    ste_Gpeak_mT=gn * 1e3, ste_max_jump_mT=jmp * 1e3,
                                    LTE_centroid_Hz=lte_cent, STE_centroid_Hz=ste_cent,
                                    shift_ms=ste["shift_ms"])
        for b in (400, 800, 1200, 1600, 2000, 2500):
            # LTE
            G = math.sqrt(b / bu)
            meta = dict(family="BTensor_Clinical80", label=f"LTE_TE{TE:g}_b{b}", shape_type="LTE", TE=TE, TE_min=TE,
                        delta=dl, Delta=Delta, b_nominal=float(b), G_peak_mT=G * 1e3, slew_T_per_m_s=G / H_S,
                        spec_centroid_Hz=lte_cent)
            reasons = []
            if G > G_CLIN * (1 + 1e-12):
                reasons.append(f"G={G*1e3:.1f} mT/m > 80")
            if reasons:
                meta["reason"] = "; ".join(reasons)
                bld.add(meta, None)
            else:
                bld.add(meta, [[(bld.shape_index(_unit_norm(lte_shape)), G, EX)]])
            # STE
            meta = dict(family="BTensor_Clinical80", label=f"STE_TE{TE:g}_b{b}", shape_type="STE", TE=TE, TE_min=TE,
                        delta=None, Delta=None, b_nominal=float(b), b_max_STE=bmax, spec_centroid_Hz=ste_cent)
            if b <= bmax * (1 + 1e-12):
                sc = math.sqrt(b / bmax)
                meta.update(G_peak_mT=gn * sc * 1e3, slew_T_per_m_s=jmp * sc / H_S)
                bld.add(meta, [[(sh_ids[i], Gax[i] * sc, np.eye(3)[i]) for i in range(3)]])
            else:
                meta.update(G_peak_mT=None, slew_T_per_m_s=None, reason=f"b > STE b_max({TE:g}) = {bmax:.0f}")
                bld.add(meta, None)
    info["btensor"] = bt_info

    # --- 4. FEXI / DDE
    rows = []
    def g2000(d, D):
        return math.sqrt(2000.0 / b_of_unit_shape(pair_shape(d, D)))
    for d, D in ((13.0, 19.0), (15.0, 22.0)):  # SPEC "tried first" points (Delta < delta+8.5: outside timing-valid grid)
        rows.append(dict(delta=d, Delta=D, G2000_mT=g2000(d, D) * 1e3, in_grid=False, ok=g2000(d, D) <= G_FEXI))
    d = 13.0
    while d <= 20.0 + 1e-9:
        D = d + 8.5
        while D <= 30.0 + 1e-9:
            G = g2000(d, D)
            rows.append(dict(delta=d, Delta=D, G2000_mT=G * 1e3, in_grid=True, ok=G <= G_FEXI * (1 + 1e-12),
                             sum=d + D))
            D += H_MS
        d += H_MS
    cand = [r for r in rows if r["in_grid"] and r["ok"]]
    choice = min(cand, key=lambda r: (r["sum"], r["G2000_mT"]))
    dF, DF = choice["delta"], choice["Delta"]
    info["fexi_search"] = dict(table=rows, choice=dict(delta=dF, Delta=DF, G2000_mT=choice["G2000_mT"]))
    shape_f = pair_shape(dF, DF)
    bu_f = b_of_unit_shape(shape_f)
    blen = DF + dF + H_MS                       # block duration
    T_tf, _ = min_te(dF, DF, TIMING_NOEPI)
    T_tr, _ = min_te(dF, DF, TIMING)
    sf_id = bld.shape_index(_unit_norm(shape_f))

    def fexi_meta(label, b_f, b_r, t_m, cfg, total):
        return dict(family="FEXI_DDE_Clinical80", label=label, shape_type="FEXI", b_nominal=float(b_f + b_r),
                    b_f=float(b_f), b_r=float(b_r), t_m=t_m, config=cfg, delta=dF, Delta=DF, TE_min=T_tr,
                    T_trans_f=T_tf, T_trans_r=T_tr, total_ms=total)
    # b_f = 0: readout only (shape identical to the filter shape: block starts at 1.0 ms)
    for b_r in (500, 1000, 1500, 2000):
        G = math.sqrt(b_r / bu_f)
        meta = fexi_meta(f"FEXI_bf0_br{b_r}", 0, b_r, None, "readout_only", START_MS + blen)
        meta.update(G_peak_mT=G * 1e3, slew_T_per_m_s=G / H_S)
        bld.add(meta, [[(sf_id, G, EX)]] if G <= G_FEXI * (1 + 1e-12) else None)
    for b_f in (1500, 2000):
        for t_m in (15, 50, 120, 250):
            start_r = START_MS + blen + t_m
            total = start_r + blen
            sr = pair_shape(dF, DF, start_ms=start_r) if total <= T_MAX_MS + 1e-9 else None
            for cfg, n2 in (("par", EX), ("orth", EY)):
                for b_r in (500, 1000, 1500, 2000):
                    Gf, Gr = math.sqrt(b_f / bu_f), math.sqrt(b_r / bu_f)
                    meta = fexi_meta(f"FEXI_bf{b_f}_br{b_r}_tm{t_m}_{cfg}", b_f, b_r, float(t_m), cfg, total)
                    meta.update(G_peak_mT=max(Gf, Gr) * 1e3, slew_T_per_m_s=max(Gf, Gr) / H_S)
                    if sr is None:
                        meta["reason"] = f"total {total:.1f} ms > {T_MAX_MS:.0f}"
                        bld.add(meta, None)
                    elif max(Gf, Gr) > G_FEXI * (1 + 1e-12):
                        meta["reason"] = f"G={max(Gf, Gr)*1e3:.1f} mT/m > 76"
                        bld.add(meta, None)
                    else:
                        bld.add(meta, [[(sf_id, Gf, EX)], [(bld.shape_index(_unit_norm(sr)), Gr, n2)]])

    # --- assemble
    C = len(bld.cols)
    ngr = np.zeros(C, int)
    ts = -np.ones((C, 2, 3), int)
    tG = np.zeros((C, 2, 3))
    tn = np.zeros((C, 2, 3, 3))
    columns = []
    for c, (meta, groups) in enumerate(bld.cols):
        ngr[c] = len(groups)
        for g, terms in enumerate(groups):
            for t, (s, G, n) in enumerate(terms):
                ts[c, g, t], tG[c, g, t], tn[c, g, t] = s, G, n
        meta = dict(meta)
        meta["col"] = c
        meta["ngroups"] = len(groups)
        columns.append(meta)
    enc = EncodingSet(np.array(bld.shapes), ngr, ts, tG, tn, columns, bld.infeasible, info)
    for c in range(C):
        Bg = btensor_of_column(enc, c)
        Bt = Bg.sum(axis=0)
        w = np.sort(np.linalg.eigvalsh(Bt))[::-1]
        columns[c]["b_total"] = float(np.trace(Bt))
        columns[c]["B_eig"] = [float(x) for x in w]
        wf = reconstruct_waveform(enc, c)
        nz = np.nonzero(np.abs(wf).sum(axis=(0, 2)))[0]
        columns[c]["total_ms"] = float((nz[-1] + 1) * H_MS) if len(nz) else 0.0
    return enc


def write_outputs(enc: EncodingSet, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc.to_npz(out_dir / "encodings.npz")
    (out_dir / "encodings.json").write_text(json.dumps(_jsonable({
        "n_shapes": int(enc.shapes.shape[0]), "n_columns": enc.n_cols, "columns": enc.columns,
        "infeasible": enc.infeasible, "info": enc.info}), indent=1))
    keys = []
    for m in enc.columns + enc.infeasible:
        for k in m:
            if k not in keys and k != "B_eig":
                keys.append(k)
    keys += ["B_eig1", "B_eig2", "B_eig3"]
    with open(out_dir / "encodings_columns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for m in enc.columns + enc.infeasible:
            row = {k: m.get(k) for k in keys}
            for i, v in enumerate(m.get("B_eig", [None] * 3)):
                row[f"B_eig{i+1}"] = v
            w.writerow(row)


def main():
    t0 = time.time()
    enc = build_encoding_set(verbose=True)
    write_outputs(enc)
    fams = {}
    for m in enc.columns:
        fams.setdefault(m["family"], [0, 0])[0] += 1
    for m in enc.infeasible:
        fams.setdefault(m["family"], [0, 0])[1] += 1
    print(f"columns: {enc.n_cols} feasible, {len(enc.infeasible)} infeasible; unique shapes: {enc.shapes.shape[0]}")
    for k, (a, b) in fams.items():
        reasons = sorted({m.get("reason", "") for m in enc.infeasible if m["family"] == k})
        print(f"  {k}: feasible {a}, infeasible {b} {reasons[:6]}")
    for k, v in enc.info["btensor"].items():
        print(f"  {k}: b_max STE {v['b_max_STE']:.0f}  Gpk {v['ste_Gpeak_mT']:.1f} mT/m  "
              f"centroid LTE {v['LTE_centroid_Hz']:.1f} Hz STE {v['STE_centroid_Hz']:.1f} Hz  ({v['design_seconds']:.0f}s)")
    print("  FEXI choice:", enc.info["fexi_search"]["choice"])
    for r in enc.info["fexi_search"]["table"][:2]:
        print("   tried:", r)
    print("  PGSE_Clinical80 TE_min:")
    for r in enc.info["pgse_clinical80_te_table"]:
        print("   ", r)
    print(f"done in {time.time()-t0:.0f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
