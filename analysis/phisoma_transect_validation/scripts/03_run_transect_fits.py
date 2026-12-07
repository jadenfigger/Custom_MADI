"""Phase 3 Compute Execution: Neuropil_5D, Voronoi_MADI Cross-Window, Free-Water Mass,
and Boundary Transects + Synthetic Linear-Mixing Curves across all 12 Locked ROIs.

Reuses read-only validated banks/libraries:
  - analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_2p19.npz
  - analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz
  - analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz

Reuses extracted ROI/transect archives:
  - analysis/phisoma_transect_validation/work/cdmd_roi_signals.npz
  - analysis/phisoma_transect_validation/work/c2_sub01_roi_signals.npz

Outputs (zero NaNs):
  - analysis/phisoma_transect_validation/tables/neuropil5d_roi_summary.csv
  - analysis/phisoma_transect_validation/tables/neuropil5d_cdmd_subjects.csv
  - analysis/phisoma_transect_validation/tables/voronoi_crosswindow_12roi.csv
  - analysis/phisoma_transect_validation/tables/boundary_transects_and_mixing.csv

Usage:
  python analysis/phisoma_transect_validation/scripts/03_run_transect_fits.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis/post_abstract_strategy/probes"))
sys.path.insert(0, str(REPO / "analysis/neuropil_waveform_pilot/realdata"))
import pas  # noqa: E402
import run_joint18_transfer as rjt  # noqa: E402

STUDY_ROOT = REPO / "analysis/phisoma_transect_validation"
WORK_DIR = STUDY_ROOT / "work"
TABLES_DIR = STUDY_ROOT / "tables"

BANK_PATH = REPO / "analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_2p19.npz"
LIB_CDMD_PATH = REPO / "analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz"
LIB_C2_PATH = REPO / "analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz"

CDMD_NPZ_PATH = WORK_DIR / "cdmd_roi_signals.npz"
C2_NPZ_PATH = WORK_DIR / "c2_sub01_roi_signals.npz"

SIGMA_M = 0.010934
AMP_BOUNDS = (0.80, 1.25)
VI_MIN, VI_MAX = 0.40, 0.99

B_SHORT = [1500.0, 2400.0, 3450.0, 4750.0, 6000.0]
B_LONG = [2300.0, 4250.0, 6750.0, 9850.0]
B_ALL = np.array(B_SHORT + B_LONG, dtype=np.float64)
SH_CDMD = [(19.0, b) for b in B_SHORT] + [(49.0, b) for b in B_LONG]
SH_C2 = [(13.0, b) for b in B_SHORT] + [(30.0, b) for b in B_LONG]

N_DIR_9 = np.array([32, 64, 64, 64, 64, 32, 64, 64, 64], dtype=np.float64)
CDMD_BLOCK = [([0, 1, 2, 3, 4, 5, 6, 7, 8], 50.0)]
C2_SHARED_BLOCK = [([0, 1, 2, 3, 4, 5, 6, 7, 8], 86.0)]
C2_4BLOCKS = [([0], 22.0), ([1, 2, 3, 4], 20.0), ([5], 19.0), ([6, 7, 8], 25.0)]

# Split-Delta block definitions for within-dataset (short vs long) drift & dchi2
CDMD_SHORT_BLOCK = [([0, 1, 2, 3, 4], 50.0)]
CDMD_LONG_BLOCK = [([5, 6, 7, 8], 50.0)]
C2_SHARED_SHORT_BLOCK = [([0, 1, 2, 3, 4], 42.0)]
C2_SHARED_LONG_BLOCK = [([5, 6, 7, 8], 44.0)]
C2_4_SHORT_BLOCKS = [([0], 22.0), ([1, 2, 3, 4], 20.0)]
C2_4_LONG_BLOCKS = [([5], 19.0), ([6, 7, 8], 25.0)]

# Neuropil 5D parameter definitions & uniform prior SDs (span / sqrt(12))
NEU_PARAMS = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i", "V_soma_pL")
NEU_LO = np.array([0.45, 0.0, 3.0, 0.0, 1.5, (4.0 / 3.0) * np.pi * (3.0 ** 3) / 1000.0], dtype=np.float64)
NEU_HI = np.array([0.88, 1.0, 10.0, 0.06, 3.0, (4.0 / 3.0) * np.pi * (10.0 ** 3) / 1000.0], dtype=np.float64)
NEU_PRIOR_SD = (NEU_HI - NEU_LO) / np.sqrt(12.0)

# Residence time constants (exact match to fit_residence.py)
R_N = 0.5
TAU_MAX = 1.0e4


def compute_taus_ms(theta: np.ndarray) -> np.ndarray:
    """theta (N, 5) -> (tau_n, tau_s, tau_i) in ms, capped at TAU_MAX = 1e4."""
    phi = theta[:, 1].astype(np.float64)
    R_s = theta[:, 2].astype(np.float64)
    kap = theta[:, 3].astype(np.float64)
    k_ne = 2.0 * kap / R_N
    k_se = 3.0 * kap / R_s
    k_i = phi * k_se + (1.0 - phi) * k_ne
    with np.errstate(divide="ignore"):
        t = np.stack([1.0 / k_ne, 1.0 / k_se, 1.0 / k_i], axis=1)
    return np.minimum(t, TAU_MAX)


def log_pchip_ratio_4250(s9: np.ndarray) -> float:
    """S(long, b=4250) / S_interp(short, b=4250) via log-PCHIP on short shells."""
    s_short = s9[:5]
    s_long_4250 = s9[6]
    if np.any(s_short <= 0.0) or s_long_4250 <= 0.0:
        return np.nan
    interp = PchipInterpolator(np.array(B_SHORT, dtype=np.float64), np.log(s_short))
    s_short_4250 = float(np.exp(interp(4250.0)))
    return float(s_long_4250 / s_short_4250)


# --------------------------------------------------------------------------- Batched Bank Solvers
@njit(parallel=True, cache=True)
def _quantiles_numba(W: np.ndarray, sort_idx: np.ndarray, val_sorted: np.ndarray) -> np.ndarray:
    """Exact weighted quantiles (0.25, 0.50, 0.75) for batch W (M, N) using presorted (N, P) indices."""
    M, N = W.shape
    P = sort_idx.shape[1]
    out = np.empty((M, P, 3), dtype=np.float64)
    qs = np.array([0.25, 0.50, 0.75], dtype=np.float64)
    for mp in prange(M * P):
        m = mp // P
        p = mp % P
        cdf_prev = 0.0
        v_prev = val_sorted[0, p]
        qi = 0
        c = 0.0
        has_prev = False
        for j in range(N):
            idx = sort_idx[j, p]
            wj = W[m, idx]
            if wj <= 0.0:
                continue
            vj = val_sorted[j, p]
            c_mid = c + 0.5 * wj
            while qi < 3 and c_mid >= qs[qi]:
                if not has_prev:
                    out[m, p, qi] = vj
                else:
                    denom = c_mid - cdf_prev
                    frac = (qs[qi] - cdf_prev) / denom if denom > 0.0 else 0.5
                    out[m, p, qi] = v_prev + frac * (vj - v_prev)
                qi += 1
            if qi >= 3:
                break
            c += wj
            cdf_prev = c_mid
            v_prev = vj
            has_prev = True
        while qi < 3:
            out[m, p, qi] = v_prev if has_prev else val_sorted[N - 1, p]
            qi += 1
    return out


@njit(parallel=True, cache=True)
def _eval_post_from_logL(
    logL: np.ndarray,
    Q: np.ndarray,
    has_prior: bool,
    log_prior: np.ndarray,
    fill_W: bool,
    W_out: np.ndarray,
):
    """Given logL (M, N), compute idx, ess, m1, m2, and optionally row-normalized W (M, N)."""
    M, N = logL.shape
    P = Q.shape[1]
    idx = np.empty(M, dtype=np.int64)
    ess = np.empty(M, dtype=np.float64)
    m1 = np.empty((M, P), dtype=np.float64)
    m2 = np.empty((M, P), dtype=np.float64)

    for m in prange(M):
        mx = -1e300
        bi = 0
        mx_ll = -1e300
        for j in range(N):
            ll = logL[m, j]
            if ll > mx_ll:
                mx_ll = ll
                bi = j
            lw = ll + (log_prior[j] if has_prior else 0.0)
            if lw > mx:
                mx = lw
        idx[m] = bi

        sw = 0.0
        sw2 = 0.0
        mu = np.zeros(P, dtype=np.float64)
        mu2 = np.zeros(P, dtype=np.float64)
        for j in range(N):
            lw = logL[m, j] + (log_prior[j] if has_prior else 0.0)
            if lw < mx - 42.0:
                if fill_W:
                    W_out[m, j] = 0.0
            else:
                w = math.exp(lw - mx)
                if fill_W:
                    W_out[m, j] = w
                sw += w
                sw2 += w * w
                for p in range(P):
                    q = Q[j, p]
                    mu[p] += w * q
                    mu2[p] += w * q * q
        inv_sw = 1.0 / sw
        if fill_W:
            for j in range(N):
                if W_out[m, j] > 0.0:
                    W_out[m, j] *= inv_sw
        ess[m] = (sw * sw) / sw2
        for p in range(P):
            a = mu[p] * inv_sw
            m1[m, p] = a
            v = mu2[p] * inv_sw - a * a
            m2[m, p] = math.sqrt(v if v > 0.0 else 0.0)
    return idx, ess, m1, m2


@njit(parallel=True, cache=True)
def _gauss_logL_and_amp(
    XY: np.ndarray,
    XX: np.ndarray,
    YY: np.ndarray,
    profiled: bool,
    a_lo: float,
    a_hi: float,
    fill_a: bool,
    a_out: np.ndarray,
) -> np.ndarray:
    """Compute logL = -0.5 * chi2 (M, N) without extra (M, N) temporaries."""
    M, N = XY.shape
    logL = np.empty((M, N), dtype=np.float64)
    for m in prange(M):
        xx = XX[m]
        for j in range(N):
            xy = XY[m, j]
            yy = YY[j]
            if profiled:
                a = xy / yy
                if a < a_lo:
                    a = a_lo
                elif a > a_hi:
                    a = a_hi
                if fill_a:
                    a_out[m, j] = a
                c2 = xx - 2.0 * a * xy + a * a * yy
            else:
                if fill_a:
                    a_out[m, j] = 1.0
                c2 = xx - 2.0 * xy + yy
            if c2 < 0.0:
                c2 = 0.0
            logL[m, j] = -0.5 * c2
    return logL


class PrecomputedBank:
    """Holds sorted indices for exact fast weighted quantiles and precomputed B2 blocks."""

    def __init__(self, X: np.ndarray, Q: np.ndarray | None = None, taus: np.ndarray | None = None,
                 log_prior: np.ndarray | None = None):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        self.N, self.K = self.X.shape
        self.log_prior = None if log_prior is None else np.ascontiguousarray(log_prior, dtype=np.float64)
        self.Q = None if Q is None else np.ascontiguousarray(Q, dtype=np.float64)
        self.taus = None if taus is None else np.ascontiguousarray(taus, dtype=np.float64)
        self.Ys = self.X / SIGMA_M
        self.YY = (self.Ys * self.Ys).sum(1)  # (N,)

        # Combined presort indices for Q and taus for parallel Numba quantile lookup
        self.n_q = 0 if self.Q is None else self.Q.shape[1]
        self.n_t = 0 if self.taus is None else self.taus.shape[1]
        self.QT_sort_idx = None
        self.QT_sorted = None
        if self.n_q > 0 or self.n_t > 0:
            parts = []
            if self.n_q > 0:
                parts.append(self.Q)
            if self.n_t > 0:
                parts.append(self.taus)
            QT = np.ascontiguousarray(np.hstack(parts), dtype=np.float64)
            self.QT_sort_idx = np.ascontiguousarray(np.argsort(QT, axis=0))
            self.QT_sorted = np.ascontiguousarray(np.take_along_axis(QT, self.QT_sort_idx, axis=0))

        self._b2_cache: dict[tuple, dict] = {}

    def get_b2_pre(self, blocks: list[tuple[list[int], float]], cols: list[int] | None = None):
        key = (tuple((tuple(sh), float(w0)) for sh, w0 in blocks), None if cols is None else tuple(cols))
        if key in self._b2_cache:
            return self._b2_cache[key]

        col_map = None if cols is None else {c: i for i, c in enumerate(cols)}
        m = len(blocks)
        N_obs = sum(len(sh) + 1 for sh, _ in blocks)
        dof = N_obs - m
        slr = np.zeros(self.N, dtype=np.float64)
        pre_blocks = []
        b_weights = []
        for sh, w0 in blocks:
            sh_arr = np.asarray(sh, dtype=int)
            local_sh = sh_arr if col_map is None else np.array([col_map[int(c)] for c in sh_arr], dtype=int)
            w = np.concatenate([N_DIR_9[sh_arr % 9], [w0]])
            sqw = np.sqrt(w)
            Sb = np.concatenate([self.X[:, sh_arr], np.ones((self.N, 1), dtype=np.float64)], axis=1) * sqw[None, :]
            ss = (Sb * Sb).sum(1)
            slr += np.log(ss)
            pre_blocks.append((sh_arr, local_sh, sqw, Sb, ss))
            b_weights.append(w.sum())

        bw = np.asarray(b_weights, dtype=np.float64)
        bw /= bw.sum()
        res = dict(dof=dof, slr=slr, pre_blocks=pre_blocks, bw=bw, m=m)
        self._b2_cache[key] = res
        return res


def fit_batch(
    Y: np.ndarray,
    bank: PrecomputedBank,
    mode: str,
    blocks_b2: list[tuple[list[int], float]] | None = None,
    cols: list[int] | None = None,
    chunk_sig: int = 32,
    compute_quantiles: bool = True,
    return_weights: bool = False,
) -> dict:
    """Vectorized batched fitter over signals Y (M, K_sub) against bank (optionally subsetted to `cols`)."""
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    M = Y.shape[0]

    if cols is None:
        X = bank.X
        Ys = bank.Ys
        YY = bank.YY
        K = bank.K
    else:
        col_arr = np.asarray(cols, dtype=int)
        X = bank.X[:, col_arr]
        Ys = bank.Ys[:, col_arr]
        YY = (Ys * Ys).sum(1)
        K = len(col_arr)

    assert Y.shape[1] == K, f"Shape mismatch Y={Y.shape}, expected K={K}"

    idx_out = np.empty(M, dtype=np.int64)
    chi2_out = np.empty(M, dtype=np.float64)
    a_out = np.empty(M, dtype=np.float64)
    ess_out = np.empty(M, dtype=np.float64)
    a_all_out = np.empty((M, bank.N), dtype=np.float64) if return_weights else None
    W_out = np.empty((M, bank.N), dtype=np.float64) if return_weights else None

    P_q = 0 if bank.Q is None else bank.Q.shape[1]
    q_mean = np.empty((M, P_q), dtype=np.float64) if P_q else None
    q_sd = np.empty((M, P_q), dtype=np.float64) if P_q else None
    q_quants = np.empty((M, P_q, 3), dtype=np.float64) if (P_q and compute_quantiles) else None
    t_quants = np.empty((M, 3, 3), dtype=np.float64) if (bank.taus is not None and compute_quantiles) else None

    b2_pre = bank.get_b2_pre(blocks_b2, cols) if mode in ("B2_shared", "B2_4block") else None
    has_prior = bank.log_prior is not None
    log_prior = bank.log_prior if has_prior else np.zeros(1, dtype=np.float64)
    Q_use = bank.Q if bank.Q is not None else np.zeros((bank.N, 1), dtype=np.float64)
    need_W = bool(return_weights or (compute_quantiles and bank.QT_sort_idx is not None))

    for c0 in range(0, M, chunk_sig):
        c1 = min(M, c0 + chunk_sig)
        nc = c1 - c0
        Yc = Y[c0:c1]
        rr = np.arange(nc)
        W_buf = np.empty((nc, bank.N), dtype=np.float64) if need_W else np.empty((0, 0), dtype=np.float64)

        if mode in ("a_fixed", "a_profiled"):
            Xs = Yc / SIGMA_M
            XX = (Xs * Xs).sum(1)
            XY = Xs @ Ys.T
            profiled = mode == "a_profiled"
            a_buf = a_all_out[c0:c1] if return_weights else np.empty((0, 0), dtype=np.float64)
            logL = _gauss_logL_and_amp(XY, XX, YY, profiled, AMP_BOUNDS[0], AMP_BOUNDS[1], return_weights, a_buf)
            idx, ess_b, m1, m2 = _eval_post_from_logL(logL, Q_use, has_prior, log_prior, need_W, W_buf)
            chi2_b = -2.0 * logL[rr, idx]
            if profiled:
                a_b = np.clip(XY[rr, idx] / YY[idx], AMP_BOUNDS[0], AMP_BOUNDS[1])
            else:
                a_b = np.ones(nc, dtype=np.float64)
        elif mode in ("B2_shared", "B2_4block"):
            dof = b2_pre["dof"]
            slr = b2_pre["slr"]
            bw = b2_pre["bw"]
            pre_blocks = b2_pre["pre_blocks"]
            mm_total = np.zeros(nc, dtype=np.float64)
            proj_total = np.zeros((nc, bank.N), dtype=np.float64)
            ok_all = np.ones((nc, bank.N), dtype=bool)
            s0_wmean = np.zeros((nc, bank.N), dtype=np.float64) if return_weights else None
            s0_best_list = []

            for bi, (_sh_orig, local_sh, sqw, Sb, ss) in enumerate(pre_blocks):
                Mb = np.concatenate([Yc[:, local_sh], np.ones((nc, 1), dtype=np.float64)], axis=1) * sqw[None, :]
                mm_total += (Mb * Mb).sum(1)
                ms = Mb @ Sb.T
                ok_all &= (ms > 0.0)
                proj_total += (ms * ms) / ss[None, :]
                s0_bi = ms / ss[None, :]
                if return_weights:
                    s0_wmean += bw[bi] * s0_bi
                s0_best_list.append(s0_bi)

            Q_b2 = np.maximum(mm_total[:, None] - proj_total, 1e-12 * mm_total[:, None])
            logL = np.where(ok_all, -0.5 * slr[None, :] - 0.5 * dof * np.log(Q_b2), -np.inf)
            idx, ess_b, m1, m2 = _eval_post_from_logL(logL, Q_use, has_prior, log_prior, need_W, W_buf)
            pred = np.empty((nc, K), dtype=np.float64)
            a_b = np.zeros(nc, dtype=np.float64)
            for bi, (_sh_orig, local_sh, _sqw, _Sb, _ss) in enumerate(pre_blocks):
                s0_bi_best = s0_best_list[bi][rr, idx]
                a_b += bw[bi] * s0_bi_best
                pred[:, local_sh] = s0_bi_best[:, None] * X[idx][:, local_sh]
            chi2_b = np.sum(((Yc - pred) / SIGMA_M) ** 2, axis=1)
            if return_weights:
                a_all_out[c0:c1] = s0_wmean
        else:
            raise ValueError(mode)

        idx_out[c0:c1] = idx
        chi2_out[c0:c1] = chi2_b
        a_out[c0:c1] = a_b
        ess_out[c0:c1] = ess_b
        if return_weights:
            W_out[c0:c1] = W_buf

        if bank.Q is not None:
            q_mean[c0:c1] = m1
            q_sd[c0:c1] = m2

        if compute_quantiles and bank.QT_sort_idx is not None:
            qt_q = _quantiles_numba(W_buf, bank.QT_sort_idx, bank.QT_sorted)
            if bank.n_q > 0:
                q_quants[c0:c1] = qt_q[:, :bank.n_q, :]
            if bank.n_t > 0:
                t_quants[c0:c1] = qt_q[:, bank.n_q:, :]

    return dict(
        idx=idx_out,
        chi2=chi2_out,
        a=a_out,
        ess=ess_out,
        q_mean=q_mean,
        q_sd=q_sd,
        q_quants=q_quants,
        t_quants=t_quants,
        W=W_out,
        a_all=a_all_out,
    )


def fit_bank_18_batch(
    Y_c: np.ndarray,
    Y_2: np.ndarray,
    X_c: np.ndarray,
    X_2: np.ndarray,
    mode: str,
    blocks_c2: list[tuple[list[int], float]] | None,
    log_prior: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    chunk_sig: int = 8,
) -> dict:
    """Batched 18-shell joint fit on paired bank (X_c, X_2)."""
    Y_c = np.atleast_2d(np.asarray(Y_c, dtype=np.float64))
    Y_2 = np.atleast_2d(np.asarray(Y_2, dtype=np.float64))
    M, N = Y_c.shape[0], X_c.shape[0]

    idx_out = np.empty(M, dtype=np.int64)
    chi2_out = np.empty(M, dtype=np.float64)
    chi2_c_out = np.empty(M, dtype=np.float64)
    chi2_2_out = np.empty(M, dtype=np.float64)
    a_c_out = np.empty(M, dtype=np.float64)
    a_2_out = np.empty(M, dtype=np.float64)

    P_q = 0 if Q is None else Q.shape[1]
    q_mean = np.empty((M, P_q), dtype=np.float64) if P_q else None
    q_sd = np.empty((M, P_q), dtype=np.float64) if P_q else None

    if mode in ("a_fixed", "a_profiled"):
        Ys_c = X_c / SIGMA_M
        Ys_2 = X_2 / SIGMA_M
        YY_c = (Ys_c * Ys_c).sum(1)
        YY_2 = (Ys_2 * Ys_2).sum(1)
    else:
        X18 = np.hstack([X_c, X_2])
        blocks_18 = list(CDMD_BLOCK) + [([s + 9 for s in sh], w0) for sh, w0 in blocks_c2]
        m = len(blocks_18)
        N_obs = sum(len(sh) + 1 for sh, _ in blocks_18)
        dof = N_obs - m
        slr = np.zeros(N, dtype=np.float64)
        pre_18 = []
        for sh, w0 in blocks_18:
            sh_a = np.asarray(sh, dtype=int)
            w = np.concatenate([N_DIR_9[sh_a % 9], [w0]])
            sqw = np.sqrt(w)
            Sb = np.concatenate([X18[:, sh_a], np.ones((N, 1), dtype=np.float64)], axis=1) * sqw[None, :]
            ss = (Sb * Sb).sum(1)
            slr += np.log(ss)
            pre_18.append((sh_a, sqw, Sb, ss))
        bw2 = np.array([N_DIR_9[sh].sum() + w0 for sh, w0 in blocks_c2], dtype=np.float64)
        bw2 /= bw2.sum()

    has_prior = log_prior is not None
    lp_arr = log_prior if has_prior else np.zeros(1, dtype=np.float64)
    Q_use = Q if Q is not None else np.zeros((N, 1), dtype=np.float64)
    W_dummy = np.empty((0, 0), dtype=np.float64)

    for c0 in range(0, M, chunk_sig):
        c1 = min(M, c0 + chunk_sig)
        nc = c1 - c0
        rr = np.arange(nc)
        Yc = Y_c[c0:c1]
        Y2 = Y_2[c0:c1]

        if mode == "a_fixed":
            Xsc = Yc / SIGMA_M
            Xs2 = Y2 / SIGMA_M
            c_c = np.maximum((Xsc * Xsc).sum(1)[:, None] - 2.0 * (Xsc @ Ys_c.T) + YY_c[None, :], 0.0)
            c_2 = np.maximum((Xs2 * Xs2).sum(1)[:, None] - 2.0 * (Xs2 @ Ys_2.T) + YY_2[None, :], 0.0)
            logL = -0.5 * (c_c + c_2)
            idx, _ess, m1, m2 = _eval_post_from_logL(logL, Q_use, has_prior, lp_arr, False, W_dummy)
            idx_out[c0:c1] = idx
            chi2_c_out[c0:c1] = c_c[rr, idx]
            chi2_2_out[c0:c1] = c_2[rr, idx]
            chi2_out[c0:c1] = -2.0 * logL[rr, idx]
            a_c_out[c0:c1] = 1.0
            a_2_out[c0:c1] = 1.0
        elif mode == "a_profiled":
            Xsc = Yc / SIGMA_M
            Xs2 = Y2 / SIGMA_M
            XYc = Xsc @ Ys_c.T
            XY2 = Xs2 @ Ys_2.T
            ac = np.clip(XYc / YY_c[None, :], AMP_BOUNDS[0], AMP_BOUNDS[1])
            a2 = np.clip(XY2 / YY_2[None, :], AMP_BOUNDS[0], AMP_BOUNDS[1])
            c_c = np.maximum((Xsc * Xsc).sum(1)[:, None] - 2.0 * ac * XYc + (ac * ac) * YY_c[None, :], 0.0)
            c_2 = np.maximum((Xs2 * Xs2).sum(1)[:, None] - 2.0 * a2 * XY2 + (a2 * a2) * YY_2[None, :], 0.0)
            logL = -0.5 * (c_c + c_2)
            idx, _ess, m1, m2 = _eval_post_from_logL(logL, Q_use, has_prior, lp_arr, False, W_dummy)
            idx_out[c0:c1] = idx
            chi2_c_out[c0:c1] = c_c[rr, idx]
            chi2_2_out[c0:c1] = c_2[rr, idx]
            chi2_out[c0:c1] = -2.0 * logL[rr, idx]
            a_c_out[c0:c1] = ac[rr, idx]
            a_2_out[c0:c1] = a2[rr, idx]
        else:
            Y18 = np.hstack([Yc, Y2])
            mm_total = np.zeros(nc, dtype=np.float64)
            proj_total = np.zeros((nc, N), dtype=np.float64)
            ok_all = np.ones((nc, N), dtype=bool)
            s0_b_list = []
            for sh_a, sqw, Sb, ss in pre_18:
                Mb = np.concatenate([Y18[:, sh_a], np.ones((nc, 1), dtype=np.float64)], axis=1) * sqw[None, :]
                mm_total += (Mb * Mb).sum(1)
                ms = Mb @ Sb.T
                ok_all &= (ms > 0.0)
                proj_total += (ms * ms) / ss[None, :]
                s0_b_list.append(ms / ss[None, :])
            Q_b2 = np.maximum(mm_total[:, None] - proj_total, 1e-12 * mm_total[:, None])
            logL = np.where(ok_all, -0.5 * slr[None, :] - 0.5 * dof * np.log(Q_b2), -np.inf)
            idx, _ess, m1, m2 = _eval_post_from_logL(logL, Q_use, has_prior, lp_arr, False, W_dummy)
            idx_out[c0:c1] = idx
            s0_best = np.stack([sb[rr, idx] for sb in s0_b_list], axis=1)  # (nc, m)
            pred18 = np.empty((nc, 18), dtype=np.float64)
            for bi, (sh_a, _sqw, _Sb, _ss) in enumerate(pre_18):
                pred18[:, sh_a] = s0_best[:, [bi]] * X18[idx][:, sh_a]
            res18 = (Y18 - pred18) / SIGMA_M
            chi2_c_out[c0:c1] = np.sum(res18[:, :9] ** 2, axis=1)
            chi2_2_out[c0:c1] = np.sum(res18[:, 9:] ** 2, axis=1)
            chi2_out[c0:c1] = chi2_c_out[c0:c1] + chi2_2_out[c0:c1]
            a_c_out[c0:c1] = s0_best[:, 0]
            a_2_out[c0:c1] = s0_best[:, 1:] @ bw2

        if Q is not None:
            q_mean[c0:c1] = m1
            q_sd[c0:c1] = m2

    return dict(
        idx=idx_out,
        chi2=chi2_out,
        chi2_cdmd=chi2_c_out,
        chi2_c2=chi2_2_out,
        a_cdmd=a_c_out,
        a_c2=a_2_out,
        q_mean=q_mean,
        q_sd=q_sd,
    )


def build_fw_signals_and_weights(lib_path: Path, shells: list[tuple[float, float]]):
    """Build (74614, 9) signals + normalized quadrature weights including index-0 free-water atom
    matching madi/fitters.py prepare_bayes_candidates(..., include_free_water=True).
    """
    z = np.load(lib_path)
    fw = z["is_free_water"]
    ok = fw | ((~fw) & (z["vis"] >= VI_MIN) & (z["vis"] <= VI_MAX))
    assert int(fw.sum()) == 1 and bool(fw[0])
    w = z["weights"][ok].astype(np.float64)
    w /= w.sum()
    pD = z["pair_Deltas"].astype(np.float64)
    bg = z["b_values"].astype(np.float64)
    nb = int(z["n_b"])
    logS = np.log(np.clip(z["vectors"][ok], 1e-12, None)).reshape(int(ok.sum()), len(pD), nb)
    itp = [PchipInterpolator(bg, logS[:, p, :], axis=1) for p in range(len(pD))]
    cols = []
    for D, b in shells:
        p = int(np.argmin(np.abs(pD - D)))
        assert abs(pD[p] - D) < 0.6
        cols.append(np.exp(itp[p](b)))
    X_fw = np.stack(cols, axis=1)
    is_fw_sub = fw[ok]
    assert bool(is_fw_sub[0]) and not np.any(is_fw_sub[1:])
    return X_fw, np.log(w)


def compute_fw_mass(Y: np.ndarray, X_fw: np.ndarray, log_q_fw: np.ndarray) -> np.ndarray:
    """Posterior free-water mass (index 0) under a_fixed (sigma_m = 0.010934)."""
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    Xs = Y / SIGMA_M
    Ys = X_fw / SIGMA_M
    XX = (Xs * Xs).sum(1)[:, None]
    YY = (Ys * Ys).sum(1)[None, :]
    chi2 = np.maximum(XX - 2.0 * (Xs @ Ys.T) + YY, 0.0)
    lw = -0.5 * chi2 + log_q_fw[None, :]
    lZ = logsumexp(lw, axis=1, keepdims=True)
    W = np.exp(lw - lZ)
    return W[:, 0]


def verify_against_reference(
    yc: np.ndarray,
    y2: np.ndarray,
    bank_neu_c: PrecomputedBank,
    bank_neu_2: PrecomputedBank,
    S_neu_c: np.ndarray,
    S_neu_2: np.ndarray,
    Q_neu: np.ndarray,
    bank_madi_c: PrecomputedBank,
    bank_madi_2: PrecomputedBank,
    lib_c: pas.Lib,
    lib_2: pas.Lib,
    X_madi_c: np.ndarray,
    X_madi_2: np.ndarray,
    log_q_madi: np.ndarray,
) -> None:
    """Verify batched solvers bit-exact (< 1e-12) against run_joint18_transfer.py on 1 ROI."""
    for mode_name, blk_c, blk_2 in [
        ("a_fixed", None, None),
        ("B2_shared", CDMD_BLOCK, C2_SHARED_BLOCK),
        ("B2_4block", CDMD_BLOCK, C2_4BLOCKS),
        ("a_profiled", None, None),
    ]:
        # Reference MADI
        rc = rjt.fit_bank_9(yc, X_madi_c, mode_name, blk_c, log_q_madi)
        r2 = rjt.fit_bank_9(y2, X_madi_2, mode_name, blk_2, log_q_madi)
        rj = rjt.fit_bank_18(yc, y2, X_madi_c, X_madi_2, mode_name, blk_2, log_q_madi)

        # Batched MADI
        bc = fit_batch(yc[None, :], bank_madi_c, mode_name, blk_c, compute_quantiles=False, return_weights=True)
        b2 = fit_batch(y2[None, :], bank_madi_2, mode_name, blk_2, compute_quantiles=False, return_weights=True)
        bj = fit_bank_18_batch(yc[None, :], y2[None, :], X_madi_c, X_madi_2, mode_name, blk_2, log_q_madi,
                               Q=bank_madi_c.Q)

        assert int(bc["idx"][0]) == rc["idx"]
        assert int(b2["idx"][0]) == r2["idx"]
        assert int(bj["idx"][0]) == rj["idx"]
        assert abs(float(bc["chi2"][0]) - rc["chi2"]) < 1e-11
        assert abs(float(b2["chi2"][0]) - r2["chi2"]) < 1e-11
        assert abs(float(bj["chi2"][0]) - rj["chi2"]) < 1e-11
        assert abs(float(bc["q_mean"][0, 1]) - float(rc["W"] @ lib_c.V)) < 1e-12
        assert abs(float(b2["q_mean"][0, 1]) - float(r2["W"] @ lib_2.V)) < 1e-12

        # Reference Neuropil_5D
        rnc = rjt.fit_bank_9(yc, S_neu_c, mode_name, blk_c, None)
        rn2 = rjt.fit_bank_9(y2, S_neu_2, mode_name, blk_2, None)
        rnj = rjt.fit_bank_18(yc, y2, S_neu_c, S_neu_2, mode_name, blk_2, None)

        # Batched Neuropil_5D
        bnc = fit_batch(yc[None, :], bank_neu_c, mode_name, blk_c, compute_quantiles=True, return_weights=True)
        bn2 = fit_batch(y2[None, :], bank_neu_2, mode_name, blk_2, compute_quantiles=True, return_weights=True)
        bnj = fit_bank_18_batch(yc[None, :], y2[None, :], S_neu_c, S_neu_2, mode_name, blk_2, None, Q=Q_neu)

        assert int(bnc["idx"][0]) == rnc["idx"]
        assert int(bn2["idx"][0]) == rn2["idx"]
        assert int(bnj["idx"][0]) == rnj["idx"]
        assert abs(float(bnc["chi2"][0]) - rnc["chi2"]) < 1e-11
        assert abs(float(bn2["chi2"][0]) - rn2["chi2"]) < 1e-11
        assert abs(float(bnj["chi2"][0]) - rnj["chi2"]) < 1e-11
        assert np.max(np.abs(bnc["q_mean"][0] - (rnc["W"] @ Q_neu))) < 1e-12
        assert np.max(np.abs(bnj["q_mean"][0] - (rnj["W"] @ Q_neu))) < 1e-12

        # Check posterior-predictive transfer
        pp_ref = (rnc["W"] * rnc["a_all"]) @ S_neu_2
        pp_bat = (bnc["W"][0] * bnc["a_all"][0]) @ S_neu_2
        assert np.max(np.abs(pp_ref - pp_bat)) < 1e-12

    print("[verify] Single-ROI bit-exact check vs run_joint18_transfer.py PASS (all 4 modes, < 1e-11)", flush=True)


# --------------------------------------------------------------------------- Helpers for Neuropil_5D tables
def run_neuropil_5d_records(
    meta_rows: list[dict],
    Y: np.ndarray,
    scanner: str,
    bank: PrecomputedBank,
    mode: str,
    split_quantiles: bool = True,
) -> list[dict]:
    """Fit full 9-shell + short (0..4) + long (5..8) splits on batch Y and return formatted rows."""
    if len(meta_rows) == 0:
        return []

    if scanner == "CDMD":
        blk_full = CDMD_BLOCK if mode == "B2_shared" else None
        blk_short = CDMD_SHORT_BLOCK if mode == "B2_shared" else None
        blk_long = CDMD_LONG_BLOCK if mode == "B2_shared" else None
    elif scanner == "C2":
        if mode == "B2_shared":
            blk_full, blk_short, blk_long = C2_SHARED_BLOCK, C2_SHARED_SHORT_BLOCK, C2_SHARED_LONG_BLOCK
        elif mode == "B2_4block":
            blk_full, blk_short, blk_long = C2_4BLOCKS, C2_4_SHORT_BLOCKS, C2_4_LONG_BLOCKS
        else:
            blk_full = blk_short = blk_long = None
    else:
        raise ValueError(scanner)

    f9 = fit_batch(Y, bank, mode, blk_full, cols=None, chunk_sig=32, compute_quantiles=True, return_weights=False)
    fs = fit_batch(Y[:, :5], bank, mode, blk_short, cols=[0, 1, 2, 3, 4], chunk_sig=32,
                   compute_quantiles=split_quantiles, return_weights=False)
    fl = fit_batch(Y[:, 5:], bank, mode, blk_long, cols=[5, 6, 7, 8], chunk_sig=32,
                   compute_quantiles=split_quantiles, return_weights=False)

    tau_names = ("tau_n", "tau_s", "tau_i")
    rows = []
    for i, meta in enumerate(meta_rows):
        c9 = float(f9["chi2"][i])
        cs = float(fs["chi2"][i])
        cl = float(fl["chi2"][i])
        row = {
            **meta,
            "mode": mode,
            "chi2": c9,
            "chi2_short": cs,
            "chi2_long": cl,
            "dchi2_J_minus_S": c9 - (cs + cl),
            "a_hat": float(f9["a"][i]),
            "ess": float(f9["ess"][i]),
        }
        map_vals = bank.Q[int(f9["idx"][i])]
        for pi, pn in enumerate(NEU_PARAMS):
            mu = float(f9["q_mean"][i, pi])
            sd = float(f9["q_sd"][i, pi])
            q25, q50, q75 = [float(x) for x in f9["q_quants"][i, pi]]
            mu_s = float(fs["q_mean"][i, pi])
            mu_l = float(fl["q_mean"][i, pi])
            row[f"{pn}_mean"] = mu
            row[f"{pn}_sd"] = sd
            row[f"{pn}_q25"] = q25
            row[f"{pn}_median"] = q50
            row[f"{pn}_q75"] = q75
            row[f"{pn}_sd_over_prior_sd"] = sd / float(NEU_PRIOR_SD[pi])
            row[f"{pn}_mean_short"] = mu_s
            row[f"{pn}_mean_long"] = mu_l
            row[f"{pn}_delta_drift"] = mu_l - mu_s
            if split_quantiles:
                q50_s = float(fs["q_quants"][i, pi, 1])
                q50_l = float(fl["q_quants"][i, pi, 1])
                row[f"{pn}_median_short"] = q50_s
                row[f"{pn}_median_long"] = q50_l
                row[f"{pn}_median_delta_drift"] = q50_l - q50_s
            row[f"{pn}_map"] = float(map_vals[pi])

        for ti, tn in enumerate(tau_names):
            tq25, tq50, tq75 = [float(x) for x in f9["t_quants"][i, ti]]
            row[f"{tn}_q25_ms"] = tq25
            row[f"{tn}_median_ms"] = tq50
            row[f"{tn}_q75_ms"] = tq75

        rows.append(row)
    return rows


# --------------------------------------------------------------------------- Main
def main():
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[03] Loading Neuropil_5D paired 2^19 bank and Voronoi_MADI libraries...", flush=True)
    bank_npz = np.load(BANK_PATH)
    TH_neu = bank_npz["theta"].astype(np.float64)
    V_soma_neu = (4.0 / 3.0) * np.pi * (TH_neu[:, 2] ** 3) / 1000.0
    Q_neu = np.column_stack([TH_neu, V_soma_neu])
    taus_neu = compute_taus_ms(TH_neu)
    S_neu_c = bank_npz["S_cdmd"].astype(np.float64)
    S_neu_2 = bank_npz["S_c2"].astype(np.float64)
    bank_neu_c = PrecomputedBank(S_neu_c, Q=Q_neu, taus=taus_neu, log_prior=None)
    bank_neu_2 = PrecomputedBank(S_neu_2, Q=Q_neu, taus=taus_neu, log_prior=None)

    lib_c = pas.Lib(LIB_CDMD_PATH, vi_min=VI_MIN, vi_max=VI_MAX)
    lib_2 = pas.Lib(LIB_C2_PATH, vi_min=VI_MIN, vi_max=VI_MAX)
    assert lib_c.N == lib_2.N == 74613
    X_madi_c = lib_c.signals(SH_CDMD)
    X_madi_2 = lib_2.signals(SH_C2)
    log_q_madi = np.log(lib_c.q)
    # Q_madi columns: [rho, V, kio, ln_vi]
    Q_madi_c = np.column_stack([lib_c.rho, lib_c.V, lib_c.kio, np.log(lib_c.vi)])
    Q_madi_2 = np.column_stack([lib_2.rho, lib_2.V, lib_2.kio, np.log(lib_2.vi)])
    bank_madi_c = PrecomputedBank(X_madi_c, Q=Q_madi_c, taus=None, log_prior=log_q_madi)
    bank_madi_2 = PrecomputedBank(X_madi_2, Q=Q_madi_2, taus=None, log_prior=log_q_madi)

    X_fw_c, log_q_fw_c = build_fw_signals_and_weights(LIB_CDMD_PATH, SH_CDMD)
    X_fw_2, log_q_fw_2 = build_fw_signals_and_weights(LIB_C2_PATH, SH_C2)

    print(f"[03] Banks precomputed in {time.time() - t0:.1f}s. Loading ROI archives...", flush=True)
    cdmd_npz = np.load(CDMD_NPZ_PATH, allow_pickle=True)
    c2_npz = np.load(C2_NPZ_PATH, allow_pickle=True)

    roi_names = cdmd_npz["roi_names"].tolist()
    hist_ranks = cdmd_npz["roi_hist_rank"].astype(int).tolist()
    roi_groups = cdmd_npz["roi_group"].tolist()
    assert c2_npz["roi_names"].tolist() == roi_names

    # Verify batched engine on 1 ROI (Cortical_GM_Mean, erode=0) against run_joint18_transfer.py
    ri_cgm = roi_names.index("Cortical_GM_Mean")
    verify_against_reference(
        cdmd_npz["group__real_ses01__median_S9"][ri_cgm, 0].astype(np.float64),
        c2_npz["medians_a8_e0"][ri_cgm].astype(np.float64),
        bank_neu_c, bank_neu_2, S_neu_c, S_neu_2, Q_neu,
        bank_madi_c, bank_madi_2, lib_c, lib_2, X_madi_c, X_madi_2, log_q_madi,
    )

    # =========================================================================
    # PART 1A: Neuropil_5D ROI Cohort Summary + C2 sub-01
    # =========================================================================
    t1 = time.time()
    print("[03] Running Part 1A: Neuropil_5D cohort-median & C2 ROI fits...", flush=True)
    cdmd_groups = [
        ("CDMD_real_ses01", "real_ses01"),
        ("CDMD_real_ses02", "real_ses02"),
        ("CDMD_real_ses01_sub1to7", "real_ses01_sub1to7"),
        ("CDMD_real_ses01_sub8to14", "real_ses01_sub8to14"),
        ("CDMD_mag_raw_ses01", "mag_raw_ses01"),
        ("CDMD_mag_rice_ses01", "mag_rice_ses01"),
    ]
    cdmd_meta_all, cdmd_Y_all = [], []
    for ds_name, gkey in cdmd_groups:
        nv = cdmd_npz[f"group__{gkey}__median_nvox"]
        ns = cdmd_npz[f"group__{gkey}__n_subs"]
        s9 = cdmd_npz[f"group__{gkey}__median_S9"]
        adc = cdmd_npz[f"group__{gkey}__median_ADC"]
        rat = cdmd_npz[f"group__{gkey}__S49_4250_over_S19_interp4250"]
        for ri, (rname, hrank, rgrp) in enumerate(zip(roi_names, hist_ranks, roi_groups)):
            for ero in (0, 1, 2):
                if float(nv[ri, ero]) < 20.0:
                    continue
                cdmd_meta_all.append({
                    "dataset": ds_name,
                    "scanner": "CDMD",
                    "roi_name": rname,
                    "hist_rank": int(hrank),
                    "roi_group": rgrp,
                    "erode": int(ero),
                    "n_vox": float(nv[ri, ero]),
                    "n_subs": int(ns[ri, ero]),
                    "adc_median_1e3": float(adc[ri, ero]) * 1e3,
                    "S_long_4250_over_S_short_interp4250": float(rat[ri, ero]),
                })
                cdmd_Y_all.append(s9[ri, ero].astype(np.float64))
    cdmd_Y_mat = np.vstack(cdmd_Y_all)

    c2_meta_all, c2_Y_all = [], []
    for ero in (0, 1, 2):
        nv2 = c2_npz[f"n_vox_e{ero}"]
        s9_2 = c2_npz[f"medians_a8_e{ero}"]
        adc2 = c2_npz[f"adc_median_e{ero}"]
        for ri, (rname, hrank, rgrp) in enumerate(zip(roi_names, hist_ranks, roi_groups)):
            if int(nv2[ri]) < 20:
                continue
            y_vec = s9_2[ri].astype(np.float64)
            c2_meta_all.append({
                "dataset": "C2_sub01",
                "scanner": "C2",
                "roi_name": rname,
                "hist_rank": int(hrank),
                "roi_group": rgrp,
                "erode": int(ero),
                "n_vox": float(nv2[ri]),
                "n_subs": 1,
                "adc_median_1e3": float(adc2[ri]) * 1e3,
                "S_long_4250_over_S_short_interp4250": log_pchip_ratio_4250(y_vec),
            })
            c2_Y_all.append(y_vec)
    c2_Y_mat = np.vstack(c2_Y_all)

    roi_summary_rows = []
    for mode in ("a_fixed", "a_profiled", "B2_shared"):
        roi_summary_rows.extend(run_neuropil_5d_records(cdmd_meta_all, cdmd_Y_mat, "CDMD", bank_neu_c, mode))
    for mode in ("a_fixed", "a_profiled", "B2_shared", "B2_4block"):
        roi_summary_rows.extend(run_neuropil_5d_records(c2_meta_all, c2_Y_mat, "C2", bank_neu_2, mode))

    roi_summary_df = pd.DataFrame(roi_summary_rows)
    assert int(roi_summary_df.isna().sum().sum()) == 0, f"NaNs in neuropil5d_roi_summary: {roi_summary_df.isna().sum()}"
    roi_summary_df.to_csv(TABLES_DIR / "neuropil5d_roi_summary.csv", index=False)
    print(f"  Saved neuropil5d_roi_summary.csv ({len(roi_summary_df)} rows) in {time.time() - t1:.1f}s", flush=True)

    # =========================================================================
    # PART 1B: Neuropil_5D Individual CDMD Subjects (ses-01 sub-001..014, ses-02 sub-001..007, erode=0,1)
    # =========================================================================
    t1b = time.time()
    print("[03] Running Part 1B: Neuropil_5D individual CDMD subject fits...", flush=True)
    subj_meta_all, subj_Y_all = [], []
    for sset in ("real_ses01", "real_ses02"):
        subs = cdmd_npz[f"{sset}__subs"].tolist()
        nv = cdmd_npz[f"{sset}__n_vox"]
        s9 = cdmd_npz[f"{sset}__median_S9"]
        adc = cdmd_npz[f"{sset}__median_ADC"]
        rat = cdmd_npz[f"{sset}__S49_4250_over_S19_interp4250"]
        for si, sub in enumerate(subs):
            for ri, (rname, hrank, rgrp) in enumerate(zip(roi_names, hist_ranks, roi_groups)):
                for ero in (0, 1):
                    if int(nv[si, ri, ero]) < 20:
                        continue
                    subj_meta_all.append({
                        "session": sset,
                        "subject": sub,
                        "roi_name": rname,
                        "hist_rank": int(hrank),
                        "roi_group": rgrp,
                        "erode": int(ero),
                        "n_vox": int(nv[si, ri, ero]),
                        "adc_median_1e3": float(adc[si, ri, ero]) * 1e3,
                        "S49_4250_over_S19_interp4250": float(rat[si, ri, ero]),
                    })
                    subj_Y_all.append(s9[si, ri, ero].astype(np.float64))
    subj_Y_mat = np.vstack(subj_Y_all)

    subj_rows = []
    for mode in ("a_fixed", "a_profiled", "B2_shared"):
        subj_rows.extend(run_neuropil_5d_records(subj_meta_all, subj_Y_mat, "CDMD", bank_neu_c, mode, split_quantiles=False))

    subj_df = pd.DataFrame(subj_rows)
    assert int(subj_df.isna().sum().sum()) == 0, f"NaNs in neuropil5d_cdmd_subjects: {subj_df.isna().sum()}"
    subj_df.to_csv(TABLES_DIR / "neuropil5d_cdmd_subjects.csv", index=False)
    print(f"  Saved neuropil5d_cdmd_subjects.csv ({len(subj_df)} rows, {len(subj_meta_all)} fits/mode) in {time.time() - t1b:.1f}s", flush=True)

    # =========================================================================
    # PART 2: Voronoi_MADI Cross-Window & 18-Shell Joint/Transfer + Free-Water Mass + Neuropil_5D Comparator
    # =========================================================================
    t2 = time.time()
    print("[03] Running Part 2: Voronoi_MADI & Neuropil_5D 18-shell cross-window fits + Free-Water Mass...", flush=True)
    cw_cdmd_groups = [
        ("CDMD_real_ses01", "real_ses01"),
        ("CDMD_real_ses02", "real_ses02"),
        ("CDMD_mag_rice_ses01", "mag_rice_ses01"),
        ("CDMD_real_ses01_sub1to7", "real_ses01_sub1to7"),
        ("CDMD_real_ses01_sub8to14", "real_ses01_sub8to14"),
    ]

    pair_meta, pair_Yc_list, pair_Y2_list = [], [], []
    for cdmd_name, gkey in cw_cdmd_groups:
        nv_c = cdmd_npz[f"group__{gkey}__median_nvox"]
        s9_c = cdmd_npz[f"group__{gkey}__median_S9"]
        adc_c = cdmd_npz[f"group__{gkey}__median_ADC"]
        for ero in (0, 1, 2):
            nv_2 = c2_npz[f"n_vox_e{ero}"]
            s9_2 = c2_npz[f"medians_a8_e{ero}"]
            adc_2 = c2_npz[f"adc_median_e{ero}"]
            for ri, (rname, hrank, rgrp) in enumerate(zip(roi_names, hist_ranks, roi_groups)):
                if float(nv_c[ri, ero]) < 20.0 or int(nv_2[ri]) < 20:
                    continue
                pair_meta.append({
                    "cdmd_group": cdmd_name,
                    "roi_name": rname,
                    "hist_rank": int(hrank),
                    "roi_group": rgrp,
                    "erode": int(ero),
                    "n_vox_CDMD": float(nv_c[ri, ero]),
                    "n_vox_C2": int(nv_2[ri]),
                    "adc_CDMD_1e3": float(adc_c[ri, ero]) * 1e3,
                    "adc_C2_1e3": float(adc_2[ri]) * 1e3,
                })
                pair_Yc_list.append(s9_c[ri, ero].astype(np.float64))
                pair_Y2_list.append(s9_2[ri].astype(np.float64))

    pair_Yc = np.vstack(pair_Yc_list)
    pair_Y2 = np.vstack(pair_Y2_list)

    # Deduplicate unique C2 ROI signals across the 5 CDMD groups so C2 is fitted once per mode
    c2_unique_keys = []
    c2_key_to_idx = {}
    c2_unique_Y = []
    pair_c2_u_idx = []
    for k, meta in enumerate(pair_meta):
        ukey = (meta["roi_name"], meta["erode"])
        if ukey not in c2_key_to_idx:
            c2_key_to_idx[ukey] = len(c2_unique_keys)
            c2_unique_keys.append(ukey)
            c2_unique_Y.append(pair_Y2[k])
        pair_c2_u_idx.append(c2_key_to_idx[ukey])
    c2_unique_Y_mat = np.vstack(c2_unique_Y)

    # Free-water mass check (a_fixed, include_free_water=True)
    fw_mass_c = compute_fw_mass(pair_Yc, X_fw_c, log_q_fw_c)
    fw_mass_2_u = compute_fw_mass(c2_unique_Y_mat, X_fw_2, log_q_fw_2)

    cw_rows = []
    modes_cw = [
        ("a_fixed", None, None),
        ("B2_shared", CDMD_BLOCK, C2_SHARED_BLOCK),
        ("B2_4block", CDMD_BLOCK, C2_4BLOCKS),
        ("a_profiled", None, None),
    ]
    for mode_name, blk_c, blk_2 in modes_cw:
        tm = time.time()
        # Voronoi_MADI 9-shell sep + 18-shell joint
        mc = fit_batch(pair_Yc, bank_madi_c, mode_name, blk_c, compute_quantiles=False, return_weights=False)
        m2 = fit_batch(c2_unique_Y_mat, bank_madi_2, mode_name, blk_2, compute_quantiles=False, return_weights=False)
        mj = fit_bank_18_batch(pair_Yc, pair_Y2, X_madi_c, X_madi_2, mode_name, blk_2, log_q_madi, Q=Q_madi_c, chunk_sig=32)

        # Neuropil_5D 9-shell sep + 18-shell joint
        nc = fit_batch(pair_Yc, bank_neu_c, mode_name, blk_c, compute_quantiles=False, return_weights=True)
        n2 = fit_batch(c2_unique_Y_mat, bank_neu_2, mode_name, blk_2, compute_quantiles=False, return_weights=True)
        nj = fit_bank_18_batch(pair_Yc, pair_Y2, S_neu_c, S_neu_2, mode_name, blk_2, None, Q=Q_neu, chunk_sig=16)

        # Neuropil_5D Posterior-Predictive (PP) bidirectional transfer
        pp_c2_mat = (nc["W"] * nc["a_all"]) @ S_neu_2
        pp_cm_mat = (n2["W"] * n2["a_all"]) @ S_neu_c

        for k, meta in enumerate(pair_meta):
            ku = pair_c2_u_idx[k]
            # Voronoi_MADI transfer
            tr_c2 = rjt.eval_transfer_metrics(pair_Y2[k], float(mc["a"][k]) * X_madi_2[int(mc["idx"][k])], float(m2["chi2"][ku]))
            tr_cm = rjt.eval_transfer_metrics(pair_Yc[k], float(m2["a"][ku]) * X_madi_c[int(m2["idx"][ku])], float(mc["chi2"][k]))
            Vc, V2 = float(lib_c.V[int(mc["idx"][k])]), float(lib_2.V[int(m2["idx"][ku])])
            pVc, pV2 = float(mc["q_mean"][k, 1]), float(m2["q_mean"][ku, 1])

            # Neuropil_5D transfer (MAP & PP)
            trn_map_c2 = rjt.eval_transfer_metrics(pair_Y2[k], float(nc["a"][k]) * S_neu_2[int(nc["idx"][k])], float(n2["chi2"][ku]))
            trn_map_cm = rjt.eval_transfer_metrics(pair_Yc[k], float(n2["a"][ku]) * S_neu_c[int(n2["idx"][ku])], float(nc["chi2"][k]))
            trn_pp_c2 = rjt.eval_transfer_metrics(pair_Y2[k], pp_c2_mat[k], float(n2["chi2"][ku]))
            trn_pp_cm = rjt.eval_transfer_metrics(pair_Yc[k], pp_cm_mat[ku], float(nc["chi2"][k]))

            nVc, nV2 = float(Q_neu[int(nc["idx"][k]), 5]), float(Q_neu[int(n2["idx"][ku]), 5])
            npVc, npV2 = float(nc["q_mean"][k, 5]), float(n2["q_mean"][ku, 5])

            cw_rows.append({
                **meta,
                "mode": mode_name,
                # Voronoi_MADI
                "V_CDMD": Vc,
                "V_C2": V2,
                "V_ratio": V2 / Vc,
                "post_V_CDMD": pVc,
                "post_V_C2": pV2,
                "post_V_ratio": pV2 / pVc,
                "post_V_sd_CDMD": float(mc["q_sd"][k, 1]),
                "post_V_sd_C2": float(m2["q_sd"][ku, 1]),
                "kio_CDMD": float(lib_c.kio[int(mc["idx"][k])]),
                "kio_C2": float(lib_2.kio[int(m2["idx"][ku])]),
                "post_kio_CDMD": float(mc["q_mean"][k, 2]),
                "post_kio_C2": float(m2["q_mean"][ku, 2]),
                "vi_CDMD": float(lib_c.vi[int(mc["idx"][k])]),
                "vi_C2": float(lib_2.vi[int(m2["idx"][ku])]),
                "post_vi_CDMD": float(np.exp(mc["q_mean"][k, 3])),
                "post_vi_C2": float(np.exp(m2["q_mean"][ku, 3])),
                "a_CDMD": float(mc["a"][k]),
                "a_C2": float(m2["a"][ku]),
                "a_joint_CDMD": float(mj["a_cdmd"][k]),
                "a_joint_C2": float(mj["a_c2"][k]),
                "chi2_sep_CDMD": float(mc["chi2"][k]),
                "chi2_sep_C2": float(m2["chi2"][ku]),
                "chi2_joint18": float(mj["chi2"][k]),
                "dchi2_J_minus_S": float(mj["chi2"][k]) - (float(mc["chi2"][k]) + float(m2["chi2"][ku])),
                "chi2_tr_CDMDtoC2": tr_c2["chi2"],
                "excess_tr_CDMDtoC2": tr_c2["excess"],
                "mean_res_short_CDMDtoC2": tr_c2["mean_short"],
                "mean_res_long_CDMDtoC2": tr_c2["mean_long"],
                "chi2_tr_C2toCDMD": tr_cm["chi2"],
                "excess_tr_C2toCDMD": tr_cm["excess"],
                "mean_res_short_C2toCDMD": tr_cm["mean_short"],
                "mean_res_long_C2toCDMD": tr_cm["mean_long"],
                # Free-water mass check
                "fw_mass_CDMD": float(fw_mass_c[k]),
                "fw_mass_C2": float(fw_mass_2_u[ku]),
                # Neuropil_5D 18-shell comparator
                "neu_V_soma_CDMD": nVc,
                "neu_V_soma_C2": nV2,
                "neu_V_soma_ratio": nV2 / nVc,
                "neu_post_V_soma_CDMD": npVc,
                "neu_post_V_soma_C2": npV2,
                "neu_post_V_soma_ratio": npV2 / npVc,
                "neu_post_phi_soma_CDMD": float(nc["q_mean"][k, 1]),
                "neu_post_phi_soma_C2": float(n2["q_mean"][ku, 1]),
                "neu_post_phi_soma_joint18": float(nj["q_mean"][k, 1]),
                "neu_post_phi_soma_joint18_sd": float(nj["q_sd"][k, 1]),
                "neu_chi2_sep_CDMD": float(nc["chi2"][k]),
                "neu_chi2_sep_C2": float(n2["chi2"][ku]),
                "neu_chi2_joint18": float(nj["chi2"][k]),
                "neu_dchi2_J_minus_S": float(nj["chi2"][k]) - (float(nc["chi2"][k]) + float(n2["chi2"][ku])),
                "neu_excess_tr_CDMDtoC2_MAP": trn_map_c2["excess"],
                "neu_excess_tr_C2toCDMD_MAP": trn_map_cm["excess"],
                "neu_excess_tr_CDMDtoC2_PP": trn_pp_c2["excess"],
                "neu_excess_tr_C2toCDMD_PP": trn_pp_cm["excess"],
                "neu_mean_res_short_CDMDtoC2_PP": trn_pp_c2["mean_short"],
                "neu_mean_res_long_CDMDtoC2_PP": trn_pp_c2["mean_long"],
                "neu_mean_res_short_C2toCDMD_PP": trn_pp_cm["mean_short"],
                "neu_mean_res_long_C2toCDMD_PP": trn_pp_cm["mean_long"],
            })
        print(f"    mode {mode_name} done in {time.time() - tm:.1f}s", flush=True)

    cw_df = pd.DataFrame(cw_rows)
    assert int(cw_df.isna().sum().sum()) == 0, f"NaNs in voronoi_crosswindow_12roi: {cw_df.isna().sum()}"
    cw_df.to_csv(TABLES_DIR / "voronoi_crosswindow_12roi.csv", index=False)
    print(f"  Saved voronoi_crosswindow_12roi.csv ({len(cw_df)} rows) in {time.time() - t2:.1f}s", flush=True)

    # =========================================================================
    # PART 3: Boundary Transects & Synthetic Linear-Mixing Null Curves
    # =========================================================================
    t3 = time.time()
    print("[03] Running Part 3: Boundary transects & synthetic linear-mixing curves...", flush=True)
    tr_names = ["cerebral_wm_gm", "cerebral_gm_csf", "cerebellar_wm_gm", "cerebellar_gm_csf"]

    # Collect CDMD curves (real_ses01 cohort median) and C2 curves (sub-01)
    cdmd_curve_meta, cdmd_curve_Y = [], []
    c2_curve_meta, c2_curve_Y = [], []

    for tn in tr_names:
        # CDMD
        bins_c = cdmd_npz[f"transect__{tn}__bins"].tolist()
        nv_c = cdmd_npz[f"transect__{tn}__cohort_median_nvox"]
        s9_c = cdmd_npz[f"transect__{tn}__cohort_median_S9"]
        adc_c = cdmd_npz[f"transect__{tn}__cohort_median_ADC"]
        for bi, b_val in enumerate(bins_c):
            cdmd_curve_meta.append({
                "curve_type": "transect",
                "curve_name": tn,
                "dataset": "CDMD_real_ses01",
                "scanner": "CDMD",
                "bin_or_f": float(b_val),
                "n_vox": float(nv_c[bi]),
                "adc_median_1e3": float(adc_c[bi]) * 1e3,
            })
            cdmd_curve_Y.append(s9_c[bi].astype(np.float64))

        # C2
        bins_2 = c2_npz[f"transect_{tn}__bins"].tolist()
        nv_2 = c2_npz[f"transect_{tn}__nvox"]
        s9_2 = c2_npz[f"transect_{tn}__medians_a8"]
        adc_2 = c2_npz[f"transect_{tn}__adc_median"]
        for bi, b_val in enumerate(bins_2):
            c2_curve_meta.append({
                "curve_type": "transect",
                "curve_name": tn,
                "dataset": "C2_sub01",
                "scanner": "C2",
                "bin_or_f": float(b_val),
                "n_vox": float(nv_2[bi]),
                "adc_median_1e3": float(adc_2[bi]) * 1e3,
            })
            c2_curve_Y.append(s9_2[bi].astype(np.float64))

    # Synthetic linear-mixing null curves from pure interior signals
    # Cerebral_WM (erode=2), Cortical_GM_Mean (erode=1), Cerebellar_WM (erode=2), Cerebellar_Cortex (erode=2)
    ri_cerwm = roi_names.index("Cerebral_WM")
    ri_cgm = roi_names.index("Cortical_GM_Mean")
    ri_cbwm = roi_names.index("Cerebellar_WM")
    ri_cbctx = roi_names.index("Cerebellar_Cortex")

    S_csf = np.exp(-B_ALL * 3.0e-3)
    f_11 = np.round(0.1 * np.arange(11), 2)
    f_csf = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40], dtype=np.float64)

    for ds_lbl, sc_lbl, s_cerwm, s_cgm, s_cbwm, s_cbctx, meta_list, y_list in [
        (
            "CDMD_real_ses01", "CDMD",
            cdmd_npz["group__real_ses01__median_S9"][ri_cerwm, 2].astype(np.float64),
            cdmd_npz["group__real_ses01__median_S9"][ri_cgm, 1].astype(np.float64),
            cdmd_npz["group__real_ses01__median_S9"][ri_cbwm, 2].astype(np.float64),
            cdmd_npz["group__real_ses01__median_S9"][ri_cbctx, 2].astype(np.float64),
            cdmd_curve_meta, cdmd_curve_Y,
        ),
        (
            "C2_sub01", "C2",
            c2_npz["medians_a8_e2"][ri_cerwm].astype(np.float64),
            c2_npz["medians_a8_e1"][ri_cgm].astype(np.float64),
            c2_npz["medians_a8_e2"][ri_cbwm].astype(np.float64),
            c2_npz["medians_a8_e2"][ri_cbctx].astype(np.float64),
            c2_curve_meta, c2_curve_Y,
        ),
    ]:
        for f in f_11:
            y_mix = float(f) * s_cerwm + (1.0 - float(f)) * s_cgm
            meta_list.append({
                "curve_type": "synthetic_mix",
                "curve_name": "mix_cerebral_wm_gm",
                "dataset": ds_lbl,
                "scanner": sc_lbl,
                "bin_or_f": float(f),
                "n_vox": 0.0,
                "adc_median_1e3": float(-np.log(max(y_mix[0], 1e-12)) / 1500.0 * 1e3),
            })
            y_list.append(y_mix)
        for f in f_11:
            y_mix = float(f) * s_cbwm + (1.0 - float(f)) * s_cbctx
            meta_list.append({
                "curve_type": "synthetic_mix",
                "curve_name": "mix_cerebellar_wm_gm",
                "dataset": ds_lbl,
                "scanner": sc_lbl,
                "bin_or_f": float(f),
                "n_vox": 0.0,
                "adc_median_1e3": float(-np.log(max(y_mix[0], 1e-12)) / 1500.0 * 1e3),
            })
            y_list.append(y_mix)
        for f in f_csf:
            y_mix = (1.0 - float(f)) * s_cgm + float(f) * S_csf
            meta_list.append({
                "curve_type": "synthetic_mix",
                "curve_name": "mix_gm_csf",
                "dataset": ds_lbl,
                "scanner": sc_lbl,
                "bin_or_f": float(f),
                "n_vox": 0.0,
                "adc_median_1e3": float(-np.log(max(y_mix[0], 1e-12)) / 1500.0 * 1e3),
            })
            y_list.append(y_mix)

    cdmd_curve_Y_mat = np.vstack(cdmd_curve_Y)
    c2_curve_Y_mat = np.vstack(c2_curve_Y)

    fw_curve_c = compute_fw_mass(cdmd_curve_Y_mat, X_fw_c, log_q_fw_c)
    fw_curve_2 = compute_fw_mass(c2_curve_Y_mat, X_fw_2, log_q_fw_2)

    btm_rows = []
    for ds_meta, ds_Y, b_neu, b_madi, lib_obj, fw_arr, blk_b2 in [
        (cdmd_curve_meta, cdmd_curve_Y_mat, bank_neu_c, bank_madi_c, lib_c, fw_curve_c, CDMD_BLOCK),
        (c2_curve_meta, c2_curve_Y_mat, bank_neu_2, bank_madi_2, lib_2, fw_curve_2, C2_SHARED_BLOCK),
    ]:
        for mode_name, blk in [("B2_shared", blk_b2), ("a_fixed", None)]:
            fn = fit_batch(ds_Y, b_neu, mode_name, blk, compute_quantiles=True, return_weights=False)
            fm = fit_batch(ds_Y, b_madi, mode_name, blk, compute_quantiles=False, return_weights=False)
            for k, meta in enumerate(ds_meta):
                btm_rows.append({
                    **meta,
                    "mode": mode_name,
                    "S_long_4250_over_S_short_interp4250": log_pchip_ratio_4250(ds_Y[k]),
                    # Neuropil_5D
                    "neu_v_i_mean": float(fn["q_mean"][k, 0]),
                    "neu_v_i_sd": float(fn["q_sd"][k, 0]),
                    "neu_phi_soma_mean": float(fn["q_mean"][k, 1]),
                    "neu_phi_soma_sd": float(fn["q_sd"][k, 1]),
                    "neu_phi_soma_median": float(fn["q_quants"][k, 1, 1]),
                    "neu_R_s_mean": float(fn["q_mean"][k, 2]),
                    "neu_R_s_sd": float(fn["q_sd"][k, 2]),
                    "neu_kappa_m_mean": float(fn["q_mean"][k, 3]),
                    "neu_D_i_mean": float(fn["q_mean"][k, 4]),
                    "neu_V_soma_pL_mean": float(fn["q_mean"][k, 5]),
                    "neu_tau_n_median_ms": float(fn["t_quants"][k, 0, 1]),
                    "neu_chi2": float(fn["chi2"][k]),
                    "neu_a_hat": float(fn["a"][k]),
                    "neu_ess": float(fn["ess"][k]),
                    # Voronoi_MADI
                    "madi_V": float(lib_obj.V[int(fm["idx"][k])]),
                    "madi_post_V": float(fm["q_mean"][k, 1]),
                    "madi_post_V_sd": float(fm["q_sd"][k, 1]),
                    "madi_kio": float(lib_obj.kio[int(fm["idx"][k])]),
                    "madi_post_kio": float(fm["q_mean"][k, 2]),
                    "madi_vi": float(lib_obj.vi[int(fm["idx"][k])]),
                    "madi_post_vi": float(np.exp(fm["q_mean"][k, 3])),
                    "madi_chi2": float(fm["chi2"][k]),
                    "madi_a_hat": float(fm["a"][k]),
                    "madi_fw_mass": float(fw_arr[k]),
                })

    btm_df = pd.DataFrame(btm_rows)
    assert int(btm_df.isna().sum().sum()) == 0, f"NaNs in boundary_transects_and_mixing: {btm_df.isna().sum()}"
    btm_df.to_csv(TABLES_DIR / "boundary_transects_and_mixing.csv", index=False)
    print(f"  Saved boundary_transects_and_mixing.csv ({len(btm_df)} rows) in {time.time() - t3:.1f}s", flush=True)
    print(f"[03] All 4 CSVs written with 0 NaNs in {time.time() - t0:.1f}s total.\n", flush=True)

    # =========================================================================
    # Concise Summary Table of the 12 ROIs (erode=0 and erode=1)
    # =========================================================================
    for ero in (0, 1):
        print(f"=== 12-ROI Summary (erode={ero}, mode=B2_shared, CDMD_real_ses01 vs C2_sub01) ===")
        hdr = (
            f"{'Rank':>4s} {'ROI':17s} | {'N5D CDMD phi':>16s} {'(c)':>5s} {'Rs':>5s} {'taun':>6s} | "
            f"{'N5D C2 phi':>16s} {'(c)':>5s} | {'MADI pVr':>8s} {'excC->2':>7s} {'fw_C/fw_2':>11s} | "
            f"{'N5D Vsr':>7s} {'pVsr':>7s} {'excPP':>6s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for ri, (rname, hrank) in enumerate(zip(roi_names, hist_ranks)):
            sub_nc = roi_summary_df[
                (roi_summary_df["dataset"] == "CDMD_real_ses01")
                & (roi_summary_df["mode"] == "B2_shared")
                & (roi_summary_df["roi_name"] == rname)
                & (roi_summary_df["erode"] == ero)
            ]
            sub_n2 = roi_summary_df[
                (roi_summary_df["dataset"] == "C2_sub01")
                & (roi_summary_df["mode"] == "B2_shared")
                & (roi_summary_df["roi_name"] == rname)
                & (roi_summary_df["erode"] == ero)
            ]
            sub_cw = cw_df[
                (cw_df["cdmd_group"] == "CDMD_real_ses01")
                & (cw_df["mode"] == "B2_shared")
                & (cw_df["roi_name"] == rname)
                & (cw_df["erode"] == ero)
            ]
            if len(sub_nc) == 0 or len(sub_n2) == 0 or len(sub_cw) == 0:
                print(f"{hrank:4d} {rname:17s} | (skipped: n_vox < 20)")
                continue
            rc = sub_nc.iloc[0]
            r2 = sub_n2.iloc[0]
            rw = sub_cw.iloc[0]
            print(
                f"{hrank:4d} {rname:17s} | "
                f"{rc['phi_soma_mean']:.3f} +/- {rc['phi_soma_sd']:.3f} {rc['phi_soma_sd_over_prior_sd']:.2f} "
                f"{rc['R_s_mean']:5.2f} {rc['tau_n_median_ms']:6.1f} | "
                f"{r2['phi_soma_mean']:.3f} +/- {r2['phi_soma_sd']:.3f} {r2['phi_soma_sd_over_prior_sd']:.2f} | "
                f"{rw['post_V_ratio']:8.3f} {rw['excess_tr_CDMDtoC2']:7.2f} "
                f"{rw['fw_mass_CDMD']:.1e}/{rw['fw_mass_C2']:.1e} | "
                f"{rw['neu_V_soma_ratio']:7.3f} {rw['neu_post_V_soma_ratio']:7.3f} {rw['neu_excess_tr_CDMDtoC2_PP']:6.2f}"
            )
        print()


if __name__ == "__main__":
    main()
