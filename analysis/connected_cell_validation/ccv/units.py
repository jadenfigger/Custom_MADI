"""Units, constants and the acquisition table shared by every ccv module (lead-owned).

Internal units: length um, time ms, diffusivity um^2/ms, volume um^3 (1 pL = 1000 um^3),
permeability kappa um/ms, rates ms^-1 (x1000 -> s^-1 in reports), b in ms/um^2
(b[ms/um^2] = b[s/mm^2] / 1000).

Rectangular finite-pulse PGSE (idealized experiment, no ramps), lobes [0, delta] and
[Delta, Delta + delta] with opposite effective sign:
    dM = Y(delta) + Y(Delta) - Y(Delta + delta),   Y(t) = int_0^t r(t') dt'   [um*ms]
    phase = K * (n . dM),   K = sqrt(b / (delta^2 (Delta - delta/3)))         [1/(um*ms)]
This is the same identity as madi/signal.py (`Y(delta)+Y(Delta)-Y(Delta+delta)`).
Free diffusion: E[cos(phase)] = exp(-b D) exactly in the continuum.
Hardware gradient: gamma*G [1/(um*ms)] = 0.26752218744 * G[T/m]  ->  G = K / 0.26752218744 T/m.
"""
from __future__ import annotations

import math

import numpy as np

GAMMA_SI = 2.6752218744e8            # rad s^-1 T^-1
GAMMA_UM_MS_PER_T_M = GAMMA_SI * 1e-9  # (1/(um*ms)) per (T/m) = 0.26752...
PL_PER_UM3 = 1e-3

# --- timing pairs (delta, Delta) in ms. Index order is part of the output schema. -------------
# 0-3: the two acquired protocols (CDMD: delta 8, Delta 19/49; Connectome 2.0: delta 6, Delta 13/30)
# 4-7: crossed timing control (each pulse width with the other protocol's separations)
TIMING_PAIRS = np.array([
    [8.0, 19.0], [8.0, 49.0],      # CDMD
    [6.0, 13.0], [6.0, 30.0],      # C2
    [8.0, 13.0], [8.0, 30.0],      # crossed: delta 8 with C2 separations
    [6.0, 19.0], [6.0, 49.0],      # crossed: delta 6 with CDMD separations
], dtype=np.float64)
N_PAIRS = TIMING_PAIRS.shape[0]
PAIR_LABELS = ["d8_D19", "d8_D49", "d6_D13", "d6_D30", "d8_D13", "d8_D30", "d6_D19", "d6_D49"]

# Snapshot times (ms) at which Y is recorded: union of delta, Delta, Delta+delta over all pairs.
SNAP_TIMES_MS = np.array(sorted({float(t) for d, D in TIMING_PAIRS for t in (d, D, D + d)}),
                         dtype=np.float64)
T_MAX_MS = float(SNAP_TIMES_MS.max())  # 57 ms
N_SNAP = SNAP_TIMES_MS.size            # 13


def snap_index(t_ms: float) -> int:
    i = int(np.flatnonzero(np.isclose(SNAP_TIMES_MS, t_ms))[0])
    return i


# (i_delta, i_Delta, i_sum) snapshot indices per timing pair, for dM = Y[i_d] + Y[i_D] - Y[i_s]
PAIR_SNAP_IDX = np.array([[snap_index(d), snap_index(D), snap_index(D + d)] for d, D in TIMING_PAIRS],
                         dtype=np.int64)

# --- b-values (s/mm^2) ---------------------------------------------------------------------
# Nine-shell layout actually acquired (run_joint18_transfer.SH_CDMD / SH_C2):
B_SHORT = (1500.0, 2400.0, 3450.0, 4750.0, 6000.0)   # short separation (19 or 13 ms)
B_LONG = (2300.0, 4250.0, 6750.0, 9850.0)            # long separation (49 or 30 ms)
N_DIR_9 = np.array([32, 64, 64, 64, 64, 32, 64, 64, 64], dtype=np.float64)  # directions per shell
# Universal-library grid (madi_dense_universal_remediated.npz b_values): 0..12000 step 500.
B_UNIVERSAL = tuple(float(x) for x in np.arange(0.0, 12000.0 + 1.0, 500.0))
# Every pair is evaluated on the same 32 b-values (universal grid + both nine-shell lists),
# so crossed-timing and common-b comparisons need no interpolation.
B_COLUMNS = np.array(sorted(set(B_UNIVERSAL) | set(B_SHORT) | set(B_LONG)), dtype=np.float64)
N_B = B_COLUMNS.size  # 32


def b_col(b_s_mm2: float) -> int:
    return int(np.flatnonzero(np.isclose(B_COLUMNS, b_s_mm2))[0])


def nine_shell_columns(pair_short: int, pair_long: int):
    """[(pair_index, b_column_index)] for the 9 acquired shells of a protocol (short then long)."""
    return [(pair_short, b_col(b)) for b in B_SHORT] + [(pair_long, b_col(b)) for b in B_LONG]


PROTOCOLS = {
    # name: (short pair index, long pair index)
    "CDMD": (0, 1),
    "C2": (2, 3),
    "X_d8_D13-30": (4, 5),
    "X_d6_D19-49": (6, 7),
}


def k_of_b(b_s_mm2, delta_ms, Delta_ms):
    """Phase factor K [1/(um*ms)] such that phase = K * (n . dM) for rectangular PGSE."""
    b = np.asarray(b_s_mm2, dtype=np.float64) / 1000.0
    return np.sqrt(b / (delta_ms ** 2 * (Delta_ms - delta_ms / 3.0)))


def gradient_mT_per_m(b_s_mm2, delta_ms, Delta_ms):
    return k_of_b(b_s_mm2, delta_ms, Delta_ms) / GAMMA_UM_MS_PER_T_M * 1e3


K_TABLE = np.array([[float(k_of_b(b, d, D)) for b in B_COLUMNS] for d, D in TIMING_PAIRS])  # (8, 32)

# Fixed direction set for direction-resolved signals (angular convergence check): Fibonacci
# sphere, N_DIR_SET points, deterministic (no RNG). Antipodal pairs are not merged.
N_DIR_SET = 64


def fibonacci_directions(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    phi = math.pi * (1.0 + math.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


DIRS = fibonacci_directions(N_DIR_SET)

# Working discrepancy scale used across the project (sigma_m, fraction of baseline).
SIGMA_M = 0.010934
