"""Exact no-exchange compartment signals per encoding column (for the compartment-T2 stress test).

ECS: exp(-b D_e). Neurites: infinitely long sticks, Gaussian along the axis -> exp(-D_i sum_g n^T B_g n), powder
averaged (multi-group FEXI: cross-covariance between zero-moment blocks vanishes for free 1-D diffusion, so
<cos phi_f cos phi_r> = product). Soma: impermeable sphere, Gaussian-phase approximation (sim/gpa_sphere.py);
two-group FEXI via <cos a cos b> = (E[g_f + g_r] + E[g_f - g_r]) / 2, which keeps the restricted cross term.
"""
from functools import lru_cache

import numpy as np

from analysis.neuropil_waveform_pilot.sim import gpa_sphere
from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet, btensor_of_column, reconstruct_waveform
from analysis.neuropil_waveform_pilot.stage2 import common as C

ENC = EncodingSet.from_npz(C.PILOT / "sim" / "encodings" / "encodings.npz")
NC = ENC.n_cols


def _fib_sphere(n=3000):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    ph = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


DIRS = _fib_sphere()
BT = [btensor_of_column(ENC, c) for c in range(NC)]          # per-group B, s/mm^2
BSUM = np.array([b.sum(0) for b in BT])                      # (C, 3, 3)
B_TOT = np.array([np.trace(b) for b in BSUM])
WF = [reconstruct_waveform(ENC, c) for c in range(NC)]


def stick_powder(D_i):
    q = np.einsum("ni,cij,nj->cn", DIRS, BSUM, DIRS) / 1000.0  # ms/um^2
    return np.exp(-D_i * q).mean(1)


@lru_cache(maxsize=64)
def sphere(R, D_i):
    out = np.ones(NC)
    for c in range(NC):
        w = WF[c]
        if not np.any(w):
            continue
        if w.shape[0] == 1:
            out[c] = np.exp(gpa_sphere.ln_E(w[0], 0.5, R, D_i))
        else:
            out[c] = 0.5 * (np.exp(gpa_sphere.ln_E(w[0] + w[1], 0.5, R, D_i)) +
                            np.exp(gpa_sphere.ln_E(w[0] - w[1], 0.5, R, D_i)))
    return out


def compartment_signals(theta):
    """(C, 3) no-exchange signals (ECS, SOMA, NEURITE) and fractions (3,)."""
    v, phi, R, kappa, D_i = [float(x) for x in theta]
    D_e = 3.0 / (1.0 + 0.8 * v)
    S = np.stack([np.exp(-B_TOT / 1000.0 * D_e), sphere(round(R, 6), round(D_i, 6)), stick_powder(D_i)], 1)
    f = np.array([1 - v, v * phi, v * (1 - phi)])
    return S, f


def t2_perturbation(theta, prot, t2=C.T2_COMP, t2_ref=C.T2_REF):
    """Per protocol row: T2-reweighted normalised signal minus the T2-matched one, in the no-exchange model."""
    S, f = compartment_signals(theta)
    T2 = np.array([t2["ecs"], t2["soma"], t2["neurite"]])
    te = prot.te[:, None]
    wgt = f[None, :] * np.exp(-te / T2[None, :]) / np.exp(-te / t2_ref)  # (R, 3)
    Sr = S[prot.col]                                                       # (R, 3)
    return (wgt * Sr).sum(1) - (f[None, :] * Sr).sum(1)
