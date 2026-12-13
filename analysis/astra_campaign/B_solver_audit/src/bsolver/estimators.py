"""Tested estimators (N, N_eff, F2, F8, Fstar) with cancellation-free 2x2 exponentials & exact Jacobians.

Strictly isolated from physics_ref.py: uses closed-form vectorized 2x2 matrix exponentials (piecewise-constant
or 4th-order two-exponential Commutator-Free Magnus CF4) with exact Cayley-Hamilton Frechet derivatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import roots_legendre

from .design import AcquisitionGrid


@dataclass(frozen=True)
class EstimatorSpec:
    name: str  # "N", "N_eff", "F2", "F8", "Fstar", or calibration tag
    scheme: Literal["narrow", "narrow_eff", "pwc", "cf4"]
    ramp_intervals: int = 0
    n_orientation_nodes: int = 32
    transpose_a_c_mutant: bool = False
    reverse_ramp_mutant: bool = False
    zero_exchange: bool = False
    equal_scalar_D: float | None = None


def _gl_01(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = roots_legendre(int(n_nodes))
    return np.ascontiguousarray(0.5 * (x + 1.0), dtype=np.float64), np.ascontiguousarray(0.5 * w, dtype=np.float64)


def _build_steps_for_grid(
    grid: AcquisitionGrid,
    spec: EstimatorSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute step weights (h_Q, h_D) of shape (N_steps, M) for M grid points.

    Each chronological step s in 0..N_steps-1 applies exp(h_Q[s, m] * Q - h_D[s, m] * D(u)).
    """
    big_d = grid.Delta_ms
    small_d = grid.delta_ms
    b = grid.b_ms_um2
    m_pts = grid.size

    if spec.scheme == "narrow":
        h_q = big_d[None, :].copy()
        h_d = b[None, :].copy()
        return h_q, h_d

    if spec.scheme == "narrow_eff":
        h_q = (big_d - small_d / 3.0)[None, :].copy()
        h_d = b[None, :].copy()
        return h_q, h_d

    eff_t = big_d - small_d / 3.0
    q0_sq = np.where(b > 0.0, b / eff_t, 0.0)

    K = int(spec.ramp_intervals)
    if K < 1:
        raise ValueError(f"ramp_intervals must be >= 1 for {spec.scheme}, got {K}")

    if spec.scheme == "pwc":
        # K steps on ramp 1 + 1 flat step + K steps on ramp 2 = 2K + 1 steps
        j = np.arange(1, K + 1, dtype=np.float64)
        w1 = (3.0 * j * j - 3.0 * j + 1.0) / (3.0 * K * K)
        if spec.reverse_ramp_mutant:
            w1 = w1[::-1]
            w2 = w1  # deliberately mis-ordered ramp weights
        else:
            w2 = w1[::-1]

        dt_ramp = small_d / K  # (M,)
        dt_flat = big_d - small_d  # (M,)

        h_q_list = []
        h_d_list = []
        for s in range(K):
            h_q_list.append(dt_ramp)
            h_d_list.append(dt_ramp * q0_sq * w1[s])
        h_q_list.append(dt_flat)
        h_d_list.append(dt_flat * q0_sq)
        for s in range(K):
            h_q_list.append(dt_ramp)
            h_d_list.append(dt_ramp * q0_sq * w2[s])

        return np.vstack(h_q_list), np.vstack(h_d_list)

    if spec.scheme == "cf4":
        # 4th-order 2-exponential Commutator-Free Magnus integrator on each of K subintervals per ramp
        # For step [t0, t0+h], U = exp(h*(alpha2*A1 + alpha1*A2)) * exp(h*(alpha1*A1 + alpha2*A2))
        # Chronological application to state m: first factor (alpha1*A1 + alpha2*A2), second factor (alpha2*A1 + alpha1*A2)
        s3 = np.sqrt(3.0)
        c1 = 0.5 - s3 / 6.0
        c2 = 0.5 + s3 / 6.0
        alpha1 = 0.25 + s3 / 6.0
        alpha2 = 0.25 - s3 / 6.0

        dt_ramp = small_d / K
        half_dt = 0.5 * dt_ramp
        dt_flat = big_d - small_d

        h_q_list = []
        h_d_list = []
        # Ramp 1: q(t)/q0 = tau_norm in [0, 1]
        ramp_indices = list(range(K))
        if spec.reverse_ramp_mutant:
            ramp_indices = ramp_indices[::-1]

        for idx_k in ramp_indices:
            tau1 = (idx_k + c1) / K
            tau2 = (idx_k + c2) / K
            q1_sq = tau1 * tau1
            q2_sq = tau2 * tau2
            # First applied exponential: dt * (alpha1*A1 + alpha2*A2) => h_Q = 0.5*dt, h_D = dt*(alpha1*q1_sq + alpha2*q2_sq)
            # Second applied exponential: dt * (alpha2*A1 + alpha1*A2) => h_Q = 0.5*dt, h_D = dt*(alpha2*q1_sq + alpha1*q2_sq)
            w_first = alpha1 * q1_sq + alpha2 * q2_sq
            w_second = alpha2 * q1_sq + alpha1 * q2_sq
            if spec.reverse_ramp_mutant:
                w_first, w_second = w_second, w_first
            h_q_list.append(half_dt)
            h_d_list.append(dt_ramp * q0_sq * w_first)
            h_q_list.append(half_dt)
            h_d_list.append(dt_ramp * q0_sq * w_second)

        # Exact flat plateau
        h_q_list.append(dt_flat)
        h_d_list.append(dt_flat * q0_sq)

        # Ramp 2: q(t)/q0 = (K - idx_k - c)/K from 1 down to 0
        for idx_k in range(K):
            tau1 = (K - idx_k - c1) / K
            tau2 = (K - idx_k - c2) / K
            q1_sq = tau1 * tau1
            q2_sq = tau2 * tau2
            w_first = alpha1 * q1_sq + alpha2 * q2_sq
            w_second = alpha2 * q1_sq + alpha1 * q2_sq
            h_q_list.append(half_dt)
            h_d_list.append(dt_ramp * q0_sq * w_first)
            h_q_list.append(half_dt)
            h_d_list.append(dt_ramp * q0_sq * w_second)

        return np.vstack(h_q_list), np.vstack(h_d_list)

    raise ValueError(f"Unsupported scheme: {spec.scheme}")


def _exp2x2_and_frechet(
    hq: np.ndarray,       # (M, 1)
    hd: np.ndarray,       # (M, 1)
    u2: np.ndarray,       # (1, U)
    a: float,
    c: float,
    k: float,
    dn: float,
    de: float,
    with_jac: bool,
    scalar_mode: bool = False,
    zero_exch: bool = False,
):
    """Cancellation-free closed-form 2x2 exponential E = exp(hq*Q - hd*D(u)) and exact Frechet derivatives.

    Shapes: arrays broadcast to (M, U). Derivatives wrt (f, Dn, De, log_tau).
    """
    d1 = np.full_like(u2, dn) if scalar_mode else (dn * u2)  # (1, U)
    d2 = de  # scalar

    hd_d1 = hd * d1  # (M, U)
    hd_d2 = hd * d2  # (M, 1) -> broadcasts with (M, U)

    hq_a = hq * a
    hq_c = hq * c

    m11 = -hq_a - hd_d1
    m22 = -hq_c - hd_d2
    m12 = np.broadcast_to(hq_c, m11.shape)
    m21 = np.broadcast_to(hq_a, m11.shape)

    mu = 0.5 * (m11 + m22)
    eta = 0.5 * (m11 - m22)
    m12_m21 = hq_a * hq_c  # (M, 1) >= 0
    gamma = eta * eta + m12_m21
    rho = np.sqrt(gamma)

    # Nonnegative determinant without subtraction: det(M) = hd_d1*hd_d2 + hq_a*hd_d2 + hq_c*hd_d1 >= 0
    det_m = hd_d1 * hd_d2 + hq_a * hd_d2 + hq_c * hd_d1
    lam_minus = mu - rho  # <= 0, no cancellation
    lam_plus = np.where(lam_minus < 0.0, det_m / np.where(lam_minus < 0.0, lam_minus, -1.0), 0.0)

    exp_lp = np.exp(lam_plus)
    exp_lm = np.exp(lam_minus)
    exp_m2rho = np.exp(-2.0 * rho)

    # Non-cancelling weights w_plus = (rho + eta)/(2*rho), w_minus = (rho - eta)/(2*rho)
    abs_eta = np.abs(eta)
    sum_re = rho + abs_eta
    # When sum_re == 0 (rho == 0), both weights are 0.5
    safe_sum = np.where(sum_re > 0.0, sum_re, 1.0)
    small_part = np.where(sum_re > 0.0, m12_m21 / safe_sum, 0.0)
    two_rho = np.where(rho > 0.0, 2.0 * rho, 1.0)
    w_big = np.where(rho > 0.0, sum_re / two_rho, 0.5)
    w_small = np.where(rho > 0.0, small_part / two_rho, 0.5)

    w_plus = np.where(eta >= 0.0, w_big, w_small)
    w_minus = np.where(eta >= 0.0, w_small, w_big)

    e11 = w_plus * exp_lp + w_minus * exp_lm
    e22 = w_minus * exp_lp + w_plus * exp_lm

    # phi1 = exp(mu) * sinh(rho)/rho = exp(lam_plus) * (-expm1(-2*rho)) / (2*rho)
    small_rho = rho < 1e-4
    rho2 = gamma
    phi1_series = np.exp(mu) * (1.0 + rho2 * (1.0 / 6.0 + rho2 * (1.0 / 120.0 + rho2 / 5040.0)))
    phi1_exact = exp_lp * (-np.expm1(-2.0 * rho)) / two_rho
    phi1 = np.where(small_rho, phi1_series, phi1_exact)

    e12 = m12 * phi1
    e21 = m21 * phi1

    if not with_jac:
        return (e11, e12, e21, e22), None

    phi0 = 0.5 * exp_lp * (1.0 + exp_m2rho)
    # phi2 = (phi0 - phi1) / rho^2 = exp(mu) * sum_{n>=1} 2n/(2n+1)! * rho^(2n-2)
    med_rho = rho < 0.05
    phi2_series = np.exp(mu) * (
        1.0 / 3.0 + rho2 * (1.0 / 30.0 + rho2 * (1.0 / 840.0 + rho2 * (1.0 / 45360.0 + rho2 / 3991680.0)))
    )
    safe_rho2 = np.where(med_rho, 1.0, rho2)
    phi2 = np.where(med_rho, phi2_series, (phi0 - phi1) / safe_rho2)

    # Derivatives of M wrt 4 parameters (f, Dn, De, log_tau)
    # For each param p: dE = dphi0 * I + dphi1 * B + phi1 * dB
    # where B = [[eta, m12], [m21, -eta]], dphi0 = phi0*dmu + 0.5*phi1*dgamma, dphi1 = phi1*dmu + 0.5*phi2*dgamma
    dE_list = []

    # 0) wrt f: (assuming standard a=(1-f)k, c=fk; zero if zero_exch)
    if zero_exch:
        z0 = np.zeros_like(e11)
        dE_list.append((z0, z0, z0, z0))
    else:
        hq_k = hq * k
        # standard: a=(1-f)k => da=-k, dc=+k => dm11=+hq*k, dm12=+hq*k, dm21=-hq*k, dm22=-hq*k
        dmu_f = 0.0
        deta_f = hq_k
        dm12_f = hq_k
        dm21_f = -hq_k
        dgamma_f = 2.0 * eta * deta_f + m21 * dm12_f + m12 * dm21_f
        dphi0_f = 0.5 * phi1 * dgamma_f
        dphi1_f = 0.5 * phi2 * dgamma_f
        dE_list.append(
            (
                dphi0_f + dphi1_f * eta + phi1 * deta_f,
                dphi1_f * m12 + phi1 * dm12_f,
                dphi1_f * m21 + phi1 * dm21_f,
                dphi0_f - dphi1_f * eta - phi1 * deta_f,
            )
        )

    # 1) wrt Dn: dm11 = -hd * u2, others 0
    u2_eff = np.ones_like(u2) if scalar_mode else u2
    dmu_dn = -0.5 * hd * u2_eff
    deta_dn = dmu_dn
    dgamma_dn = 2.0 * eta * deta_dn
    dphi0_dn = phi0 * dmu_dn + 0.5 * phi1 * dgamma_dn
    dphi1_dn = phi1 * dmu_dn + 0.5 * phi2 * dgamma_dn
    dE_list.append(
        (
            dphi0_dn + dphi1_dn * eta + phi1 * deta_dn,
            dphi1_dn * m12,
            dphi1_dn * m21,
            dphi0_dn - dphi1_dn * eta - phi1 * deta_dn,
        )
    )

    # 2) wrt De: dm22 = -hd, others 0
    dmu_de = -0.5 * hd
    deta_de = +0.5 * hd
    dgamma_de = 2.0 * eta * deta_de
    dphi0_de = phi0 * dmu_de + 0.5 * phi1 * dgamma_de
    dphi1_de = phi1 * dmu_de + 0.5 * phi2 * dgamma_de
    dE_list.append(
        (
            dphi0_de + dphi1_de * eta + phi1 * deta_de,
            dphi1_de * m12,
            dphi1_de * m21,
            dphi0_de - dphi1_de * eta - phi1 * deta_de,
        )
    )

    # 3) wrt log_tau: dk/d(log_tau) = -k => da = -a, dc = -c
    if zero_exch:
        z0 = np.zeros_like(e11)
        dE_list.append((z0, z0, z0, z0))
    else:
        dm11_lt = hq_a
        dm12_lt = -hq_c
        dm21_lt = -hq_a
        dm22_lt = hq_c
        dmu_lt = 0.5 * (hq_a + hq_c)
        deta_lt = 0.5 * (hq_a - hq_c)
        dgamma_lt = 2.0 * eta * deta_lt + m21 * dm12_lt + m12 * dm21_lt
        dphi0_lt = phi0 * dmu_lt + 0.5 * phi1 * dgamma_lt
        dphi1_lt = phi1 * dmu_lt + 0.5 * phi2 * dgamma_lt
        dE_list.append(
            (
                dphi0_lt + dphi1_lt * eta + phi1 * deta_lt,
                dphi1_lt * m12 + phi1 * dm12_lt,
                dphi1_lt * m21 + phi1 * dm21_lt,
                dphi0_lt - dphi1_lt * eta - phi1 * deta_lt,
            )
        )

    return (e11, e12, e21, e22), dE_list


class PreparedEstimator:
    """Precomputed quadrature and step weights for fast, exact evaluation of an estimator on a grid."""

    def __init__(self, grid: AcquisitionGrid, spec: EstimatorSpec):
        self.grid = grid
        self.spec = spec
        self.u, self.wu = _gl_01(spec.n_orientation_nodes)
        self.u2 = (self.u * self.u)[None, :]  # (1, U)
        self.h_q, self.h_d = _build_steps_for_grid(grid, spec)  # (S, M)
        self.n_steps = int(self.h_q.shape[0])

    @property
    def exp_evals_per_call(self) -> int:
        return int(self.n_steps * self.grid.size * self.spec.n_orientation_nodes)

    def integrated_b(self) -> np.ndarray:
        return np.sum(self.h_d, axis=0)

    def evaluate(
        self,
        params: np.ndarray,
        with_jac: bool = False,
        return_populations: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Evaluate signal S (M,) and optionally Jacobian dS/d(f, Dn, De, log_tau) of shape (M, 4).

        params: (f, Dn, De, tau_ms).
        """
        f, dn, de, tau = [float(x) for x in params]
        if self.spec.equal_scalar_D is not None:
            dn = float(self.spec.equal_scalar_D)
            de = float(self.spec.equal_scalar_D)
            scalar_mode = True
        else:
            scalar_mode = False

        if self.spec.zero_exchange:
            k = 0.0
            a = 0.0
            c = 0.0
        else:
            k = 1.0 / tau
            a = (1.0 - f) * k
            c = f * k
            if self.spec.transpose_a_c_mutant:
                a, c = c, a

        m_pts = self.grid.size
        n_u = self.spec.n_orientation_nodes

        m0 = np.full((m_pts, n_u), f, dtype=np.float64)
        m1 = np.full((m_pts, n_u), 1.0 - f, dtype=np.float64)

        if with_jac:
            if self.spec.transpose_a_c_mutant:
                raise ValueError("Analytic Jacobian not used for transpose mutant check")
            dm0 = [np.zeros((m_pts, n_u), dtype=np.float64) for _ in range(4)]
            dm1 = [np.zeros((m_pts, n_u), dtype=np.float64) for _ in range(4)]
            dm0[0].fill(1.0)
            dm1[0].fill(-1.0)

        for s in range(self.n_steps):
            hq_s = self.h_q[s, :, None]  # (M, 1)
            hd_s = self.h_d[s, :, None]  # (M, 1)
            (e11, e12, e21, e22), dE = _exp2x2_and_frechet(
                hq=hq_s,
                hd=hd_s,
                u2=self.u2,
                a=a,
                c=c,
                k=k,
                dn=dn,
                de=de,
                with_jac=with_jac,
                scalar_mode=scalar_mode,
                zero_exch=self.spec.zero_exchange,
            )
            if with_jac and dE is not None:
                for p_idx in range(4):
                    de11, de12, de21, de22 = dE[p_idx]
                    new_dm0 = e11 * dm0[p_idx] + e12 * dm1[p_idx] + de11 * m0 + de12 * m1
                    new_dm1 = e21 * dm0[p_idx] + e22 * dm1[p_idx] + de21 * m0 + de22 * m1
                    dm0[p_idx] = new_dm0
                    dm1[p_idx] = new_dm1

            next_m0 = e11 * m0 + e12 * m1
            next_m1 = e21 * m0 + e22 * m1
            m0, m1 = next_m0, next_m1

        if return_populations:
            return np.stack([m0, m1], axis=0)  # (2, M, U)

        sig = (m0 + m1) @ self.wu  # (M,)
        if not with_jac:
            return sig

        jac = np.empty((m_pts, 4), dtype=np.float64)
        for p_idx in range(4):
            jac[:, p_idx] = (dm0[p_idx] + dm1[p_idx]) @ self.wu
        return sig, jac

    def evaluate_first_ramp_state(
        self,
        params: np.ndarray,
        Delta_ms: float,
        delta_ms: float,
        b_ms_um2: float,
        u_nodes: np.ndarray,
    ) -> np.ndarray:
        """Return intermediate state m(delta, u) of shape (2, len(u_nodes)) at the end of ramp 1."""
        one_grid = AcquisitionGrid(
            name="one_point",
            Delta_ms=np.array([Delta_ms], dtype=np.float64),
            delta_ms=np.array([delta_ms], dtype=np.float64),
            b_ms_um2=np.array([b_ms_um2], dtype=np.float64),
        )
        h_q, h_d = _build_steps_for_grid(one_grid, self.spec)
        if self.spec.scheme == "pwc":
            n_ramp1 = self.spec.ramp_intervals
        elif self.spec.scheme == "cf4":
            n_ramp1 = 2 * self.spec.ramp_intervals
        else:
            raise ValueError("First ramp state applies only to finite-pulse schemes")

        f, dn, de, tau = [float(x) for x in params]
        k = 1.0 / tau
        a = (1.0 - f) * k
        c = f * k
        if self.spec.transpose_a_c_mutant:
            a, c = c, a

        u2 = (u_nodes * u_nodes)[None, :]
        m0 = np.full((1, u_nodes.shape[0]), f, dtype=np.float64)
        m1 = np.full((1, u_nodes.shape[0]), 1.0 - f, dtype=np.float64)

        for s in range(n_ramp1):
            (e11, e12, e21, e22), _ = _exp2x2_and_frechet(
                hq=h_q[s, :, None],
                hd=h_d[s, :, None],
                u2=u2,
                a=a,
                c=c,
                k=k,
                dn=dn,
                de=de,
                with_jac=False,
            )
            m0, m1 = e11 * m0 + e12 * m1, e21 * m0 + e22 * m1

        return np.vstack([m0[0], m1[0]])


def make_standard_arm_specs(
    fstar_scheme: Literal["pwc", "cf4"],
    fstar_ramp_intervals: int,
    n_orientation_nodes: int = 32,
) -> dict[str, EstimatorSpec]:
    return {
        "N": EstimatorSpec(name="N", scheme="narrow", ramp_intervals=0, n_orientation_nodes=n_orientation_nodes),
        "F2": EstimatorSpec(name="F2", scheme="pwc", ramp_intervals=2, n_orientation_nodes=n_orientation_nodes),
        "F8": EstimatorSpec(name="F8", scheme="pwc", ramp_intervals=8, n_orientation_nodes=n_orientation_nodes),
        "Fstar": EstimatorSpec(
            name="Fstar",
            scheme=fstar_scheme,
            ramp_intervals=fstar_ramp_intervals,
            n_orientation_nodes=n_orientation_nodes,
        ),
    }
