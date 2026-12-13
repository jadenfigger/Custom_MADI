"""Independent adaptive high-order ODE reference generator and cross-validation physics.

Strictly isolated from estimators.py: shares no numerical propagator kernel with N, F2, F8, or Fstar.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.special import erf, roots_legendre

from .design import AcquisitionGrid


def gauss_legendre_01(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights mapped to [0, 1]."""
    x, w = roots_legendre(int(n_nodes))
    u = 0.5 * (x + 1.0)
    wu = 0.5 * w
    return np.ascontiguousarray(u, dtype=np.float64), np.ascontiguousarray(wu, dtype=np.float64)


def clenshaw_curtis_01(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent Clenshaw-Curtis quadrature nodes and weights on [0, 1] (n_nodes >= 3)."""
    n = int(n_nodes) - 1
    theta = np.pi * np.arange(n + 1, dtype=np.float64) / n
    x = np.cos(theta)  # in [-1, 1], descending
    w = np.zeros(n + 1, dtype=np.float64)
    ii = np.arange(1, n)
    v = np.ones(n - 1, dtype=np.float64)
    if n % 2 == 0:
        w[0] = 1.0 / (n * n - 1.0)
        w[n] = w[0]
        for k in range(1, n // 2):
            v -= 2.0 * np.cos(2.0 * k * theta[1:-1]) / (4.0 * k * k - 1.0)
        v -= np.cos(n * theta[1:-1]) / (n * n - 1.0)
    else:
        w[0] = 1.0 / (n * n)
        w[n] = w[0]
        for k in range(1, (n - 1) // 2 + 1):
            v -= 2.0 * np.cos(2.0 * k * theta[1:-1]) / (4.0 * k * k - 1.0)
    w[1:-1] = 2.0 * v / n
    # Sort ascending on [0, 1]
    order = np.argsort(x)
    u = 0.5 * (x[order] + 1.0)
    wu = 0.5 * w[order]
    return np.ascontiguousarray(u, dtype=np.float64), np.ascontiguousarray(wu, dtype=np.float64)


def build_exchange_matrix(f: float, tau_ms: float, zero_exchange: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return equilibrium vector p (2,) and exchange rate matrix Q (2,2)."""
    p = np.array([f, 1.0 - f], dtype=np.float64)
    if zero_exchange:
        Q = np.zeros((2, 2), dtype=np.float64)
    else:
        k = 1.0 / float(tau_ms)
        a = (1.0 - f) * k
        c = f * k
        Q = np.array([[-a, c], [a, -c]], dtype=np.float64)
    return p, Q


def pgse_q0(Delta_ms: float, delta_ms: float, b_ms_um2: float) -> float:
    if b_ms_um2 <= 0.0:
        return 0.0
    eff_t = Delta_ms - delta_ms / 3.0
    if eff_t <= 0.0:
        raise ValueError(f"Invalid PGSE timing Delta={Delta_ms}, delta={delta_ms}")
    return float(np.sqrt(b_ms_um2 / eff_t))


def pgse_q_of_t(t_ms: float, Delta_ms: float, delta_ms: float, b_ms_um2: float) -> float:
    q0 = pgse_q0(Delta_ms, delta_ms, b_ms_um2)
    if q0 == 0.0:
        return 0.0
    if t_ms <= 0.0 or t_ms >= Delta_ms + delta_ms:
        return 0.0
    if t_ms < delta_ms:
        return q0 * (t_ms / delta_ms)
    if t_ms <= Delta_ms:
        return q0
    return q0 * ((Delta_ms + delta_ms - t_ms) / delta_ms)


def numerical_b_closure(Delta_ms: float, delta_ms: float, b_ms_um2: float) -> float:
    """Integrate q(t)^2 across exact breakpoints [0, delta], [delta, Delta], [Delta, Delta+delta]."""
    i1, _ = quad(lambda t: pgse_q_of_t(t, Delta_ms, delta_ms, b_ms_um2) ** 2, 0.0, delta_ms, epsabs=1e-13, epsrel=1e-13)
    i2, _ = quad(lambda t: pgse_q_of_t(t, Delta_ms, delta_ms, b_ms_um2) ** 2, delta_ms, Delta_ms, epsabs=1e-13, epsrel=1e-13)
    i3, _ = quad(
        lambda t: pgse_q_of_t(t, Delta_ms, delta_ms, b_ms_um2) ** 2,
        Delta_ms,
        Delta_ms + delta_ms,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    return float(i1 + i2 + i3)


def _expm_2x2_pade66(A: np.ndarray) -> np.ndarray:
    """Vectorized [6/6] Pade scaling-and-squaring matrix exponential for (..., 2, 2) arrays.

    Algorithmically independent of both DOP853 and estimators.py's closed-form Cayley-Hamilton formula.
    """
    norm_inf = np.max(np.sum(np.abs(A), axis=-1), axis=-1)
    max_norm = float(np.max(norm_inf))
    s = max(0, int(np.ceil(np.log2(max(max_norm / 0.125, 1.0)))))
    Y = A * (0.5 ** s)

    def matmul2(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
        out = np.empty_like(X)
        out[..., 0, 0] = X[..., 0, 0] * Z[..., 0, 0] + X[..., 0, 1] * Z[..., 1, 0]
        out[..., 0, 1] = X[..., 0, 0] * Z[..., 0, 1] + X[..., 0, 1] * Z[..., 1, 1]
        out[..., 1, 0] = X[..., 1, 0] * Z[..., 0, 0] + X[..., 1, 1] * Z[..., 1, 0]
        out[..., 1, 1] = X[..., 1, 0] * Z[..., 0, 1] + X[..., 1, 1] * Z[..., 1, 1]
        return out

    Y2 = matmul2(Y, Y)
    Y4 = matmul2(Y2, Y2)
    Y6 = matmul2(Y4, Y2)

    ident = np.zeros_like(Y)
    ident[..., 0, 0] = 1.0
    ident[..., 1, 1] = 1.0

    U = matmul2(Y, 332640.0 * ident + 10080.0 * Y2 + 42.0 * Y4)
    V = 665280.0 * ident + 75600.0 * Y2 + 840.0 * Y4 + 1.0 * Y6

    num = V + U
    den = V - U
    # Exact 2x2 linear solve den @ R = num via Cramer's rule (den is near 665280*I, condition number ~ 1)
    det_den = den[..., 0, 0] * den[..., 1, 1] - den[..., 0, 1] * den[..., 1, 0]
    inv_det = 1.0 / det_den
    den_inv = np.empty_like(den)
    den_inv[..., 0, 0] = den[..., 1, 1] * inv_det
    den_inv[..., 0, 1] = -den[..., 0, 1] * inv_det
    den_inv[..., 1, 0] = -den[..., 1, 0] * inv_det
    den_inv[..., 1, 1] = den[..., 0, 0] * inv_det

    R = matmul2(den_inv, num)
    for _ in range(s):
        R = matmul2(R, R)
    return R


def _evolve_grouped_pgse_adaptive(
    p: np.ndarray,
    Q: np.ndarray,
    d1_u: np.ndarray,
    d2_u: np.ndarray,
    Delta_ms: float,
    delta_ms: float,
    b_shells: np.ndarray,
    method: str = "DOP853",
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> np.ndarray:
    """Adaptive high-order ODE evolution across exact breakpoints for all b-shells sharing (Delta, delta).
    Returns m_final of shape (2, B, N_u).
    """
    n_b = b_shells.shape[0]
    n_u = d1_u.shape[0]
    m0 = np.empty((2, n_b, n_u), dtype=np.float64)
    m0[0, :, :] = p[0]
    m0[1, :, :] = p[1]
    y = m0.ravel().copy()
    half = n_b * n_u

    q0_sq = np.array([pgse_q0(Delta_ms, delta_ms, float(b)) ** 2 for b in b_shells], dtype=np.float64)[:, None]  # (B, 1)
    q0_sq_d1 = (q0_sq * d1_u[None, :]).ravel()  # (B*U,)
    q0_sq_d2 = (q0_sq * d2_u[None, :]).ravel()  # (B*U,)
    q00, q01 = Q[0, 0], Q[0, 1]
    q10, q11 = Q[1, 0], Q[1, 1]

    def make_rhs(scale_func):
        def rhs(t: float, state: np.ndarray) -> np.ndarray:
            sc = scale_func(t)
            s0 = state[:half]
            s1 = state[half:]
            out = np.empty_like(state)
            out[:half] = (q00 - sc * q0_sq_d1) * s0 + q01 * s1
            out[half:] = q10 * s0 + (q11 - sc * q0_sq_d2) * s1
            return out

        return rhs

    if delta_ms > 0.0:
        inv_d2 = 1.0 / (delta_ms * delta_ms)
        sol1 = solve_ivp(make_rhs(lambda t: t * t * inv_d2), (0.0, delta_ms), y, method=method, rtol=rtol, atol=atol)
        if not sol1.success:
            raise RuntimeError(f"Reference ODE failed on ramp 1: {sol1.message}")
        y = sol1.y[:, -1]

    if Delta_ms > delta_ms:
        sol2 = solve_ivp(make_rhs(lambda _t: 1.0), (delta_ms, Delta_ms), y, method=method, rtol=rtol, atol=atol)
        if not sol2.success:
            raise RuntimeError(f"Reference ODE failed on flat segment: {sol2.message}")
        y = sol2.y[:, -1]

    if delta_ms > 0.0:
        inv_d2 = 1.0 / (delta_ms * delta_ms)
        t_end = Delta_ms + delta_ms
        sol3 = solve_ivp(
            make_rhs(lambda t: ((t_end - t) ** 2) * inv_d2),
            (Delta_ms, t_end),
            y,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol3.success:
            raise RuntimeError(f"Reference ODE failed on ramp 2: {sol3.message}")
        y = sol3.y[:, -1]

    return y.reshape(2, n_b, n_u)


def _evolve_single_pgse_adaptive(
    p: np.ndarray,
    Q: np.ndarray,
    d1_u: np.ndarray,
    d2_u: np.ndarray,
    Delta_ms: float,
    delta_ms: float,
    b_ms_um2: float,
    method: str = "DOP853",
    rtol: float = 1e-11,
    atol: float = 1e-13,
    stop_after_first_ramp: bool = False,
) -> np.ndarray:
    """Adaptive high-order ODE evolution across exact breakpoints; returns m_final of shape (2, N_u)."""
    n_u = d1_u.shape[0]
    m0 = np.empty((2, n_u), dtype=np.float64)
    m0[0, :] = p[0]
    m0[1, :] = p[1]
    y = m0.ravel().copy()

    q0 = pgse_q0(Delta_ms, delta_ms, b_ms_um2)
    q0_sq = q0 * q0
    q00, q01 = Q[0, 0], Q[0, 1]
    q10, q11 = Q[1, 0], Q[1, 1]

    def make_rhs(q2_func):
        def rhs(t: float, state: np.ndarray) -> np.ndarray:
            q2 = q2_func(t)
            s0 = state[:n_u]
            s1 = state[n_u:]
            out = np.empty_like(state)
            out[:n_u] = (q00 - q2 * d1_u) * s0 + q01 * s1
            out[n_u:] = q10 * s0 + (q11 - q2 * d2_u) * s1
            return out

        return rhs

    # Segment 1: [0, delta]
    if delta_ms > 0.0:
        inv_d2 = 1.0 / (delta_ms * delta_ms)
        sol1 = solve_ivp(
            make_rhs(lambda t: q0_sq * (t * t * inv_d2)),
            (0.0, delta_ms),
            y,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol1.success:
            raise RuntimeError(f"Reference ODE failed on ramp 1: {sol1.message}")
        y = sol1.y[:, -1]

    if stop_after_first_ramp:
        return y.reshape(2, n_u)

    # Segment 2: [delta, Delta]
    if Delta_ms > delta_ms:
        sol2 = solve_ivp(
            make_rhs(lambda _t: q0_sq),
            (delta_ms, Delta_ms),
            y,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol2.success:
            raise RuntimeError(f"Reference ODE failed on flat segment: {sol2.message}")
        y = sol2.y[:, -1]

    # Segment 3: [Delta, Delta + delta]
    if delta_ms > 0.0:
        inv_d2 = 1.0 / (delta_ms * delta_ms)
        t_end = Delta_ms + delta_ms
        sol3 = solve_ivp(
            make_rhs(lambda t: q0_sq * ((t_end - t) ** 2 * inv_d2)),
            (Delta_ms, t_end),
            y,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol3.success:
            raise RuntimeError(f"Reference ODE failed on ramp 2: {sol3.message}")
        y = sol3.y[:, -1]

    return y.reshape(2, n_u)


def reference_signal_grid(
    params: np.ndarray,
    grid: AcquisitionGrid,
    n_u: int = 96,
    quad_rule: Literal["gauss_legendre", "clenshaw_curtis"] = "gauss_legendre",
    method: str = "DOP853",
    rtol: float = 1e-11,
    atol: float = 1e-13,
    zero_exchange: bool = False,
    equal_scalar_D: float | None = None,
    return_min_pop: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Compute reference signals over an AcquisitionGrid via adaptive ODE + quadrature."""
    f, dn, de, tau = [float(x) for x in params]
    p, Q = build_exchange_matrix(f, tau, zero_exchange=zero_exchange)

    if quad_rule == "gauss_legendre":
        u, wu = gauss_legendre_01(n_u)
    elif quad_rule == "clenshaw_curtis":
        u, wu = clenshaw_curtis_01(n_u)
    else:
        raise ValueError(f"Unknown quadrature rule: {quad_rule}")

    if equal_scalar_D is not None:
        d1_u = np.full_like(u, float(equal_scalar_D))
        d2_u = np.full_like(u, float(equal_scalar_D))
    else:
        d1_u = dn * (u * u)
        d2_u = np.full_like(u, de)

    signals = np.empty(grid.size, dtype=np.float64)
    min_pop = np.inf
    # Group indices by identical (Delta_ms, delta_ms) timing pairs so breakpoints are exact and shared
    pair_map: dict[tuple[float, float], list[int]] = {}
    for i in range(grid.size):
        key = (float(grid.Delta_ms[i]), float(grid.delta_ms[i]))
        pair_map.setdefault(key, []).append(i)

    for (big_d, small_d), idxs in pair_map.items():
        b_sub = grid.b_ms_um2[idxs]
        m_grp = _evolve_grouped_pgse_adaptive(
            p=p,
            Q=Q,
            d1_u=d1_u,
            d2_u=d2_u,
            Delta_ms=big_d,
            delta_ms=small_d,
            b_shells=b_sub,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        min_pop = min(min_pop, float(np.min(m_grp)))
        s_bu = m_grp[0] + m_grp[1]  # (B, U)
        signals[idxs] = s_bu @ wu

    if return_min_pop:
        return signals, min_pop
    return signals


def reference_first_ramp_state(
    params: np.ndarray,
    Delta_ms: float,
    delta_ms: float,
    b_ms_um2: float,
    u_nodes: np.ndarray,
) -> np.ndarray:
    """Independent DOP853 intermediate state m(delta, u) at the end of the first ramp."""
    f, dn, de, tau = [float(x) for x in params]
    p, Q = build_exchange_matrix(f, tau, zero_exchange=False)
    d1_u = dn * (u_nodes * u_nodes)
    d2_u = np.full_like(u_nodes, de)
    return _evolve_single_pgse_adaptive(
        p=p,
        Q=Q,
        d1_u=d1_u,
        d2_u=d2_u,
        Delta_ms=Delta_ms,
        delta_ms=delta_ms,
        b_ms_um2=b_ms_um2,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        stop_after_first_ramp=True,
    )


def reference_time_ordered_expm_grid(
    params: np.ndarray,
    grid: AcquisitionGrid,
    n_ramp_steps: int = 128,
    n_u: int = 129,
) -> np.ndarray:
    """Separately implemented time-ordered exponential product using explicit-commutator 4th-order Magnus
    with [6/6] Pade scaling-and-squaring + Clenshaw-Curtis quadrature (independent of DOP853 and estimators.py).
    """
    f, dn, de, tau = [float(x) for x in params]
    p, Q = build_exchange_matrix(f, tau, zero_exchange=False)
    u, wu = clenshaw_curtis_01(n_u)

    K = int(n_ramp_steps)
    s3 = np.sqrt(3.0)
    c1 = 0.5 - s3 / 6.0
    c2 = 0.5 + s3 / 6.0

    m_pts = grid.size
    big_d = grid.Delta_ms[:, None]  # (M, 1)
    small_d = grid.delta_ms[:, None]  # (M, 1)
    b = grid.b_ms_um2[:, None]  # (M, 1)
    q0_sq = np.where(b > 0.0, b / (big_d - small_d / 3.0), 0.0)  # (M, 1)
    dt = small_d / K  # (M, 1)
    dt_flat = big_d - small_d  # (M, 1)

    d1 = (dn * u * u)[None, :]  # (1, U)
    d2 = np.full((1, n_u), de, dtype=np.float64)

    def make_A(q_sq_mu: np.ndarray) -> np.ndarray:
        A = np.empty((m_pts, n_u, 2, 2), dtype=np.float64)
        A[:, :, 0, 0] = Q[0, 0] - q_sq_mu * d1
        A[:, :, 0, 1] = Q[0, 1]
        A[:, :, 1, 0] = Q[1, 0]
        A[:, :, 1, 1] = Q[1, 1] - q_sq_mu * d2
        return A

    def comm_2x2(A2: np.ndarray, A1: np.ndarray) -> np.ndarray:
        C = np.empty_like(A1)
        # [A2, A1] = A2@A1 - A1@A2
        C[..., 0, 0] = A2[..., 0, 1] * A1[..., 1, 0] - A1[..., 0, 1] * A2[..., 1, 0]
        C[..., 0, 1] = (A2[..., 0, 0] - A2[..., 1, 1]) * A1[..., 0, 1] - (A1[..., 0, 0] - A1[..., 1, 1]) * A2[..., 0, 1]
        C[..., 1, 0] = (A2[..., 1, 1] - A2[..., 0, 0]) * A1[..., 1, 0] - (A1[..., 1, 1] - A1[..., 0, 0]) * A2[..., 1, 0]
        C[..., 1, 1] = -C[..., 0, 0]
        return C

    m_vec = np.empty((m_pts, n_u, 2), dtype=np.float64)
    m_vec[:, :, 0] = p[0]
    m_vec[:, :, 1] = p[1]

    dt_4d = dt[:, :, None, None]
    c_pref = (s3 / 12.0) * (dt_4d * dt_4d)

    for s in range(K):
        A1 = make_A(q0_sq * (((s + c1) / K) ** 2))
        A2 = make_A(q0_sq * (((s + c2) / K) ** 2))
        omega = 0.5 * dt_4d * (A1 + A2) + c_pref * comm_2x2(A2, A1)
        E = _expm_2x2_pade66(omega)
        m_vec = np.einsum("muij,muj->mui", E, m_vec)

    omega_flat = dt_flat[:, :, None, None] * make_A(q0_sq * np.ones((1, n_u)))
    E_flat = _expm_2x2_pade66(omega_flat)
    m_vec = np.einsum("muij,muj->mui", E_flat, m_vec)

    for s in range(K):
        A1 = make_A(q0_sq * (((K - s - c1) / K) ** 2))
        A2 = make_A(q0_sq * (((K - s - c2) / K) ** 2))
        omega = 0.5 * dt_4d * (A1 + A2) + c_pref * comm_2x2(A2, A1)
        E = _expm_2x2_pade66(omega)
        m_vec = np.einsum("muij,muj->mui", E, m_vec)

    s_mu = m_vec[:, :, 0] + m_vec[:, :, 1]
    return s_mu @ wu


def pwc_discrete_expm_reference(
    params: np.ndarray,
    grid: AcquisitionGrid,
    ramp_intervals: int,
    n_u: int = 32,
) -> np.ndarray:
    """Independent Pade [6/6] + scipy.linalg.expm spot-checked evaluation of defined F_K discrete operator."""
    f, dn, de, tau = [float(x) for x in params]
    p, Q = build_exchange_matrix(f, tau, zero_exchange=False)
    u, wu = gauss_legendre_01(n_u)
    K = int(ramp_intervals)
    j = np.arange(1, K + 1, dtype=np.float64)
    w1 = (3.0 * j * j - 3.0 * j + 1.0) / (3.0 * K * K)
    w2 = w1[::-1]

    m_pts = grid.size
    big_d = grid.Delta_ms[:, None]
    small_d = grid.delta_ms[:, None]
    b = grid.b_ms_um2[:, None]
    q0_sq = np.where(b > 0.0, b / (big_d - small_d / 3.0), 0.0)
    dt = (small_d / K)[:, :, None, None]
    dt_flat = (big_d - small_d)[:, :, None, None]
    d1 = (dn * u * u)[None, :]
    d2 = np.full((1, n_u), de, dtype=np.float64)

    def step_mat(scale_w: float) -> np.ndarray:
        A = np.empty((m_pts, n_u, 2, 2), dtype=np.float64)
        A[:, :, 0, 0] = Q[0, 0] - (q0_sq * scale_w) * d1
        A[:, :, 0, 1] = Q[0, 1]
        A[:, :, 1, 0] = Q[1, 0]
        A[:, :, 1, 1] = Q[1, 1] - (q0_sq * scale_w) * d2
        return A

    m_vec = np.empty((m_pts, n_u, 2), dtype=np.float64)
    m_vec[:, :, 0] = p[0]
    m_vec[:, :, 1] = p[1]

    for s in range(K):
        M_step = dt * step_mat(float(w1[s]))
        if s == 0:
            # Spot-check _expm_2x2_pade66 against scipy.linalg.expm on element (0, -1)
            e_pade = _expm_2x2_pade66(M_step[0:1, -1:, :, :])[0, 0]
            e_scipy = expm(M_step[0, -1])
            if np.max(np.abs(e_pade - e_scipy)) > 1e-13:
                raise RuntimeError("Pade66 / scipy.linalg.expm discrepancy detected")
        E = _expm_2x2_pade66(M_step)
        m_vec = np.einsum("muij,muj->mui", E, m_vec)

    E_flat = _expm_2x2_pade66(dt_flat * step_mat(1.0))
    m_vec = np.einsum("muij,muj->mui", E_flat, m_vec)

    for s in range(K):
        E = _expm_2x2_pade66(dt * step_mat(float(w2[s])))
        m_vec = np.einsum("muij,muj->mui", E, m_vec)

    return (m_vec[:, :, 0] + m_vec[:, :, 1]) @ wu


def reference_narrow_pulse_ode_grid(
    params: np.ndarray,
    grid: AcquisitionGrid,
    n_u: int = 96,
) -> np.ndarray:
    """Independent constant-coefficient ODE control for narrow-pulse N: dw/ds = [Q*Delta - b*D(u)] w(s), s in [0,1]."""
    f, dn, de, tau = [float(x) for x in params]
    p, Q = build_exchange_matrix(f, tau, zero_exchange=False)
    u, wu = gauss_legendre_01(n_u)
    d1_u = dn * (u * u)
    d2_u = np.full_like(u, de)

    m0 = np.empty((2, n_u), dtype=np.float64)
    m0[0, :] = p[0]
    m0[1, :] = p[1]
    y0 = m0.ravel()

    signals = np.empty(grid.size, dtype=np.float64)
    for i in range(grid.size):
        big_d = float(grid.Delta_ms[i])
        b = float(grid.b_ms_um2[i])
        a00 = big_d * Q[0, 0] - b * d1_u
        a01 = big_d * Q[0, 1]
        a10 = big_d * Q[1, 0]
        a11 = big_d * Q[1, 1] - b * d2_u

        def rhs(_s: float, state: np.ndarray) -> np.ndarray:
            s0 = state[:n_u]
            s1 = state[n_u:]
            out = np.empty_like(state)
            out[:n_u] = a00 * s0 + a01 * s1
            out[n_u:] = a10 * s0 + a11 * s1
            return out

        sol = solve_ivp(rhs, (0.0, 1.0), y0, method="DOP853", rtol=1e-12, atol=1e-14)
        if not sol.success:
            raise RuntimeError(f"Constant-coeff narrow-pulse ODE failed: {sol.message}")
        m_end = sol.y[:, -1].reshape(2, n_u)
        signals[i] = float(np.dot(wu, m_end[0, :] + m_end[1, :]))
    return signals


def analytic_zero_exchange_grid(f: float, dn: float, de: float, b_arr: np.ndarray) -> np.ndarray:
    """Closed-form k=0 stick powder integral + isotropic extracellular exponential."""
    b = np.asarray(b_arr, dtype=np.float64)
    alpha = b * float(dn)
    stick = np.ones_like(alpha)
    pos = alpha > 1e-14
    sq = np.sqrt(alpha[pos])
    stick[pos] = 0.5 * np.sqrt(np.pi) * erf(sq) / sq
    extra = np.exp(-b * float(de))
    return float(f) * stick + (1.0 - float(f)) * extra


def analytic_equal_scalar_diffusivity_grid(D_scalar: float, b_arr: np.ndarray) -> np.ndarray:
    return np.exp(-np.asarray(b_arr, dtype=np.float64) * float(D_scalar))
