"""Box-constrained multistart least-squares inference, stationarity diagnostics, and branch tau-profiling.

Strictly isolated from truth and holdout reference values: receives only observation vector y_obs,
acquisition grid evaluators, bounds, and shared multistart initializations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .estimators import PreparedEstimator


@dataclass(frozen=True)
class BoundsSpec:
    f: tuple[float, float]
    Dn: tuple[float, float]
    De: tuple[float, float]
    tau_ms: tuple[float, float]

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> "BoundsSpec":
        return cls(
            f=(float(d["f"][0]), float(d["f"][1])),
            Dn=(float(d["Dn"][0]), float(d["Dn"][1])),
            De=(float(d["De"][0]), float(d["De"][1])),
            tau_ms=(float(d["tau_ms"][0]), float(d["tau_ms"][1])),
        )

    @property
    def log_tau(self) -> tuple[float, float]:
        return (float(np.log(self.tau_ms[0])), float(np.log(self.tau_ms[1])))

    @property
    def scales(self) -> np.ndarray:
        lt0, lt1 = self.log_tau
        return np.array(
            [
                self.f[1] - self.f[0],
                self.Dn[1] - self.Dn[0],
                self.De[1] - self.De[0],
                lt1 - lt0,
            ],
            dtype=np.float64,
        )

    def z_to_params(self, z: np.ndarray) -> np.ndarray:
        lt0, lt1 = self.log_tau
        f = self.f[0] + z[0] * (self.f[1] - self.f[0])
        dn = self.Dn[0] + z[1] * (self.Dn[1] - self.Dn[0])
        de = self.De[0] + z[2] * (self.De[1] - self.De[0])
        tau = np.exp(lt0 + z[3] * (lt1 - lt0))
        return np.array([f, dn, de, tau], dtype=np.float64)

    def params_to_z(self, params: np.ndarray) -> np.ndarray:
        lt0, lt1 = self.log_tau
        return np.array(
            [
                (params[0] - self.f[0]) / (self.f[1] - self.f[0]),
                (params[1] - self.Dn[0]) / (self.Dn[1] - self.Dn[0]),
                (params[2] - self.De[0]) / (self.De[1] - self.De[0]),
                (np.log(params[3]) - lt0) / (lt1 - lt0),
            ],
            dtype=np.float64,
        )


def compute_box_projected_gradient(z: np.ndarray, grad_z: np.ndarray, active_eps: float = 1e-7) -> tuple[float, float]:
    """Return (kkt_projected_grad_inf_norm, projected_step_inf_norm) on z in [0, 1]^d."""
    g_kkt = np.empty_like(grad_z)
    for j in range(z.shape[0]):
        if z[j] <= active_eps:
            g_kkt[j] = min(0.0, float(grad_z[j]))
        elif z[j] >= 1.0 - active_eps:
            g_kkt[j] = max(0.0, float(grad_z[j]))
        else:
            g_kkt[j] = float(grad_z[j])
    proj_step = np.clip(z - grad_z, 0.0, 1.0) - z
    return float(np.max(np.abs(g_kkt))), float(np.max(np.abs(proj_step)))


def scaled_jacobian_at_params(estimator: PreparedEstimator, params: np.ndarray, bounds: BoundsSpec) -> np.ndarray:
    """Return scaled Jacobian dS/dz of shape (M, 4) at physical params."""
    _, jac_theta = estimator.evaluate(params, with_jac=True)
    return jac_theta * bounds.scales[None, :]


def profile_tau_both_branches(
    estimator: PreparedEstimator,
    y_obs: np.ndarray,
    bounds: BoundsSpec,
    seed_params_list: list[np.ndarray],
    n_grid: int = 7,
    max_nfev: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Profile SSE(tau) over log-spaced tau grid across plausible branches:
    branch 0: Dn >= De
    branch 1: Dn <= De
    Returns (tau_grid [n_grid], profile_sse [2, n_grid]).
    """
    lt0, lt1 = bounds.log_tau
    tau_grid = np.exp(np.linspace(lt0, lt1, int(n_grid)))
    prof_sse = np.full((2, int(n_grid)), np.nan, dtype=np.float64)

    f_lo, f_hi = bounds.f
    f_span = f_hi - f_lo

    # Branch 0: Dn >= De => De in [De_lo, min(De_hi, Dn_hi)], Dn = lo_dn(De) + xi * (Dn_hi - lo_dn(De))
    de0_lo = bounds.De[0]
    de0_hi = min(bounds.De[1], bounds.Dn[1])
    de0_span = max(de0_hi - de0_lo, 1e-12)

    # Branch 1: Dn <= De => Dn in [Dn_lo, min(Dn_hi, De_hi)], De = lo_de(Dn) + xi * (De_hi - lo_de(Dn))
    dn1_lo = bounds.Dn[0]
    dn1_hi = min(bounds.Dn[1], bounds.De[1])
    dn1_span = max(dn1_hi - dn1_lo, 1e-12)

    # Pick initial 3D state for each branch from multistart solutions
    def init_u_branch0() -> np.ndarray:
        best_u = np.array([0.5, 0.4, 0.5], dtype=np.float64)
        for p in seed_params_list:
            if p[1] >= p[2]:
                uf = np.clip((p[0] - f_lo) / f_span, 0.02, 0.98)
                ude = np.clip((min(p[2], de0_hi) - de0_lo) / de0_span, 0.02, 0.98)
                de_val = de0_lo + ude * de0_span
                lo_dn = max(bounds.Dn[0], de_val)
                span_dn = max(bounds.Dn[1] - lo_dn, 1e-9)
                uxi = np.clip((p[1] - lo_dn) / span_dn, 0.02, 0.98)
                return np.array([uf, ude, uxi], dtype=np.float64)
        return best_u

    def init_u_branch1() -> np.ndarray:
        best_u = np.array([0.5, 0.4, 0.5], dtype=np.float64)
        for p in seed_params_list:
            if p[1] <= p[2]:
                uf = np.clip((p[0] - f_lo) / f_span, 0.02, 0.98)
                udn = np.clip((min(p[1], dn1_hi) - dn1_lo) / dn1_span, 0.02, 0.98)
                dn_val = dn1_lo + udn * dn1_span
                lo_de = max(bounds.De[0], dn_val)
                span_de = max(bounds.De[1] - lo_de, 1e-9)
                uxi = np.clip((p[2] - lo_de) / span_de, 0.02, 0.98)
                return np.array([uf, udn, uxi], dtype=np.float64)
        return best_u

    for branch in (0, 1):
        u_curr = init_u_branch0() if branch == 0 else init_u_branch1()
        for it, tau_fixed in enumerate(tau_grid):
            cache: dict[str, Any] = {"u": None, "res": None, "jac": None}

            def eval_3d(u3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                if cache["u"] is not None and np.array_equal(u3, cache["u"]):
                    return cache["res"], cache["jac"]
                f_val = f_lo + u3[0] * f_span
                if branch == 0:
                    de_val = de0_lo + u3[1] * de0_span
                    # Smoothly handle max(Dn_lo, de_val)
                    if de_val >= bounds.Dn[0]:
                        lo_dn = de_val
                        d_lodn_dde = 1.0
                    else:
                        lo_dn = bounds.Dn[0]
                        d_lodn_dde = 0.0
                    span_dn = bounds.Dn[1] - lo_dn
                    dn_val = lo_dn + u3[2] * span_dn
                    sig, j4 = estimator.evaluate(np.array([f_val, dn_val, de_val, tau_fixed]), with_jac=True)
                    j3 = np.empty((sig.shape[0], 3), dtype=np.float64)
                    j3[:, 0] = j4[:, 0] * f_span
                    # d(dn)/d(u1) = de0_span * d_lodn_dde * (1 - u3[2])
                    j3[:, 1] = de0_span * (j4[:, 2] + j4[:, 1] * d_lodn_dde * (1.0 - u3[2]))
                    j3[:, 2] = j4[:, 1] * span_dn
                else:
                    dn_val = dn1_lo + u3[1] * dn1_span
                    if dn_val >= bounds.De[0]:
                        lo_de = dn_val
                        d_lode_ddn = 1.0
                    else:
                        lo_de = bounds.De[0]
                        d_lode_ddn = 0.0
                    span_de = bounds.De[1] - lo_de
                    de_val = lo_de + u3[2] * span_de
                    sig, j4 = estimator.evaluate(np.array([f_val, dn_val, de_val, tau_fixed]), with_jac=True)
                    j3 = np.empty((sig.shape[0], 3), dtype=np.float64)
                    j3[:, 0] = j4[:, 0] * f_span
                    j3[:, 1] = dn1_span * (j4[:, 1] + j4[:, 2] * d_lode_ddn * (1.0 - u3[2]))
                    j3[:, 2] = j4[:, 2] * span_de

                res = sig - y_obs
                cache["u"] = u3.copy()
                cache["res"] = res
                cache["jac"] = j3
                return res, j3

            sol = least_squares(
                lambda u3: eval_3d(u3)[0],
                u_curr,
                jac=lambda u3: eval_3d(u3)[1],
                bounds=(0.0, 1.0),
                method="trf",
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
                max_nfev=max_nfev,
            )
            prof_sse[branch, it] = float(np.sum(sol.fun * sol.fun))
            if np.all(np.isfinite(sol.x)):
                u_curr = np.clip(sol.x, 1e-4, 1.0 - 1e-4)

    return tau_grid, prof_sse


def fit_observation_vector(
    estimator_train: PreparedEstimator,
    y_obs: np.ndarray,
    starts_z: np.ndarray,
    bounds: BoundsSpec,
    sigma: float = 0.0,
    estimator_holdout: PreparedEstimator | None = None,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
    max_nfev: int = 200,
    boundary_tol: float = 0.001,
    near_tie_delta_chi2: float = 1.0,
    compute_profile: bool = True,
    profile_grid_pts: int = 7,
) -> dict[str, Any]:
    """Multistart box-constrained least-squares fit of one observation vector for one arm."""
    n_starts = int(starts_z.shape[0])
    scales = bounds.scales

    all_z = np.full((n_starts, 4), np.nan, dtype=np.float64)
    all_params = np.full((n_starts, 4), np.nan, dtype=np.float64)
    all_sse = np.full(n_starts, np.inf, dtype=np.float64)
    all_status = np.zeros(n_starts, dtype=np.int32)
    all_nfev = np.zeros(n_starts, dtype=np.int32)
    all_njev = np.zeros(n_starts, dtype=np.int32)
    all_pgrad = np.full(n_starts, np.nan, dtype=np.float64)

    for s in range(n_starts):
        cache: dict[str, Any] = {"z": None, "res": None, "jac": None}

        def eval_4d(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if cache["z"] is not None and np.array_equal(z, cache["z"]):
                return cache["res"], cache["jac"]
            p = bounds.z_to_params(z)
            sig, j_theta = estimator_train.evaluate(p, with_jac=True)
            res = sig - y_obs
            j_z = j_theta * scales[None, :]
            cache["z"] = z.copy()
            cache["res"] = res
            cache["jac"] = j_z
            return res, j_z

        try:
            sol = least_squares(
                lambda z: eval_4d(z)[0],
                starts_z[s],
                jac=lambda z: eval_4d(z)[1],
                bounds=(0.0, 1.0),
                method="trf",
                ftol=ftol,
                xtol=xtol,
                gtol=gtol,
                max_nfev=max_nfev,
            )
            z_hat = sol.x
            p_hat = bounds.z_to_params(z_hat)
            res_hat, j_hat = eval_4d(z_hat)
            sse_val = float(np.sum(res_hat * res_hat))
            grad_z = j_hat.T @ res_hat
            kkt_inf, _ = compute_box_projected_gradient(z_hat, grad_z)

            all_z[s] = z_hat
            all_params[s] = p_hat
            all_sse[s] = sse_val
            all_status[s] = int(sol.status)
            all_nfev[s] = int(sol.nfev)
            all_njev[s] = int(sol.njev if sol.njev is not None else sol.nfev)
            all_pgrad[s] = kkt_inf
        except Exception:
            all_status[s] = -99

    valid_mask = (all_status > 0) & np.isfinite(all_sse) & np.all(np.isfinite(all_params), axis=1)
    if not np.any(valid_mask):
        # True solver nonconvergence failure across all starts
        failed = True
        best_idx = int(np.argmin(np.where(np.isfinite(all_sse), all_sse, np.inf)))
        best_z = np.full(4, np.nan, dtype=np.float64)
        best_params = np.full(4, np.nan, dtype=np.float64)
        best_sse = np.nan
        best_pgrad = np.nan
        best_step_norm = np.nan
        bound_dist_z = np.full(4, np.nan, dtype=np.float64)
        at_bound_mask = np.zeros(4, dtype=bool)
        pred_train = np.full(estimator_train.grid.size, np.nan, dtype=np.float64)
        pred_holdout = (
            np.full(estimator_holdout.grid.size, np.nan, dtype=np.float64)
            if estimator_holdout is not None
            else np.empty(0, dtype=np.float64)
        )
        failure_reason = "all_starts_nonconverged"
        near_tie_count = 0
        alt_min_tau = np.nan
        alt_min_delta_chi2 = np.nan
        tau_grid = np.full(profile_grid_pts, np.nan, dtype=np.float64)
        prof_sse = np.full((2, profile_grid_pts), np.nan, dtype=np.float64)
    else:
        failed = False
        failure_reason = ""
        valid_indices = np.where(valid_mask)[0]
        best_idx = int(valid_indices[int(np.argmin(all_sse[valid_indices]))])
        best_z = all_z[best_idx].copy()
        best_params = all_params[best_idx].copy()
        best_sse = float(all_sse[best_idx])

        sig_tr, j_th = estimator_train.evaluate(best_params, with_jac=True)
        grad_best = (j_th * scales[None, :]).T @ (sig_tr - y_obs)
        best_pgrad, best_step_norm = compute_box_projected_gradient(best_z, grad_best)

        bound_dist_z = np.minimum(best_z, 1.0 - best_z)
        at_bound_mask = (best_z <= boundary_tol) | (best_z >= 1.0 - boundary_tol)
        pred_train = sig_tr
        pred_holdout = (
            estimator_holdout.evaluate(best_params, with_jac=False)
            if estimator_holdout is not None
            else np.empty(0, dtype=np.float64)
        )

        # Cluster distinct converged local minima in z-space (L_inf separation > 0.02)
        order = valid_indices[np.argsort(all_sse[valid_indices])]
        clusters_idx: list[int] = []
        for idx_s in order:
            if all(np.max(np.abs(all_z[idx_s] - all_z[c])) > 0.02 for c in clusters_idx):
                clusters_idx.append(int(idx_s))

        sigma_eff = sigma if sigma > 0.0 else 0.02
        delta_sse_thresh = near_tie_delta_chi2 * (sigma_eff * sigma_eff)
        near_ties = [c for c in clusters_idx[1:] if (all_sse[c] - best_sse) <= delta_sse_thresh]
        near_tie_count = len(near_ties)
        if len(clusters_idx) > 1:
            second_c = clusters_idx[1]
            alt_min_tau = float(all_params[second_c, 3])
            alt_min_delta_chi2 = float((all_sse[second_c] - best_sse) / (sigma_eff * sigma_eff))
        else:
            alt_min_tau = np.nan
            alt_min_delta_chi2 = np.nan

        if compute_profile:
            seed_list = [all_params[c] for c in clusters_idx]
            tau_grid, prof_sse = profile_tau_both_branches(
                estimator=estimator_train,
                y_obs=y_obs,
                bounds=bounds,
                seed_params_list=seed_list,
                n_grid=profile_grid_pts,
            )
        else:
            tau_grid = np.full(profile_grid_pts, np.nan, dtype=np.float64)
            prof_sse = np.full((2, profile_grid_pts), np.nan, dtype=np.float64)

    return {
        "failed": failed,
        "failure_reason": failure_reason,
        "best_start_idx": best_idx,
        "best_z": best_z,
        "best_params": best_params,
        "best_sse": best_sse,
        "proj_grad_inf": best_pgrad,
        "proj_step_inf": best_step_norm,
        "bound_dist_z": bound_dist_z,
        "at_bound_mask": at_bound_mask,
        "at_any_bound": bool(np.any(at_bound_mask)),
        "at_tau_bound": bool(at_bound_mask[3]),
        "near_tie_count": int(near_tie_count),
        "alt_min_tau": alt_min_tau,
        "alt_min_delta_chi2": alt_min_delta_chi2,
        "total_nfev": int(np.sum(all_nfev)),
        "total_njev": int(np.sum(all_njev)),
        "n_converged_starts": int(np.sum(valid_mask)),
        "all_starts_z": all_z,
        "all_starts_params": all_params,
        "all_starts_sse": all_sse,
        "all_starts_status": all_status,
        "all_starts_nfev": all_nfev,
        "all_starts_pgrad": all_pgrad,
        "pred_train": pred_train,
        "pred_holdout": pred_holdout,
        "profile_tau_grid": tau_grid,
        "profile_sse": prof_sse,
    }
