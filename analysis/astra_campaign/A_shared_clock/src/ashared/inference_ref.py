"""Separately coded reference fitter (verification only).

Dense rate grid + scipy bounded scalar refinement, with design-matrix least squares
(np.linalg.lstsq) and full SVD. It does not import or reuse inference.py kernels.
Homoscedastic only; residuals in noise units.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def _channel_fit(y, t, k):
    X = np.column_stack([np.ones_like(t), np.exp(-k * t)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return coef, float(r @ r)


def joint_rss(Y, t, k):
    """Rank-one shared-rate RSS at fixed k: unrestricted per-channel OLS, then rank-one amplitude penalty."""
    e = np.exp(-k * t)
    ec = e - e.mean()
    h = float(ec @ ec)
    beta = np.empty(9)
    rss_un = 0.0
    for c in range(9):
        coef, r = _channel_fit(Y[c], t, k)
        beta[c] = coef[1]
        rss_un += r
    s = np.linalg.svd(np.sqrt(h) * beta.reshape(3, 3), compute_uv=False)
    return rss_un + float(np.sum(s[1:] ** 2))


def sep_rss(y, t, k):
    return _channel_fit(y, t, k)[1]


def _profile(fun, lo, hi, n_dense=20001):
    g = np.linspace(lo, hi, n_dense)
    v = np.array([fun(x) for x in g])
    best = v.min()
    cand = [i for i in range(n_dense) if (i == 0 or v[i] < v[i - 1]) and (i == n_dense - 1 or v[i] <= v[i + 1])]
    for i in cand:
        a, b = g[max(i - 1, 0)], g[min(i + 1, n_dense - 1)]
        r = minimize_scalar(fun, bounds=(a, b), method="bounded", options={"xatol": 1e-12})
        best = min(best, float(r.fun))
    return best


def reference_fit(Y, t, sigma, lo, hi, n_dense=20001):
    t = np.asarray(t, float)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    rss0 = float(np.sum(Yc ** 2))
    Tj = min(rss0, _profile(lambda x: joint_rss(Y, t, 10 ** x), lo, hi, n_dense)) / sigma ** 2
    Ts = []
    for c in range(9):
        r0 = float(np.sum(Yc[c] ** 2))
        Ts.append(min(r0, _profile(lambda x: sep_rss(Y[c], t, 10 ** x), lo, hi, n_dense)) / sigma ** 2)
    return Tj, np.array(Ts)
