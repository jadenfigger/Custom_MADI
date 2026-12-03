"""Validation of the fixed-delta A-optimal exact-N mode (needs the local delta cache).

Run: python -m pytest analysis/adaptive_protocol/test_aopt.py -q
Build the cache first: python -m analysis.adaptive_protocol.aopt_data --build
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from . import aopt, aopt_data
from madi.fisher_crlb import gradient_strength_t_per_m

CONFIG = json.loads(Path(__file__).with_name("config_aopt_delta4.json").read_text())
pytestmark = pytest.mark.skipif(not aopt_data.cache_path(CONFIG).exists(), reason="delta=4 cache not built")


@pytest.fixture(scope="module")
def cache():
    return aopt_data.load_cache(CONFIG)


@pytest.fixture(scope="module")
def problem(cache):
    return aopt.AoptProblem(cache, CONFIG, log=lambda *a, **k: None)


def reference(problem, cache, cols):
    """Straightforward numpy from raw cache arrays: sigma(TE), Var_i = sigma^2(1+f^2/4), magnitude
    noise-floor attenuation a = f/sqrt(f^2+2 sigma^2) (J -> aJ, debias -> a^2 debias), F, np.linalg.inv."""
    cols = sorted(cols)
    te = (problem.columns[cols, 1].max() + 4.0 + 10.0) / 1000.0
    sigma = math.exp(te / 0.040) / 50.0
    th = problem.theta
    F = np.zeros((len(th), 3, 3))
    for c in cols:
        J = cache["J"][c][th].astype(float)                      # (n, 3)
        f = cache["signal"][c][th].astype(float)                 # (n,)
        var_meas = sigma ** 2 * (1.0 + f ** 2 / 4.0)             # y = S/S0ref, ref averaged over 4
        a = f / np.sqrt(f ** 2 + 2.0 * sigma ** 2)               # dm/dtheta = a J
        Ja = a[:, None] * J
        M = Ja[:, :, None] * Ja[:, None, :]
        for k in range(3):
            M[:, k, k] -= a ** 2 * cache["varj"][c][th][:, k]    # MC variance of the scaled derivative
        F += M / var_meas[:, None, None]
    tr = np.full(len(th), np.nan)
    ok = np.zeros(len(th), bool)
    for n in range(len(th)):
        w = np.linalg.eigvalsh(F[n])
        if np.all(np.isfinite(F[n])) and w[0] > 0:
            tr[n] = np.trace(np.linalg.inv(F[n])); ok[n] = True
    return te, sigma, F, tr, ok


def test_te_and_sigma():
    te, sigma = aopt.te_sigma(50.0, 4.0, CONFIG["noise"])
    assert te == pytest.approx(0.064)                            # max(Delta)+delta+10 ms
    assert sigma == pytest.approx(math.exp(0.064 / 0.040) / 50.0)
    assert aopt.te_sigma(4.0, 4.0, CONFIG["noise"])[0] == pytest.approx(0.018)
    with pytest.raises(ValueError):
        aopt.check_noise(dict(CONFIG["noise"], T2_s=0.08))


def test_candidates_delta4(problem):
    cols = problem.columns
    assert np.all(cols[:, 0] == 4) and np.all(cols[:, 2] > 0)
    assert len(cols) == 53 * 24 == 1272
    assert sorted(set(cols[:, 1])) == list(map(float, list(range(4, 51)) + list(range(55, 81, 5))))
    assert sorted(set(cols[:, 2])) == [500.0 * k for k in range(1, 25)]
    assert len(problem.candidates(None)) == 1272 and list(CONFIG["candidates"]["variants"]) == ["V1"]
    # optional gradient filter (not used by the shipped config) still matches an independent computation
    g = gradient_strength_t_per_m(cols[:, 0], cols[:, 1], cols[:, 2])
    assert set(problem.candidates(0.3)) == set(np.flatnonzero(g <= 0.3))


def test_fast_evaluator_matches_independent_numpy(problem, cache):
    assert problem.noise_floor == "magnitude_smooth" and problem.rician_min == 0 and problem.trust_floor == 0
    rng = np.random.default_rng(3)
    for trial in range(2):
        cols = rng.choice(1272, 8, replace=False)
        te, sigma, F, tr, ok = reference(problem, cache, cols)
        assert (te, sigma) == pytest.approx(problem.te_sigma(cols))
        problem.evaluate(cols)                                   # fills the scratch arrays
        fast_ok = problem._status != 0
        assert (fast_ok != ok).mean() < 1e-3
        both = fast_ok & ok
        assert both.sum() > 0
        rel = np.abs(problem._trace[both] - tr[both]) / np.abs(tr[both])
        w = np.linalg.eigvalsh(F[both])
        cond = w[:, -1] / w[:, 0]
        assert rel[cond < 1e6].max() < 1e-8                      # well-conditioned nodes: rel err < 1e-8
        assert (rel / (cond * 2.2e-16)).max() < 10               # all nodes: error is rounding x condition number
        for n in np.flatnonzero(both)[:5]:
            assert problem._trace[n] == pytest.approx(tr[n], rel=1e-8)
    # total L = SUM of per-node traces (not mean), on a feasible column set
    pilot16 = "1000@4 1000@5 500@9 500@13 2000@16 1500@20 500@21 1500@21 1500@24 1500@27 1500@28 1500@29 1500@30 1500@41 1000@60 1500@60"
    ids = [int(np.flatnonzero((problem.columns[:, 2] == float(x.split("@")[0])) &
                              (problem.columns[:, 1] == float(x.split("@")[1])))[0]) for x in pilot16.split()]
    for cols in (np.array(ids), np.arange(1272)):
        te, sigma, F, tr, ok = reference(problem, cache, cols)
        L, bad = problem.evaluate(cols)
        assert bad == int((~ok).sum())
        if bad == 0:
            assert L == pytest.approx(tr.sum(), rel=1e-8)
            assert L != pytest.approx(tr.mean()) and L / problem.n_theta == pytest.approx(tr.mean(), rel=1e-8)
            det = problem.details(cols)                           # core.diagnostics path agrees too
            assert det["L"] == pytest.approx(L, rel=1e-8)
            assert sum(det["sum_var"].values()) == pytest.approx(L, rel=1e-8)
            break
    else:
        pytest.fail("no feasible reference column set found")


def test_variance_term_and_attenuation(problem, cache):
    cols = [100, 400, 800]
    n = 0
    te, sigma = problem.te_sigma(cols)
    assert te == pytest.approx((problem.columns[cols, 1].max() + 14.0) / 1000.0)
    f = problem.f[cols, n]
    G = problem.G[cols, n]
    # G_c = (J J^T - debias)/(1 + f^2/4): the b0-reference variance term
    j = cache["J"][cols][:, problem.theta[n]].astype(float)
    raw = np.einsum("ci,cj->cij", j, j)
    for k in range(3):
        raw[:, k, k] -= cache["varj"][cols][:, problem.theta[n], k]
    expect = raw / (1 + f ** 2 / 4)[:, None, None]
    got = np.stack([G[:, 0], G[:, 1], G[:, 2], G[:, 1], G[:, 3], G[:, 4], G[:, 2], G[:, 4], G[:, 5]], 1).reshape(-1, 3, 3)
    assert np.allclose(got, expect, rtol=1e-12, atol=0)
    # a_i independent computation: m = sqrt(f^2+2 sigma^2); a = f/m; a^2 = f^2/(f^2+2 sigma^2)
    d = problem.details(cols)
    m = np.sqrt(f.astype(float) ** 2 + 2 * sigma ** 2)
    a = f / m
    assert np.allclose(d["weights"][n], a ** 2, rtol=1e-13)
    assert np.all((a ** 2 > 0) & (a ** 2 < 1))
    # a is the derivative of m = sqrt(f^2 + 2 sigma^2) with respect to f
    h = 1e-7
    dm = (np.sqrt((f + h) ** 2 + 2 * sigma ** 2) - np.sqrt((f - h) ** 2 + 2 * sigma ** 2)) / (2 * h)
    assert np.allclose(dm, a, rtol=1e-6)
    # F at the node = sum_c a^2 G_c / sigma^2 ; no hard mask: every column contributes
    assert np.allclose(d["F"][n], (a[:, None] ** 2 * G).sum(0) / sigma ** 2, rtol=1e-12)
    # a hard rician mask is rejected in this mode
    bad = json.loads(json.dumps(CONFIG)); bad["evaluation"]["rician_min"] = 3.0
    with pytest.raises(ValueError):
        aopt.AoptProblem(aopt_data.load_cache(CONFIG), bad, log=lambda *a, **k: None)


def test_nonpd_gives_inf_and_ordering(problem):
    L, bad = problem.evaluate([10, 500])                          # two columns cannot identify 3 parameters
    assert math.isinf(L) and bad == problem.n_theta
    assert aopt.better((5.0, 0), (6.0, 0)) and not aopt.better((6.0, 0), (5.0, 0))   # lower L preferred
    assert aopt.better((math.inf, 3), (math.inf, 7)) and aopt.better((9.0, 0), (math.inf, 2))
    assert not aopt.better((5.0, 0), (5.0, 0))


def test_theta_exclusion_rule(problem, cache):
    from .core import diagnostics
    n = problem.n_all_nodes
    F = np.zeros((n, 6))
    for s in range(0, n, 500):
        sl = slice(s, s + 500)
        F[sl] = aopt._G_block(cache["J"][:, sl], cache["varj"][:, sl], cache["signal"][:, sl]).sum(axis=0)
    pos = diagnostics(F, problem.kref_all, 1e-12, np.ones(n))["positive"]
    assert np.array_equal(pos, problem.theta_mask)
    assert len(problem.excluded) == 3669 and n == 11417
    # Theta* = structural Theta (7748) minus the union of non-PD nodes of the six N=4 pilot optima
    info = problem.theta_star_info
    assert info["theta_before"] == 7748 and info["theta_star"] == problem.n_theta == 7748 - info["excluded"]
    assert set(problem.theta) == set(np.flatnonzero(pos)) - set(info["excluded_cache_node_indices"])
    # each of the six pilot protocols is feasible on Theta* ... only if its own invalid nodes were all excluded
    for pairs in CONFIG["theta_extra_exclusion"]["protocols"]:
        pass
    finite = [problem.evaluate(problem.protocol_ids(q))[0] for q in CONFIG["theta_extra_exclusion"]["protocols"]]
    assert all(np.isfinite(x) for x in finite)


def test_swaps_keep_exactly_n_unique_columns(problem):
    rng = np.random.default_rng(0)
    space = aopt.Space(problem, problem.candidates(None))
    for n in (4, 8, 16):
        cols = tuple(sorted(int(c) for c in rng.choice(space.allowed, n, replace=False)))
        for _ in range(300):
            nxt = space.swap_nearby(cols, rng, 2, 3) if rng.random() < .5 else space.swap_random(cols, rng)
            assert len(nxt) == n == len(set(nxt)) and set(nxt) <= set(space.allowed)
            assert len(set(nxt) - set(cols)) == 1
            cols = nxt
        seeds = [aopt.seed_spread(space, n), aopt.seed_random(space, aopt.Scorer(problem), rng, n)]
        if n > 4:
            base = aopt.seed_spread(space, n // 2)
            seeds.append(aopt.seed_random_extend(space, rng, n, base))
            seeds.append(aopt.seed_greedy(space, aopt.Scorer(problem), rng, n, 30, base, len(base)))
        for s in seeds:
            assert len(s) == n == len(set(s))
            assert len({(problem.columns[c, 1], problem.columns[c, 2]) for c in s}) == n


def test_annealing_minimises_and_local_search_reaches_one_swap_optimum(problem):
    """The annealer/local search never report a worse (n_invalid, L) than their start, and the
    local-search result is a verified 1-swap optimum (lower L, or fewer invalid nodes, preferred)."""
    rng = np.random.default_rng(5)
    space = aopt.Space(problem, problem.candidates(None))
    score = aopt.Scorer(problem)
    n = 12
    start = aopt.seed_random(space, score, rng, n)
    s0 = score(start)
    opt = dict(CONFIG["optimizer"])
    best, bs, _ = aopt.anneal(space, score, start, rng, 200, opt, problem.n_theta)
    assert not aopt.better(s0, bs)
    cols, s, passes, conv = aopt.local_search(space, score, best, 30, rng)
    assert conv and not aopt.better(bs, s) and len(cols) == n == len(set(cols))
    assert aopt.verify_one_swap_optimum(space, score, cols)
    assert s[1] < s0[1] or s[0] < s0[0]
    # direction check: of two finite scores the lower L is preferred
    L_full, L_drop = problem.evaluate(np.arange(1272))[0], problem.evaluate(np.arange(1271))[0]
    if np.isfinite(L_full) and np.isfinite(L_drop):
        assert aopt.better((min(L_full, L_drop), 0), (max(L_full, L_drop), 0))


def test_b_min_filter_removes_500(cache):
    cfg = json.loads(json.dumps(CONFIG)); cfg["candidates"]["b_min_s_mm2"] = 1000.0; cfg.pop("theta_extra_exclusion")
    p = aopt.AoptProblem(cache, cfg, log=lambda *a, **k: None)
    assert len(p.columns) == 53 * 23 == 1219 and p.columns[:, 2].min() == 1000.0
    assert sorted(set(p.columns[:, 2])) == [500.0 * k for k in range(2, 25)]
    assert np.all(p.columns[:, 0] == 4) and len(p.cache_index) == 1219
    # J/signal rows of the filtered problem are the matching rows of the full cache
    k = 700
    full = int(p.cache_index[k])
    assert np.array_equal(p._cache["J"][k], cache["J"][full]) and np.array_equal(p.columns[k], cache["columns"][full])
    assert p.n_theta <= 7748      # structural Theta can only shrink or stay when columns are removed


def test_objectives_relative_and_logdet_match_independent_numpy(problem, cache):
    kref = problem.kref
    rng = np.random.default_rng(11)
    old = problem.objective
    try:
        assert old == "native"
        pilot16 = "1000@4 1000@5 500@9 500@13 2000@16 1500@20 500@21 1500@21 1500@24 1500@27 1500@28 1500@29 1500@30 1500@41 1000@60 1500@60"
        ids = [int(np.flatnonzero((problem.columns[:, 2] == float(x.split("@")[0])) &
                                  (problem.columns[:, 1] == float(x.split("@")[1])))[0]) for x in pilot16.split()]
        for cols in (rng.choice(1272, 8, replace=False), np.array(ids)):
            te, sigma, F, tr, ok = reference(problem, cache, cols)
            inv = np.full_like(F, np.nan)
            inv[ok] = np.linalg.inv(F[ok])
            o2 = inv[:, 0, 0] + inv[:, 1, 1] + inv[:, 2, 2] / kref ** 2     # (1, 1, 1/max(k_io,5)^2) scale
            o3 = np.where(ok, np.linalg.slogdet(np.where(ok[:, None, None], inv, np.eye(3)))[1], np.nan)
            assert np.allclose(kref, np.maximum(problem.theta_params[:, 2], 5.0))
            for name, ref in (("native", tr), ("relative", o2), ("logdet", o3)):
                problem.objective = name
                L, bad = problem.evaluate(cols)
                both = (problem._status != 0) & ok
                w = np.linalg.eigvalsh(F[both]); cond = w[:, -1] / w[:, 0]
                err = np.abs(problem._trace[both] - ref[both]) / np.maximum(np.abs(ref[both]), 1e-300)
                assert err[cond < 1e6].max() < 1e-8, name
                if bad == 0:
                    assert L == pytest.approx(np.nansum(ref), rel=1e-8), name
                    assert problem.details(cols)["L"] == pytest.approx(L, rel=1e-8), name
        # relative objective equals the framework's scaled_trace_crlb; logdet equals -sum log det F
        problem.objective = "logdet"
        det = problem.details(np.array(ids))
        assert det["objectives"]["logdet"] == pytest.approx(-np.log(np.linalg.det(det["F"] if det["F"].ndim == 3 else
                                                              __import__("madi.fisher_crlb", fromlist=["x"]).unpack_fisher(det["F"]))).sum(), rel=1e-8)
        # better() handles negative objective values (log det can be < 0)
        assert aopt.better((-5.0, 0), (-4.0, 0)) and not aopt.better((-4.0, 0), (-5.0, 0))
        assert not aopt.better((-4.0, 0), (-4.0, 0))
    finally:
        problem.objective = old
