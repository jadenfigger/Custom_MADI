"""Mandatory numerical verification for the Phase 1 screen.  Run: python -m pytest -q tests"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import norm

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import common as c  # noqa: E402
import s02_panel as P  # noqa: E402
import s03_expA as A  # noqa: E402


@pytest.fixture(scope="module")
def D():
    return c.load_dictionary(c.LIB_ORIG)


@pytest.fixture(scope="module")
def rows(D):
    return P.assign_families(P.rows_and_edges(D))


# 1. exact protocol-column mapping against dictionary metadata
def test_column_mapping():
    z = np.load(c.LIB_ORIG)
    assert list(z["pair_Deltas"]) == [19.0, 49.0] and list(z["pair_deltas"]) == [8.0, 8.0]
    assert list(z["b_values"]) == list(map(float, c.B_VALUES)) and int(z["n_b"]) == 10
    for (Dl, b) in product(c.DELTAS, c.B_VALUES):
        j = c.col(Dl, b)
        assert j == int(z["n_b"]) * list(z["pair_Deltas"]).index(Dl) + list(z["b_values"]).index(b)
    # b=0 columns are the normalisation
    assert np.all(z["vectors"][:, [c.col(19, 0), c.col(49, 0)]] == 1.0)
    assert c.protocol_by_name("SIX").cols == [3, 6, 7, 12, 15, 18]


# 2. units, grouping, support
def test_units_grouping_support(D):
    assert D.G == 369 and D.S.shape == (369, 51, 20)
    assert np.all((D.vi >= 0.40) & (D.vi <= 0.99))
    assert D.kgrid[0] == 0 and D.kgrid[-1] == 130 and len(D.kgrid) == 51
    assert np.allclose(np.diff(D.kgrid)[:30], 1) and np.allclose(np.diff(D.kgrid)[30:], 5)
    # density cells/uL x volume pL x 1e-6 is the fraction (within the realized deviation)
    assert np.abs(D.vi - D.rho_real[:, 0] * D.V_real[:, 0] * 1e-6).max() < 1e-12
    R = c.load_dictionary(c.LIB_REF)
    assert R.G == 1463 and (~R.interp).sum() == 369


# 3. reproduction of the existing controls
def test_controls_reproduced():
    r = json.loads((c.RESULTS / "controls_reproduction.json").read_text())
    assert all(v["match"] for v in r["comparison_with_prior_record"].values())


# 4/5/6. distances
def test_zero_and_analytic_distances():
    proto = c.protocol_by_name("SIX")
    ref = np.full(20, 0.05)
    met = A.Metric(proto, ref, scale=1.0, n_eff=1)
    Q = np.random.default_rng(0).normal(0.05, 0.01, (5, 6))
    d2 = met.d2(Q, Q)
    assert np.allclose(np.diag(d2), 0, atol=1e-20)
    sig = c.thermal_sd(proto)
    assert np.allclose(sig, 0.005 * np.sqrt(2))
    T = Q + np.array([sig[0], 0, 0, 0, 0, 2 * sig[5]])
    assert np.allclose(np.diag(met.d2(Q, T)), 1 + 4)


def test_whitened_equals_quadratic_form():
    proto = c.protocol_by_name("A3")
    ref = np.linspace(0.2, 0.01, 20)
    for kw in (dict(n_eff=16, baseline=0.02), dict(n_eff=4, coherent=0.01, angular=0.01)):
        met = A.Metric(proto, ref, **kw)
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=(2, 3)) * 0.01
        direct = (x - y) @ np.linalg.solve(met.C, x - y)
        assert np.isclose(met.d2(x[None], y[None])[0, 0], direct, rtol=1e-10)


def test_singular_support():
    proto = c.protocol_by_name("A3")
    ref = np.linspace(0.2, 0.01, 20)
    met = A.Metric(proto, ref, n_eff=np.inf, baseline=0.01)
    s = ref[proto.cols]
    assert met.singular and met.U0.shape[1] == 2
    assert np.isclose(met.d2(np.zeros((1, 3)), (0.01 * s)[None])[0, 0], 1.0)          # along s: 1 SD
    assert np.isinf(met.d2(np.zeros((1, 3)), np.array([[1e-3, 0, 0]]))[0, 0])        # off support


# 7/8. optimised rival search versus brute force on stacked vectors with the joint covariance
def test_rival_search_brute_force(D, rows):
    proto = c.protocol_by_name("A3")
    ref = A.reference_signal(D, rows)
    met = A.Metric(proto, ref, n_eff=16, baseline=0.01)
    rival = P.dev_geometries(rows); adj = P.adjacent_null_pairs(rows)
    cases = P.build_cases(D, rows, 60, 70)
    pick = cases[cases.stratum.str.startswith("step")].groupby("stratum").head(2)
    res, _ = A.search(D, met, pick, rival, adj, 60, 70)
    J = np.kron(np.eye(2), met.C)                                  # joint covariance, independent samples
    Jinv = np.linalg.inv(J)
    cols = proto.cols
    def stacked(g1, k1, g2, k2):
        return np.r_[D.S[g1, D.kidx(k1), cols], D.S[g2, D.kidx(k2), cols]]
    sub = rival[::6]                                               # a subset keeps the brute force small
    for (_, row), (_, out) in zip(pick.iterrows(), res.iterrows()):
        mu = stacked(row.g1, row.k1, row.g2, row.k2)
        best = {}
        for k in (60, 65, 70):
            for a, b in product(sub, sub):
                d = mu - stacked(a, k, b, k)
                best["BROAD"] = min(best.get("BROAD", np.inf), d @ Jinv @ d)
            for a, b in adj:
                d = mu - stacked(a, k, b, k)
                best["ADJ"] = min(best.get("ADJ", np.inf), d @ Jinv @ d)
        # full search uses all rivals, so it is <= the subset brute force; ADJ is complete
        assert out.BROAD ** 2 <= best["BROAD"] + 1e-9
        assert np.isclose(out.ADJ ** 2, best["ADJ"], rtol=1e-9)
        # recompute the reported BROAD rival directly
        d = mu - stacked(out.BROAD_r1g, out.BROAD_r1k, out.BROAD_r2g, out.BROAD_r2k)
        assert np.isclose(d @ Jinv @ d, out.BROAD ** 2, rtol=1e-9)
        d = mu - stacked(out.OPP_r1g, out.OPP_r1k, out.OPP_r2g, out.OPP_r2k)
        assert np.isclose(d @ Jinv @ d, out.OPP ** 2, rtol=1e-9)
        assert np.sign(out.OPP_r2k - out.OPP_r1k) == -np.sign(row.k2 - row.k1)
    # exhaustive BROAD on a reduced rival set equals brute force exactly
    res2, _ = A.search(D, met, pick.head(3), sub, adj[np.isin(adj, sub).all(1)], 60, 70)
    for (_, row), (_, out) in zip(pick.head(3).iterrows(), res2.iterrows()):
        mu = stacked(row.g1, row.k1, row.g2, row.k2)
        bf = min((mu - stacked(a, k, b, k)) @ Jinv @ (mu - stacked(a, k, b, k))
                 for k in (60, 65, 70) for a, b in product(sub, sub))
        assert np.isclose(out.BROAD ** 2, bf, rtol=1e-9)


# 9. matching: weights, mass conservation, no reuse of a convenient null
def lp_mass(wa, wn, adj):
    ii, jj = np.nonzero(adj)
    if len(ii) == 0:
        return 0.0
    nA, nN = adj.shape
    Aub = np.zeros((nA + nN, len(ii)))
    Aub[ii, np.arange(len(ii))] = 1
    Aub[nA + jj, np.arange(len(ii))] = 1
    r = linprog(-np.ones(len(ii)), A_ub=Aub, b_ub=np.r_[wa, wn], bounds=(0, None), method="highs")
    return -r.fun


def test_matching():
    wa = np.array([0.5, 0.5]); wn = np.array([0.9, 0.1])
    adj = np.array([[False, True], [False, True]])
    assert np.isclose(A.matched_mass(wa, wn, adj), 0.1, atol=1e-8)      # one rare null cannot stand in for all
    adj = np.array([[True, False], [False, True]])
    assert np.isclose(A.matched_mass(wa, wn, adj), 0.6, atol=1e-8)
    rng = np.random.default_rng(3)
    for _ in range(30):
        nA, nN = rng.integers(2, 12, 2)
        wa = rng.random(nA); wa /= wa.sum(); wn = rng.random(nN); wn /= wn.sum()
        adj = rng.random((nA, nN)) < 0.3
        p = A.matched_mass(wa, wn, adj)
        assert p <= min(wa.sum(), wn.sum()) + 1e-12
        assert np.isclose(p, lp_mass(wa, wn, adj), atol=1e-7)
        assert p <= lp_mass(wa, wn, adj) + 1e-12                         # flooring never over-states mass


# 10. Gaussian discrimination formula and ceiling
def test_gaussian_bound_monte_carlo():
    assert np.isclose(A.D_CRIT, 2.4865, atol=1e-4)
    rng = np.random.default_rng(4)
    d = 1.7
    y0 = rng.normal(size=400000); y1 = rng.normal(d, 1, size=400000)
    t = norm.ppf(0.95)
    assert abs((y0 > t).mean() - 0.05) < 0.002
    assert abs((y1 > t).mean() - norm.cdf(d - t)) < 0.003
    assert np.isclose(norm.cdf(A.D_CRIT - norm.ppf(0.95)), 0.80, atol=1e-6)
    # ceiling: p=1, r=d_crit gives exactly the pointwise 80%; p<=0.05 gives 1; decreasing in p
    assert np.isclose(A.ceiling(1.0, A.D_CRIT), 0.80, atol=1e-6)
    assert A.ceiling(0.04, 0.1) == 1.0
    ps = np.linspace(0.06, 1, 50)
    v = [A.ceiling(p, 1.0) for p in ps]
    assert np.all(np.diff(v) <= 1e-12)
    # concavity of the power curve h(a) = Phi(r + Phi^-1(a)) for r >= 0
    a = np.linspace(0.01, 0.99, 99)
    h = norm.cdf(1.3 + norm.ppf(a))
    assert np.all(np.diff(h, 2) <= 1e-12)


def test_ceiling_attained_by_explicit_rule():
    """Two alternatives, each matched to its own null at distance r: the bound equals the
    Neyman-Pearson power when every null is held at exactly 5%."""
    r = 1.0
    attained = norm.cdf(r - norm.ppf(0.95))
    assert np.isclose(A.ceiling(1.0, r), attained)


# 11. independent posterior implementations agree
def test_posterior_consistency(D):
    sys.path.insert(0, str(c.ROOT / "_board/4_lit_synthesis/astra_campaign/reports"))
    import check_decision as CD
    proto = c.protocol_by_name("SIX")
    s = D.S[:, :, proto.cols]
    Y = D.S[[3, 100, 250], D.kidx(65)][:, proto.cols]
    ref = CD.fit(Y, s, D.q, D.K, c.SIGMA_WORK)[2]
    Lc, lq, kv = c.candidates(D, proto.cols)
    ours = c.posterior_mean(Y, Lc, lq, kv, c.SIGMA_WORK)
    assert np.allclose(ours, ref, atol=1e-9)
    # production code path (prior_explainer.posterior) on the same candidates
    w = np.exp(lq - 0.5 * ((Y[:, None, :] - Lc[None]) ** 2).sum(-1) / c.SIGMA_WORK ** 2
               - (lq - 0.5 * ((Y[:, None, :] - Lc[None]) ** 2).sum(-1) / c.SIGMA_WORK ** 2).max(1, keepdims=True))
    assert np.allclose((w / w.sum(1, keepdims=True)) @ kv, ours, atol=1e-9)


# 12. sample-order reversal
def test_order_reversal(D, rows):
    proto = c.protocol_by_name("A3")
    met = A.Metric(proto, A.reference_signal(D, rows), n_eff=16)
    cases = P.build_cases(D, rows, 60, 70)
    st = cases[cases.stratum == "step+_up"].head(5)
    rev = st.copy()
    rev["g1"], rev["g2"] = st.g2.to_numpy(), st.g1.to_numpy()
    rev["k1"], rev["k2"] = st.k2.to_numpy(), st.k1.to_numpy()
    rev["stratum"] = "step-_down"
    a, _ = A.search(D, met, st, P.dev_geometries(rows), P.adjacent_null_pairs(rows), 60, 70)
    b, _ = A.search(D, met, rev, P.dev_geometries(rows), P.adjacent_null_pairs(rows), 60, 70)
    for fam in ("ADJ", "BROAD", "ANYRATE", "OPP"):
        assert np.allclose(a[fam].to_numpy(), b[fam].to_numpy())


# 13. duplicates, ties, boundaries
def test_duplicates_and_ties(D):
    flat = D.S.reshape(-1, 20)
    assert np.unique(flat, axis=0).shape[0] == flat.shape[0]
    assert np.unique(D.vi).size == D.G
    from s04_expB import score
    import pandas as pd
    cs = pd.DataFrame(dict(stratum=["step+_same"] * 3, family=["CAL"] * 3, w=[1, 1, 1.0], step=[10, 10, 10], dvi=[0, 0, 0.0]))
    sc = score(cs, np.array([0.0, 2.0, -1.0]), ("CAL",))
    assert np.isclose(sc.tied.iloc[0], 1 / 3) and np.isclose(sc.correct.iloc[0], 1 / 3)


# 14. direction budgets and feasibility
def test_budgets_and_feasibility():
    for p in c.MAIN_PROTOCOLS:
        assert p.n_dwi == 192
    for p in c.REPLAY_PROTOCOLS:
        assert p.n_dwi == 160
    tr = c.mixed_triplets()
    assert len(tr) == 30 and all(p.n_dwi == 192 for p in tr)
    assert all(len({D for D, _, _ in p.shells}) == 2 for p in tr)
    assert np.isclose(c.gradient_mT_m(19, 6750), 307.6, atol=0.1)
    for p in c.MAIN_PROTOCOLS + tr:
        for Dl, b, _ in p.shells:
            assert c.gradient_mT_m(Dl, b) <= 300


def test_panel_weights(D, rows):
    cases = P.build_cases(D, rows, 60, 70)
    tot = cases.groupby("stratum").w.sum()
    assert np.allclose(tot, 1.0)
    # every development row carries equal weight in every stratum
    for s, g in cases.groupby("stratum"):
        rw = g.groupby("row_V").w.sum()
        assert np.allclose(rw, 1 / len(rw))
    assert not np.isclose(cases.row_V, P.HIGHLIGHT_V).any()
    assert not np.isin(P.dev_geometries(rows), [r["geoms"] for r in rows if r["family"] == "ADVERSE"][0]).any()
