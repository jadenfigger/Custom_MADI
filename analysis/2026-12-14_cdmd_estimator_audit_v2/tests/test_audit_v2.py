"""Tests for the CDMD estimator audit v2. Run from the repo root:
  PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider analysis/2026-12-14_cdmd_estimator_audit_v2/tests -q
Unit tests need only the library and stored fits. The tamper tests need the smoke outputs (run_stage.py --smoke for
both stages, then verify --smoke) and are skipped otherwise: each copies raw_smoke/, corrupts one thing while keeping
hashes self-consistent where that is the point, and requires the verifier to exit nonzero with the specific failure.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
os.environ["CDMD_AUDIT_CONFIG"] = str(HERE / "config" / "smoke_config.json")
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import attribution as AT  # noqa: E402
import variants as VA  # noqa: E402
import verify_cdmd_audit_v2 as V  # noqa: E402

RNG = np.random.default_rng(7)


# --------------------------------------------------------------------------- sampling order

def test_stratified_order_independent_and_nested():
    shape = (40, 50, 30)
    ras = np.sort(RNG.choice(np.prod(shape), 3000, replace=False))
    a = core.stratified_order(ras, shape)
    b = V.strat_order(ras, shape)
    assert np.array_equal(a, b)
    assert np.array_equal(np.sort(a), np.arange(len(ras)))            # a permutation: every voxel exactly once
    # nesting: the first n of the order is the same set whatever larger n is taken
    for n in (256, 1024):
        assert set(a[:n]) <= set(a[:2 * n])
    # balance: the first 16 voxels cover all 16 strata
    x, y, z = np.unravel_index(ras, shape)
    st = (2 * (x >= np.median(x)) + (y >= np.median(y))) * 4 + np.searchsorted(
        np.quantile(z, [0.25, 0.5, 0.75]), z, side="right")
    assert len(set(st[a[:16]])) == 16


def test_select_voxels_identical_across_arms_and_prefix():
    r1, g1 = core.select_voxels("sub-001", "ses-01", ["cortical_GM", "caudate"], 300)
    r2, g2 = core.select_voxels("sub-001", "ses-01", ["cortical_GM", "caudate"], None)
    assert np.array_equal(r1[g1 == 0], r2[g2 == 0][:300])
    st = core.stored_fit("sub-001", "ses-01", "A2_D49")
    st1 = core.stored_fit("sub-001", "ses-01", "A1_D19")
    assert np.array_equal(st["ras_idx"], st1["ras_idx"]) and np.array_equal(st["region"], st1["region"])


# --------------------------------------------------------------------------- bins and attribution

@pytest.mark.parametrize("w", [0.02, 0.01, 0.04])
@pytest.mark.parametrize("half", [False, True])
def test_band_index_matches_spec(w, half):
    gv = np.sort(RNG.uniform(0.40, 0.99, 500))
    gv[:3] = [0.40, 0.99, 0.40 + w]                                    # edges
    off = w / 2 if half else 0.0
    idx, edges = AT.band_index(gv, w, off)
    assert np.array_equal(idx, V.bands(gv, w, off))
    assert idx.min() == 0 and np.array_equal(np.unique(idx), np.arange(idx.max() + 1))   # compact, all assigned
    raw = np.floor((gv - (0.40 - off)) / w + 1e-9)
    for b in np.unique(idx):                                            # each band is one width-w interval
        assert len(np.unique(raw[idx == b])) == 1
    assert V.bands(np.array([0.40 + w - 1e-12]), w, 0.0)[0] == 0


def _fake_geom(n=6, G=40):
    lp = RNG.normal(size=(n, G)) * 2
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    return lp, RNG.uniform(20, 120, (n, G))


def test_counterfactual_reconstruction_and_shapley_closure():
    gv = np.sort(RNG.uniform(0.40, 0.99, 40))
    idx, _ = AT.band_index(gv, 0.04, 0.0)
    s0, s1 = _fake_geom(), _fake_geom()
    cf = AT.counterfactuals(s0, s1, idx)
    e0 = (np.exp(s0[0]) * s0[1]).sum(1)
    e1 = (np.exp(s1[0]) * s1[1]).sum(1)
    assert np.allclose(cf[:, 0], e0, atol=1e-10) and np.allclose(cf[:, 7], e1, atol=1e-10)
    assert np.allclose(cf, V.cf_numpy(s0[0], s0[1], s1[0], s1[1], idx), atol=1e-10)
    # P from state 1, pi and mu from state 0 (coalition index 4): band mass moves, within-band shape does not
    P1 = np.stack([np.exp(s1[0][:, idx == b]).sum(1) for b in range(idx.max() + 1)], 1)
    pi0 = np.exp(s0[0] - np.log(np.stack([np.exp(s0[0][:, idx == b]).sum(1) for b in range(idx.max() + 1)], 1))[:, idx])
    assert np.allclose(cf[:, 4], (P1[:, idx] * pi0 * s0[1]).sum(1), atol=1e-10)
    f = np.median(cf, 0)
    phi = AT.shapley(f)
    assert np.allclose(phi, V.shap3(f), atol=1e-12)
    assert abs(phi.sum() - (f[7] - f[0])) < 1e-12
    out = AT.shapley_median(cf)
    assert abs(out["closure"]) < 1e-12


def test_band_stats_reconstruct_mean():
    gv = np.sort(RNG.uniform(0.40, 0.99, 40))
    idx, _ = AT.band_index(gv, 0.02, 0.01)
    lp, mu = _fake_geom()
    lP, M, Vb = AT.band_stats(lp, mu, gv, idx)
    assert np.allclose((np.exp(lP) * M).sum(1), (np.exp(lp) * mu).sum(1), atol=1e-10)
    assert np.allclose(np.exp(lP).sum(1), 1.0, atol=1e-12)
    assert np.all((Vb >= 0.40 - 1e-9) & (Vb <= 0.99 + 1e-9))


# --------------------------------------------------------------------------- likelihoods

class _TinyCand:
    def __init__(self, L):
        import torch
        self.t_L = torch.from_numpy(L)


def test_covariance_loglik_equals_explicit_mahalanobis():
    import torch
    L = RNG.uniform(0.05, 0.6, (25, 3))
    x = RNG.uniform(0.05, 0.6, (4, 3))
    cal = dict(sigma_abs=30.0, sigma_temp=0.045, n_b0=50, n_dir={"2300": 32, "4250": 64, "6750": 64})
    ft = [(8.0, 49.0, 2300.0), (8.0, 49.0, 4250.0), (8.0, 49.0, 6750.0)]
    s0 = RNG.uniform(250, 400, 4)
    sd = 0.01
    ll = VA.covariance_loglik(cal, ft, sd, s0)
    got = ll(torch.from_numpy(x), _TinyCand(L), slice(0, 4)).numpy()
    nd = VA.shell_ndir(cal, ft)
    for v in range(4):
        S = np.diag((30.0 / s0[v]) ** 2 / nd + sd ** 2) + 0.045 ** 2 / 50 * np.outer(x[v], x[v])
        Ai = np.linalg.inv(S)
        exp = np.array([-0.5 * (x[v] - c) @ Ai @ (x[v] - c) for c in L])
        assert np.allclose(got[v], exp, atol=1e-9)


def test_rician_mean_against_monte_carlo():
    rng = np.random.default_rng(3)
    for nu, s in ((0.0, 0.03), (0.02, 0.03), (0.1, 0.03), (0.5, 0.03)):
        z = rng.normal(size=(400000, 2)) * s
        mc = np.hypot(nu + z[:, 0], z[:, 1]).mean()
        assert abs(VA.rician_mean(nu, s) - mc) < 4 * s / np.sqrt(400000) * 2
    assert abs(VA.rician_mean(0.0, 1.0) - np.sqrt(np.pi / 2)) < 1e-12
    assert abs(VA.rician_mean(10.0, 0.01) - 10.0) < 1e-4


def test_bounded_baseline_pinned_equals_baseline_estimator():
    """With the amplitude pinned to 1 the bounded-baseline path equals V0 wherever every shell signal is positive.
    madi.bayes_fit's free-S0 mode also excludes candidates whose unconstrained amplitude (m.s)/(s.s) <= 0, which
    can only bite when some measured shell signal is non-positive; the verifier reports how often that occurs."""
    rng = np.random.default_rng(11)
    cand = core.Candidates([(8.0, 19.0, 2400.0), (8.0, 19.0, 4750.0), (8.0, 19.0, 6000.0)])
    g = rng.choice(cand.G, 400)
    X = cand.L.reshape(cand.G, cand.nk, -1)[g, 20] + rng.normal(size=(400, 3)) * 0.005
    pos = X.min(1) > 0
    a = core.fit(X, cand)["means"]
    b = VA.fit_bayes(X, cand, s0_posterior="fixed_sigma", a_bounds=(1.0, 1.0))
    assert pos.sum() > 300
    assert np.allclose(a[pos], b[pos], rtol=1e-9, atol=1e-9)        # rho is O(1e6): relative tolerance
    Xn = np.array([[0.0068, -0.0078, -0.0068]])                        # documented exclusion case
    assert not np.allclose(core.fit(Xn, cand)["means"],
                           VA.fit_bayes(Xn, cand, s0_posterior="fixed_sigma", a_bounds=(1.0, 1.0)), rtol=1e-9)


# --------------------------------------------------------------------------- trust floor and provenance

def test_trust_floor_guard_blocks_and_counts():
    import madi.fisher_crlb as FC
    orig = FC.fit_trust_floor_masks
    with core.trust_floor_guard() as rec:
        with pytest.raises(core.TrustFloorUsed):
            FC.fit_trust_floor_masks()
        assert rec["calls"] == 1
    assert FC.fit_trust_floor_masks is orig


def test_fitting_call_chain_never_touches_trust_floor():
    cand = core.Candidates([(8.0, 49.0, 2300.0), (8.0, 49.0, 4250.0), (8.0, 49.0, 6750.0)])
    assert cand.n == core.expected_candidate_count()
    X = cand.L[RNG.choice(cand.n, 16)] + 0.003
    with core.trust_floor_guard() as rec:
        core.fit(X, cand)
        core.fit(X, cand, geom=True)
        VA.fit_bayes(X, cand, s0_posterior="bretthorst")
        VA.fit_rician(X, cand, np.full(16, 0.03))
    assert rec["calls"] == 0


def test_job_done_refuses_changed_provenance(tmp_path):
    stem = tmp_path / "job"
    prov = core.provenance({})
    core.write_job(stem, dict(a=np.arange(3.0)), dict(provenance=prov))
    assert core.job_done(stem, prov)
    bad = dict(prov, code_sha256="0" * 64)
    with pytest.raises(RuntimeError):
        core.job_done(stem, bad)
    np.savez(stem.with_suffix(".npz"), a=np.arange(4.0))
    with pytest.raises(RuntimeError):
        core.job_done(stem, prov)


def test_intervention_parsing():
    import run_stage as RS
    ft = [(8.0, 19.0, 2400.0), (8.0, 19.0, 4750.0), (8.0, 19.0, 6000.0)]
    m = np.array([[0.5, 0.2, 0.1]])
    assert np.allclose(RS.intervention("hiB_add+0.001", ft)(m), [[0.5, 0.2, 0.101]])
    assert np.allclose(RS.intervention("hiB_frac-0.01", ft)(m), [[0.5, 0.2, 0.099]])
    assert np.allclose(RS.intervention("s0_add-0.001", ft)(m), [[0.499, 0.2, 0.1]])
    assert np.allclose(RS.intervention("s1_frac+0.01", ft)(m), [[0.5, 0.202, 0.1]])
    assert np.allclose(RS.intervention("baseline_frac+0.01", ft)(m), m / 1.01)
    assert np.allclose(RS.intervention("all_add+0.001", ft)(m), m + 0.001)
    ft2 = [(8.0, 49.0, 6750.0), (8.0, 49.0, 2300.0), (8.0, 49.0, 4250.0)]
    assert np.allclose(RS.intervention("hiB_add+0.001", ft2)(m), [[0.501, 0.2, 0.1]])  # highest b, not last column


# --------------------------------------------------------------------------- Step 3 references

def _step3_inputs(n=6, nb=5, nv=30):
    subs_ = [f"sub-{i:03d}" for i in range(1, n + 1)]
    arms = ["A1_D19", "A2_D49"]
    P, M = {}, {}
    for s in subs_:
        for a in arms:
            p = RNG.dirichlet(np.ones(nb), nv)
            P[(s, a)], M[(s, a)] = p, RNG.uniform(40, 90, (nv, nb))
    return subs_, arms, P, M


def test_reference_refuses_heldout_participant():
    subs_, arms, P, M = _step3_inputs()
    with pytest.raises(AssertionError):
        V.build_reference(P, M, [(s, a) for s in subs_ for a in arms], {"sub-001", "sub-002"}, arms)


def test_reference_excludes_heldout_pair_exactly():
    subs_, arms, P, M = _step3_inputs()
    k1, k2, _ = V.cross_arm_reference_scores(P, M, subs_, arms, 0.01, "retain_own")
    # in every pair containing participant 1, the partner's score must not depend on participant 1's data
    P2, M2 = dict(P), dict(M)
    for a in arms:
        M2[("sub-001", a)] = M[("sub-001", a)] + 50.0
    j1, j2, _ = V.cross_arm_reference_scores(P2, M2, subs_, arms, 0.01, "retain_own")
    for (i, j) in combinations(range(len(subs_)), 2):
        if i == 0:
            assert k1[(i, j, subs_[j])] == j1[(i, j, subs_[j])] and k2[(i, j, subs_[j])] == j2[(i, j, subs_[j])]
    # a pair not containing participant 1 does use it in its reference
    assert any(k1[(i, j, subs_[j])] != j1[(i, j, subs_[j])] for (i, j) in combinations(range(1, len(subs_)), 2))


@pytest.mark.parametrize("treat", ["retain_own", "renormalize_supported"])
def test_reference_unsupported_handling(treat):
    subs_, arms, P, M = _step3_inputs(nb=4)
    for s in subs_:                                   # band 3 is never occupied by anyone except sub-001
        for a in arms:
            P[(s, a)][:, 3] = 0 if s != "sub-001" else 0.5
            P[(s, a)] /= P[(s, a)].sum(1, keepdims=True)
    k1, _k2, um = V.cross_arm_reference_scores(P, M, subs_, arms, 0.01, treat)
    assert np.isfinite(list(k1.values())).all()
    pool = [(s, a) for s in subs_[2:] for a in arms]
    mu, share, _ = V.build_reference(P, M, pool, {"sub-001", "sub-002"}, arms)
    assert share[3] == 0.0


# --------------------------------------------------------------------------- integrity primitives

def test_check_job_integrity_flags(tmp_path):
    ctx_cur = dict(config_sha256="c", code_sha256="d", library_sha256="l", expected_candidates=74613)
    stem = tmp_path / "j"
    arr = dict(x=np.array([1.0, np.nan]))
    meta = dict(provenance=dict(config_sha256="c", code_sha256="d", library_sha256="l", inputs={}),
                trust_floor_guard=dict(guard_active=True, calls=1), n_candidates=74000)
    core.write_job(stem, arr, meta)
    m2 = json.loads(stem.with_suffix(".json").read_text())
    I = V.Integrity()
    V.check_job_integrity(I, "j", m2, arr, stem.with_suffix(".npz"), ctx_cur)
    msgs = " | ".join(I.failures)
    assert "non-finite" in msgs and "trust-floor" in msgs and "candidate count" in msgs
    I = V.Integrity()
    V.check_job_integrity(I, "j", m2, arr, stem.with_suffix(".npz"), dict(ctx_cur, code_sha256="other"))
    assert any("code_sha256" in f for f in I.failures)


def test_region_metrics_direction_symmetry():
    G, R = 300, 10
    base = RNG.uniform(40, 80, G)
    K = np.stack([base + 0.0, base + 2.0, base + 4.0], 1)[:, :, None] + RNG.normal(size=(G, 3, R)) * 3
    m = V.region_metrics(K, np.linspace(0.4, 0.99, G), 2.34, 1, 200, 512)
    assert m["r_up"] > 0.95 and m["r_down"] > 0.95 and abs(m["r_slope"] - m["r_slope_down"]) < 0.05
    Kflat = np.repeat(K[:, :1, :], 3, 1)
    m0 = V.region_metrics(Kflat, np.linspace(0.4, 0.99, G), 2.34, 1, 200, 512)
    assert 0.3 < m0["r_up"] < 0.7                                  # no rate change: sign at chance


# --------------------------------------------------------------------------- tamper tests (verifier end to end)

SMOKE = HERE / "raw_smoke"
needs_smoke = pytest.mark.skipif(not (SMOKE / "A" / "replay").is_dir() or not (SMOKE / "B" / "variants").is_dir(),
                                 reason="smoke outputs absent (run run_stage.py --smoke for A and B first)")


def _run_verifier(root, stage="A"):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("CDMD_AUDIT_CONFIG", None)
    r = subprocess.run([sys.executable, str(HERE / "verify_cdmd_audit_v2.py"), "--stage", stage, "--smoke",
                        "--root", str(root)], cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout + r.stderr


def _rewrite(stem: Path, arrays: dict | None = None, meta_update: dict | None = None):
    """Rewrite a job keeping its JSON's npz hash consistent (so only the targeted check can catch it)."""
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if arrays is not None:
        np.savez(stem.with_suffix(".npz"), **arrays)
        meta["npz_sha256"] = V.sha(stem.with_suffix(".npz"))
    if meta_update:
        for k, v in meta_update.items():
            meta[k] = v
    stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def smoke_copy(tmp_path):
    dst = tmp_path / "raw"
    shutil.copytree(SMOKE, dst)
    return dst


def _load(stem):
    with np.load(stem.with_suffix(".npz")) as z:
        return {k: z[k] for k in z.files}


@needs_smoke
def test_tamper_clean_copy_passes(smoke_copy):
    code, out = _run_verifier(smoke_copy)
    assert code == 0 and "INTEGRITY: PASS" in out, out[-3000:]


@needs_smoke
def test_tamper_missing_job(smoke_copy):
    for f in (smoke_copy / "A" / "replay").glob("sub-002_ses-01_A2_D49.*"):
        f.unlink()
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "replay: missing jobs" in out


@needs_smoke
def test_tamper_replay_tolerance(smoke_copy):
    stem = smoke_copy / "A" / "replay" / "sub-001_ses-01_A1_D19"
    a = _load(stem)
    a["replay"][5, 0] += 1e-3
    _rewrite(stem, a)
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "replay tolerance failed" in out


@needs_smoke
def test_tamper_nonfinite(smoke_copy):
    stem = smoke_copy / "A" / "perturb" / "sub-001_ses-01_A1_D19"
    a = _load(stem)
    a["means"][3, 2, 0] = np.nan
    _rewrite(stem, a)
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "non-finite" in out


@needs_smoke
def test_tamper_voxel_identity_across_arms(smoke_copy):
    stem = smoke_copy / "A" / "perturb" / "sub-003_ses-01_A2_D49"
    a = _load(stem)
    a["ras_idx"] = a["ras_idx"].copy()
    a["ras_idx"][[0, 1]] = a["ras_idx"][[1, 0]]
    _rewrite(stem, a)
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "voxel identity differs between arms" in out


@needs_smoke
def test_tamper_trust_floor_call(smoke_copy):
    stem = smoke_copy / "A" / "perturb" / "sub-002_ses-01_A1_D19"
    _rewrite(stem, meta_update={"trust_floor_guard": {"guard_active": True, "calls": 1}})
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "trust-floor guard not clean" in out


@needs_smoke
def test_tamper_provenance_code(smoke_copy):
    stem = smoke_copy / "A" / "replay" / "sub-001_ses-02_A1_D19"
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    meta["provenance"]["code_sha256"] = "0" * 64
    _rewrite(stem, meta_update={"provenance": meta["provenance"]})
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "code_sha256 differs" in out


@needs_smoke
def test_tamper_input_hash(smoke_copy):
    stem = smoke_copy / "A" / "replay" / "sub-002_ses-02_A2_D49"
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    meta["provenance"]["inputs"]["mask"] = "f" * 64
    _rewrite(stem, meta_update={"provenance": meta["provenance"]})
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "input mask hash differs" in out


@needs_smoke
def test_tamper_attribution_counterfactual(smoke_copy):
    stem = smoke_copy / "A" / "perturb" / "sub-001_ses-01_A2_D49"
    a = _load(stem)
    a["cf"][0, 0, 0, 4] += 0.5
    _rewrite(stem, a)
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "independent counterfactuals differ" in out


@needs_smoke
def test_tamper_region_label(smoke_copy):
    stem = smoke_copy / "A" / "replay" / "sub-003_ses-01_A1_D19"
    a = _load(stem)
    a["region"] = a["region"].copy()
    a["region"][0] = 1 if a["region"][0] != 1 else 0
    _rewrite(stem, a)
    code, out = _run_verifier(smoke_copy)
    assert code != 0 and "anatomical labels differ" in out


@needs_smoke
def test_tamper_stage_b_step3_missing_and_gate_hash(smoke_copy):
    for f in (smoke_copy / "B" / "step3").glob("sub-001_ses-01.*"):
        f.unlink()
    code, out = _run_verifier(smoke_copy, "B")
    assert code != 0 and "step3: missing jobs" in out


def test_replay_match_per_output_tolerances():
    """Deviation 1 regression: float64 rounding on rho (~1e6) passes; a real k_io or rho change fails."""
    tol = core.cfg()["tolerance"]
    ref = np.array([[60.0, 3.0e6, 1.2e-15, 0.7], [72.9, 2.9e6, 1.1e-15, 0.8]])
    ulp = ref.copy()
    ulp[:, 1] += 9.3e-9          # 3e-15 relative: failed the old absolute 1e-9 check
    ok, why = V.replay_match(ulp, ref, tol)
    assert ok and "rho rel" in why
    for col, delta in ((0, 2e-6), (1, 3.0e6 * 2e-9), (2, 1.2e-15 * 2e-9), (3, 2e-9)):
        bad = ref.copy()
        bad[0, col] += delta
        assert not V.replay_match(bad, ref, tol)[0], col


def test_no_gate_flag_leaves_gate_untouched():
    gate = HERE / "gate" / "stage_A_gate_smoke.json"
    before = gate.read_bytes() if gate.exists() else None
    r = subprocess.run([sys.executable, str(HERE / "verify_cdmd_audit_v2.py"), "--stage", "A", "--smoke",
                        "--no-gate"], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert "STAGE A GATE" in r.stdout
    assert (gate.read_bytes() if gate.exists() else None) == before
