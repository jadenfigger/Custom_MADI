"""Local verification gate. Every check returns a structured record."""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import integrate, stats

from . import design, fv, inference as I, inference_ref, model, physics, run, util

T_MS = None


def _rec(tid, stage, inputs, seed, expected, observed, tol, units, passed, t0, artifact=""):
    def leaves(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from leaves(v)
        elif isinstance(o, (list, tuple, np.ndarray)):
            for v in o:
                yield from leaves(v)
        else:
            yield o

    nums = [x for x in leaves(observed) if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)]
    finite = all(np.isfinite(float(x)) for x in nums)
    obs = float(observed) if isinstance(observed, (int, float, np.integer, np.floating)) else observed
    return {"test_id": tid, "stage": stage, "inputs": inputs, "seed": seed, "expected": expected, "observed": obs,
            "tolerance": tol, "units": units, "pass": bool(passed) and finite, "runtime_s": round(time.perf_counter() - t0, 4), "artifact": artifact}


def _cfg_basics(cfg):
    return np.asarray(cfg["times_ms"], float), cfg["filters"]


def _rp(cfg):
    rp = cfg["rate_profile"]
    return rp["log10_k_min"], rp["log10_k_max"], rp["n_grid"], rp["refine_iters"]


def v01_uniform(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    u = fv.evolve(np.ones(200), 30.0, 1.5, t)
    straight = physics.Tube(48.0, 2.0, (0.2, 0.7), (30, 30, 30))
    c, _ = physics.projections(straight, F, 256)
    obs = max(np.abs(u - 1).max(), np.abs(c[:, 1:]).max())
    return _rec("V01_uniform_zero_gradient", "verify", "FV uniform u0=1, 200 cells; straight tube c_n, n<=256", None, 0.0, obs, 1e-10, "signal", obs < 1e-10, t0)


def v02_reciprocity(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    m = 0.0
    for c in design.primary_cases(cfg):
        M, _ = design.tube_signal(cfg, c)
        m = max(m, np.abs(M - M.transpose(1, 0, 2)).max())
    Mf, _ = fv.fv_signal(30.0, 1.5, (0.2, 0.7), (0, 45, 100), F, t, 400)
    m = max(m, np.abs(Mf - Mf.transpose(1, 0, 2)).max())
    return _rec("V02_reciprocity", "verify", "36 primary cases analytic + FV 400 cells", None, 0.0, m, 1e-10, "signal", m < 1e-10, t0)


def v03_mass(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    A = fv.dense_operator(400, 30.0, 1.5)
    col = np.abs(A.sum(axis=0)).max() * (30.0 / 400)
    asym = np.abs(A - A.T).max()
    edges, vals = fv._segment_weights(30.0, 1.5, (0.2, 0.7), (0, 45, 100), 1.2, 0.0)
    u0 = fv.cell_averages(30.0, 400, edges, vals)
    u = fv.evolve(u0, 30.0, 1.5, t)
    mass = np.abs(u.sum(axis=1) - u0.sum()).max() / u0.sum()
    obs = max(col, asym, mass)
    return _rec("V03_reflecting_mass_conservation", "verify", "FV 400 cells: column sums*h, flux antisymmetry, relative mass drift", None, 0.0, obs, 1e-10, "relative", obs < 1e-10, t0)


def _quad_F(tube, f, g):
    e = tube.edges()
    tot = 0.0
    for a, b, th in zip(e[:-1], e[1:], tube.angles_deg):
        Fv = np.exp(-f["b"] * tube.D * np.cos(np.deg2rad(th) - np.deg2rad(f["phi_deg"])) ** 2)
        tot += integrate.quad(lambda s: Fv * g(s), a, b, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    return tot / tube.L


def v04_plateau(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    m = 0.0
    for c in design.primary_cases(cfg):
        tube = design.tube_of(c)
        P = physics.plateau(tube, F)
        q = np.array([_quad_F(tube, f, lambda s: 1.0) for f in F])
        m = max(m, np.abs(P - np.outer(q, q)).max())
    return _rec("V04_plateau_direct_integration", "verify", "36 cases, c0 c0^T vs quad", None, 0.0, m, 1e-10, "signal", m < 1e-10, t0)


def v05_t0(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    tube = physics.Tube(30.0, 1.5, (0.2, 0.7), (0, 45, 100))
    exact = physics.t0_exact(tube, F)
    obs, ok, bounds = [], True, []
    for N in (64, 1024, 16384):
        r = physics.signal(tube, F, [0.0], N=N)
        d = np.abs(r["M"][..., 0] - exact).max()
        b = r["tail_bound"][..., 0].max()
        obs.append(d)
        bounds.append(b)
        ok &= bool(np.all(np.abs(r["M"][..., 0] - exact) <= r["tail_bound"][..., 0] + 1e-14))
    ok &= bounds[0] > bounds[1] > bounds[2]
    return _rec("V05_t0_identity_with_tail", "verify", "series at t=0 with N=64,1024,16384 vs L^-1 int FiFj", None, "|diff|<=tail bound, bound decreasing",
                {"diff": obs, "bound": bounds}, "bound", "signal", ok, t0)


def v06_modes(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    tube = physics.Tube(30.0, 1.5, (0.2, 0.7), (0, 45, 100))
    c, _ = physics.projections(tube, F, 3)
    terms = physics.mode_terms(tube, F, [4.0])
    m = 0.0
    for n in (1, 2, 3):
        q = np.array([_quad_F(tube, f, lambda s, n=n: np.sqrt(2) * np.cos(n * np.pi * s / tube.L)) for f in F])
        m = max(m, np.abs(c[:, n] - q).max() / np.abs(q).max())
        lam = tube.D * (n * np.pi / tube.L) ** 2
        tq = np.outer(q, q) * np.exp(-lam * 4.0)
        m = max(m, np.abs(terms[n - 1][..., 0] - tq).max() / np.abs(tq).max())
    return _rec("V06_cosine_modes_n123", "verify", "analytic projection vs quad, term at t=4 ms", None, 0.0, m, 1e-7, "relative", m < 1e-7, t0)


def v07_straight(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    tube = physics.Tube(48.0, 1.0, (0.2, 0.7), (45, 45, 45))
    M = physics.signal(tube, F, t)["M"]
    obs = np.abs(M - M[..., :1]).max()
    return _rec("V07_straight_tube_no_recovery", "verify", "angles (45,45,45)", None, 0.0, obs, 1e-10, "signal", obs < 1e-10, t0)


def fv_convergence(cfg):
    v = cfg["verification"]["fv_check"]
    t, F = _cfg_basics(cfg)
    tube = physics.Tube(v["L"], v["D"], tuple(v["breaks"]), tuple(v["angles_deg"]))
    Ma = physics.signal(tube, F, t)["M"]
    errs = []
    for n in v["cells"]:
        Mf, _ = fv.fv_signal(v["L"], v["D"], v["breaks"], v["angles_deg"], F, t, n)
        errs.append(float(np.abs(Mf - Ma).max()))
    return errs, Ma


def v08_fv(cfg):
    t0 = time.perf_counter()
    v = cfg["verification"]["fv_check"]
    errs, _ = fv_convergence(cfg)
    i400 = v["cells"].index(400)
    ok = errs[i400] < v["max_err_finest"]
    for a, b in zip(errs[:-1], errs[1:]):
        if a > v["floor"]:
            ok &= a / b >= v["min_ratio"]
    return _rec("V08_fv_convergence", "verify", f"L=30 D=1.5 breaks 0.2,0.7; cells {v['cells']}", None, f"err(400)<{v['max_err_finest']}, ratio>=2 above 1e-8",
                {"cells": v["cells"], "max_err": errs, "ratios": [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]}, v["max_err_finest"], "signal", ok, t0)


def v09_sign_bug(cfg):
    t0 = time.perf_counter()
    v = cfg["verification"]["fv_check"]
    t, F = _cfg_basics(cfg)
    physics._BUG_SIGN_ERROR = True
    try:
        tube = physics.Tube(v["L"], v["D"], tuple(v["breaks"]), tuple(v["angles_deg"]))
        Mb = physics.signal(tube, F, t)["M"]
    finally:
        physics._BUG_SIGN_ERROR = False
    Mf, _ = fv.fv_signal(v["L"], v["D"], v["breaks"], v["angles_deg"], F, t, 400)
    err = np.abs(Mb - Mf).max()
    return _rec("V09_injected_sign_error_caught", "verify", "mode n=2 projection sign flipped; compare FV 400", None, f"> {v['max_err_finest']} (caught)", err,
                v["max_err_finest"], "signal", err > v["max_err_finest"], t0)


def v10_two_state(cfg):
    t0 = time.perf_counter()
    t, _ = _cfg_basics(cfg)
    n = cfg["nulls"]
    m = 0.0
    for f in n["f"]:
        for k in n["k"]:
            m = max(m, np.abs(model.two_state_signal(f, k, n["state_a_response"], n["state_b_response"], t) - model.two_state_expm(f, k, n["state_a_response"], n["state_b_response"], t)).max())
    return _rec("V10_two_state_vs_expm", "verify", "6 strata", None, 0.0, m, 1e-11, "signal", m < 1e-11, t0)


def _fit(cfg, Y, sigma, **kw):
    lo, hi, ng, it = _rp(cfg)
    return I.fit_batch(Y, I.homoscedastic_S(sigma, Y.shape[2]), np.asarray(cfg["times_ms"], float), lo, hi, ng, it, **kw)


def v11_noiseless(cfg):
    t0 = time.perf_counter()
    t, _ = _cfg_basics(cfg)
    n = cfg["nulls"]
    M = model.two_state_signal(0.35, 0.03, n["state_a_response"], n["state_b_response"], t).reshape(1, 9, -1)
    o = _fit(cfg, M, 0.004)
    rel = abs(10 ** o["logk_joint"][0] - 0.03) / 0.03
    return _rec("V11_noiseless_recovery_k0.03", "verify", "f=0.35 k=0.03 two-state, noiseless", None, 0.03, float(10 ** o["logk_joint"][0]), 1e-5, "1/ms (rel tol)", rel < 1e-5, t0)


def v12_bias(cfg):
    t0 = time.perf_counter()
    r = cfg["verification"]["recovery"]
    t, _ = _cfg_basics(cfg)
    n = cfg["nulls"]
    M = model.two_state_signal(0.35, r["k"], n["state_a_response"], n["state_b_response"], t).reshape(9, -1)
    Z = util.draw_normals(cfg["root_seed"], design.STAGES["verification"], 12, range(r["draws"]), (9, t.size))
    o = _fit(cfg, M[None] + r["sigma"] * Z, r["sigma"], withheld=False)
    med = np.median((10 ** o["logk_joint"] - r["k"]) / r["k"])
    return _rec("V12_median_rel_bias", "verify", f"{r['draws']} draws sigma={r['sigma']}", f"{cfg['root_seed']}/stage1/case12", 0.0, med, r["max_median_rel_bias"], "relative", abs(med) < r["max_median_rel_bias"], t0)


def v13_zero_contrast(cfg):
    t0 = time.perf_counter()
    t, _ = _cfg_basics(cfg)
    M = model.constant_signal(0.5, t).reshape(1, 9, -1)
    o = _fit(cfg, M, 0.004)
    ok = np.isnan(o["logk_joint"][0]) and o["joint_reason"][0] == 3 and np.all(np.isnan(o["logk_sep"][0]))
    return _rec("V13_zero_contrast_no_rate", "verify", "constant 0.5 noiseless", None, "NaN rate, reason=zero_amplitude", "NaN" if ok else str(o["logk_joint"][0]), None, "", ok, t0)


def _two_component(t, kind):
    C = np.full((3, 3), 0.3)
    if kind == "equal_rate":
        p1, q1 = np.array([1.0, 0.2, -0.5]), np.array([0.4, 1.0, 0.1])
        p2, q2 = np.array([-0.3, 1.0, 0.6]), np.array([1.0, -0.6, 0.5])
        A = 0.08 * (np.outer(p1, q1) + np.outer(p2, q2))
        return C[:, :, None] + A[:, :, None] * np.exp(-0.03 * t)[None, None, :]
    w = np.array([0.6, -0.3, 0.74])
    w /= np.linalg.norm(w)
    return C[:, :, None] + 0.1 * np.outer(w, w)[:, :, None] * (np.exp(-0.01 * t) + np.exp(-0.1 * t))[None, None, :]


def v14_v15_rank_scaling(cfg):
    out = []
    t, _ = _cfg_basics(cfg)
    for kind, tid in (("equal_rate", "V14_equal_rate_two_loading"), ("collinear", "V15_collinear_two_rate")):
        t0 = time.perf_counter()
        o = _fit(cfg, _two_component(t, kind).reshape(1, 9, -1), 0.004)
        rr, sr = float(o["rank_res"][0]), float(o["scale_res"][0])
        ok = (sr < 1e-9 and rr > 1e-4) if kind == "equal_rate" else (rr < 1e-9 and sr > 1e-4)
        exp_ = "scale<1e-9, rank>1e-4" if kind == "equal_rate" else "rank<1e-9, scale>1e-4"
        out.append(_rec(tid, "verify", kind, None, exp_, {"rank_res": rr, "scale_res": sr}, "1e-9 / 1e-4", "normalized Frobenius", ok, t0))
    return out


def tiny_cases(cfg):
    t, _ = _cfg_basics(cfg)
    pc = design.primary_cases(cfg)
    ns = design.null_strata(cfg)
    sigs = [
        (design.null_signal(cfg, ns[1]), 0.004),
        (design.tube_signal(cfg, pc[0])[0], 0.004),
        (design.tube_signal(cfg, pc[-1])[0], 0.004),
        (model.sensitivity_signal(cfg, 0.08, t), 0.004),
        (design.null_signal(cfg, ns[-1]), 0.004),
        (design.null_signal(cfg, ns[5]), 0.008),
    ]
    out = []
    for i, (M, s) in enumerate(sigs):
        Z = util.draw_normals(cfg["root_seed"], design.STAGES["verification"], 100 + i, [0], (9, t.size))[0]
        out.append((M.reshape(9, -1) + s * Z, s))
    return out


def v16_reference(cfg):
    t0 = time.perf_counter()
    t, _ = _cfg_basics(cfg)
    lo, hi, _, _ = _rp(cfg)
    dj, ds = [], []
    for Y, s in tiny_cases(cfg):
        o = _fit(cfg, Y[None], s, withheld=False)
        Tj, Ts = inference_ref.reference_fit(Y, t, s, lo, hi)
        dj.append(abs(o["T_joint"][0] - Tj))
        ds.append(np.abs(o["T_sep"][0] - Ts).max())
    obs = max(max(dj), max(ds))
    return _rec("V16_profile_vs_reference_impl", "verify", "6 tiny cases; dense 20001-pt lstsq/SVD + bounded Brent", f"{cfg['root_seed']}/stage1/case100-105", 0.0,
                {"max_abs_joint": max(dj), "max_abs_sep": max(ds)}, 1e-6, "noise units (chi2)", obs < 1e-6, t0)


def v17_covariance(cfg):
    t0 = time.perf_counter()
    s = 0.004
    n = cfg["verification"]["covariance_vectors"]
    rng = util.draw_rng(cfg["root_seed"], design.STAGES["verification"], 17, 0)
    e = s * rng.standard_normal((n, 7))
    d = np.diff(e, axis=1)
    var = d.var(axis=0, ddof=0).mean()
    cov = np.mean([np.mean((d[:, m] - d[:, m].mean()) * (d[:, m + 1] - d[:, m + 1].mean())) for m in range(d.shape[1] - 1)])
    ok = abs(var - 2 * s ** 2) < 0.05 * s ** 2 and abs(cov + s ** 2) < 0.05 * s ** 2
    return _rec("V17_adjacent_difference_covariance", "verify", f"{n} Gaussian 7-vectors, sigma=0.004", f"{cfg['root_seed']}/stage1/case17", "var=2s^2, cov=-s^2",
                {"var_over_s2": var / s ** 2, "cov_over_s2": cov / s ** 2}, "0.05 s^2", "s^2", ok, t0)


def bound_check(cfg, n_draws=200, case_offset=0):
    """Under every null stratum, minimized statistics never exceed the true-parameter residual."""
    t, _ = _cfg_basics(cfg)
    s = 0.004
    worst_j, worst_s, rate_true = -np.inf, -np.inf, []
    for st in design.null_strata(cfg):
        M = design.null_signal(cfg, st).reshape(9, -1)
        Z = util.draw_normals(cfg["root_seed"], design.STAGES["verification"], 200 + case_offset + st["case_index"], range(n_draws), (9, t.size))
        o = _fit(cfg, M[None] + s * Z, s, withheld=False, diagnostics=False)
        Zc = Z - Z.mean(axis=2, keepdims=True)
        true_ch = np.sum(Zc ** 2, axis=2)
        worst_j = max(worst_j, (o["T_joint"] - true_ch.sum(axis=1)).max())
        worst_s = max(worst_s, (o["T_sep"] - true_ch).max())
        rate_true.append(float(np.mean(true_ch.sum(axis=1) > stats.chi2.ppf(0.95, 54))))
    return worst_j, worst_s, rate_true


def v18_bound(cfg):
    t0 = time.perf_counter()
    wj, ws, rt = bound_check(cfg)
    ok = wj <= 1e-8 and ws <= 1e-8
    return _rec("V18_conservative_bound_validity", "verify", "7 null strata x 200 draws, sigma=0.004", f"{cfg['root_seed']}/stage1/case200-206", "T_min - T_true <= 0",
                {"max_joint_excess": wj, "max_sep_excess": ws, "true_param_rejection_rates": rt}, 1e-8, "noise units", ok, t0)


def v19_rerun(cfg):
    t0 = time.perf_counter()
    task = [x for x in design.task_list(cfg) if x["stage"] == "production"][0]
    task = dict(task, n_draws=32)
    a = run.compute_shard(cfg, task)
    b = run.compute_shard(cfg, task)
    m = 0.0
    for k in a:
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        both_nan = np.isnan(x) & np.isnan(y)
        m = max(m, float(np.max(np.where(both_nan, 0.0, np.abs(x - y)), initial=0.0)))
    return _rec("V19_identical_rerun", "verify", "production case 0, 32 draws, all outputs", f"{cfg['root_seed']}/stage4/case0", 0.0, m, 1e-10, "mixed", m <= 1e-10, t0)


def v20_seed_order(cfg):
    t0 = time.perf_counter()
    draws = list(range(16))
    a = util.draw_normals(cfg["root_seed"], 4, 3, draws, (9, 7))
    b = util.draw_normals(cfg["root_seed"], 4, 3, draws[::-1], (9, 7))[::-1]
    tasks = [x for x in design.task_list(cfg) if x["stage"] == "noise_0.002"][:3]
    fwd = [run.compute_shard(cfg, dict(x, n_draws=8))["T_joint"] for x in tasks]
    rev = [run.compute_shard(cfg, dict(x, n_draws=8))["T_joint"] for x in tasks[::-1]][::-1]
    m = max(np.abs(a - b).max(), max(np.abs(x - y).max() for x, y in zip(fwd, rev)))
    return _rec("V20_seed_assignment_reversed_order", "verify", "16 draws reversed; 3 shards reversed", f"{cfg['root_seed']}", 0.0, m, 0.0, "exact", m == 0.0, t0)


def v21_corrupt(cfg):
    from . import analysis
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="ashared_v21_"))
    try:
        tasks = [x for x in design.task_list(cfg) if x["stage"] == "production"][:2]
        for x in tasks:
            run.execute_task((cfg, dict(x, n_draws=8), str(tmp)))
        expected = [x["shard_id"] for x in tasks]
        good = analysis.integrity(tmp, expected, expected_draws={s: 8 for s in expected})
        npz, _ = run.shard_paths(tmp, expected[0])
        raw = bytearray(npz.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        npz.write_bytes(bytes(raw))
        bad = analysis.integrity(tmp, expected, expected_draws={s: 8 for s in expected})
        ok = good["ok"] and not bad["ok"]
        obs = {"clean_ok": good["ok"], "corrupted_ok": bad["ok"], "errors": bad["errors"][:3]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return _rec("V21_corrupted_shard_rejected", "verify", "flip one byte in shard npz", None, "clean passes, corrupted fails", obs, None, "", ok, t0)


def v22_injected_inference_bug(cfg):
    t0 = time.perf_counter()
    I._BUG_NO_CENTER = True
    try:
        r11 = v11_noiseless(cfg)
        wj, ws, _ = bound_check(cfg, n_draws=50, case_offset=50)
    finally:
        I._BUG_NO_CENTER = False
    caught = (not r11["pass"]) or wj > 1e-8 or ws > 1e-8
    return _rec("V22_injected_inference_bug_caught", "verify", "offset projection removed from exponential basis", None, "V11 or V18 fails",
                {"V11_pass_under_bug": r11["pass"], "joint_excess": wj, "sep_excess": ws}, None, "", caught, t0)


def v23_series(cfg):
    t0 = time.perf_counter()
    t, F = _cfg_basics(cfg)
    mb, md, nmax = 0.0, 0.0, 0
    for c in design.primary_cases(cfg):
        for lf in (1.0, cfg["mixture"]["length_factor"]):
            r = physics.signal(design.tube_of(c, lf), F, t)
            r2 = physics.signal(design.tube_of(c, lf), F, t, N=2 * r["N"])
            mb = max(mb, r["tail_bound"].max())
            md = max(md, np.abs(r["M"] - r2["M"]).max())
            nmax = max(nmax, r["N"])
    ok = mb < 1e-10 and md < 1e-10
    return _rec("V23_series_truncation_bound", "verify", "36 cases x {L, 1.5L}, all delays", None, "<1e-10", {"max_bound": mb, "max_N_vs_2N": md, "max_N": nmax}, 1e-10, "signal", ok, t0)


def v24_whitened(cfg):
    t0 = time.perf_counter()
    t, _ = _cfg_basics(cfg)
    lo, hi, ng, it = _rp(cfg)
    s = 0.004
    st = design.null_strata(cfg)[1]
    M = design.null_signal(cfg, st).reshape(9, -1)
    Z = util.draw_normals(cfg["root_seed"], design.STAGES["verification"], 24, range(64), (9, t.size))
    Y = M[None] + s * Z
    a = I.fit_batch(Y, I.homoscedastic_S(s, t.size), t, lo, hi, ng, it, withheld=False)
    b = I.fit_batch(Y, I.relaxation_S(s, t, [1e14] * 3), t, lo, hi, ng, it, withheld=False)
    d = np.abs(a["T_joint"] - b["T_joint"]).max()
    Tdet = np.asarray(cfg["relaxation"]["T_detector_ms"], float)
    R = np.exp(-t[None, :] / Tdet[:, None])[I.DET]
    Yc = (M[None] * R + s * Z) / R
    c = I.fit_batch(Yc, I.relaxation_S(s, t, Tdet), t, lo, hi, ng, it, withheld=False)
    Zc = Z - Z.mean(axis=2, keepdims=True)
    excess = (c["T_joint"] - np.sum(Zc ** 2, axis=(1, 2))).max()
    ok = d < 1e-8 and excess <= 1e-8
    return _rec("V24_whitened_variant", "verify", "T_det->inf equals homoscedastic; compensated null bound", None, "diff<1e-8, excess<=0",
                {"max_diff_vs_homo": d, "max_bound_excess": excess}, 1e-8, "noise units", ok, t0)


ALL = [v01_uniform, v02_reciprocity, v03_mass, v04_plateau, v05_t0, v06_modes, v07_straight, v08_fv, v09_sign_bug, v10_two_state,
       v11_noiseless, v12_bias, v13_zero_contrast, v14_v15_rank_scaling, v16_reference, v17_covariance, v18_bound, v19_rerun,
       v20_seed_order, v21_corrupt, v22_injected_inference_bug, v23_series, v24_whitened]


def run_all(cfg, log=print):
    recs = []
    for fn in ALL:
        try:
            r = fn(cfg)
        except Exception as exc:  # a crash is a failure, never a skip
            r = _rec(fn.__name__, "verify", "", None, "no exception", repr(exc), None, "", False, time.perf_counter())
        for x in (r if isinstance(r, list) else [r]):
            recs.append(x)
            log(f"{'PASS' if x['pass'] else 'FAIL'}  {x['test_id']:<40} {x['runtime_s']:>7.2f}s  {x['observed']}")
    return recs
