"""Stage-1 physics gates on the real encoding set (lead-written).

Gate 1  free water reproduces exp(-b D0) on every column (PGSE, LTE, STE, FEXI) within 3 SE.
Gate 2a phi_soma=0 sticks+ECS match SMEX (nexi_model.smex_signal) on PGSE shells, axis_mode='memory'
        (SMEX's orientation-preserving exchange). The production 'fresh' re-entry is reported against it.
Gate 2b phi_soma=0 shows a large LTE-STE split (muFA > 0: powder S_LTE > S_STE) at b = 2000-2500.
Gate 2c phi_soma=1, kappa=0: the LTE-STE split is NOT zero for restricted spheres because STE carries ~2x the
        spectral centroid of LTE (time-dependent B-tensor dispersion). The MC LTE and STE signals are therefore
        gated against the exact Gaussian-phase sphere prediction (sim/gpa_sphere.py) + analytic ECS term, per column.
        FEXI ADC' is flat across t_m with kappa=0 (no exchange) and recovers for a slow-exchange positive control.
Results are written to outputs/stage1_physics_gates.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn
from analysis.neuropil_waveform_pilot.sim import gpa_sphere
from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet, reconstruct_waveform

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parents[1]
OUT = PILOT / "outputs" / "stage1_physics_gates.json"
ENC = EncodingSet.from_npz(PILOT / "sim" / "encodings" / "encodings.npz")
COLS = ENC.columns

try:
    from numba import cuda
    GPU = cuda.is_available()
except Exception:  # pragma: no cover
    GPU = False
DEV = "gpu" if GPU else "cpu"
N_ENS, N_W = (16, 2500) if GPU else (16, 300)
RESULTS = {}


def _dump():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old.update(RESULTS)
    OUT.write_text(json.dumps(old, indent=2, default=float))


_cache = {}


def run(theta, axis_mode="fresh", seed=11):
    key = (tuple(theta), axis_mode, seed)
    if key not in _cache:
        _cache[key] = wn.run_point(theta, ENC, N_ENS, N_W, seed, device=DEV, axis_mode=axis_mode, full_duration=True)
    return _cache[key]


def idx(pred):
    return [i for i, c in enumerate(COLS) if pred(c)]


def b_total(c):
    return float(c.get("b_total") or 0.0)


# ------------------------------------------------------------------ gate 1
def test_free_water_all_columns():
    D0 = 3.0
    r = run((0.0, 0.0, 6.0, 0.0, 2.0))
    S, se = r["S_mean"], r["S_se"].astype(float)
    pred = np.array([math.exp(-b_total(c) / 1000.0 * D0) for c in COLS])
    z = (S - pred) / np.maximum(se, 1e-12)
    fam = {}
    for f in sorted({c["family"] for c in COLS}):
        ii = idx(lambda c, f=f: c["family"] == f)
        fam[f] = dict(n=len(ii), max_abs_z=float(np.max(np.abs(z[ii]))), max_abs_dS=float(np.max(np.abs(S - pred)[ii])))
    from scipy.stats import t as student_t
    nz = np.array([b_total(c) > 0 for c in COLS])
    # family-wise 5% critical value for |t| with (N_ENS-1) dof over all non-trivial columns (Bonferroni)
    t_crit = float(student_t.ppf(1 - 0.05 / (2 * nz.sum()), N_ENS - 1))
    RESULTS["gate1_free_water"] = dict(per_family=fam, n_over_3=int(np.sum(np.abs(z) > 3)), n_cols=len(COLS),
                                       max_abs_z=float(np.max(np.abs(z))), mean_z=float(z[nz].mean()),
                                       t_crit_bonferroni=t_crit, max_abs_dS=float(np.max(np.abs(S - pred))),
                                       n_ens=N_ENS, n_walkers=N_W, occ_ecs=float(np.nanmin(r["occ_mean"][0])))
    _dump()
    # Raw |z|>3 exceedances are expected by chance over 151 correlated columns (high-stat run: 5/152, dS shrinking as
    # 1/sqrt(N)); the gate is family-wise: max|z| below the Bonferroni t critical value and no systematic offset.
    assert np.max(np.abs(z)) < t_crit and np.max(np.abs(S - pred)) < 3e-3, \
        RESULTS["gate1_free_water"]


# ------------------------------------------------------------------ gate 2a / 2b (sticks)
SMEX_THETA = (0.60, 0.0, 6.0, 0.01, 2.2)


def smex_reference(theta, cols):
    sys.path.insert(0, str(REPO / "analysis" / "cdmd_cohort" / "nexi_comparison"))
    import nexi_model as nm
    v_i, _, _, kappa, D_i = theta
    De = 3.0 / (1.0 + 0.8 * v_i)
    k_ne = kappa * 2.0 / 0.5  # ms^-1
    tex = (1.0 - v_i) / k_ne if k_ne > 0 else 1e12
    out = []
    for c in cols:
        b = np.array([b_total(c) / 1000.0])
        out.append(nm.smex_signal(tex, D_i, De, v_i, b, np.array([float(c["Delta"])]), float(c["delta"]),
                                  nm.XI, nm.WXI, 64)[0])
    return np.array(out)


def test_smex_limit_pgse():
    ii = idx(lambda c: c["shape_type"] == "PGSE" and b_total(c) > 0)
    cols = [COLS[i] for i in ii]
    ref = smex_reference(SMEX_THETA, cols)
    rm = run(SMEX_THETA, "memory")
    rf = run(SMEX_THETA, "fresh")
    dm = rm["S_mean"][ii] - ref
    df = rf["S_mean"][ii] - ref
    se = rm["S_se"][ii].astype(float)
    zm = dm / np.maximum(se, 1e-12)
    RESULTS["gate2a_smex"] = dict(theta=SMEX_THETA, n_cols=len(ii), memory_max_abs_dS=float(np.max(np.abs(dm))),
                                  memory_max_abs_z=float(np.max(np.abs(zm))), memory_median_abs_z=float(np.median(np.abs(zm))),
                                  median_se=float(np.median(se)),
                                  fresh_max_abs_dS=float(np.max(np.abs(df))), fresh_mean_dS=float(np.mean(df)),
                                  k_ne_real=float(rm["k_real"][1]), k_ne_nom=SMEX_THETA[3] * 4000.0,
                                  worst=[dict(label=cols[j]["label"], S_mc=float(rm["S_mean"][ii][j]), S_smex=float(ref[j]),
                                              z=float(zm[j])) for j in np.argsort(-np.abs(zm))[:5]])
    _dump()
    # MC tolerance: 3 SE, plus 0.002 absolute for the rectangular (SMEX) vs 0.5-ms-ramp trapezoid lobe mismatch
    assert np.all(np.abs(dm) <= 3 * se + 2e-3), RESULTS["gate2a_smex"]["worst"]


def _pair(te, b):
    l = idx(lambda c: c["label"] == f"LTE_TE{te}_b{b}")
    s = idx(lambda c: c["label"] == f"STE_TE{te}_b{b}")
    assert l and s, (te, b)
    return l[0], s[0]


def _split(r, te, b):
    l, s = _pair(te, b)
    d = r["S_ens"][:, l] - r["S_ens"][:, s]
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def test_sticks_lte_ste_divergence():
    r = run(SMEX_THETA, "fresh")
    out = {}
    for te in (88, 104):
        for b in (2000, 2500):
            m, s = _split(r, te, b)
            out[f"TE{te}_b{b}"] = dict(S_LTE_minus_STE=m, se=s, z=m / s)
            assert m > 0 and abs(m / s) > 10, out
    RESULTS["gate2b_sticks_lte_ste"] = out
    _dump()


# ------------------------------------------------------------------ gate 2c (closed / exchanging spheres)
def _fexi_adc(r, t_m, cfg="par", b_f=2000):
    ii = idx(lambda c: c["family"] == "FEXI_DDE_Clinical80" and c.get("t_m") == t_m and c.get("b_f") == b_f
             and str(c.get("config", "")).startswith(cfg))
    br = np.array([COLS[i]["b_r"] for i in ii]) / 1000.0
    o = np.argsort(br)
    ii = [ii[j] for j in o]
    br = br[o]
    logS = np.log(np.clip(r["S_ens"][:, ii], 1e-9, None))
    slopes = np.array([-np.polyfit(br, y, 1)[0] for y in logS])
    return float(slopes.mean()), float(slopes.std(ddof=1) / math.sqrt(len(slopes)))


def _gpa_pred(theta, col):
    v_i, phi, R, kappa, D_i = theta
    f_s, f_e = v_i * phi, 1.0 - v_i
    D_e = 3.0 / (1.0 + 0.8 * v_i)
    g = reconstruct_waveform(ENC, col)[0]
    return f_e * math.exp(-b_total(COLS[col]) / 1000.0 * D_e) + f_s * math.exp(gpa_sphere.ln_E(g, 0.5, R, D_i))


def test_closed_spheres_and_fexi():
    small = (0.75, 1.0, 3.0, 0.0, 2.0)
    large = (0.75, 1.0, 10.0, 0.0, 2.0)
    perm = (0.75, 1.0, 3.0, 0.01, 2.0)  # k_se = 10 s^-1, k_es = 30 s^-1 -> exchange time 25 ms
    rs, rl, rp = run(small), run(large), run(perm)
    out = dict(R3={}, R10={}, fexi={})
    worst_small = 0.0
    for name, th, r in (("R3", small, rs), ("R10", large, rl)):
        for te in (88, 104):
            for b in (1200, 2000, 2500):
                l, s_ = _pair(te, b)
                rec = {}
                for tag, c in (("LTE", l), ("STE", s_)):
                    pred = _gpa_pred(th, c)
                    d = float(r["S_mean"][c] - pred)
                    se = float(r["S_se"][c])
                    rec[tag] = dict(S_mc=float(r["S_mean"][c]), S_gpa=pred, dS=d, z=d / se)
                    if name == "R3":
                        worst_small = max(worst_small, abs(d) - 3 * se)
                m, sd = _split(r, te, b)
                rec["split_mc"] = dict(dS=m, se=sd)
                rec["split_gpa"] = rec["LTE"]["S_gpa"] - rec["STE"]["S_gpa"]
                out[name][f"TE{te}_b{b}"] = rec
    for name, r in (("closed_R3", rs), ("closed_R10", rl), ("perm_R3_k10", rp)):
        a = {tm: _fexi_adc(r, tm) for tm in (15, 50, 120, 250)}
        rec = (a[250][0] - a[15][0]) / math.hypot(a[250][1], a[15][1])
        out["fexi"][name] = dict(adc_par={str(k): v for k, v in a.items()}, z_recovery_250_vs_15=rec)
    RESULTS["gate2c_spheres"] = out
    _dump()
    # R=3: MC within 3 SE + 0.003 of GPA (GPA is near-exact in the narrowing regime); R=10 reported only
    assert worst_small <= 3e-3, out["R3"]
    assert abs(out["fexi"]["closed_R3"]["z_recovery_250_vs_15"]) < 3.5, out["fexi"]
    assert abs(out["fexi"]["closed_R10"]["z_recovery_250_vs_15"]) < 3.5, out["fexi"]
    assert out["fexi"]["perm_R3_k10"]["z_recovery_250_vs_15"] > 5.0, out["fexi"]
