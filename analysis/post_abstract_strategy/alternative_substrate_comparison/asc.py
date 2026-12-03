"""Alternative-substrate comparison: shared definitions (no analysis runs on import).

Generating model (SMEX / NEXI with finite PGSE pulses): sticks (neurites, axial diffusivity Di, zero radial) plus an
isotropic extra-neurite compartment (De), Kaerger exchange.  Repository forward model, not modified:
analysis/cdmd_cohort/nexi_comparison/nexi_model.py::smex_signal(tex, Di, De, f, b, Delta, delta, xi, wxi, n_ramp)
  - parameter order (tex [ms], Di [um^2/ms], De [um^2/ms], f); b in ms/um^2 (= s/mm^2 / 1000); Delta, delta in ms.
  - exchange convention: 1/tex = r_ie + r_ei with r_ie = (1 - f)/tex (neurite -> extra-neurite, per ms) and
    r_ei = f/tex.  Reported in s^-1: r_ie = 1000 (1 - f)/tex.  No finite closed soma compartment exists.
Fitted model: MADI permeable-cell library entries (k_io, rho, V; packing v_i = rho V), via
analysis/post_abstract_strategy/probes/pas.py (Lib, profile_chi2, posterior_moments; module has no side effects).
Scores: chi2 = sum((y - a L)^2) / sigma_m^2 with sigma_m = 0.010934, i.e. tolerance-scaled squared residuals.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
TABLES = HERE / "tables"
FIGS = HERE / "figures"
LOGS = HERE / "logs"

os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / ".numba_cache"))
sys.path.insert(0, str(REPO / "analysis/post_abstract_strategy/probes"))
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/nexi_comparison"))
import pas  # noqa: E402
import nexi_model as nm  # noqa: E402

PROTS = ["CDMD", "C2"]
B_SHORT = [float(b) for b in CFG["b_short_s_mm2"]]
B_LONG = [float(b) for b in CFG["b_long_s_mm2"]]
B_ALL = np.array(B_SHORT + B_LONG)
SHELL_LABELS = [f"short b{int(b)}" for b in B_SHORT] + [f"long b{int(b)}" for b in B_LONG]
SIG = float(CFG["madi"]["sigma_m"])
AMP = tuple(CFG["madi"]["amplitude_interval"])
AMP_MODES = {"a_fixed": None, "a_profiled": AMP}   # Bayes: None = a fixed at 1; AMP = a marginalised (flat prior)
THR = CFG["declared_thresholds"]
assert abs(SIG - pas.SIGMA_M) < 1e-12


def prot(p):
    c = CFG["protocols"][p]
    return c["delta_ms"], c["Delta_short_ms"], c["Delta_long_ms"]


def shells(p):
    _, ds, dl = prot(p)
    return [(ds, b) for b in B_SHORT] + [(dl, b) for b in B_LONG]


def deltas_big(p):
    _, ds, dl = prot(p)
    return np.array([ds] * len(B_SHORT) + [dl] * len(B_LONG), float)


# ----------------------------------------------------------------------------------------------- generating model
def tissue_grid():
    g = CFG["tissue_grid"]
    rows = []
    for f, Di, De, tex in itertools.product(g["f"], g["Di_um2_ms"], g["De_um2_ms"], g["tex_ms"]):
        rows.append(dict(f=float(f), Di=float(Di), De=float(De), tex=float(tex), r_ie_s=1000.0 * (1 - f) / tex,
                         r_ei_s=1000.0 * f / tex, ex_rate_total_s=1000.0 / tex))
    for i, r in enumerate(rows):
        r["tissue_id"] = i
    return rows


def smex(tex, Di, De, f, p, n_xi=None, n_ramp=None):
    """Noise-free normalised SMEX signal (amplitude 1) on the nine shells of protocol p."""
    q = CFG["smex_quadrature"]
    xi, w = nm.legendre01(n_xi or q["n_xi"])
    b = np.ascontiguousarray(B_ALL / 1000.0)
    return nm.smex_signal(float(tex), float(Di), float(De), float(f), b, np.ascontiguousarray(deltas_big(p)),
                          float(prot(p)[0]), xi, w, int(n_ramp or q["n_ramp"]))


def no_exchange_limit(Di, De, f, b_s_mm2):
    """Analytical non-exchanging stick + Gaussian powder average (exact for any PGSE timing)."""
    x = np.asarray(b_s_mm2, float) / 1000.0
    return f * np.sqrt(np.pi / (4 * x * Di)) * erf(np.sqrt(x * Di)) + (1 - f) * np.exp(-x * De)


# ----------------------------------------------------------------------------------------------- MADI libraries
_LIBS = {}


def libs():
    """Both protocol libraries (admissible cellular entries) with the entry-correspondence checks enforced."""
    if not _LIBS:
        m = CFG["madi"]
        for p in PROTS:
            path = REPO / CFG["protocols"][p]["library"]
            L = pas.Lib(path, vi_min=m["vi_min"], vi_max=m["vi_max"])
            d, ds, dl = prot(p)
            assert np.allclose(L.pd, d) and np.allclose(sorted(L.pD), sorted([ds, dl])), (p, L.pd, L.pD)
            assert B_ALL.min() >= L.bg.min() and B_ALL.max() <= L.bg.max(), "b query outside stored domain"
            _LIBS[p] = L
        a, b = _LIBS["CDMD"], _LIBS["C2"]
        assert a.N == b.N
        for k in ("kio", "rho", "V", "vi", "q"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k
        _LIBS["signals"] = {p: _LIBS[p].signals(shells(p)) for p in PROTS}
        assert all(np.isfinite(s).all() for s in _LIBS["signals"].values())
    return _LIBS


def library_checks():
    """Facts about the two libraries that the report quotes (correspondence, domain, admissible set)."""
    out = {}
    raw = {p: np.load(REPO / CFG["protocols"][p]["library"]) for p in PROTS}
    for k in ("kios", "rhos", "Vs", "vis", "weights", "nominal_kios", "is_free_water", "interpolated"):
        out[f"identical_{k}"] = bool(np.array_equal(raw["CDMD"][k], raw["C2"][k], equal_nan=True))
    L = libs()
    out.update(n_admissible=int(L["CDMD"].N), kio_min=float(L["CDMD"].kio.min()), kio_max=float(L["CDMD"].kio.max()),
               V_min=float(L["CDMD"].V.min()), V_max=float(L["CDMD"].V.max()),
               rho_min=float(L["CDMD"].rho.min()), rho_max=float(L["CDMD"].rho.max()),
               vi_min=float(L["CDMD"].vi.min()), vi_max=float(L["CDMD"].vi.max()),
               b_grid_min=float(L["CDMD"].bg.min()), b_grid_max=float(L["CDMD"].bg.max()),
               b_queries_on_grid=[float(b) for b in B_ALL if np.any(np.isclose(L["CDMD"].bg, b))],
               b_queries_interpolated=[float(b) for b in B_ALL if not np.any(np.isclose(L["CDMD"].bg, b))],
               pairs={p: dict(delta=L[p].pd.tolist(), Delta=L[p].pD.tolist()) for p in PROTS})
    return out


# ----------------------------------------------------------------------------------------------- fitting
def fit_min_error(Y, p, amp=None):
    """Minimum-error library entry per signal row.  amp=None: a = 1; amp=(lo, hi): a profiled (clipped LS)."""
    Y = np.atleast_2d(Y)
    if len(Y) > 50:
        return [o for c in range(0, len(Y), 50) for o in fit_min_error(Y[c:c + 50], p, amp)]
    L = libs()
    X = L["signals"][p]
    Xs, Ys = Y / SIG, X / SIG
    XX = (Xs ** 2).sum(1)[:, None]
    YY = (Ys ** 2).sum(1)[None, :]
    XY = Xs @ Ys.T
    a = np.ones_like(XY) if amp is None else np.clip(XY / YY, amp[0], amp[1])
    chi = np.clip(XX - 2 * a * XY + a * a * YY, 0, None)
    i = chi.argmin(1)
    r = np.arange(len(Y))
    cmin = chi[r, i]
    lib = L[p]
    out = []
    for k in range(len(Y)):
        e = int(i[k])
        ak = float(a[k, e])
        near = chi[k] <= cmin[k] + THR["near_set_delta_chi2"]
        ties = chi[k] <= cmin[k] + THR["tie_tolerance_chi2"]
        res = (Y[k] - ak * X[e]) / SIG
        out.append(dict(entry=e, chi2=float(cmin[k]), a=ak, V=float(lib.V[e]), rho=float(lib.rho[e]),
                        vi=float(lib.vi[e]), kio=float(lib.kio[e]), n_ties=int(ties.sum()),
                        n_near=int(near.sum()), V_near_lo=float(lib.V[near].min()), V_near_hi=float(lib.V[near].max()),
                        kio_near_lo=float(lib.kio[near].min()), kio_near_hi=float(lib.kio[near].max()),
                        tie_V_spread=float(lib.V[ties].max() / lib.V[ties].min()),
                        tie_kio_spread=float(lib.kio[ties].max() - lib.kio[ties].min()),
                        resid=res, flags=boundary_flags(lib, e, ak, amp)))
    return out


def boundary_flags(lib, e, a, amp):
    f = []
    if lib.kio[e] <= lib.kio.min():
        f.append("kio@lo")
    if lib.kio[e] >= lib.kio.max():
        f.append("kio@hi")
    if lib.vi[e] <= CFG["madi"]["vi_min"] + 0.01:
        f.append("vi@lo")
    if lib.vi[e] >= CFG["madi"]["vi_max"] - 0.01:
        f.append("vi@hi")
    if lib.V[e] <= lib.V.min() * 1.0001:
        f.append("V@lo")
    if lib.V[e] >= lib.V.max() * 0.9999:
        f.append("V@hi")
    if amp is not None and (abs(a - amp[0]) < 1e-9 or abs(a - amp[1]) < 1e-9):
        f.append("a@lo" if abs(a - amp[0]) < 1e-9 else "a@hi")
    return ";".join(f) if f else "-"


def bayes(Y, p, amp=None):
    """Posterior summaries with the existing prior (library weights) and likelihood (pas.posterior_moments).
    amp=None: amplitude fixed at 1.  amp=(lo, hi): amplitude MARGINALISED over a flat prior on [lo, hi]."""
    L = libs()
    Y = np.atleast_2d(Y)
    m = pas.posterior_moments(Y, L[p], shells(p), SIG, alphas=(CFG["madi"]["diffusivity_scale_alpha"],), amp=amp)
    kmax, kmin = L[p].kio.max(), L[p].kio.min()
    out = []
    for k in range(len(Y)):
        fl = []
        if m["kio_mean"][k] - m["kio_sd"][k] <= kmin:
            fl.append("kio_post_near_lo")
        if m["kio_mean"][k] + m["kio_sd"][k] >= kmax:
            fl.append("kio_post_near_hi")
        out.append(dict(post_V_mean=m["V_mean"][k], post_V_sd=m["V_sd"][k], post_rho_mean=m["rho_mean"][k],
                        post_rho_sd=m["rho_sd"][k], post_kio_mean=m["kio_mean"][k], post_kio_sd=m["kio_sd"][k],
                        post_vi_geomean=float(np.exp(m["lnvi_mean"][k])), post_lnvi_sd=m["lnvi_sd"][k],
                        post_flags=";".join(fl) if fl else "-"))
    return out


def transfer(entry, a_src, y_tgt, p_tgt, amp_adjust=None):
    """Frozen-entry prediction of the target protocol.  Primary: source entry AND source amplitude, no refit.
    amp_adjust=(lo, hi): secondary, amplitude re-optimised on the target with the entry frozen."""
    X = libs()["signals"][p_tgt][entry]
    a = a_src
    if amp_adjust is not None:
        a = float(np.clip((y_tgt @ X) / (X @ X), amp_adjust[0], amp_adjust[1]))
    res = (y_tgt - a * X) / SIG
    return dict(chi2=float(res @ res), a=a, resid=res, pred=a * X)


def ratio(num, den, unstable_below=None):
    if den == 0:
        return np.nan, "zero_denominator"
    flag = "-"
    if unstable_below is not None and den < unstable_below:
        flag = "unstable_denominator"
    return num / den, flag
