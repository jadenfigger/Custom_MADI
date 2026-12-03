"""Shared helpers for the two-diffusion-time hypothesis tests.

Everything here reuses the abstract's exact posterior path (analysis/cdmd_cohort/finegrid/fit_gm_cohort.py): library
`madi_cdmd_d8_D19-49_rhoV2x.npz`, `prepare_bayes_candidates` (v_i 0.40-0.99 by realised v_i, no free water),
quadrature prior, Gaussian likelihood on fixed-S0 normalised shell averages, sigma_m = 0.010934. The stored fits keep
only per-voxel means and SDs, so joint posteriors are recomputed here from library + data; `selftest()` checks that the
recomputation reproduces the stored means.

Read-only with respect to data/ and every existing output: all writes go under analysis/two_delta_hypotheses/.
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/pi_update"))
import posterior_width as PW  # noqa: E402  (puts repo, scripts, cohort scripts on the path)
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import candidate_selection_mask, load_library, load_library_meta  # noqa: E402

C = PW.C
OUT = HERE / "outputs"
FIG = HERE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

LIB_FINE = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
LIB_COARSE = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
SIGMA_M = 0.010934
D0 = 3.0            # um^2/ms
TS_MS = 0.001       # walker time step (build metadata ts_ms)
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
ARM_DELTAS = PW.ARMS
SINGLE = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all"]
MIXED = ["A3_mixA", "A4_mixB"]
ARM_PRETTY = {"A1_D19": "Δ19 (3)", "A6_D19_all": "Δ19 (5)", "A2_D49": "Δ49 (3)", "A7_D49_all": "Δ49 (4)",
              "A3_mixA": "Mixed A (3)", "A4_mixB": "Mixed B (3)", "A8_all": "All 9"}
SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]
RESCAN = [f"sub-{n:03d}" for n in range(1, C.N_RESCAN + 1)]


@functools.lru_cache(maxsize=2)
def library(path=LIB_FINE):
    return load_library(str(path)), load_library_meta(str(path))


def surface_to_volume(lib_path=LIB_FINE):
    """Per-entry ensemble <A/V> (1/um) recovered from the library's own exchange labels.

    The build labels k_io = <A/V> * P_W with P_W = p_p * sqrt(D0 / (6 t_s)) (MADI I Eq. 5 and its SI mapping), and
    stores p_p as `pps`; so <A/V> = k_io / (p_p sqrt(D0/6t_s)) wherever k_io > 0.  For k_io = 0 entries and the
    interpolated (rho, V) nodes, <A/V> is taken from c(v_i) = <A/V> V^(1/3), which the contracted-Voronoi construction
    makes a function of v_i alone (checked in s0_spec.py).
    """
    z = np.load(lib_path)
    kio, pps, V, vi = z["kios"], z["pps"], z["Vs"], z["vis"]
    pw = np.sqrt(D0 / (6 * TS_MS)) * 1e3          # um/ms -> um/s
    ok = (kio > 0) & (pps > 0)
    av = np.full(kio.shape, np.nan)
    av[ok] = kio[ok] / (pps[ok] * pw)
    c = av * np.cbrt(V)
    # c(v_i) by binned median over directly labelled entries, interpolated
    vb = np.linspace(0.40, 0.99, 60)
    idx = np.digitize(vi[ok], vb)
    cen = np.array([np.median(vi[ok][idx == i]) for i in range(1, len(vb)) if (idx == i).any()])
    cmed = np.array([np.median(c[ok][idx == i]) for i in range(1, len(vb)) if (idx == i).any()])
    fill = ~ok & np.isfinite(vi) & (V > 0)
    av[fill] = np.interp(vi[fill], cen, cmed) / np.cbrt(V[fill])
    return av, (cen, cmed), c[ok], vi[ok]


@functools.lru_cache(maxsize=16)
def candidates(arm, lib_path=LIB_FINE):
    """(L, q, params) for an arm, exactly as the abstract fits built them."""
    lib, meta = library(lib_path)
    sub = "sub-001"
    _, fit_triples, *_ = PW.load_arm(sub, arm, meta["b_values"])
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    idx = np.flatnonzero(candidate_selection_mask(lib, 0.40, 0.99, None))
    z = np.load(lib_path)
    assert np.array_equal(z["kios"][idx], np.asarray(kios, float)) and np.array_equal(z["Vs"][idx], np.asarray(Vs, float))
    return np.asarray(L, float), np.asarray(q, float), entry_params(kios, rhos, Vs, _av(lib_path)[idx]), tuple(map(tuple, fit_triples))


@functools.lru_cache(maxsize=2)
def _av(lib_path=LIB_FINE):
    return surface_to_volume(lib_path)[0]


def entry_params(kios, rhos, Vs, av):
    kio = np.asarray(kios, float)
    rho = np.asarray(rhos, float) / 1e6           # 1e6 cells/uL
    V = np.asarray(Vs, float)                      # pL
    vi = rho * V                                   # = 1e-6 * rho[cells/uL] * V[pL]
    Vum = V * 1e3                                  # um^3
    return dict(kio=kio, rho=rho, V=V, vi=vi, logrho=np.log(rho), logV=np.log(V),
                AV=av,                              # <A/V>, 1/um
                SV=vi * av,                         # membrane area per tissue volume, 1/um
                kV=kio * Vum ** (2 / 3) / (D0 * 1e3),   # k_io V^(2/3) / D0 (dimensionless)
                V23_k=np.where(kio > 0, Vum ** (2 / 3) / np.maximum(kio, 1e-12), np.inf),  # um^2 s
                efflux=kio * vi)                    # per-tissue efflux rate, 1/s


def sample_voxels(sub, ses, n_per_region, seed=20261102, regions=GM):
    reg = C.get_geom(sub, ses, "real").region_idx()
    rng = np.random.default_rng(seed + int(sub[-3:]) * 7 + (ses == "ses-02"))
    out = {}
    for r in regions:
        ids = reg[r]
        out[r] = np.sort(rng.choice(ids, n_per_region, replace=False)) if len(ids) > n_per_region else ids
    return out


def measured_for(sub, ses, arm, ras, lib_path=LIB_FINE):
    """Normalised shell-averaged signals (n_vox, n_shells) of an arm at RAS voxel indices, and the fit triples."""
    _, meta = library(lib_path)
    measured, fit_triples, mask_idx, shape, mask_path = PW.load_arm(sub, arm, meta["b_values"], ses=ses)
    rows = PW.PE.native_rows(mask_path, mask_idx, shape, ras)
    assert (rows >= 0).all()
    return np.asarray(measured, float)[rows], tuple(map(tuple, fit_triples))


def sse(m, L):
    return np.clip((m ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None, :] - 2 * m @ L.T, 0, None)


def weights_from_sse(S, q, sigma=SIGMA_M):
    lw = np.log(q)[None, :] - S / (2 * sigma ** 2)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(1, keepdims=True)


def wquantiles(W, x, qs):
    """Weighted quantiles of x under each row of W -> (n_vox, len(qs))."""
    o = np.argsort(x)
    cw = np.cumsum(W[:, o], axis=1)
    cw /= cw[:, -1:]
    xs = x[o]
    return np.stack([xs[np.minimum((cw < qq).sum(1), len(xs) - 1)] for qq in qs], 1)


def wmoments(W, x):
    m = W @ x
    return m, np.sqrt(np.clip(W @ (x * x) - m * m, 0, None))
