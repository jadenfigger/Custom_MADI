"""Voxelwise NEXI/SMEX fit of CDMD shell-averaged data (same inputs, normalisation and residual as MADI A8).

Estimator, per voxel (all voxels of the cohort inclusion mask: brain mask & b0 > 0 & ADC(b1500) <= 1.5e-3):
  1. dictionary search over a grid of (t_ex, Di, De, f), Di >= De, within the Uhl 2024 bounds
     (t_ex 1-150 ms log-spaced, Di/De 0.1-3.5 um^2/ms, f 0.1-0.9);
  2. grid posterior with the MADI noise model (Gaussian, one global sigma_m = 0.010934 on S/S0, uniform over
     shells) and a prior log-uniform in t_ex, uniform in Di, De, f: posterior mean/SD of log t_ex, f, 1/t_ex,
     r_ie = (1-f)/t_ex;
  3. Levenberg-Marquardt refinement of the best grid point (parameters log t_ex, Di, De, f; box bounds by
     projection, De <= Di): the standard NEXI NLS estimate.
Variants:
  smex        exact PGSE waveform (delta 8 ms), S0 fixed to the b0 mean, 9 shells b >= 1500 (= MADI A8)  [primary]
  smex_s0     as smex but S0 free (profiled analytically; b0 volume not used)
  narrow      narrow-pulse NEXI, t = Delta - delta/3, S0 fixed
  smex_lowb   as smex but low-b shells added from madi-prep-lowb (b >= 200 here, b = 50 excluded; sub-001 only)

    python analysis/cdmd_cohort/nexi_comparison/fit_nexi.py --sub sub-001 --ses ses-01 --variant smex

Outputs (never overwritten): analysis/cdmd_cohort/nexi_comparison/outputs/fits/<sub>_<ses>_<part>_<variant>/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import nexi_model as nm  # noqa: E402
from common import DERIV, SIGMA_M, get_geom, load_ras, prep_file  # noqa: E402

OUT = HERE / "outputs" / "fits"
DELTA_SMALL = 8.0
LOWB = DERIV / "madi-prep-lowb"
N_RAMP = nm.N_RAMP

# grid
TEX_GRID = np.geomspace(1.0, 150.0, 40)
DI_GRID = np.round(np.arange(0.1, 3.5001, 0.2), 4)
DE_GRID = np.round(np.arange(0.1, 3.5001, 0.1), 4)
F_GRID = np.round(np.arange(0.1, 0.9001, 0.04), 4)
QNAMES = ["logtex", "f", "Di", "De", "rex", "rie"]   # rex = 1/t_ex, rie = (1-f)/t_ex  [1/s]


def make_grid():
    T, A, E, F = np.meshgrid(TEX_GRID, DI_GRID, DE_GRID, F_GRID, indexing="ij")
    P = np.stack([T.ravel(), A.ravel(), E.ravel(), F.ravel()], 1)
    return P[P[:, 1] >= P[:, 2] - 1e-9]


def quantities(P):
    tex, Di, De, f = P.T
    return np.stack([np.log(tex), f, Di, De, 1000.0 / tex, 1000.0 * (1 - f) / tex], 1)


# ----------------------------------------------------------------------------------------------- numba kernels
@njit(parallel=True, cache=True)
def grid_search(Y, M, Q, logprior, sigma, free_s0, ibest, rss_best, s0_best, qmean, qsd):
    nv, nmeas = Y.shape
    ne = M.shape[0]
    nq = Q.shape[1]
    for v in prange(nv):
        y = Y[v]
        # pass 1: best entry; pass 2: posterior moments (cost recomputed instead of stored, entries with
        # (rss - rss_min) / (2 sigma^2) > 40 skipped: weight < 4e-18)
        rmin = 1e30
        imin = 0
        s0min = 1.0
        for e in range(ne):
            s0 = 1.0
            if free_s0:
                num = 0.0
                den = 0.0
                for j in range(nmeas):
                    num += M[e, j] * y[j]
                    den += M[e, j] * M[e, j]
                s0 = num / den
            r = 0.0
            for j in range(nmeas):
                d = s0 * M[e, j] - y[j]
                r += d * d
            if r < rmin:
                rmin = r
                imin = e
                s0min = s0
        ibest[v] = imin
        rss_best[v] = rmin
        s0_best[v] = s0min
        cut = rmin + 80.0 * sigma * sigma
        wsum = 0.0
        m1 = np.zeros(nq)
        m2 = np.zeros(nq)
        for e in range(ne):
            s0 = 1.0
            if free_s0:
                num = 0.0
                den = 0.0
                for j in range(nmeas):
                    num += M[e, j] * y[j]
                    den += M[e, j] * M[e, j]
                s0 = num / den
            r = 0.0
            for j in range(nmeas):
                d = s0 * M[e, j] - y[j]
                r += d * d
            if r > cut:
                continue
            w = np.exp(logprior[e] - (r - rmin) / (2.0 * sigma * sigma))
            wsum += w
            for k in range(nq):
                m1[k] += w * Q[e, k]
                m2[k] += w * Q[e, k] * Q[e, k]
        for k in range(nq):
            mu = m1[k] / wsum
            qmean[v, k] = mu
            qsd[v, k] = np.sqrt(max(m2[k] / wsum - mu * mu, 0.0))


@njit(cache=True)
def _model(th, b, Dl, delta, xi, wxi, n_ramp):
    return nm.smex_signal(np.exp(th[0]), th[1], th[2], th[3], b, Dl, delta, xi, wxi, n_ramp)


@njit(cache=True)
def _project(th, lo, hi):
    for k in range(4):
        th[k] = min(max(th[k], lo[k]), hi[k])
    if th[2] > th[1]:
        th[2] = th[1]


@njit(cache=True)
def _resid(th, y, b, Dl, delta, xi, wxi, n_ramp, free_s0):
    m = _model(th, b, Dl, delta, xi, wxi, n_ramp)
    s0 = 1.0
    if free_s0:
        s0 = np.dot(m, y) / np.dot(m, m)
    return s0 * m - y, s0


@njit(parallel=True, cache=True)
def lm_refine(Y, TH0, b, Dl, delta, xi, wxi, n_ramp, free_s0, lo, hi, TH, RSS, S0, NIT):
    nv, nmeas = Y.shape
    steps = np.array([1e-4, 1e-4, 1e-4, 1e-4])
    for v in prange(nv):
        y = Y[v]
        th = TH0[v].copy()
        _project(th, lo, hi)
        r, s0 = _resid(th, y, b, Dl, delta, xi, wxi, n_ramp, free_s0)
        cost = np.dot(r, r)
        lam = 1e-2
        it = 0
        rel = 1.0
        J = np.empty((nmeas, 4))
        for it in range(40):
            for k in range(4):
                tp = th.copy()
                h = steps[k] if th[k] + steps[k] <= hi[k] else -steps[k]
                tp[k] += h
                rp, _ = _resid(tp, y, b, Dl, delta, xi, wxi, n_ramp, free_s0)
                J[:, k] = (rp - r) / h
            A = J.T @ J
            g = J.T @ r
            improved = False
            for _ in range(10):
                Ad = A.copy()
                for k in range(4):
                    Ad[k, k] += lam * (A[k, k] + 1e-12)
                dth = np.linalg.solve(Ad, -g)
                tn = th + dth
                _project(tn, lo, hi)
                rn, s0n = _resid(tn, y, b, Dl, delta, xi, wxi, n_ramp, free_s0)
                cn = np.dot(rn, rn)
                if cn < cost:
                    rel = (cost - cn) / max(cost, 1e-30)
                    th = tn
                    r = rn
                    s0 = s0n
                    cost = cn
                    lam = max(lam / 3.0, 1e-7)
                    improved = True
                    break
                lam *= 4.0
            if not improved or rel < 1e-6:
                break
        TH[v] = th
        RSS[v] = cost
        S0[v] = s0
        NIT[v] = it


# ----------------------------------------------------------------------------------------------- data
def load_signals(sub, ses, part, variant, keep):
    """Return y (nv, nmeas) = S/S0, b [ms/um^2], Delta [ms], plus provenance."""
    ys, bs, Ds, src = [], [], [], []
    s0_ref = None
    for D in (19, 49):
        if variant == "smex_lowb":
            pre = "part-real_" if part == "real" else ""
            f = LOWB / sub / ses / "dwi" / f"{sub}_{ses}_{pre}acq-delta{D}_desc-shellavg_dwi.nii.gz"
        else:
            f = prep_file(sub, ses, part, D)
        bv = np.loadtxt(str(f).replace(".nii.gz", ".bval")).ravel()
        data = load_ras(f, None, np.float64)[0]
        s0 = data[..., 0]
        if s0_ref is None:
            s0_ref = s0
        else:
            assert np.array_equal(s0, s0_ref), "b0 volume differs between Delta files"
        sel = np.flatnonzero(bv > 0)
        if variant == "smex_lowb":
            sel = np.flatnonzero(bv >= 200)
        for j in sel:
            ys.append(data[..., j][keep])
            bs.append(bv[j] / 1000.0)
            Ds.append(float(D))
        src.append(str(f))
    s0k = s0_ref[keep]
    Y = np.stack(ys, 1) / s0k[:, None]
    return Y, np.array(bs), np.array(Ds), s0k, src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--ses", required=True)
    ap.add_argument("--part", default="real", choices=["real", "mag"])
    ap.add_argument("--variant", default="smex", choices=["smex", "smex_s0", "narrow", "smex_lowb"])
    ap.add_argument("--max-vox", type=int, default=0, help="debug: fit only the first N voxels")
    a = ap.parse_args()

    out = OUT / f"{a.sub}_{a.ses}_{a.part}_{a.variant}"
    if (out / "summary.json").exists():
        print(f"[skip] {out} exists")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = get_geom(a.sub, a.ses, a.part)
    keep = g.keep
    Y, b, Dl, s0k, src = load_signals(a.sub, a.ses, a.part, a.variant, keep)
    if a.max_vox:
        Y = Y[:: max(1, len(Y) // a.max_vox)][: a.max_vox]
    nv = Y.shape[0]
    free_s0 = a.variant == "smex_s0"
    if a.variant == "narrow":
        Dfit, dfit = Dl - DELTA_SMALL / 3.0, 1e-3
    else:
        Dfit, dfit = Dl, DELTA_SMALL
    print(f"{a.sub} {a.ses} {a.part} {a.variant}: {nv} voxels, b = {b.tolist()}, Delta = {Dl.tolist()}", flush=True)

    P = make_grid()
    M = nm.smex_dictionary(P, b, Dfit, dfit, nm.XI, nm.WXI, N_RAMP)
    Q = quantities(P)
    logprior = np.zeros(len(P))     # grid is log-spaced in t_ex -> log-uniform prior; uniform in Di, De, f
    t1 = time.time()
    print(f"dictionary {len(P)} entries in {t1 - t0:.0f} s", flush=True)

    ibest = np.zeros(nv, np.int64)
    rss_g = np.zeros(nv)
    s0_g = np.ones(nv)
    qmean = np.zeros((nv, Q.shape[1]))
    qsd = np.zeros((nv, Q.shape[1]))
    grid_search(Y, M, Q, logprior, SIGMA_M, free_s0, ibest, rss_g, s0_g, qmean, qsd)
    t2 = time.time()
    print(f"grid search {t2 - t1:.0f} s", flush=True)

    TH0 = P[ibest].copy()
    TH0[:, 0] = np.log(TH0[:, 0])
    lo = np.array([np.log(nm.LO[0]), nm.LO[1], nm.LO[2], nm.LO[3]])
    hi = np.array([np.log(nm.HI[0]), nm.HI[1], nm.HI[2], nm.HI[3]])
    TH = np.zeros_like(TH0)
    RSS = np.zeros(nv)
    S0 = np.ones(nv)
    NIT = np.zeros(nv, np.int64)
    lm_refine(Y, TH0, b, Dfit, dfit, nm.XI, nm.WXI, N_RAMP, free_s0, lo, hi, TH, RSS, S0, NIT)
    t3 = time.time()
    print(f"LM refine {t3 - t2:.0f} s (median iterations {np.median(NIT):.0f})", flush=True)
    worse = RSS > rss_g * (1 + 1e-9)
    assert not worse.any(), f"LM increased the cost in {worse.sum()} voxels"

    tex = np.exp(TH[:, 0])
    maps = {
        "tex": tex, "Di": TH[:, 1], "De": TH[:, 2], "f": TH[:, 3],
        "rex": 1000.0 / tex, "rie": 1000.0 * (1 - TH[:, 3]) / tex, "rss": RSS, "s0scale": S0,
        "tex_grid": P[ibest, 0], "rss_grid": rss_g,
        "post_tex_geo": np.exp(qmean[:, 0]), "post_logtex_sd": qsd[:, 0],
        "post_f": qmean[:, 1], "post_f_sd": qsd[:, 1], "post_Di": qmean[:, 2], "post_De": qmean[:, 3],
        "post_rex": qmean[:, 4], "post_rex_sd": qsd[:, 4], "post_rie": qmean[:, 5], "post_rie_sd": qsd[:, 5],
    }
    if a.max_vox:
        np.savez(out / "debug.npz", Y=Y, **maps)
        print("debug run: saved debug.npz only")
        return
    for k, v in maps.items():
        vol = np.full(g.shape, np.nan, np.float32)
        vol[keep] = v
        nib.save(nib.Nifti1Image(vol, g.affine), str(out / f"{k}.nii.gz"))
    at_lo = float(np.mean(tex <= nm.LO[0] * 1.001))
    at_hi = float(np.mean(tex >= nm.HI[0] * 0.999))
    summ = dict(sub=a.sub, ses=a.ses, part=a.part, variant=a.variant, n_vox=int(nv), b_ms_um2=b.tolist(),
                Delta_ms=Dl.tolist(), delta_ms=DELTA_SMALL, fit_Delta=Dfit.tolist(), fit_delta=dfit,
                free_s0=free_s0, sigma_m=SIGMA_M, n_grid=int(len(P)), n_xi=int(len(nm.XI)), n_ramp=N_RAMP,
                bounds=dict(lo=nm.LO.tolist(), hi=nm.HI.tolist()), frac_tex_at_lower=at_lo,
                frac_tex_at_upper=at_hi, rms_resid_median=float(np.median(np.sqrt(RSS / Y.shape[1]))),
                sources=src, seconds=round(time.time() - t0, 1),
                note="maps saved in closest-canonical (RAS) orientation, NaN outside the inclusion mask")
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("n_vox", "frac_tex_at_lower", "frac_tex_at_upper",
                                           "rms_resid_median", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
