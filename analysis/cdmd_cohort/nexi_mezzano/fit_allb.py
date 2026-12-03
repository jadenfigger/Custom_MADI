"""Cortical NEXI and SMEX fits on all 16 shells, set up as in Mezzano et al. (MRM 2026), for their Fig. 6 comparison.

Per session (ses-01) and part:
  data       : madi-prep-allb shell averages (prep_allb.py), S/S0 with S0 = mean of the 50 b0s, all 16 shells
               (Delta 19: b 0.05-6; Delta 49: b 0.2-17.8 ms/um^2), delta = 8 ms
  voxels     : brain mask & Desikan-Killiany cortical labels (1000-1035, 2000-2035) & S0 > 0 (cortical ribbon; no ADC cut)
  models     : NEXI (narrow pulse, t = Delta - delta/3) and SMEX (exact PGSE), nexi_comparison/nexi_model.py
  noise      : magnitude -> Rician-mean model, E|S| = s * g(S/s), s = K_NOISE * b0 SD / S0 (per voxel, per DWI);
               part-real -> plain Gaussian least squares.  Mezzano used an MP-PCA noise map; on these preprocessed
               (interpolated, spatially correlated) data MP-PCA on the low-b volumes gives only ~0.4% of S0, while the
               b0-repeat SD (~4.5%) includes physiological variation. K_NOISE = 0.544 is calibrated so that the Rician
               mean of the part-real cortical signal reproduces the magnitude signal at b >= 9.85 ms/um^2 (median over
               the 14 subjects with both parts, range 0.42-0.62; effective noise ~2.3% of S0).
  estimator  : least squares: best entry of a 70k-entry grid (t_ex log 1-150 ms, Di/De 0.1-3.5 with Di >= De, f 0.1-0.9),
               then Levenberg-Marquardt within the Uhl 2024 / graymatter_swissknife bounds (Mezzano: NLS with grid start)
Not reproduced: MP-PCA denoising of the raw directions (dipy's mppca on 850 volumes x 40 datasets is not feasible here).

Writes analysis/cdmd_cohort/nexi_mezzano/fits/<sub>_<part>_<model>.npz (flat RAS voxel index + tex, Di, De, f, rss).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/nexi_mezzano/fit_allb.py [--subs ...] [--parts ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE.parent / "nexi_comparison"))
import common as C  # noqa: E402
import nexi_model as nm  # noqa: E402

PREP = C.DERIV / "madi-prep-allb"
OUT = HERE / "fits"
DELTA = 8.0
CTX = list(range(1000, 1036)) + list(range(2000, 2036))
TEX = np.geomspace(1.0, 150.0, 24)
DI = np.round(np.arange(0.1, 3.5001, 0.2), 4)
DE = np.round(np.arange(0.1, 3.5001, 0.2), 4)
FF = np.round(np.arange(0.1, 0.9001, 0.05), 4)
K_NOISE = 0.544   # effective per-DWI noise / b0-repeat SD (see the docstring)

# Rician mean lookup: E|S| = s * g(S/s), g(r) = sqrt(pi/2) [(1 + r^2/2) i0e(r^2/4) + (r^2/2) i1e(r^2/4)]
RSTEP = 0.002
RGRID = np.arange(0.0, 60.0 + RSTEP / 2, RSTEP)
_z = RGRID ** 2 / 4.0
GTAB = np.sqrt(np.pi / 2.0) * ((1.0 + 2.0 * _z) * i0e(_z) + 2.0 * _z * i1e(_z))


@njit(cache=True, inline="always")
def rician(S, s):
    if s <= 0.0:
        return S
    r = S / s
    if r < 0.0:
        r = 0.0
    if r >= 60.0:
        return s * (r + 0.5 / r)
    k = int(r / 0.002)
    t = r / 0.002 - k
    return s * (GTAB_NB[k] * (1.0 - t) + GTAB_NB[k + 1] * t)


GTAB_NB = GTAB.copy()


@njit(cache=True)
def nexi_signal(tex, Di, De, f, b, t, xi, wxi):
    """Narrow-pulse NEXI (closed-form Karger), powder average by Gauss-Legendre; S(b=0) = 1."""
    out = np.empty(b.shape[0])
    for i in range(b.shape[0]):
        s = 0.0
        r = t[i] / tex
        for k in range(xi.shape[0]):
            d1 = b[i] * Di * xi[k] * xi[k]
            d2 = b[i] * De
            disc = np.sqrt((r * (1.0 - 2.0 * f) + d1 - d2) ** 2 + 4.0 * r * r * f * (1.0 - f))
            lp = 0.5 * (r + d1 + d2) + 0.5 * disc
            lm = 0.5 * (r + d1 + d2) - 0.5 * disc
            pp = (f * d1 + (1.0 - f) * d2 - lm) / disc if disc > 0 else f
            s += wxi[k] * (pp * np.exp(-lp) + (1.0 - pp) * np.exp(-lm))
        out[i] = s
    return out


@njit(cache=True)
def model(kind, th, b, Dl, t, xi, wxi):
    tex = np.exp(th[0])
    if kind == 0:
        return nexi_signal(tex, th[1], th[2], th[3], b, t, xi, wxi)
    return nm.smex_signal(tex, th[1], th[2], th[3], b, Dl, 8.0, xi, wxi, 6)


@njit(parallel=True, cache=True)
def grid_search(Y, Sn, M, use_rm, ibest, rbest):
    nv, nb = Y.shape
    for v in prange(nv):
        best = 1e30
        bi = 0
        for e in range(M.shape[0]):
            r = 0.0
            for j in range(nb):
                m = rician(M[e, j], Sn[v]) if use_rm else M[e, j]
                d = m - Y[v, j]
                r += d * d
                if r > best:
                    break
            if r < best:
                best = r
                bi = e
        ibest[v] = bi
        rbest[v] = best


@njit(cache=True)
def _resid(kind, th, y, sn, use_rm, b, Dl, t, xi, wxi):
    m = model(kind, th, b, Dl, t, xi, wxi)
    out = np.empty(m.shape[0])
    for j in range(m.shape[0]):
        out[j] = (rician(m[j], sn) if use_rm else m[j]) - y[j]
    return out


@njit(cache=True)
def _project(th, lo, hi):
    for k in range(4):
        th[k] = min(max(th[k], lo[k]), hi[k])
    if th[2] > th[1]:
        th[2] = th[1]


@njit(parallel=True, cache=True)
def lm(kind, Y, Sn, use_rm, TH0, b, Dl, t, xi, wxi, lo, hi, TH, RSS):
    nv, nb = Y.shape
    steps = np.array([1e-4, 1e-4, 1e-4, 1e-4])
    for v in prange(nv):
        y = Y[v]
        th = TH0[v].copy()
        _project(th, lo, hi)
        r = _resid(kind, th, y, Sn[v], use_rm, b, Dl, t, xi, wxi)
        cost = np.dot(r, r)
        lam = 1e-2
        J = np.empty((nb, 4))
        for it in range(30):
            for k in range(4):
                tp = th.copy()
                h = steps[k] if th[k] + steps[k] <= hi[k] else -steps[k]
                tp[k] += h
                J[:, k] = (_resid(kind, tp, y, Sn[v], use_rm, b, Dl, t, xi, wxi) - r) / h
            A = J.T @ J
            g = J.T @ r
            improved = False
            rel = 0.0
            for _ in range(10):
                Ad = A.copy()
                for k in range(4):
                    Ad[k, k] += lam * (A[k, k] + 1e-12)
                dth = np.linalg.solve(Ad, -g)
                tn = th + dth
                _project(tn, lo, hi)
                rn = _resid(kind, tn, y, Sn[v], use_rm, b, Dl, t, xi, wxi)
                cn = np.dot(rn, rn)
                if cn < cost:
                    rel = (cost - cn) / max(cost, 1e-30)
                    th, r, cost = tn, rn, cn
                    lam = max(lam / 3.0, 1e-7)
                    improved = True
                    break
                lam *= 4.0
            if not improved or rel < 1e-7:
                break
        TH[v] = th
        RSS[v] = cost


def make_grid():
    T, A, E, F = np.meshgrid(TEX, DI, DE, FF, indexing="ij")
    P = np.stack([T.ravel(), A.ravel(), E.ravel(), F.ravel()], 1)
    return P[P[:, 1] >= P[:, 2] - 1e-9]


def load(sub, part, ses="ses-01"):
    pre = "part-real_" if part == "real" else ""
    d = PREP / sub / ses / "dwi"
    g = C.get_geom(sub, ses, part)
    sel = g.mask & np.isin(g.seg, CTX)
    ys, bs, Ds = [], [], []
    s0 = None
    for Dl in (19, 49):
        f = d / f"{sub}_{ses}_{pre}acq-delta{Dl}_desc-shellavg_dwi.nii.gz"
        bv = np.loadtxt(str(f).replace(".nii.gz", ".bval")).ravel()
        a = C.load_ras(f, None, np.float64)[0]
        s0 = a[..., 0] if s0 is None else s0
        for j in range(1, len(bv)):
            ys.append(a[..., j])
            bs.append(bv[j] / 1000.0)
            Ds.append(float(Dl))
    sd = C.load_ras(d / f"{sub}_{ses}_{pre}desc-b0sd_dwi.nii.gz", None, np.float64)[0]
    sel &= s0 > 0
    idx = np.flatnonzero(sel.ravel())
    S0 = s0.ravel()[idx]
    Y = np.stack([y.ravel()[idx] for y in ys], 1) / S0[:, None]
    Sn = K_NOISE * sd.ravel()[idx] / S0
    return idx, Y, np.array(bs), np.array(Ds), Sn


def fit(sub, part, kind_name):
    out = OUT / f"{sub}_{part}_{kind_name}.npz"
    if out.exists():
        print("[skip]", out.name)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    idx, Y, b, Dl, Sn = load(sub, part)
    kind = 0 if kind_name == "nexi" else 1
    t = Dl - DELTA / 3.0
    use_rm = part == "mag"
    P = make_grid()
    if kind == 0:
        M = np.stack([nexi_signal(*p, b, t, nm.XI, nm.WXI) for p in P])
    else:
        M = nm.smex_dictionary(P, b, Dl, DELTA, nm.XI, nm.WXI, nm.N_RAMP)
    ib = np.zeros(len(Y), np.int64)
    rb = np.zeros(len(Y))
    grid_search(Y, Sn, M, use_rm, ib, rb)
    TH0 = P[ib].copy()
    TH0[:, 0] = np.log(TH0[:, 0])
    lo = np.array([np.log(nm.LO[0]), nm.LO[1], nm.LO[2], nm.LO[3]])
    hi = np.array([np.log(nm.HI[0]), nm.HI[1], nm.HI[2], nm.HI[3]])
    TH = np.zeros_like(TH0)
    RSS = np.zeros(len(Y))
    lm(kind, Y, Sn, use_rm, TH0, b, Dl, t, nm.XI, nm.WXI, lo, hi, TH, RSS)
    np.savez_compressed(out, idx=idx, tex=np.exp(TH[:, 0]), Di=TH[:, 1], De=TH[:, 2], f=TH[:, 3], rss=RSS,
                        sn=Sn, b=b, Delta=Dl)
    print(f"{sub} {part} {kind_name}: {len(Y)} voxels, median t_ex {np.median(np.exp(TH[:, 0])):.1f} ms, "
          f"f {np.median(TH[:, 3]):.3f}, Di {np.median(TH[:, 1]):.2f}, De {np.median(TH[:, 2]):.2f}, "
          f"{time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", nargs="+", default=[f"sub-{i:03d}" for i in range(1, 27)])
    ap.add_argument("--parts", nargs="+", default=["mag", "real"])
    ap.add_argument("--models", nargs="+", default=["nexi", "smex"])
    a = ap.parse_args()
    for sub in a.subs:
        for part in a.parts:
            if part == "real" and int(sub.split("-")[1]) > 14:
                continue
            for m in a.models:
                fit(sub, part, m)


if __name__ == "__main__":
    main()
