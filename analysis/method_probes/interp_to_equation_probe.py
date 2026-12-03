"""Quick probe: could the MADI library interpolation be replaced by an analytical equation?

Uses data/libraries/madi_dense_universal_remediated.npz (memory-mapped; only the delta = 8 ms block of 49 Delta x 25 b
columns and its signal_variance are read). Cellular entries only. Errors are in units of sigma_m = 0.010934 (CDMD fit
noise); measurement SD at SNR 50 is 0.02 = 1.83 sigma_m. "9 columns" = the grid columns nearest the nine CDMD fit
shells: (Delta, b) = (19, 1500/2500/3500/4500/6000), (49, 2500/4000/7000/10000), delta = 8 ms.

Sections
  1. grid and Monte Carlo noise (SE = sqrt(signal_variance / 40 ensembles))
  2. smoothness: second differences of S along k_io, log rho, log V on the nominal grid (9 columns)
  3. PCA of log S and of S over the delta = 8 block (b >= 500): components needed for a given reconstruction error
  4. Karger two-compartment model fitted per entry (subsample) over Delta in {19, 49}, b 1000-10000
  5. polynomial emulator: total-degree Legendre polynomials in (k_io, log V, log(1 - v_i)) or (k_io, log rho, log V)
     for the first K PC scores of S (PCA of log S is dominated by near-zero, noise-only signals; see section 3),
     versus the Clough-Tocher interpolation used by build_interp_library.py, on the same hold-outs (odd rho/V nodes
     from even ones; random 20 %)
  6. analyze_library.py leave-one-out (nearest neighbour / linear RBF / thin-plate RBF), quick settings: 200 random
     entries, 9 columns, RBFInterpolator(neighbors=64) instead of the global RBF (the global one does not fit in time)

Writes analysis/outputs/interp_to_equation/probe_results.json. Fixed seed. Run from the repo root (about 5-10 min, CPU):
    PYTHONUTF8=1 python analysis/interp_to_equation_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/finegrid"))
import prepare_protocol_library as P  # noqa: E402  (member_memmap only)
import build_interp_library as B  # noqa: E402  (coords, scattered: the Clough-Tocher + RBF interpolant)

LIB = REPO / "data/libraries/madi_dense_universal_remediated.npz"
OUT = REPO / "analysis/outputs/interp_to_equation"
SEED = 20261027
SIGMA_M = 0.010934
FLOOR = 1e-6
SMALL_DELTA = 8.0
COLS9 = [(19, 1500), (19, 2500), (19, 3500), (19, 4500), (19, 6000), (49, 2500), (49, 4000), (49, 7000), (49, 10000)]


def pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(x.size), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def fmt(d):
    return f"n={d['n']:5d} median {d['median']:.3g}  p95 {d['p95']:.3g}  p99 {d['p99']:.3g}  max {d['max']:.3g}"


def load():
    z = np.load(LIB)
    cell = ~z["is_free_water"]
    pd_, pD, bv, nb = z["pair_deltas"], z["pair_Deltas"], z["b_values"], int(z["n_b"])
    pairs = np.flatnonzero(pd_ == SMALL_DELTA)
    assert np.all(np.diff(pairs) == 1)
    c0, c1 = pairs[0] * nb, (pairs[-1] + 1) * nb
    rows = np.flatnonzero(cell)
    S = np.asarray(P.member_memmap(LIB, "vectors")[:, c0:c1][rows], dtype=np.float64)
    var = np.asarray(P.member_memmap(LIB, "signal_variance")[:, c0:c1][rows], dtype=np.float64)
    n_ens = json.loads(str(z["build_metadata_json"]))["ensembles_per_entry"]
    Ds = np.repeat(pD[pairs], nb)
    bs = np.tile(bv, len(pairs))
    meta = dict(nk=z["nominal_kios"][cell], nr=z["nominal_rhos"][cell], nv=z["nominal_Vs"][cell],
                k=z["kios"][cell], r=z["rhos"][cell], v=z["Vs"][cell], vi=z["vis"][cell])
    return S, np.sqrt(var / n_ens), Ds, bs, meta


def grid_index(meta):
    ku = np.unique(meta["nk"])
    ik = np.searchsorted(ku, meta["nk"])
    sr = np.log(np.geomspace(1e4, 1e7, 64)[1] / 1e4)
    sv = np.log(np.geomspace(0.01, 200, 64)[1] / 0.01)
    ir = np.rint(np.log(meta["nr"] / 1e4) / sr).astype(int)
    iv = np.rint(np.log(meta["nv"] / 0.01) / sv).astype(int)
    return ku, ik, ir, iv


# ---------------------------------------------------------------- 2. smoothness
def second_differences(S9, ku, ik, ir, iv):
    G = np.full((len(ku), 64, 64, S9.shape[1]), np.nan)
    G[ik, ir, iv] = S9
    out = {}
    for name, ax in (("k_io (1 s^-1 steps, 0-30)", 0), ("k_io (5 s^-1 steps, 30-130)", 0),
                     ("log rho", 1), ("log V", 2)):
        A = np.moveaxis(G, ax, 0)
        d2 = A[:-2] - 2 * A[1:-1] + A[2:]
        if ax == 0:
            mid = ku[1:-1]
            keep = (mid < 30) if "0-30" in name else (mid > 30)
            d2 = d2[keep]
        e = np.nanmax(np.abs(d2), axis=-1)
        out[name] = pct(e[np.isfinite(e)] / SIGMA_M)
    return out


# ---------------------------------------------------------------- 3. PCA
def pca_table(L, S, keep_cols, ks, back=np.exp):
    """PCA of L (log S or S itself); reconstruction error measured in S after back-transform."""
    mu = L.mean(0)
    U, s, Vt = np.linalg.svd(L - mu, full_matrices=False)
    ev = s ** 2 / np.sum(s ** 2)
    rows = []
    for k in ks:
        rec = back(mu + (U[:, :k] * s[:k]) @ Vt[:k])
        e_all = np.abs(rec - S).max(1) / SIGMA_M
        e9 = np.abs(rec[:, keep_cols] - S[:, keep_cols]).max(1) / SIGMA_M
        rows.append(dict(K=k, cum_var=float(ev[:k].sum()), err_all=pct(e_all), err9=pct(e9)))
    return rows, ev


# ---------------------------------------------------------------- 4. Karger
def karger(Di, De, f, k, b, Delta, delta=SMALL_DELTA):
    """Two-compartment Karger signal; b s/mm^2, D um^2/ms, k (in->out) s^-1, times ms."""
    td = Delta - delta / 3.0
    q2 = b * 1e-3 / td                                  # 1/um^2 per ms-of-diffusion-time
    kio = k * 1e-3
    kei = kio * f / (1.0 - f)
    a11, a22 = q2 * Di + kio, q2 * De + kei
    tr, det = a11 + a22, a11 * a22 - kio * kei
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0.0))
    l1, l2 = tr / 2 - disc, tr / 2 + disc
    # weight of the slow mode: P1 l1 + (1 - P1) l2 = -dS/dt(0) = q2 (f Di + (1 - f) De)
    abar = q2 * (f * Di + (1 - f) * De)
    with np.errstate(invalid="ignore", divide="ignore"):
        p1 = np.where(l2 > l1, (l2 - abar) / (l2 - l1), 1.0)
    return p1 * np.exp(-l1 * td) + (1 - p1) * np.exp(-l2 * td)


def karger_fits(S, Ds, bs, meta, idx):
    sel = np.isin(Ds, (19, 49)) & (bs >= 1000) & (bs <= 10000)
    b, D = bs[sel], Ds[sel]
    res = {"K2 (f = v_i, k = k_io fixed; Di, De free)": [], "K4 (Di, De, f, k free)": []}
    kfit, ktrue = [], []
    for i in idx:
        y = S[i, sel]
        f0, k0 = meta["vi"][i], meta["k"][i]
        r2 = least_squares(lambda p: karger(np.exp(p[0]), np.exp(p[1]), f0, k0, b, D) - y,
                           x0=np.log([0.3, 1.5]), bounds=(np.log([1e-4, 1e-3]), np.log([3.0, 3.0])))
        res["K2 (f = v_i, k = k_io fixed; Di, De free)"].append(np.abs(r2.fun).max() / SIGMA_M)
        best = None
        for kk in (5.0, 30.0, 100.0):
            r4 = least_squares(lambda p: karger(np.exp(p[0]), np.exp(p[1]), 1 / (1 + np.exp(-p[2])), np.exp(p[3]), b, D) - y,
                               x0=[np.log(0.3), np.log(1.5), np.log(f0 / (1 - f0)), np.log(kk)],
                               bounds=([np.log(1e-4), np.log(1e-3), -6, np.log(0.01)], [np.log(3.0), np.log(3.0), 6, np.log(1000)]))
            if best is None or r4.cost < best.cost:
                best = r4
        res["K4 (Di, De, f, k free)"].append(np.abs(best.fun).max() / SIGMA_M)
        kfit.append(np.exp(best.x[3]))
        ktrue.append(k0)
    kfit, ktrue = np.array(kfit), np.array(ktrue)
    from scipy.stats import spearmanr
    m = ktrue > 0
    return ({k: pct(v) for k, v in res.items()},
            {"spearman_kfit_vs_kio": float(spearmanr(kfit, ktrue)[0]),
             "median_kfit_over_kio (k_io>0)": float(np.median(kfit[m] / ktrue[m])),
             "IQR_kfit_over_kio": [float(np.percentile(kfit[m] / ktrue[m], 25)), float(np.percentile(kfit[m] / ktrue[m], 75))]},
            int(sel.sum()))


# ---------------------------------------------------------------- 5. polynomial emulator
def legendre_design(X, deg):
    """Total-degree <= deg tensor Legendre basis; X already scaled to [-1, 1]."""
    n, d = X.shape
    P1 = [legendre.legvander(X[:, j], deg) for j in range(d)]
    terms = [(a, b_, c) for a in range(deg + 1) for b_ in range(deg + 1 - a) for c in range(deg + 1 - a - b_)]
    assert len(terms) == comb(deg + 3, 3)
    return np.stack([P1[0][:, a] * P1[1][:, b_] * P1[2][:, c] for a, b_, c in terms], 1)


def scale_to(X, lo, hi):
    return 2 * (X - lo) / (hi - lo) - 1


def poly_emulator(S, coords, tr, te, cols9, K, deg):
    """PCA of linear S on the training entries, total-degree-deg Legendre polynomial for each of the first K scores.

    Returns hold-out errors (9 columns, all columns), the PCA-truncation-only error on the hold-out (the floor this
    emulator cannot beat), the polynomial coefficient count and the total count of stored numbers."""
    mu = S[tr].mean(0)
    U, s, Vt = np.linalg.svd(S[tr] - mu, full_matrices=False)
    scores = U[:, :K] * s[:K]
    lo, hi = coords.min(0), coords.max(0)
    A = legendre_design(scale_to(coords[tr], lo, hi), deg)
    coef, *_ = np.linalg.lstsq(A, scores, rcond=None)
    pred = mu + (legendre_design(scale_to(coords[te], lo, hi), deg) @ coef) @ Vt[:K]
    trunc = mu + ((S[te] - mu) @ Vt[:K].T) @ Vt[:K]
    e9 = np.abs(pred[:, cols9] - S[te][:, cols9]).max(1) / SIGMA_M
    eall = np.abs(pred - S[te]).max(1) / SIGMA_M
    e9_trunc = np.abs(trunc[:, cols9] - S[te][:, cols9]).max(1) / SIGMA_M
    n_coef = coef.size + Vt[:K].size + mu.size
    return pct(e9), pct(eall), pct(e9_trunc), int(coef.size), int(n_coef), e9


def ct_baseline(L9, S9, meta, tr, te):
    """Clough-Tocher per k_io; also returns per-entry errors and the mask of hold-out entries outside the training
    convex hull (filled by the thin-plate RBF), i.e. the v_i-band edges."""
    X = B.coords(meta["nr"], meta["nv"])
    err = np.full(len(L9), np.nan)
    edge = np.zeros(len(L9), bool)
    for k in np.unique(meta["nk"]):
        a, t = tr & (meta["nk"] == k), te & (meta["nk"] == k)
        if t.any():
            p, miss = B.scattered(X[a], L9[a], X[t])
            err[t] = np.abs(np.exp(p) - S9[t]).max(1) / SIGMA_M
            edge[np.flatnonzero(t)[miss]] = True
    return pct(err[te]), err[te], edge[te]


# ---------------------------------------------------------------- 6. analyze_library-style LOO
def analyze_library_loo(S9, meta, rng):
    params = np.c_[meta["k"], meta["r"] / 1e6, meta["v"]]
    pn = (params - params.min(0)) / np.ptp(params, 0)
    test = rng.choice(len(S9), 200, replace=False)
    out = {"nearest neighbour": [], "linear RBF (64 nbrs)": [], "thin-plate RBF (64 nbrs, smoothing 1e-4)": []}
    for ti in test:
        m = np.ones(len(S9), bool)
        m[ti] = False
        d = np.sum((pn[m] - pn[ti]) ** 2, 1)
        out["nearest neighbour"].append(np.sqrt(np.mean((S9[m][np.argmin(d)] - S9[ti]) ** 2)))
        for name, kern, sm in (("linear RBF (64 nbrs)", "linear", 0.0),
                               ("thin-plate RBF (64 nbrs, smoothing 1e-4)", "thin_plate_spline", 1e-4)):
            nb = np.argsort(d)[:64]
            try:                                       # as analyze_library.py: a failed solve is recorded as NaN
                f = RBFInterpolator(pn[m][nb], S9[m][nb], kernel=kern, smoothing=sm)
                out[name].append(np.sqrt(np.mean((f(pn[ti:ti + 1])[0] - S9[ti]) ** 2)))
            except np.linalg.LinAlgError:
                out[name].append(np.nan)
    return {k: {"rmse_median": float(np.nanmedian(v)), "rmse_mean": float(np.nanmean(v)),
                "rmse_median_over_sigma_m": float(np.nanmedian(v) / SIGMA_M),
                "n_failed_singular": int(np.isnan(v).sum())} for k, v in out.items()}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S, se, Ds, bs, meta = load()
    cols9 = [int(np.flatnonzero((Ds == D) & (bs == b))[0]) for D, b in COLS9]
    ku, ik, ir, iv = grid_index(meta)
    R = {"library": str(LIB.relative_to(REPO)), "n_cellular": int(len(S)), "block_columns": int(S.shape[1]),
         "grid": {"k_io": ku.tolist(), "n_rho_nominal": int(np.unique(meta["nr"]).size),
                  "n_V_nominal": int(np.unique(meta["nv"]).size),
                  "vi_nominal_range": [float((meta["nr"] * meta["nv"] * 1e-6).min()), float((meta["nr"] * meta["nv"] * 1e-6).max())]}}
    print(f"[load {time.time() - t0:.0f}s] {len(S)} cellular entries x {S.shape[1]} columns (delta = 8 ms block); "
          f"min S in block {S.min():.2e}")

    # 1. MC noise
    R["mc_se"] = {"9 columns, over sigma_m": pct(se[:, cols9].ravel() / SIGMA_M),
                  "9 columns, absolute": pct(se[:, cols9].ravel()),
                  "block b>=500, absolute": pct(se[:, bs >= 500].ravel())}
    print("\n1. Monte Carlo SE of the library signal")
    for k, v in R["mc_se"].items():
        print(f"   {k:28s} {fmt(v)}")

    # 2. smoothness
    S9 = S[:, cols9]
    R["second_diff_over_sigma_m"] = second_differences(S9, ku, ik, ir, iv)
    print("\n2. |second difference| of S on the native grid, worst of 9 columns, / sigma_m (linear-midpoint error ~ half)")
    for k, v in R["second_diff_over_sigma_m"].items():
        print(f"   {k:30s} {fmt(v)}")

    # 3. PCA
    keep = bs >= 500
    Sk = S[:, keep]
    Lk = np.log(np.clip(Sk, FLOOR, None))
    cols9k = [int(np.flatnonzero(np.flatnonzero(keep) == c)[0]) for c in cols9]
    R["frac_block_cells_S_below_1e-3"] = float(np.mean(Sk < 1e-3))
    print(f"\n3. PCA, delta = 8 block, b >= 500 ({Sk.shape[1]} columns); reconstruction error / sigma_m. "
          f"{R['frac_block_cells_S_below_1e-3']:.1%} of block values have S < 1e-3 (log S there is MC noise)")
    for label, X, back in (("log S", Lk, np.exp), ("S", Sk, lambda x: x)):
        rows, _ = pca_table(X, Sk, cols9k, [1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40], back)
        R[f"pca_{label.replace(' ', '')}"] = rows
        print(f"   PCA of {label}")
        for r in rows:
            print(f"   K={r['K']:3d} cum.var {r['cum_var']:.6f}  all cols: {fmt(r['err_all'])}\n"
                  f"   {'':22s}9 cols:   {fmt(r['err9'])}")
    print(f"   [{time.time() - t0:.0f}s]")

    # 4. Karger
    idx = rng.choice(len(S), 600, replace=False)
    kres, kinfo, ncol = karger_fits(S, Ds, bs, meta, idx)
    R["karger"] = {"n_entries": len(idx), "n_columns": ncol, "max_abs_residual_over_sigma_m": kres, "k_recovery": kinfo}
    print(f"\n4. Karger fits per entry (600 random entries, {ncol} columns: Delta 19/49, b 1000-10000); max |residual| / sigma_m")
    for k, v in kres.items():
        print(f"   {k:44s} {fmt(v)}")
    print(f"   K4 fitted k vs library k_io: {kinfo}   [{time.time() - t0:.0f}s]")

    # 5. polynomial emulator vs Clough-Tocher
    even = (ir % 2 == 0) & (iv % 2 == 0)
    rand_te = rng.random(len(S)) < 0.2
    holdouts = {"odd rho/V nodes from even (2x spacing)": (even, ~even), "random 20 %": (~rand_te, rand_te)}
    k_s = meta["nk"]
    coord_sets = {"(k_io, log V, log(1-v_i))": np.c_[k_s, np.log(meta["nv"]), np.log(1 - meta["nr"] * meta["nv"] * 1e-6)],
                  "(k_io, log rho, log V)": np.c_[k_s, np.log(meta["nr"]), np.log(meta["nv"])]}
    L9, S9k = Lk[:, cols9k], Sk[:, cols9k]
    R["emulator"] = []
    print("\n5. Hold-out error / sigma_m, worst of 9 columns per entry")
    for hname, (tr, te) in holdouts.items():
        ct, ct_e, edge = ct_baseline(L9, S9k, meta, tr, te)
        R["emulator"].append(dict(holdout=hname, method="Clough-Tocher per k_io (build_interp_library)", err9=ct,
                                  err9_inside_hull=pct(ct_e[~edge]), err9_hull_edge=pct(ct_e[edge]) if edge.any() else None))
        print(f"   [{hname}] Clough-Tocher per k_io            {fmt(ct)}\n"
              f"   {'':52s}inside hull {fmt(pct(ct_e[~edge]))}"
              + (f"\n   {'':52s}hull edge   {fmt(pct(ct_e[edge]))}" if edge.any() else ""))
        for cname, C in coord_sets.items():
            for K, deg in ((10, 4), (10, 8), (20, 8), (20, 12), (40, 12)):
                e9, eall, e9t, ncoef, ntot, e9_raw = poly_emulator(Sk, C, tr, te, cols9k, K, deg)
                R["emulator"].append(dict(holdout=hname, method=f"poly deg {deg} on {K} S-PCs in {cname}", err9=e9,
                                          err9_inside_hull=pct(e9_raw[~edge]),
                                          err9_hull_edge=pct(e9_raw[edge]) if edge.any() else None,
                                          err_all=eall, err9_pca_truncation_only=e9t, n_poly_coef=ncoef,
                                          n_total_numbers=ntot))
                print(f"   [{hname}] poly d={deg:2d} K={K:2d} {cname:26s} coef {ncoef:5d}  9 cols {fmt(e9)}\n"
                      f"   {'':52s}inside hull {fmt(pct(e9_raw[~edge]))}"
                      + (f"\n   {'':52s}hull edge   {fmt(pct(e9_raw[edge]))}" if edge.any() else "") +
                      f"\n   {'':52s}PCA truncation only, 9 cols {fmt(e9t)}\n"
                      f"   {'':62s}all cols {fmt(eall)}")
        print(f"   [{time.time() - t0:.0f}s]")

    # 6. analyze_library LOO
    R["analyze_library_loo_9cols"] = analyze_library_loo(S9, meta, rng)
    print("\n6. analyze_library.py-style leave-one-out (200 entries, RMSE over 9 columns)")
    for k, v in R["analyze_library_loo_9cols"].items():
        print(f"   {k:44s} median RMSE {v['rmse_median']:.5f} ({v['rmse_median_over_sigma_m']:.3f} sigma_m), "
              f"mean {v['rmse_mean']:.5f}, singular solves {v['n_failed_singular']}/200")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe_results.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"\nwrote {(OUT / 'probe_results.json').relative_to(REPO)}  [{time.time() - t0:.0f}s total]")


if __name__ == "__main__":
    main()
