"""Step 0: freeze and verify the specification (prior, measure, units, libraries, interpolation and MC error).

Writes outputs/s0_spec.json and prints a summary.  Deterministic (no random numbers except the seeded voxel pick of
the reproduction check).  Run from anywhere:  PYTHONUTF8=1 python analysis/two_delta_hypotheses/s0_spec.py
"""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np

import core as K

UNIV = K.REPO / "data/libraries/madi_dense_universal_remediated.npz"


def moments(x, w):
    w = w / w.sum()
    m = float(w @ x)
    sd = float(np.sqrt(w @ (x - m) ** 2))
    return dict(mean=m, sd=sd, cv_pct=100 * sd / m)


def continuous_prior(rho_lo=1e4, rho_hi=1e7, V_lo=0.01, V_hi=200.0, vi_lo=0.40, vi_hi=0.99, n=4000):
    """Uniform density on {rho in [lo,hi] cells/uL, V in [lo,hi] pL, vi_lo <= 1e-6 rho V <= vi_hi}, by quadrature in
    (log rho, log V) with Jacobian rho V and the band applied as an exact sub-cell clip along log V."""
    x = np.linspace(np.log(rho_lo), np.log(rho_hi), n + 1)
    xc = 0.5 * (x[1:] + x[:-1])
    dx = np.diff(x)
    rho = np.exp(xc)
    # for each rho, V runs over [max(V_lo, vi_lo/rho'), min(V_hi, vi_hi/rho')] with rho' = 1e-6 rho
    a = np.maximum(V_lo, vi_lo / (rho * 1e-6))
    b = np.minimum(V_hi, vi_hi / (rho * 1e-6))
    ok = b > a
    # integrals over V of 1, V, V^2 (uniform density in V)
    I0 = np.where(ok, b - a, 0)
    I1 = np.where(ok, (b ** 2 - a ** 2) / 2, 0)
    I2 = np.where(ok, (b ** 3 - a ** 3) / 3, 0)
    wr = rho * dx                                   # d rho
    Z = (wr * I0).sum()
    Er, Er2 = (wr * I0 * rho).sum() / Z, (wr * I0 * rho ** 2).sum() / Z
    EV, EV2 = (wr * I1).sum() / Z, (wr * I2).sum() / Z
    vi = rho * 1e-6
    Evi, Evi2 = (wr * I1 * vi).sum() / Z, (wr * I2 * vi ** 2).sum() / Z
    cv = lambda m, m2: 100 * np.sqrt(m2 - m * m) / m
    rect = (rho_hi - rho_lo) * (V_hi - V_lo)
    return dict(rho_cv_pct=cv(Er, Er2), V_cv_pct=cv(EV, EV2), vi_mean=Evi, vi_cv_pct=cv(Evi, Evi2),
                rho_mean_1e6=Er / 1e6, V_mean=EV, admitted_fraction_of_rectangle_pct=100 * Z / rect,
                rectangle=dict(rho=[rho_lo, rho_hi], V=[V_lo, V_hi]))


def prior_block(lib_path, label):
    z = np.load(lib_path)
    free = z["is_free_water"]
    vis_real = z["vis"]
    cand = (~free) & (vis_real >= 0.40) & (vis_real <= 0.99)
    out = {"n_candidates": int(cand.sum())}
    q = z["weights"][cand]
    P = dict(kio=z["kios"][cand], rho=z["rhos"][cand] / 1e6, V=z["Vs"][cand], vi=z["vis"][cand])
    out["quadrature_prior"] = {k: moments(v, q) for k, v in P.items()}
    out["counting_measure"] = {k: moments(v, np.ones_like(v)) for k, v in P.items()}
    Pn = dict(kio=z["nominal_kios"][cand], rho=z["nominal_rhos"][cand] / 1e6, V=z["nominal_Vs"][cand])
    Pn["vi"] = Pn["rho"] * Pn["V"]
    out["quadrature_prior_nominal_labels"] = {k: moments(v, q) for k, v in Pn.items()}
    out["total_weight"] = float(q.sum())
    # nominal vs realised band membership
    vin = z["nominal_rhos"] * z["nominal_Vs"] * 1e-6
    cand_nom = (~free) & (vin >= 0.40) & (vin <= 0.99)
    out["band_membership_disagreements_nominal_vs_realised"] = int((cand != cand_nom).sum())
    # units: stored vis against 1e-6 rho V (realised)
    rv = z["rhos"][~free] * z["Vs"][~free] * 1e-6
    out["max_rel_diff_vis_vs_1e-6_rho_V"] = float(np.max(np.abs(z["vis"][~free] - rv) / rv))
    out["realised_minus_nominal"] = {
        "rho_rel_median": float(np.median(z["rhos"][cand] / z["nominal_rhos"][cand] - 1)),
        "V_rel_median": float(np.median(z["Vs"][cand] / z["nominal_Vs"][cand] - 1)),
        "kio_abs_max": float(np.nanmax(np.abs(z["kios"][cand] - z["nominal_kios"][cand]))),
    }
    print(f"\n[{label}] n={out['n_candidates']} total weight {out['total_weight']:.6g}")
    for k in ("kio", "rho", "V", "vi"):
        a, b = out["quadrature_prior"][k], out["counting_measure"][k]
        print(f"  {k:4s} quadrature mean {a['mean']:.4g} CV {a['cv_pct']:.2f}%   counting mean {b['mean']:.4g} CV {b['cv_pct']:.2f}%")
    return out


def code_path_prior_check():
    """Run the production bayes_fit with a huge sigma_m on real voxels: the posterior must return the prior moments."""
    from madi.fitters import bayes_fit
    lib, meta = K.library()
    vox = K.sample_voxels("sub-001", "ses-01", 20, regions=["cortical_GM"])["cortical_GM"]
    m, triples = K.measured_for("sub-001", "ses-01", "A8_all", vox)
    res = bayes_fit(m, lib, sigma_m=1e3, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"],
                    n_b=meta["n_b"], fit_triples=list(triples), vi_min=0.40, vi_max=0.99, use_gpu=False)
    keys = {k: v for k, v in res.items() if hasattr(v, "shape")}
    out = {}
    for name in ("kio", "rho", "V"):
        km = [k for k in keys if k.startswith(name) and "mean" in k]
        ks = [k for k in keys if k.startswith(name) and ("std" in k or "sd" in k)]
        if km:
            out[name] = dict(mean=float(np.median(keys[km[0]])), sd=float(np.median(keys[ks[0]])) if ks else None,
                             keys=[km[0]] + ks[:1])
    return out


def reproduce_stored_fit():
    """Recompute posterior means for stored abstract fits (sub-001 ses-01, three arms) and compare."""
    rep = {}
    for arm in ("A1_D19", "A3_mixA", "A8_all"):
        st = np.load(K.HERE.parents[0] / f"cdmd_cohort/finegrid/fits/sub-001_ses-01_{arm}.npz")
        sel = np.arange(0, len(st["ras_idx"]), 97)[:60]
        L, q, P, _ = K.candidates(arm)
        m, _ = K.measured_for("sub-001", "ses-01", arm, st["ras_idx"][sel])
        W = K.weights_from_sse(K.sse(m, L), q)
        rep[arm] = {k: float(np.max(np.abs(W @ P[k] - st[f"mean_{k}"][sel] * (1e-6 if k == "rho" else 1))
                                    / np.abs(st[f"mean_{k}"][sel] * (1e-6 if k == "rho" else 1))))
                    for k in ("kio", "rho", "V")}
    return rep


def universal_checks():
    out = {}
    z = zipfile.ZipFile(UNIV)
    d = np.load(io.BytesIO(z.read("pair_deltas.npy")))
    D = np.load(io.BytesIO(z.read("pair_Deltas.npy")))
    bm = json.loads(str(np.load(io.BytesIO(z.read("build_metadata_json.npy")))))
    out["pair_382"] = [float(d[382]), float(D[382])]
    out["pair_412"] = [float(d[412]), float(D[412])]
    out["n_pairs"] = int(len(d))
    out["walkers_per_ensemble"] = bm.get("walkers_per_ensemble")
    out["ensembles_per_entry"] = bm.get("ensembles_per_entry")
    out["axis_walks_per_entry"] = bm.get("axis_walks_per_entry")
    out["ts_ms"] = bm.get("ts_ms")
    out["build_seed"] = bm.get("build_seed")
    # Monte Carlo SE per entry per column for the two pairs: sqrt(signal_variance / n_ensembles)
    sys_path = K.REPO / "scripts"
    import sys
    sys.path.insert(0, str(sys_path))
    from prepare_protocol_library import member_memmap
    var = member_memmap(UNIV, "signal_variance")
    n_b = 25
    grid_b = np.arange(0, 12001, 500.0)
    ne = int(bm.get("ensembles_per_entry"))
    for pi, D_ in ((382, 19), (412, 49)):
        cols = np.asarray(var[:, pi * n_b:(pi + 1) * n_b], dtype=np.float64)
        se = np.sqrt(np.clip(cols, 0, None) / ne)
        sel = [list(grid_b).index(b) for b in (1500, 2500, 4500, 6000, 7000, 10000)]
        out[f"mc_se_Delta{D_}"] = {f"b{int(grid_b[j])}": dict(median=float(np.median(se[1:, j])),
                                                              p99=float(np.percentile(se[1:, j], 99)),
                                                              max=float(np.max(se[1:, j]))) for j in sel}
    return out


def b_interp_loo():
    sc = json.load(open(K.REPO / "data/libraries/madi_cdmd_d8_D19-49.json"))
    rows = [r for r in sc["validation"]["leave_one_out"] if r["method"] == "log"]
    keep = {}
    for r in rows:
        if r["b"] in (2000.0, 2500.0, 3500.0, 4500.0, 6500.0, 9500.0, 10000.0):
            keep[f"pair{r['pair_index']}_b{int(r['b'])}"] = dict(
                abs_err_median=r["abs_error"]["median"], abs_err_p99=r["abs_error"]["p99"],
                abs_err_max=r["abs_error"]["max"], over_sigma_m_p99=r["abs_error"]["p99"] / K.SIGMA_M)
    return dict(note="LOO removes one 500-spaced grid column and rebuilds it from the rest (1000 s/mm2 gap: about 2x "
                     "the production spacing). Production targets sit between 500-spaced nodes.", rows=keep)


def geometry_selfsimilarity():
    av, (cen, cmed), c, vi = K.surface_to_volume(K.LIB_COARSE)
    # spread of c = <A/V> V^(1/3) within narrow v_i bins: zero if <A/V> = c(v_i) V^(-1/3) exactly
    bins = np.linspace(0.40, 0.99, 30)
    idx = np.digitize(vi, bins)
    spreads = [float(np.std(c[idx == i]) / np.mean(c[idx == i])) for i in range(1, len(bins)) if (idx == i).sum() > 20]
    # A/V per (rho, V) should be identical across k_io
    z = np.load(K.LIB_COARSE)
    ok = (z["kios"] > 0) & (z["pps"] > 0)
    key = np.round(z["nominal_rhos"][ok]) * 1e3 + np.round(np.log(z["nominal_Vs"][ok]) * 1e4)
    avk = (z["kios"] / z["pps"])[ok]
    _, inv = np.unique(key, return_inverse=True)
    rel = []
    for g in range(inv.max() + 1):
        a = avk[inv == g]
        if len(a) > 1:
            rel.append(np.ptp(a) / np.mean(a))
    sphere = (36 * np.pi) ** (1 / 3)   # A/V V^(1/3) for a sphere
    return dict(c_over_sphere_range=[float(cmed.min() / sphere), float(cmed.max() / sphere)],
                c_within_vi_bin_cv_median=float(np.median(spreads)), c_within_vi_bin_cv_max=float(np.max(spreads)),
                AV_rel_range_across_kio_max=float(np.max(rel)),
                note="c(v_i) = <A/V> V^(1/3), from k_io / (p_p sqrt(D0/6 t_s)). Sphere value (36 pi)^(1/3) = 4.836.")


def main():
    res = {}
    res["continuous_prior_grid_bounds"] = continuous_prior()
    res["continuous_prior_abstract_V_0.04_92"] = continuous_prior(V_lo=0.04, V_hi=92.0)
    res["kio_continuous_cv_pct"] = 100 / np.sqrt(3)
    print("continuous:", json.dumps(res["continuous_prior_grid_bounds"], indent=1))
    print("continuous (V 0.04-92):", json.dumps(res["continuous_prior_abstract_V_0.04_92"], indent=1))
    res["prior_coarse"] = prior_block(K.LIB_COARSE, "coarse 18,819")
    res["prior_fine"] = prior_block(K.LIB_FINE, "rhoV2x 74,664")
    res["code_path_sigma_1e3"] = code_path_prior_check()
    print("code path (sigma_m = 1e3):", res["code_path_sigma_1e3"])
    res["reproduce_stored_fits_max_rel_err"] = reproduce_stored_fit()
    print("reproduction of stored means:", res["reproduce_stored_fits_max_rel_err"])
    res["geometry"] = geometry_selfsimilarity()
    print("geometry:", res["geometry"])
    res["universal"] = universal_checks()
    print("universal:", json.dumps(res["universal"], indent=1))
    res["b_interp_loo"] = b_interp_loo()
    res["data_timing"] = json.load(open(K.REPO / "data/subjects/cdmd/sub-001/ses-01/dwi/sub-001_ses-01_part-real_dwi.json"))
    json.dump(res, open(K.OUT / "s0_spec.json", "w"), indent=1, default=float)
    print("wrote", K.OUT / "s0_spec.json")


if __name__ == "__main__":
    main()
