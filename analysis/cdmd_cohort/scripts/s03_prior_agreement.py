"""Step 3b: voxel-level diagnostics of every finished Bayes fit.

(A) Prior-shrinkage diagnostic.  Prior used by fit_data.py --method bayes (verified by reading the code, not edited):
    the candidate library entries are those with v_i = rho*V*1e-6 in [vi_min, vi_max] = [0.40, 0.99] (defaults), no free-water
    atom, rho_max None (madi.library.candidate_selection_mask); each entry carries the per-entry quadrature weight stored in the
    library ('weights', schema madi-library-v5: midpoint quadrature elements rho*V*dlogrho*dlogV*dk for a prior density
    uniform in physical (rho, V, k_io)); the posterior is w_i ~ weight_i * exp(-resid_i / (2 sigma_m^2)) (madi.fitters
    _bayes_posterior).  The prior is therefore the weight-normalised distribution of these entries; its marginal moments are
    computed here with the same weights ('prior_info.json').  Posterior mean/SD maps are the weighted moments of the same atoms.
    v_i posterior SD is not saved by fit_data.py, so the SD ratio is NaN for v_i.
    Per session x part x arm x region (voxel medians): posterior SD / prior SD (1 = no information) for k_io, rho, V, and
    |posterior mean - prior mean| / prior SD for k_io, rho, V, v_i.  A robust prior SD (weighted IQR / 1.349) is also stored
    because the rho and V priors are extremely heavy tailed.
(B) Voxelwise agreement of each matched arm (A1-A4) with A8 within the same session (same voxels, no registration):
    Pearson r and median |arm - A8| / A8 per region and parameter.
Outputs: outputs/prior_info.json, outputs/prior_shrinkage.csv, outputs/agreement_voxelwise_by_session.csv (incremental, keyed by
fit timing.json mtimes; --force recomputes).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import common as C

STEMS = {"kio": ("kio_mean", "kio_std"), "rho": ("rho_mean", "rho_std"), "V": ("V_mean", "V_std"), "vi": ("vi_map", None)}
LIB = C.REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
VI_MIN, VI_MAX = 0.40, 0.99     # fit_data.py defaults (used by every cohort fit)


def _wq(v, w, q):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(np.interp(q, cw / cw[-1], v[o]))


def prior_info():
    f = C.OUTPUTS / "prior_info.json"
    mt = int(LIB.stat().st_mtime)
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("library_mtime") == mt:
            return d
    sys.path.insert(0, str(C.REPO))
    from madi.library import candidate_selection_mask, load_library
    lib = load_library(str(LIB))
    m = candidate_selection_mask(lib, VI_MIN, VI_MAX, None, include_free_water=False)
    e = [x for x, k in zip(lib, m) if k]
    w = np.array([x.weight for x in e], float)
    if not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("library has no positive quadrature weights")
    w = w / w.sum()
    vals = {"kio": np.array([x.kio for x in e]), "rho": np.array([x.rho for x in e]) / C.RHO_SCALE,
            "V": np.array([x.V for x in e]), "vi": np.array([x.rho * x.V * 1e-6 for x in e])}
    out = {"library": str(LIB.relative_to(C.REPO)), "library_mtime": mt, "vi_limits": [VI_MIN, VI_MAX],
           "n_library": len(lib), "n_candidates": len(e), "prior_n_eff": float(1 / np.sum(w ** 2)),
           "weighting": "per-entry quadrature weights from the library (not counting measure)", "params": {}}
    for p, v in vals.items():
        mu = float((w * v).sum())
        sd = float(np.sqrt((w * (v - mu) ** 2).sum()))
        q25, q50, q75 = (_wq(v, w, q) for q in (0.25, 0.5, 0.75))
        out["params"][p] = dict(mean=mu, sd=sd, median=q50, q25=q25, q75=q75, sd_robust=(q75 - q25) / 1.349,
                                min=float(v.min()), max=float(v.max()))
    f.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _load(folder, stem):
    return C.load_ras(folder / f"{stem}.nii.gz", dtype=np.float32)[0].ravel()


def run(force=False):
    t0 = time.time()
    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    pri = prior_info()
    pp = pri["params"]
    f_ps, f_ag = C.OUTPUTS / "prior_shrinkage.csv", C.OUTPUTS / "agreement_voxelwise_by_session.csv"
    old_ps = pd.read_csv(f_ps) if (f_ps.exists() and not force) else pd.DataFrame()
    old_ag = pd.read_csv(f_ag) if (f_ag.exists() and not force) else pd.DataFrame()
    done_ps = {k: g for k, g in old_ps.groupby(["sub", "ses", "part", "arm"])} if len(old_ps) else {}
    done_ag = {k: g for k, g in old_ag.groupby(["sub", "ses", "part", "arm"])} if len(old_ag) else {}
    rows_ps, rows_ag, n_new, n_reuse = [], [], 0, 0
    for sub, ses in C.all_sessions():
        for part in C.parts_for(sub):
            if not C.geom_available(sub, ses, part):
                continue
            fits = {a: C.fit_folder(sub, ses, part, a, "bayes") for a in C.BAYES_ARMS}
            fits = {a: f for a, f in fits.items() if C.fit_ok(f)}
            if not fits:
                continue
            geom = None
            a8 = None
            a8_mt = C.fit_mtime(fits["A8_all"]) if "A8_all" in fits else -1
            for arm, fdir in fits.items():
                mt = C.fit_mtime(fdir)
                key = (sub, ses, part, arm)
                g1 = done_ps.get(key)
                g2 = done_ag.get(key)
                ok1 = g1 is not None and len(g1) == len(C.REGION_NAMES) and (g1.fit_mtime == mt).all()
                need_ag = arm != "A8_all" and a8_mt > 0
                ok2 = (not need_ag) or (g2 is not None and (g2.fit_mtime == mt).all() and (g2.a8_mtime == a8_mt).all())
                if ok1 and ok2:
                    rows_ps.extend(g1.to_dict("records"))
                    if g2 is not None and need_ag:
                        rows_ag.extend(g2.to_dict("records"))
                    n_reuse += 1
                    continue
                if geom is None:
                    geom = C.get_geom(sub, ses, part)
                idx = geom.region_idx()
                if a8 is None and a8_mt > 0:
                    a8 = {p: _load(fits["A8_all"], STEMS[p][0]).astype(np.float64) for p in C.PARAM_KEYS}
                    a8["rho"] = a8["rho"] / C.RHO_SCALE
                mean, sd = {}, {}
                for p in C.PARAM_KEYS:
                    mean[p] = _load(fdir, STEMS[p][0]).astype(np.float64)
                    if p == "rho":
                        mean[p] = mean[p] / C.RHO_SCALE
                    if STEMS[p][1]:
                        sd[p] = _load(fdir, STEMS[p][1]).astype(np.float64)
                        if p == "rho":
                            sd[p] = sd[p] / C.RHO_SCALE
                for r in C.REGION_NAMES:
                    ii = idx[r]
                    row = dict(sub=sub, ses=ses, part=part, arm=arm, region=r, n_vox=len(ii), fit_mtime=mt)
                    for p in C.PARAM_KEYS:
                        m = mean[p][ii]
                        row[f"absdev_{p}"] = C.nanmed(np.abs(m - pp[p]["mean"]) / pp[p]["sd"])
                        if p in sd:
                            s = sd[p][ii]
                            row[f"sdratio_{p}"] = C.nanmed(s / pp[p]["sd"])
                            row[f"sdratio_robust_{p}"] = C.nanmed(s / pp[p]["sd_robust"])
                        else:
                            row[f"sdratio_{p}"] = np.nan
                            row[f"sdratio_robust_{p}"] = np.nan
                    rows_ps.append(row)
                    if need_ag:
                        for p in C.PARAM_KEYS:
                            x, y = mean[p][ii], a8[p][ii]
                            ok = np.isfinite(x) & np.isfinite(y)
                            x, y = x[ok], y[ok]
                            rr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 10 and x.std() > 0 and y.std() > 0 else np.nan
                            pos = y > 0
                            rows_ag.append(dict(sub=sub, ses=ses, part=part, arm=arm, region=r, param=p, n_vox=len(x), r=rr,
                                                madrel=C.nanmed(np.abs(x[pos] - y[pos]) / y[pos]),
                                                fit_mtime=mt, a8_mtime=a8_mt))
                n_new += 1
    if not rows_ps:
        C.note("step 3b: no Bayes fits found")
        return None
    ps = pd.DataFrame(rows_ps)
    ps.to_csv(f_ps, index=False, float_format="%.6g")
    if rows_ag:
        pd.DataFrame(rows_ag).to_csv(f_ag, index=False, float_format="%.6g")
    print(f"step 3b: prior shrinkage and A8 agreement: {n_new} fits computed, {n_reuse} reused, {time.time() - t0:.0f}s; "
          f"prior (k_io, rho, V, v_i) mean = " + ", ".join(f"{pp[p]['mean']:.4g}" for p in C.PARAM_KEYS) + " ; SD = "
          + ", ".join(f"{pp[p]['sd']:.4g}" for p in C.PARAM_KEYS))
    return ps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    run(**vars(ap.parse_args()))
