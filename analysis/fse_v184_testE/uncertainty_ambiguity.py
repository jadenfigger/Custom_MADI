"""muGUIDE uncertainty and ambiguity (Jallais & Palombo 2024, eLife 13:RP101069, Sec. 4.2.4) for every voxel of the
FSE-DWI (v184 testE) Bayes fits.  Grid / quantiles / fwhm and the unc / amb / wr90 / relsd / fwhm_trunc logic are copied
verbatim from analysis/cdmd_cohort/finegrid/fit_gm_widths.py (definitions in its docstring):
  uncertainty (unc_*) = posterior interquartile range / prior range;  ambiguity (amb_*) = posterior FWHM / prior range;
  coordinates k_io linear, rho and V log10 (127-point log grids); prior range = span of the grid cells holding prior mass.

The posterior is the one of scripts/fit_data.py --method bayes --device cpu: the same loader
(fit_data.load_dwi_and_average, same arguments as the --fit path), madi.fitters.prepare_bayes_candidates (vi 0.40-0.99,
no free water, fixed S0, linear residual) and, as in madi.fitters.bayes_fit / _bayes_posterior,
    resid = max(|m|^2 + |l|^2 - 2 m.l, 0),  log w = log q - resid / (2 sigma_m^2),  subtract the row max, normalise.
sigma_m is read from <arm>_sigma.json (the value the Bayes fit was run with, also checked against the fit's sidecar).
The posterior means / SDs / n_eff are checked against <arm>_bayes/{kio,rho,V}_{mean,std}.nii.gz and n_eff.nii.gz.

Writes into <arm>_bayes/: unc_{kio,rho,V}, amb_{kio,rho,V}, relsd_{kio,rho,V}, fwhm_trunc_{kio,rho,V} (uint8) and
n_eff_recomputed (the fit's own n_eff.nii.gz is left untouched); and fits/uncertainty_ambiguity_summary.json.
Run from the repo root:  PYTHONUTF8=1 python analysis/fse_v184_testE/uncertainty_ambiguity.py [--arms D15 D40 all]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))
import fit_data as FD  # noqa: E402  (loader functions; main() is not run)
import run_fits as RF  # noqa: E402  (paths, arm definitions)
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

PARAMS = ("kio", "rho", "V")
LOG_GRID = {"rho": (4.0, 7.0), "V": (np.log10(0.01), np.log10(200.0))}   # log10 ends of the nominal grids (cells/uL, pL)
N_LOG = 127
CHUNK = 200
TOL = 1e-4


# ---- verbatim from analysis/cdmd_cohort/finegrid/fit_gm_widths.py -------------------------------------------------

class Grid:
    """Bins of one parameter in its coordinate (k_io linear, rho/V log10): entry -> bin index, edges, centres."""

    def __init__(self, name, x):
        if name == "kio":
            nodes = np.unique(x)
            self.edges = np.r_[nodes[0], 0.5 * (nodes[1:] + nodes[:-1]), nodes[-1]]
            self.idx = np.searchsorted(nodes, x)
            self.centre = nodes
        else:
            lo, hi = LOG_GRID[name]
            step = (hi - lo) / (N_LOG - 1)
            self.idx = np.rint((np.log10(x) - lo) / step).astype(int)
            assert self.idx.min() >= 0 and self.idx.max() < N_LOG
            self.edges = lo + step * (np.arange(N_LOG + 1) - 0.5)
            self.centre = lo + step * np.arange(N_LOG)
        self.n = len(self.edges) - 1
        self.width = np.diff(self.edges)


def quantiles(mass, edges, qs):
    """Rows of `mass` (n, bins) spread evenly over their cells: interpolated quantiles in the edges' coordinate."""
    cdf = np.concatenate([np.zeros((mass.shape[0], 1)), np.cumsum(mass, 1)], 1)
    cdf /= cdf[:, -1:]
    out = []
    for q in qs:
        j = np.clip((cdf < q).sum(1), 1, cdf.shape[1] - 1)     # cdf[j-1] < q <= cdf[j]
        r = np.arange(len(j))
        c0, c1 = cdf[r, j - 1], cdf[r, j]
        f = np.where(c1 > c0, (q - c0) / np.where(c1 > c0, c1 - c0, 1), 0.0)
        out.append(edges[j - 1] + f * (edges[j] - edges[j - 1]))
    return out


def fwhm(mass, g):
    """Outermost half-maximum span of the density (per unit of the coordinate) through the cell centres;
    (width, truncated) in the coordinate's units."""
    d = mass / g.width
    h = 0.5 * d.max(1, keepdims=True)
    above = d >= h
    i0 = above.argmax(1)
    i1 = d.shape[1] - 1 - above[:, ::-1].argmax(1)
    r = np.arange(len(d))
    c = g.centre

    def cross(i, j):     # crossing between centres i (below half max) and j (above)
        di, dj = d[r, i], d[r, j]
        f = (h[:, 0] - di) / np.where(dj != di, dj - di, 1)
        return c[i] + f * (c[j] - c[i])
    left = np.where(i0 > 0, cross(np.maximum(i0 - 1, 0), i0), g.edges[0])
    right = np.where(i1 < d.shape[1] - 1, cross(np.minimum(i1 + 1, d.shape[1] - 1), i1), g.edges[-1])
    return right - left, (i0 == 0) | (i1 == d.shape[1] - 1)

# -------------------------------------------------------------------------------------------------------------------


def load_measured(arm):
    """Measured S/S0 exactly as fit_data.py --fit does for the arm (no Rician correction, prescanner_averaged)."""
    lib = load_library(str(REPO / RF.LIB))
    meta = load_library_meta(str(REPO / RF.LIB))
    specs = sorted((FD.parse_input(s) for s in RF.input_specs(arm)), key=lambda x: x[1])
    specs = [(d, D, str(REPO / p), str(REPO / b), v) for d, D, p, b, v in specs]
    measured, fit_triples, affine, mask_idx, shape, extras, sigma_used = FD.load_dwi_and_average(
        specs, str(RF.P / "brain_mask.nii.gz"), lib_b_values=meta["b_values"], default_small_delta=None,
        rician_correct=False, noise_sigma=None, avg_s0=False, return_raw=False, return_metadata=True,
        direction_scheme="prescanner_averaged", z_slice=None)
    return lib, meta, measured, fit_triples, affine, mask_idx, shape


def posterior(m, L, q, sigma_m):
    """Posterior weights as in madi.fitters.bayes_fit (fixed S0, linear residual) -> _bayes_posterior."""
    l2 = np.sum(L ** 2, axis=1, keepdims=True).T
    m2 = np.sum(m ** 2, axis=1, keepdims=True)
    resid = np.maximum(m2 + l2 - 2.0 * m @ L.T, 0.0)
    log_w = np.log(q)[None, :] - resid / (2.0 * sigma_m ** 2)
    row_max = np.max(log_w, axis=1, keepdims=True)
    invalid = ~np.isfinite(row_max)
    log_w = log_w - np.where(invalid, 0.0, row_max)
    w = np.where(invalid, 0.0, np.exp(log_w))
    w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-300)
    return w


def load_map(path, mask_idx):
    return np.asarray(nib.load(str(path)).dataobj)[mask_idx].astype(np.float64)


def build_prior(lib, meta, fit_triples):
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    x = dict(kio=np.asarray(kios, float), rho=np.asarray(rhos, float), V=np.asarray(Vs, float))
    grids = {p: Grid(p, x[p]) for p in PARAMS}
    off = np.cumsum([0] + [grids[p].n for p in PARAMS])
    cols = np.concatenate([grids[p].idx + off[i] for i, p in enumerate(PARAMS)])
    q = np.asarray(q, float)
    M = sparse.csr_matrix((np.ones(len(cols)), (np.tile(np.arange(len(q)), len(PARAMS)), cols)),
                          shape=(len(q), off[-1]))
    qm = np.asarray(q[None, :] @ M)
    prior_w, prior_range, prior_iqr = {}, {}, {}
    for i, p in enumerate(PARAMS):
        qb = qm[:, off[i]:off[i + 1]]
        prior_w[p] = np.subtract(*quantiles(qb, grids[p].edges, (0.95, 0.05)))[0]
        occ = np.flatnonzero(qb[0] > 0)
        prior_range[p] = grids[p].edges[occ[-1] + 1] - grids[p].edges[occ[0]]
        prior_iqr[p] = np.subtract(*quantiles(qb, grids[p].edges, (0.75, 0.25)))[0] / prior_range[p]
    P = np.c_[x["kio"], x["rho"], x["V"]]
    return dict(L=np.asarray(L, float), q=q, grids=grids, off=off, M=M, prior_w=prior_w,
                prior_range=prior_range, prior_iqr=prior_iqr, P=P)


def run_arm(arm, ref=None):
    out_dir = RF.O / f"{arm}_bayes"
    sig = json.loads((RF.O / f"{arm}_sigma.json").read_text(encoding="utf-8"))
    sigma_m = float(sig["sigma_m"])
    side = json.loads((out_dir / f"{arm}_bayes.json").read_text(encoding="utf-8"))
    sidecar_sigma = side["fit_configuration"]["method_options"]["sigma_m"]
    assert abs(sidecar_sigma - sigma_m) < 1e-12, (sidecar_sigma, sigma_m)

    lib, meta, measured, fit_triples, affine, mask_idx, shape = load_measured(arm)
    pr = build_prior(lib, meta, fit_triples)
    assert [list(map(float, t)) for t in fit_triples] == [list(map(float, t)) for t in sig["fit_triples_delta_Delta_b"]]
    L, q, grids, off, M, P = pr["L"], pr["q"], pr["grids"], pr["off"], pr["M"], pr["P"]
    prior_range = pr["prior_range"]
    n = measured.shape[0]
    m = np.asarray(measured, float)

    res = {f"{k}_{p}": np.empty(n) for k in ("unc", "amb", "wr90", "relsd") for p in PARAMS}
    res.update({f"fwhm_trunc_{p}": np.empty(n, bool) for p in PARAMS})
    mean, sd, neff = np.empty((n, 3)), np.empty((n, 3)), np.empty(n)
    for s in range(0, n, CHUNK):
        W = posterior(m[s:s + CHUNK], L, q, sigma_m)
        sl = slice(s, s + CHUNK)
        mu, m2 = W @ P, W @ P ** 2
        sdc = np.sqrt(np.maximum(m2 - mu ** 2, 0.0))
        mean[sl], sd[sl] = mu, sdc
        neff[sl] = 1.0 / np.maximum(np.sum(W ** 2, axis=1), 1e-300)
        B = np.asarray(W @ M)                                   # marginals binned on the grids
        for i, p in enumerate(PARAMS):
            b = B[:, off[i]:off[i + 1]]
            q95, q75, q25, q05 = quantiles(b, grids[p].edges, (0.95, 0.75, 0.25, 0.05))
            res[f"unc_{p}"][sl] = (q75 - q25) / prior_range[p]
            res[f"wr90_{p}"][sl] = (q95 - q05) / pr["prior_w"][p]
            w, t = fwhm(b, grids[p])
            res[f"amb_{p}"][sl] = w / prior_range[p]
            res[f"fwhm_trunc_{p}"][sl] = t
            pos = mu[:, i] > 1e-6
            res[f"relsd_{p}"][sl] = np.where(pos, sdc[:, i] / np.where(pos, mu[:, i], 1), np.nan)

    # ---- verification against the fit_data.py Bayes maps ----
    ver = {}
    for i, p in enumerate(PARAMS):
        for kind, arr in (("mean", mean[:, i]), ("std", sd[:, i])):
            saved = load_map(out_dir / f"{p}_{kind}.nii.gz", mask_idx)
            # saved maps are float32: compare with a float32-rounded copy of ours and a floor on tiny values
            rel = np.abs(arr - saved) / np.maximum(np.abs(saved), 1e-12)
            ver[f"{p}_{kind}"] = float(rel.max())
    saved_neff = load_map(out_dir / "n_eff.nii.gz", mask_idx)
    ver["n_eff"] = float((np.abs(neff - saved_neff) / np.maximum(np.abs(saved_neff), 1e-12)).max())
    print(f"[{arm}] sigma_m {sigma_m:g}; verification max rel diff over mask ({n} voxels): "
          + ", ".join(f"{k} {v:.2e}" for k, v in ver.items()), flush=True)
    ok = all(ver[f"{p}_mean"] < TOL for p in PARAMS) and all(ver[f"{p}_std"] < TOL for p in PARAMS)
    if not ok:
        print(f"[{arm}] VERIFICATION FAILED (tolerance {TOL}); not writing maps", flush=True)
        return dict(arm=arm, verification=ver, ok=False)

    for k in ("unc", "amb", "relsd"):
        for p in PARAMS:
            FD.save_map(res[f"{k}_{p}"], mask_idx, shape, affine, str(out_dir / f"{k}_{p}.nii.gz"))
    for p in PARAMS:
        FD.save_map(res[f"fwhm_trunc_{p}"], mask_idx, shape, affine, str(out_dir / f"fwhm_trunc_{p}.nii.gz"),
                    dtype=np.uint8)
    FD.save_map(neff, mask_idx, shape, affine, str(out_dir / "n_eff_recomputed.nii.gz"))

    prior_txt = (" | ".join(f"{p}: range {prior_range[p]:.4f}, IQR/range {pr['prior_iqr'][p]:.4f}" for p in PARAMS))
    print(f"[{arm}] prior range (k_io s^-1; rho, V decades) and prior IQR/range: {prior_txt}", flush=True)
    ident = None
    if ref is not None:
        ident = bool(len(ref["q"]) == len(q) and np.array_equal(ref["P"], P) and np.array_equal(ref["q"], q))
        print(f"[{arm}] candidate set (kio, rho, V, q) identical to first arm: {ident}", flush=True)
    return dict(arm=arm, ok=True, sigma_m=sigma_m, n_voxels=int(n), n_candidates=int(len(q)), verification=ver,
                prior_range={p: float(prior_range[p]) for p in PARAMS},
                prior_iqr_over_range={p: float(pr["prior_iqr"][p]) for p in PARAMS},
                candidate_set_identical_to_first_arm=ident,
                median_n_eff=float(np.median(neff)),
                fwhm_trunc_fraction={p: float(res[f"fwhm_trunc_{p}"].mean()) for p in PARAMS},
                _prior=dict(q=q, P=P))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(RF.ARMS))
    RF.add_root_arg(ap)
    a = ap.parse_args()
    RF.set_root(a.out_root)
    summary, ref = {}, None
    for arm in a.arms:
        r = run_arm(arm, ref)
        if not r["ok"]:
            sys.exit(f"verification failed for {arm}")
        if ref is None:
            ref = r["_prior"]
        r.pop("_prior")
        summary[arm] = r
    (RF.O / "uncertainty_ambiguity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
