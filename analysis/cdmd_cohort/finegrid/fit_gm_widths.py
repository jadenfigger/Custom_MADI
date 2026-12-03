"""muGUIDE uncertainty and ambiguity (Jallais & Palombo 2024, eLife 13:RP101069, Sec. 4.2.4) for every grey-matter
voxel, 2x rho/V library.

Same posterior as fit_gm_cohort.py (prepare_bayes_candidates, v_i 0.40-0.99, no free water, quadrature prior, Gaussian
likelihood, sigma_m = 0.010934, fixed S0) for the 14 part-real ses-01 sessions x 7 protocols (98 jobs), all voxels of
the five GM regions. Per voxel, the marginal posterior of each parameter is binned onto the library grid (k_io: its 51
values, midpoint cells closed at 0 and 130 s^-1; rho and V: the 127-point log grids, cells of +-half a log step; realised
rho and V lie < 0.005 decades from their nominal value, well inside a cell). The mass is spread evenly over each cell,
so the CDF is piecewise linear and the quantiles are interpolated within cells (no snapping to grid values).

Coordinates: k_io linear; rho and V log10. muGUIDE measures in the coordinate in which its priors are uniform; here
the prior is uniform in physical (k_io, rho, V) on 0.40 <= rho V <= 0.99, which makes the rho and V marginals ~ 1/x,
i.e. uniform in log10, so log10 is the matching coordinate (on a linear rho axis the prior itself would score ~17%).
Prior range = the span of the grid cells holding prior mass (k_io 0-130 s^-1, rho ~3.0 and V ~3.4 decades).
  uncertainty (unc_*) : posterior interquartile range (25-75%) / prior range (a posterior equal to the prior: ~0.5)
  ambiguity (amb_*)   : posterior FWHM / prior range. FWHM of the marginal density in the same coordinate, through the
                        cell centres: distance between the outermost points where the density is at least half its
                        maximum (linearly interpolated), so a second peak above half maximum widens it and the
                        library's discretisation dips (between the crossings) do not; it stops at the prior range when
                        the density there is above half maximum (fwhm_trunc_* flags this). A flat posterior: ~1.
  wr90 (wr90_*)       : 5-95% interval / the prior's 5-95% interval (the earlier width ratio), for reference
  relsd               : posterior SD / mean, recomputed as a check against fits/ (fit_gm_cohort.py)
muGUIDE reports these only for voxels whose posterior is not degenerate (two-Gaussian test); that test is not applied
here (the library's discretisation dips would make peak counting unreliable), so every voxel is kept.

Output per job: finegrid/widths/<sub>_ses-01_<arm>.npz (ras_idx, region, unc_*, amb_*, fwhm_trunc_*, wr90_*, relsd_*).
--aggregate writes pi_update/unc_amb_region_medians_rhoV2x.csv (per sub x arm x region: median over voxels).
Run from the repo root:
  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/fit_gm_widths.py [--worker i --nworkers n] [--limit k]
  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/fit_gm_widths.py --aggregate
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_gm_cohort as F  # noqa: E402  (posterior_width, prior_explainer, common, madi on the path)

PW, C = F.PW, F.C
OUT = HERE / "widths"
PARAMS = ("kio", "rho", "V")
LOG_GRID = {"rho": (4.0, 7.0), "V": (np.log10(0.01), np.log10(200.0))}   # log10 ends of the nominal grids (cells/uL, pL)
N_LOG = 127


def jobs():
    return [(f"sub-{n:03d}", "ses-01", a) for n in range(1, C.N_REAL + 1) for a in F.ARMS]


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


def run_job(lib, meta, sub, ses, arm, cache):
    out = OUT / f"{sub}_{ses}_{arm}.npz"
    if out.is_file():
        return None
    t0 = time.time()
    reg = C.get_geom(sub, ses, "real").region_idx()
    ras = np.concatenate([reg[r] for r in F.GM])
    region = np.concatenate([np.full(len(reg[r]), i, np.int8) for i, r in enumerate(F.GM)])
    measured, fit_triples, mask_idx, shape, mask_path = PW.load_arm(sub, arm, meta["b_values"], ses=ses)
    key = tuple(map(tuple, fit_triples))
    if key not in cache:
        L, kios, rhos, Vs, q = F.prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        x = dict(kio=np.asarray(kios, float), rho=np.asarray(rhos, float), V=np.asarray(Vs, float))
        grids = {p: Grid(p, x[p]) for p in PARAMS}
        off = np.cumsum([0] + [grids[p].n for p in PARAMS])
        cols = np.concatenate([grids[p].idx + off[i] for i, p in enumerate(PARAMS)])
        rows_ = np.tile(np.arange(len(q)), len(PARAMS))
        M = sparse.csr_matrix((np.ones(len(cols)), (rows_, cols)), shape=(len(q), off[-1]))
        q = np.asarray(q, float)
        qm = np.asarray(q[None, :] @ M)
        prior_w, prior_range, prior_iqr = {}, {}, {}
        for i, p in enumerate(PARAMS):
            qb = qm[:, off[i]:off[i + 1]]
            prior_w[p] = np.subtract(*quantiles(qb, grids[p].edges, (0.95, 0.05)))[0]
            occ = np.flatnonzero(qb[0] > 0)
            prior_range[p] = grids[p].edges[occ[-1] + 1] - grids[p].edges[occ[0]]
            prior_iqr[p] = np.subtract(*quantiles(qb, grids[p].edges, (0.75, 0.25)))[0] / prior_range[p]
        print("  prior range (k_io s^-1; rho, V decades): " + ", ".join(f"{p} {prior_range[p]:.3f}" for p in PARAMS)
              + " | prior IQR / range: " + ", ".join(f"{p} {prior_iqr[p]:.3f}" for p in PARAMS), flush=True)
        P = np.c_[x["kio"], x["rho"], x["V"]]
        cache[key] = (np.asarray(L, float), q, grids, off, M, prior_w, prior_range, P)
    L, q, grids, off, M, prior_w, prior_range, P = cache[key]
    rows = PW.PE.native_rows(mask_path, mask_idx, shape, ras)
    assert (rows >= 0).all(), f"{sub} {ses}: GM voxel outside the fit mask"
    m = np.asarray(measured, float)[rows]
    n = len(rows)
    res = {f"{k}_{p}": np.empty(n, np.float32) for k in ("unc", "amb", "wr90", "relsd") for p in PARAMS}
    res.update({f"fwhm_trunc_{p}": np.empty(n, bool) for p in PARAMS})
    for s in range(0, n, F.CHUNK):
        W = PW.PE.posterior(m[s:s + F.CHUNK], L, q)
        B = np.asarray(W @ M)                                   # marginals binned on the grids
        mu, m2 = W @ P, W @ P ** 2
        sd = np.sqrt(np.clip(m2 - mu ** 2, 0, None))
        for i, p in enumerate(PARAMS):
            b = B[:, off[i]:off[i + 1]]
            q95, q75, q25, q05 = quantiles(b, grids[p].edges, (0.95, 0.75, 0.25, 0.05))
            res[f"unc_{p}"][s:s + F.CHUNK] = (q75 - q25) / prior_range[p]
            res[f"wr90_{p}"][s:s + F.CHUNK] = (q95 - q05) / prior_w[p]
            w, t = fwhm(b, grids[p])
            res[f"amb_{p}"][s:s + F.CHUNK] = w / prior_range[p]
            res[f"fwhm_trunc_{p}"][s:s + F.CHUNK] = t
            pos = mu[:, i] > 1e-6
            res[f"relsd_{p}"][s:s + F.CHUNK] = np.where(pos, sd[:, i] / np.where(pos, mu[:, i], 1), np.nan)
    np.savez_compressed(out, ras_idx=ras, region=region, **res)
    return time.time() - t0, n


def aggregate():
    import pandas as pd
    rows = []
    for sub, ses, arm in jobs():
        z = np.load(OUT / f"{sub}_{ses}_{arm}.npz")
        for i, r in enumerate(F.GM):
            s = z["region"] == i
            row = dict(sub=sub, arm=arm, region=r, n_vox=int(s.sum()))
            for p in PARAMS:
                for k in ("unc", "amb", "wr90", "relsd"):
                    v = z[f"{k}_{p}"][s].astype(float)
                    row[f"{k}_{p}"] = float(np.median(v[np.isfinite(v)]))
                row[f"fwhm_trunc_frac_{p}"] = float(z[f"fwhm_trunc_{p}"][s].mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    path = C.COHORT_DIR / "pi_update" / "unc_amb_region_medians_rhoV2x.csv"
    df.to_csv(path, index=False, float_format="%.6g")
    print("wrote", path, len(df), "rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="run at most this many jobs (timing test)")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        return aggregate()
    OUT.mkdir(exist_ok=True)
    mine = jobs()[a.worker::a.nworkers]
    todo = [j for j in mine if not (OUT / f"{j[0]}_{j[1]}_{j[2]}.npz").is_file()][:a.limit]
    print(f"worker {a.worker}/{a.nworkers}: {len(todo)} of {len(mine)} jobs to do", flush=True)
    if not todo:
        return
    lib, meta = F.load_library(str(F.LIB)), F.load_library_meta(str(F.LIB))
    cache = {}
    for i, (sub, ses, arm) in enumerate(todo, 1):
        r = run_job(lib, meta, sub, ses, arm, cache)
        if r:
            print(f"  [{a.worker}] {i}/{len(todo)} {sub} {ses} {arm}: {r[1]} voxels, {r[0]:.0f} s", flush=True)


if __name__ == "__main__":
    main()
