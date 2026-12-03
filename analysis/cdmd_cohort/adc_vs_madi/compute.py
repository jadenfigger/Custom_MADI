"""Exploration (after the ISMRM submission): a plain ADC posterior next to MADI's, sub-002 ses-01, part-real.

ADC model: S/S0 = exp(-b ADC) on the shells of a single-Δ protocol (the measured signal is already divided by S0,
S0 fixed, as in the MADI fits). Flat prior on ADC over 0-3 µm²/ms (3 ≈ free water at 37 °C), Gaussian likelihood with
the MADI sigma_m = 0.010934, evaluated on a 6000-cell grid. Only the four single-Δ protocols: with two Δs a single
exponential in b has no Δ dependence, so a mixed protocol would mix two different ADCs.
MADI: the abstract's posterior (2x rho/V library, v_i 0.40-0.99, no free water, quadrature prior, fixed S0), seven
protocols.

Per voxel of one axial slice (the RAS slice with the most cortical-GM voxels; display mask common.Geom.tissue_show,
i.e. inclusion mask minus CSF/ventricles): MAP (the grid cell / library entry with the highest posterior), posterior
mean, and the muGUIDE uncertainty (IQR / prior range) and ambiguity (FWHM / prior range), computed exactly as in
finegrid/fit_gm_widths.py (k_io linear; rho and V in log10; ADC linear).
Also the ADC posterior of the region-averaged cortex and putamen signals and of Fig. 2's single cortical voxel
(same selection as make_abstract_v3_figures.voxel_posteriors), for the PDF figure.

Writes adc_vs_madi/cache/slice_<arm>.npz and cache/adc_pdfs.npz. Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/adc_vs_madi/compute.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "finegrid"))
import fit_gm_widths as FW  # noqa: E402  (fit_gm_cohort, posterior_width, prior_explainer, common, madi on the path)

F, PW, C = FW.F, FW.PW, FW.C
PE = PW.PE
SUB, SES = "sub-002", "ses-01"
CACHE = HERE / "cache"
SINGLE = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all"]
ADC_MAX, N_ADC = 3.0, 6000                     # µm²/ms
ADC_EDGES = np.linspace(0, ADC_MAX, N_ADC + 1)
ADC = SimpleNamespace(edges=ADC_EDGES, centre=0.5 * (ADC_EDGES[1:] + ADC_EDGES[:-1]), width=np.diff(ADC_EDGES))


def pick_slice(geom):
    """Axial (RAS axis 2) slice with the most cortical-GM voxels; returns z and the slice's display voxels (flat RAS)."""
    cx = np.unravel_index(geom.region_idx()["cortical_GM"], geom.shape)
    z = int(np.bincount(cx[2], minlength=geom.shape[2]).argmax())
    sel = np.zeros(geom.shape, bool)
    sel[:, :, z] = geom.tissue_show[:, :, z]
    return z, np.flatnonzero(sel.ravel())


def adc_posterior(m, b):
    """Posterior mass of ADC on the grid cells, per row of m (n, n_b); b in s/mm²."""
    S = np.exp(-np.outer(ADC.centre * 1e-3, b))                      # (cells, n_b)
    sse = (m ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None, :] - 2 * m @ S.T
    lw = -np.clip(sse, 0, None) / (2 * PE.SIGMA_M ** 2)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(1, keepdims=True)


def adc_summary(w):
    q75, q25 = FW.quantiles(w, ADC.edges, (0.75, 0.25))
    amb, trunc = FW.fwhm(w, ADC)
    return dict(map=ADC.centre[w.argmax(1)], mean=w @ ADC.centre, unc=(q75 - q25) / ADC_MAX, amb=amb / ADC_MAX,
                amb_trunc=trunc)


def madi_setup(lib, meta, fit_triples):
    """Candidates, prior, per-parameter grids and the entry -> bin matrix (as in fit_gm_widths.run_job)."""
    L, kios, rhos, Vs, q = F.prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    x = dict(kio=np.asarray(kios, float), rho=np.asarray(rhos, float), V=np.asarray(Vs, float))
    grids = {p: FW.Grid(p, x[p]) for p in FW.PARAMS}
    off = np.cumsum([0] + [grids[p].n for p in FW.PARAMS])
    cols = np.concatenate([grids[p].idx + off[i] for i, p in enumerate(FW.PARAMS)])
    rows = np.tile(np.arange(len(q)), len(FW.PARAMS))
    M = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(q), off[-1]))
    q = np.asarray(q, float)
    qm = np.asarray(q[None, :] @ M)
    prange = {}
    for i, p in enumerate(FW.PARAMS):
        occ = np.flatnonzero(qm[0, off[i]:off[i + 1]] > 0)
        prange[p] = grids[p].edges[occ[-1] + 1] - grids[p].edges[occ[0]]
    return np.asarray(L, float), q, grids, off, M, prange, np.c_[x["kio"], x["rho"], x["V"]]


def madi_slice(m, setup):
    L, q, grids, off, M, prange, P = setup
    n = len(m)
    res = {f"{k}_{p}": np.empty(n) for k in ("map", "mean", "unc", "amb") for p in FW.PARAMS}
    res.update({f"amb_trunc_{p}": np.empty(n, bool) for p in FW.PARAMS})
    for s in range(0, n, F.CHUNK):
        sl = slice(s, s + F.CHUNK)
        W = PE.posterior(m[sl], L, q)
        B = np.asarray(W @ M)
        imax, mu = W.argmax(1), W @ P
        for i, p in enumerate(FW.PARAMS):
            b = B[:, off[i]:off[i + 1]]
            q75, q25 = FW.quantiles(b, grids[p].edges, (0.75, 0.25))
            w, t = FW.fwhm(b, grids[p])
            res[f"map_{p}"][sl], res[f"mean_{p}"][sl] = P[imax, i], mu[:, i]
            res[f"unc_{p}"][sl], res[f"amb_{p}"][sl], res[f"amb_trunc_{p}"][sl] = (q75 - q25) / prange[p], \
                w / prange[p], t
    return res


def main():
    CACHE.mkdir(exist_ok=True)
    from madi.library import load_library, load_library_meta
    lib, meta = load_library(str(F.LIB)), load_library_meta(str(F.LIB))
    geom = C.get_geom(SUB, SES, "real")
    z, ras = pick_slice(geom)
    reg = geom.region_idx()
    print(f"slice z = {z}: {len(ras)} display voxels", flush=True)

    # Fig. 2's single cortical voxel (closest nine-shell signal to the region's voxelwise median)
    m9, _ft, mi, sh, mp = PW.load_arm(SUB, "A8_all", meta["b_values"])
    r9 = PE.native_rows(mp, mi, sh, reg["cortical_GM"])
    iv = int(np.argmin(np.linalg.norm(m9[r9] - np.median(m9[r9], axis=0), axis=1)))
    vox = reg["cortical_GM"][iv:iv + 1]
    print(f"Fig. 2 voxel: RAS flat index {int(vox[0])}", flush=True)

    pdfs = {}
    for arm in F.ARMS:
        t0 = time.time()
        measured, ft, mask_idx, shape, mask_path = PW.load_arm(SUB, arm, meta["b_values"])
        rows = PE.native_rows(mask_path, mask_idx, shape, ras)
        assert (rows >= 0).all()
        m = measured[rows]
        out = dict(ras_idx=ras, z=z, shape=np.array(geom.shape), b=np.array([t[2] for t in ft]),
                   delta=np.array([t[1] for t in ft]))
        out.update({f"madi_{k}": v for k, v in madi_slice(m, madi_setup(lib, meta, ft)).items()})
        if arm in SINGLE:
            b = out["b"]
            assert len(set(out["delta"])) == 1
            parts = [adc_summary(adc_posterior(m[s:s + 1000], b)) for s in range(0, len(m), 1000)]
            out.update({f"adc_{k}": np.concatenate([p[k] for p in parts]) for k in parts[0]})
            for name, idx in (("cortex", reg["cortical_GM"]), ("putamen", reg["putamen"]), ("voxel", vox)):
                r = PE.native_rows(mask_path, mask_idx, shape, idx)
                mm = measured[r[r >= 0]].mean(0, keepdims=True)
                w = adc_posterior(mm, b)[0]
                fit = np.exp(-b * ADC.centre[w.argmax()] * 1e-3)
                pdfs[f"{arm}|{name}"] = w
                pdfs[f"{arm}|{name}|rms_over_sigma"] = np.sqrt(np.mean((mm[0] - fit) ** 2)) / PE.SIGMA_M
                s = adc_summary(w[None])
                print(f"  ADC {arm} {name}: MAP {s['map'][0]:.4f} µm²/ms, IQR/range {s['unc'][0]:.2e}, "
                      f"fit RMS / sigma_m {pdfs[f'{arm}|{name}|rms_over_sigma']:.1f}", flush=True)
        np.savez_compressed(CACHE / f"slice_{arm}.npz", **out)
        print(f"{arm}: shells {sorted(set(out['b'].round()))}, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(CACHE / "adc_pdfs.npz", edges=ADC.edges, **pdfs)


if __name__ == "__main__":
    main()
