"""Establish the data contract of the two protocol dictionaries (read-only).

Outputs: results/data_contract.json, results/input_manifest.json
"""
from __future__ import annotations

import json
import platform
import subprocess
import time

import numpy as np
import scipy

import common as c


def kio_cell_width(k):
    """Piecewise quadrature width of the k grid (1 s^-1 to 30, then 5; half cells at ends)."""
    g = np.asarray(k, float)
    edges = np.r_[g[0], (g[1:] + g[:-1]) / 2, g[-1]]
    return np.diff(edges)


def describe(path):
    z = np.load(path)
    free = z["is_free_water"]
    vis = z["vis"]
    cell = ~free
    sup = cell & (vis >= c.VI_MIN) & (vis <= c.VI_MAX)
    vec = z["vectors"]
    D = c.load_dictionary(path)
    rows = np.unique(D.V_nom)
    per_row = np.array([(D.V_nom == v).sum() for v in rows])
    # prior weights: q / (rho V) must depend on k only, times dlogrho dlogV
    wk = kio_cell_width(D.kgrid)
    ratio = D.q / (D.rho_nom[:, None] * D.V_nom[:, None]) / wk[None, :]
    weight_formula_rel_err = float((np.ptp(ratio, 1) / ratio.mean(1)).max())   # factorization in k
    area = ratio[:, 0] / ratio[:, 0].max()
    area_levels = {str(v): int(n) for v, n in zip(*np.unique(area.round(6), return_counts=True))}
    i60 = D.kidx(60)
    info = {
        "path": str(path.relative_to(c.ROOT)),
        "sha256": c.sha256(path),
        "arrays": {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files},
        "n_entries": int(len(free)), "n_free_water": int(free.sum()),
        "n_cellular": int(cell.sum()), "n_supported_cellular": int(sup.sum()),
        "n_cellular_outside_support": int((cell & ~sup).sum()),
        "n_geometries_supported": D.G, "n_k_labels": int(len(D.kgrid)),
        "k_grid_s^-1": D.kgrid.tolist(),
        "k_grid_spacing": "1 s^-1 for 0-30, 5 s^-1 for 30-130",
        "kios_equal_nominal": bool(np.allclose(z["kios"][cell], z["nominal_kios"][cell])),
        "realized_rho_rel_dev_from_nominal_max": float(np.abs(D.rho_real[:, 0] / D.rho_nom - 1).max()),
        "realized_V_rel_dev_from_nominal_max": float(np.abs(D.V_real[:, 0] / D.V_nom - 1).max()),
        "realized_rho_V_constant_within_geometry": bool(np.ptp(D.rho_real, 1).max() == 0 and np.ptp(D.V_real, 1).max() == 0),
        "realized_vi_constant_within_geometry": True,
        "vi_minus_nominal_rhoV_abs_max": float(np.abs(D.vi - D.rho_nom * D.V_nom * 1e-6).max()),
        "vi_minus_realized_rhoV_abs_max": float(np.abs(D.vi - D.rho_real[:, 0] * D.V_real[:, 0] * 1e-6).max()),
        "distinct_realized_vi": int(np.unique(D.vi).size),
        "vi_range_supported": [float(D.vi.min()), float(D.vi.max())],
        "nominal_rho_range_cells_per_uL": [float(D.rho_nom.min()), float(D.rho_nom.max())],
        "nominal_V_range_pL": [float(D.V_nom.min()), float(D.V_nom.max())],
        "nominal_V_rows": int(len(rows)),
        "geometries_per_row": per_row.tolist(),
        "rows_with_single_geometry": int((per_row == 1).sum()),
        "prior_weight_formula": "q = rho_nom * V_nom * A_g * dk, dk = midpoint k-cell width (0.5 at k=0, 1 to 30, 3 at 30, 5 after, 2.5 at 130); "
                                "A_g = dlogrho*dlogV (=0.0172363) or half of it at mask-edge geometries",
        "prior_weight_k_factorization_max_rel_err": weight_formula_rel_err,
        "prior_area_element_levels_relative": area_levels,
        "b0_columns_all_one": bool(np.all(vec[:, [0, 10]] == 1.0)),
        "nan_or_inf": int((~np.isfinite(vec)).sum()),
        "negative_values_supported": int((D.S < 0).sum()),
        "negative_values_by_column": (D.S < 0).sum((0, 1)).tolist(),
        "values_above_one_supported_nonb0": int((np.delete(D.S, [0, 10], axis=2) > 1).sum()),
        "max_supported_nonb0": float(np.delete(D.S, [0, 10], axis=2).max()),
        "increasing_in_b_adjacent_columns": {
            "19ms": int((np.diff(D.S[:, :, 1:10], axis=2) > 0).sum()),
            "49ms": int((np.diff(D.S[:, :, 11:20], axis=2) > 0).sum())},
        "duplicate_signal_rows": int(len(vec) - np.unique(vec, axis=0).shape[0]),
        "median_supported_signal_at_k60": dict(zip(
            [f"{d}/{b}" for d in c.DELTAS for b in c.B_VALUES], np.median(D.S[:, i60], 0).round(5).tolist())),
        "free_water_entry": {"rho": 0, "V": 0, "kio": "NaN", "vector": vec[free][0].tolist(),
                             "weight": float(z["weights"][free][0]),
                             "use_here": "excluded (production GM fits exclude it)"},
    }
    if "interpolated" in z.files:
        it = z["interpolated"]
        info["n_interpolated_entries"] = int(it.sum())
        info["n_interpolated_supported_geometries"] = int(D.interp.sum())
        info["n_original_supported_geometries"] = int((~D.interp).sum())
        bad = np.delete(D.S, [0, 10], axis=2) > 1
        info["geometries_with_values_above_one"] = int(bad.any(axis=(1, 2)).sum())
    return info, D


def mc_and_binterp(D):
    """Monte-Carlo SE at grid columns and b-interpolation sensitivity, from the source library.

    Reads only the 25 grid columns of the two (8,19)/(8,49) pairs.
    """
    vec = c.source_member("vectors")
    var = c.source_member("signal_variance")
    kios = np.asarray(c.source_member("kios"))
    z = np.load(c.LIB_ORIG)
    out = {}
    from scipy.interpolate import PchipInterpolator
    for Delta, pidx in c.SOURCE_PAIR_INDEX.items():
        cols = pidx * 25 + np.arange(25)
        G = np.asarray(vec[:, cols], float)
        SE = np.sqrt(np.asarray(var[:, cols], float) / 40.0)
        # recompute the protocol columns by the documented method and an alternative
        bt = np.array(c.B_VALUES, float)
        prot = z["vectors"][:, [c.col(Delta, b) for b in c.B_VALUES]]
        logok = np.all(G > 1e-6, axis=1)
        rec_log = np.empty((len(G), len(bt)))
        rec_lin = np.empty_like(rec_log)
        for i in range(len(G)):
            rec_lin[i] = PchipInterpolator(c.SOURCE_B_GRID, G[i])(bt)
            if logok[i]:
                rec_log[i] = np.exp(PchipInterpolator(c.SOURCE_B_GRID, np.log(G[i]))(bt))
            else:
                rec_log[i] = rec_lin[i]
        cellular = ~z["is_free_water"]
        rep = np.abs(rec_log - prot)[cellular].max()
        alt = np.abs(rec_lin - rec_log)[cellular]
        se_interp = np.empty((len(G), len(bt)))
        for i in range(len(G)):
            se_interp[i] = np.interp(bt, c.SOURCE_B_GRID, SE[i])
        out[f"{Delta}ms"] = {
            "reconstruction_max_abs_err_vs_stored": float(rep),
            "pchip_log_vs_pchip_linear_abs_diff_median_by_b": dict(zip(map(str, c.B_VALUES), np.median(alt, 0).round(7).tolist())),
            "pchip_log_vs_pchip_linear_abs_diff_p95_by_b": dict(zip(map(str, c.B_VALUES), np.quantile(alt, .95, 0).round(7).tolist())),
            "mc_se_median_by_b_interp": dict(zip(map(str, c.B_VALUES), np.median(se_interp[cellular], 0).round(7).tolist())),
            "mc_se_p95_by_b_interp": dict(zip(map(str, c.B_VALUES), np.quantile(se_interp[cellular], .95, 0).round(7).tolist())),
        }
        np.savez_compressed(c.RESULTS / f"source_aux_{Delta}.npz", grid=G.astype(np.float32),
                            se=SE.astype(np.float32), prot_pchip_lin=rec_lin, se_prot=se_interp,
                            kios=kios)
    return out


def crn_reduction():
    """Paired (common-random-number) vs independent MC SE of neighbour differences.

    Uses ensemble_means_subset (40 ensembles, shared seeds) at the declared pairs
    nearest our timings; (8,19) and (8,49) themselves are not stored per ensemble.
    """
    em = c.source_member("ensemble_means_subset")       # (entry, 40, 200)
    z = np.load(c.LIB_ORIG)
    D = c.load_dictionary(c.LIB_ORIG)
    # map supported (geometry, k) -> original entry index
    ok = (z["vis"] >= c.VI_MIN) & (z["vis"] <= c.VI_MAX) & ~z["is_free_water"]
    idx = np.flatnonzero(ok)
    geo = np.c_[z["nominal_rhos"][ok], z["nominal_Vs"][ok]]
    g, inv = np.unique(geo, axis=0, return_inverse=True)
    order = np.lexsort((z["kios"][ok], inv.ravel()))
    entry = idx[order].reshape(-1, 51)
    rng = np.random.default_rng(20261212)
    pairs = {"(7,25) for (8,19)": 1, "(20,50) for (8,49)": 5}
    res = {}
    rows = np.unique(D.V_nom)
    for tag, p in pairs.items():
        for b in (4000, 6000):
            cidx = p * 25 + int(b / 500)
            ratios_k, ratios_g = [], []
            for _ in range(60):
                gi = rng.integers(D.G)
                # rate neighbour (60 vs 70) at fixed geometry
                a, bb = entry[gi, D.kidx(60)], entry[gi, D.kidx(70)]
                ea, eb = np.asarray(em[a, :, cidx], float), np.asarray(em[bb, :, cidx], float)
                paired = np.std(ea - eb, ddof=1)
                indep = np.sqrt(np.var(ea, ddof=1) + np.var(eb, ddof=1))
                ratios_k.append(paired / indep)
                # packing neighbour in the same row at k=65
                r = np.flatnonzero(D.V_nom == D.V_nom[gi])
                r = r[np.argsort(D.vi[r])]
                pos = int(np.flatnonzero(r == gi)[0])
                h = r[pos + 1] if pos + 1 < len(r) else (r[pos - 1] if pos > 0 else gi)
                if h != gi:
                    a, bb = entry[gi, D.kidx(65)], entry[h, D.kidx(65)]
                    ea, eb = np.asarray(em[a, :, cidx], float), np.asarray(em[bb, :, cidx], float)
                    ratios_g.append(np.std(ea - eb, ddof=1) / np.sqrt(np.var(ea, ddof=1) + np.var(eb, ddof=1)))
            res[f"{tag} b={b}"] = {"rate_neighbour_paired_over_independent_median": float(np.median(ratios_k)),
                                   "packing_neighbour_paired_over_independent_median": float(np.median(ratios_g))}
    return res


def main():
    t0 = time.time()
    c.RESULTS.mkdir(exist_ok=True)
    orig, D = describe(c.LIB_ORIG)
    ref, R = describe(c.LIB_REF)
    sidecar = json.loads((c.LIBDIR / "madi_cdmd_d8_D19-49.json").read_text())
    loo = [dict(Delta=19 if v["pair_index"] == 382 else 49, b=v["b"], method=v["method"],
                abs_err_median=v["abs_error"]["median"], abs_err_p99=v["abs_error"]["p99"],
                err_over_mc_sd_median=v["error_over_mc_sd"]["median"])
           for v in sidecar["validation"]["leave_one_out"]]
    # relationship of refined to original: original geometries present with identical signals?
    common_geo = 0; maxdiff = 0.0
    for gi in range(D.G):
        m = np.flatnonzero(np.isclose(R.rho_nom, D.rho_nom[gi], rtol=1e-9) & np.isclose(R.V_nom, D.V_nom[gi], rtol=1e-9))
        if m.size:
            common_geo += 1
            maxdiff = max(maxdiff, float(np.abs(R.S[m[0]] - D.S[gi]).max()))
    contract = {
        "original": orig, "refined": ref,
        "refined_contains_original_geometries": common_geo,
        "refined_vs_original_max_abs_signal_diff_on_shared_geometries": maxdiff,
        "column_map": {f"{D_}/{b}": c.col(D_, b) for D_ in c.DELTAS for b in c.B_VALUES},
        "column_order": "pair-major (Delta 19 then 49), b-major within pair; delta = 8 ms for both",
        "signal_definition": "real part of the ensemble-mean phase factor, normalized so b=0 is exactly 1 (S/S0); fixed baseline",
        "waveform": "finite rectangular gradient lobes, delta=8 ms, Delta=onset separation; exact phase integral (docs/deviations_from_paper.md); no ramps; TE not modelled (no relaxation)",
        "b_interpolation": {
            "exact_simulated_b": sidecar["exact_grid_b_values"],
            "interpolated_b": sidecar["interpolated_b_values"],
            "method": sidecar["interpolation"],
            "source_grid_b": sidecar["source_grid_b_values"],
            "leave_one_out_at_1000_gap": loo,
            "note": sidecar.get("note"),
        },
        "kio_label": "MADI I Eq. 5 ensemble outward rate from untrimmed arithmetic <A/V> (build_metadata.kio_label); "
                     "not 1/<tau_i> (residence-time measurement intentionally absent), not a two-way exchange time, not AXR",
        "common_random_numbers": orig and D.meta.get("common_random_numbers"),
        "build": {k: D.meta.get(k) for k in ("build_seed", "ensembles_per_entry", "walkers_per_ensemble",
                                             "axis_walks_per_entry", "D0_um2_ms", "T_max_ms", "ts_ms",
                                             "kappa", "phase_model", "boundary_mode")},
        "mc_and_b_interpolation_from_source": mc_and_binterp(D),
        "crn_variance_reduction_proxy": crn_reduction(),
        "runtime_s": None,
    }
    contract["runtime_s"] = time.time() - t0
    c.dump(contract, c.RESULTS / "data_contract.json")
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=c.ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "data/libraries", "madi"], cwd=c.ROOT,
                               capture_output=True, text=True).stdout.strip()
    except Exception as e:  # pragma: no cover
        head, dirty = f"unavailable: {e}", ""
    manifest = {
        "inputs": {str(p.relative_to(c.ROOT)): {"sha256": orig["sha256"] if p == c.LIB_ORIG else ref["sha256"] if p == c.LIB_REF else c.sha256(p),
                                                 "bytes": p.stat().st_size}
                   for p in (c.LIB_ORIG, c.LIB_REF, c.LIBDIR / "madi_cdmd_d8_D19-49.json")},
        "source_library_read_columns_only": {"path": str(c.LIB_SOURCE.relative_to(c.ROOT)),
                                             "bytes": c.LIB_SOURCE.stat().st_size,
                                             "note": "memory-mapped read of 50 grid columns of vectors/signal_variance and "
                                                     "a few ensemble_means_subset cells; not hashed (15 GB)"},
        "git_head": head, "git_dirty_inputs": dirty or "clean",
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
    }
    c.dump(manifest, c.RESULTS / "input_manifest.json")
    print(json.dumps({k: contract["original"][k] for k in ("n_entries", "n_supported_cellular", "n_geometries_supported",
                                                           "nominal_V_rows", "negative_values_supported",
                                                           "prior_weight_k_factorization_max_rel_err", "prior_area_element_levels_relative")}, indent=1))
    print(json.dumps({k: contract["refined"].get(k) for k in ("n_entries", "n_supported_cellular", "n_geometries_supported",
                                                          "n_cellular_outside_support", "values_above_one_supported_nonb0",
                                                          "geometries_with_values_above_one", "max_supported_nonb0")}, indent=1))
    print(json.dumps(contract["mc_and_b_interpolation_from_source"], indent=1))
    print(json.dumps(contract["crn_variance_reduction_proxy"], indent=1))
    print("shared geometries", common_geo, maxdiff, "runtime", contract["runtime_s"])


if __name__ == "__main__":
    main()
