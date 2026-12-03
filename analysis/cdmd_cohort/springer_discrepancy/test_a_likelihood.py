"""Test A: how strongly do the sub-001 ses-01 part-real data reject Springer's MADI II GM/WM points under our library?

For every voxel of the cohort inclusion mask (brain mask & b0>0 & ADC<=1.5e-3, FreeSurfer regions from
analysis/cdmd_cohort/scripts/common.py) and for each arm, this reproduces the fit_data.py Bayes setup exactly:
  * data: scripts/fit_data.load_dwi_and_average (S/S0, S0 = the input's b=0 volume, shells snapped to the
    library b grid, b=0 not a feature) with the same --input specs as <arm>_bayes_sigopt/command.txt;
  * candidates: madi.fitters.prepare_bayes_candidates (v_i 0.40-0.99, no rho_max, no free water) -> library
    columns for the arm's (delta, Delta, b) triples and the per-entry quadrature weights;
  * SSE_i = max(||m||^2 + ||s_i||^2 - 2 m.s_i, 0); posterior w_i ∝ q_i exp(-SSE_i / 2 sigma_m^2).
It then reports, per voxel: best SSE; min SSE inside a +-tol box (relative, on realised rho, V, k_io) around
Springer's GM point (rho 0.11e6/uL, V 6.0 pL, k_io 6.6/s) and WM point (0.69e6, 0.91, 22); delta chi^2 =
(SSE_box - SSE_best) / sigma_m^2; posterior mass in each box; and the same at the single nearest library entry.

Likelihood modes, evaluated on the same voxels (m = S/S0_measured, s = library entry, e = library free-water atom):
  fixed   : S0 fixed to the measured b=0 (what the production fits use);
  free    : per-candidate amplitude a = m.s/s.s profiled out, SSE = ||m||^2 - (m.s)^2/(s.s), a > 0
            (on the measured-S0-normalised scale, so sigma_m keeps its meaning);
  free_le1: same but a <= 1 (a CSF / perfusion compartment that is invisible at b>=1500 can only lower the
            tissue amplitude below the measured S0; a > 1 falls back to a = 1, i.e. the fixed-S0 SSE);
  --set lowb adds two CSF partial-volume modes (a free-water signal fraction c, profiled per candidate):
  fw_fixed: m = (1 - c) s + c e, 0 <= c <= 1 (fixed S0);
  fw_free : m = a s + c e, a > 0, c >= 0 (free S0); if the unconstrained solution has c < 0 or a < 0 the
            c = 0 boundary (free mode) is used, so a tissue component is always present.
Validation (fixed mode only): best SSE vs <arm>_map/residual_map.nii.gz and posterior means vs
<arm>_bayes_sigopt/{kio,rho,V}_mean.nii.gz on every region voxel (skipped for an arm with no production fit).

    python analysis/cdmd_cohort/springer_discrepancy/test_a_likelihood.py                  # b >= 1500 arms
    python analysis/cdmd_cohort/springer_discrepancy/test_a_likelihood.py --set lowb       # arms with b < 1500
    python analysis/cdmd_cohort/springer_discrepancy/test_a_likelihood.py --set lowb \\
        --library analysis/cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb_pchip.npz --tag pchip
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/scripts"))

import common as C  # noqa: E402
import fit_data as FD  # noqa: E402
from madi.library import _grid_columns, load_library, load_library_meta  # noqa: E402
from madi.fitters import prepare_bayes_candidates  # noqa: E402

SUB, SES, PART = "sub-001", "ses-01", "real"
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
ARMS_DIR = REPO / "data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi/arms"
FITS = C.FITS / SUB / SES
SIGMA_M = 0.010934
ARMS = {"A8_all": [19, 49], "A1_D19": [19], "A2_D49": [49], "A3_mixA": [19, 49]}
SETS = {
    "highb": dict(library=LIB, arms_dir=ARMS_DIR, arms=ARMS, modes=["fixed", "free", "free_le1"]),
    "lowb": dict(library=HERE / "libraries/madi_cdmd_d8_D19-49_lowb.npz",
                 arms_dir=REPO / "data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi/arms",
                 arms={"L8_all": [19, 49], "L8_noB50": [19, 49], "L1_D19": [19], "L2_D49": [49], "L2s_D49": [49]},
                 modes=["fixed", "free", "free_le1", "fw_fixed", "fw_free"]),
}
REGIONS = ["cortical_GM", "cerebral_WM", "thalamus", "caudate", "putamen", "hippocampus"]
POINTS = {  # Springer et al. 2023 MADI II, Table 2
    "springer_GM": dict(rho=0.11e6, V=6.0, kio=6.6),
    "springer_WM": dict(rho=0.69e6, V=0.91, kio=22.0),
}
TOL_LADDER = [0.30, 0.40, 0.50]
MIN_BOX_ENTRIES = 3
CHUNK = 500
OUT = HERE / "outputs"


def box_mask(kios, rhos, Vs, p, tol):
    return ((np.abs(rhos / p["rho"] - 1) <= tol) & (np.abs(Vs / p["V"] - 1) <= tol)
            & (np.abs(kios / p["kio"] - 1) <= tol))


def nearest_entry(kios, rhos, Vs, p):
    d = (np.log(rhos / p["rho"]) ** 2 + np.log(Vs / p["V"]) ** 2
         + np.log(np.maximum(kios, 1e-3) / p["kio"]) ** 2)
    return int(np.argmin(d))


def native_rows_for_ras(mask_path, mask_idx, shape):
    """Map RAS-canonical flat voxel index -> row of the fit_data measured matrix (-1 = not in mask)."""
    img = nib.load(str(mask_path))
    idx_native = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    idx_img = nib.as_closest_canonical(nib.Nifti1Image(idx_native.astype(np.float64), img.affine))
    idx_ras = np.rint(np.asanyarray(idx_img.dataobj)).astype(np.int64).ravel()
    row_of_native = np.full(int(np.prod(shape)), -1, np.int64)
    row_of_native[np.ravel_multi_index(mask_idx, shape)] = np.arange(len(mask_idx[0]))
    return row_of_native[idx_ras]


def load_arm(arm, lib_b_values, arms_dir=ARMS_DIR, arms=ARMS):
    specs = []
    for D in arms[arm]:
        stem = Path(arms_dir) / f"{SUB}_{SES}_part-real_arm-{arm}_acq-delta{D}_dwi"
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
    mask_path, _ = C.seg_files(SUB, SES, PART)
    measured, fit_triples, affine, mask_idx, shape, _ = FD.load_dwi_and_average(
        specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None)
    return measured, fit_triples, mask_idx, shape, mask_path


def mode_sse(m, L, e, modes):
    """Per (voxel, candidate) SSE and auxiliary per-candidate quantities for each requested mode."""
    m2 = np.sum(m * m, axis=1, keepdims=True)
    l2 = np.sum(L * L, axis=1)[None, :]
    ms = m @ L.T
    raw = m2 + l2 - 2.0 * ms
    out = {}
    a = ms / l2
    sse_free = np.where(a > 0, np.maximum(m2 - ms ** 2 / l2, 0.0), np.inf)
    if "fixed" in modes:
        out["fixed"] = (np.maximum(raw, 0.0), {})
    if "free" in modes:
        out["free"] = (sse_free, {"amp": a})
    if "free_le1" in modes:
        out["free_le1"] = (np.where(a <= 1.0, sse_free, np.maximum(raw, 0.0)), {"amp": np.minimum(a, 1.0)})
    if "fw_fixed" in modes or "fw_free" in modes:
        me = (m @ e)[:, None]
        se = (L @ e)[None, :]
        ee = float(e @ e)
    if "fw_fixed" in modes:
        rd = me - ms - se + l2
        dd = ee - 2.0 * se + l2
        c = np.clip(rd / dd, 0.0, 1.0)
        out["fw_fixed"] = (np.maximum(raw - 2.0 * c * rd + c ** 2 * dd, 0.0), {"fw": c})
    if "fw_free" in modes:
        det = l2 * ee - se ** 2
        au = (ms * ee - me * se) / det
        cu = (me * l2 - ms * se) / det
        both = (au > 0) & (cu >= 0)
        sse_two = np.maximum(m2 - au * ms - cu * me, 0.0)
        aa = np.where(both, au, a)
        cc = np.where(both, cu, 0.0)
        tot = aa + cc
        out["fw_free"] = (np.where(both, sse_two, sse_free),
                          {"amp": tot, "fw": np.where(tot > 0, cc / np.where(tot > 0, tot, 1.0), 0.0)})
    return out


def evaluate(m, L, e, logq, kios, rhos, Vs, boxes, near, modes):
    """Per-voxel statistics for one chunk; returns dict of (n,) arrays keyed '<mode>_<stat>'."""
    out = {}
    r = np.arange(len(m))
    for mode, (sse, aux) in mode_sse(m, L, e, modes).items():
        logw = logq[None, :] - sse / (2 * SIGMA_M ** 2)
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        w /= w.sum(axis=1, keepdims=True)
        ib = np.argmin(sse, axis=1)
        best = sse[r, ib]
        out[f"{mode}_best_sse"] = best
        out[f"{mode}_best_kio"], out[f"{mode}_best_rho"], out[f"{mode}_best_V"] = kios[ib], rhos[ib], Vs[ib]
        out[f"{mode}_post_kio"], out[f"{mode}_post_rho"], out[f"{mode}_post_V"] = w @ kios, w @ rhos, w @ Vs
        for k, v in aux.items():
            out[f"{mode}_best_{k}"] = v[r, ib]
            out[f"{mode}_post_{k}"] = np.sum(w * v, axis=1)
        for name, bm in boxes.items():
            sub = sse[:, bm]
            j = np.argmin(sub, axis=1)
            out[f"{mode}_{name}_box_sse"] = sub[r, j]
            out[f"{mode}_{name}_box_dchi2"] = (sub[r, j] - best) / SIGMA_M ** 2
            out[f"{mode}_{name}_box_mass"] = w[:, bm].sum(axis=1)
            for k, v in aux.items():
                out[f"{mode}_{name}_box_{k}"] = v[:, bm][r, j]
            k = near[name]
            out[f"{mode}_{name}_near_dchi2"] = (sse[:, k] - best) / SIGMA_M ** 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="highb")
    ap.add_argument("--library", default=None, help="override the set's library (sensitivity runs)")
    ap.add_argument("--tag", default=None, help="output-name tag (default: '' for highb, 'lowb' for lowb)")
    args = ap.parse_args()
    cfg = SETS[args.set]
    lib_path = Path(args.library) if args.library else Path(cfg["library"])
    if not lib_path.is_absolute():
        lib_path = REPO / lib_path
    tag = args.tag if args.tag is not None else ("" if args.set == "highb" else "lowb")
    if args.set == "lowb" and args.tag is not None:
        tag = f"lowb_{args.tag}"
    sfx = f"_{tag}" if tag else ""
    modes = cfg["modes"]
    validate = args.library is None

    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    lib = load_library(str(lib_path))
    meta = load_library_meta(str(lib_path))
    fw_entry = [x for x in lib if x.is_free_water]
    assert len(fw_entry) == 1
    geom = C.get_geom(SUB, SES, PART)
    reg_idx = geom.region_idx()
    ras_flat = np.concatenate([reg_idx[r] for r in REGIONS])
    ras_region = np.concatenate([np.full(len(reg_idx[r]), r, dtype=object) for r in REGIONS])
    print(f"[A] set {args.set}, library {lib_path.name} ({len(lib)} entries), modes {modes}; {len(ras_flat)} "
          f"region voxels ({', '.join(f'{r}={len(reg_idx[r])}' for r in REGIONS)})", flush=True)

    summary, valid, boxinfo = [], [], []
    for arm in cfg["arms"]:
        ta = time.time()
        measured, fit_triples, mask_idx, shape, mask_path = load_arm(arm, meta["b_values"], cfg["arms_dir"],
                                                                     cfg["arms"])
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        e = np.asarray(fw_entry[0].vector, float)[_grid_columns(fit_triples, meta["delta_pairs"],
                                                                meta["b_values"], meta["n_b"])]
        logq = np.log(q)
        boxes, near = {}, {}
        for name, p in POINTS.items():
            for tol in TOL_LADDER:
                bm = box_mask(kios, rhos, Vs, p, tol)
                if bm.sum() >= MIN_BOX_ENTRIES:
                    break
            boxes[name] = bm
            near[name] = nearest_entry(kios, rhos, Vs, p)
            k = near[name]
            boxinfo.append(dict(arm=arm, point=name, tol=tol, n_entries=int(bm.sum()),
                                prior_mass=float(q[bm].sum() / q.sum()),
                                nearest_kio=kios[k], nearest_rho=rhos[k], nearest_V=Vs[k],
                                box_kio=sorted(set(np.round(kios[bm], 2))),
                                box_rho_range=[float(rhos[bm].min()), float(rhos[bm].max())],
                                box_V_range=[float(Vs[bm].min()), float(Vs[bm].max())]))
        rows = native_rows_for_ras(mask_path, mask_idx, shape)[ras_flat]
        assert (rows >= 0).all(), "region voxel outside fit mask"
        m_all = measured[rows]
        parts = [evaluate(m_all[i:i + CHUNK], L, e, logq, kios, rhos, Vs, boxes, near, modes)
                 for i in range(0, len(rows), CHUNK)]
        res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        df = pd.DataFrame(res)
        df.insert(0, "region", ras_region)
        df.insert(0, "ras_flat", ras_flat)
        df.to_csv(OUT / f"test_a_voxels{sfx}_{arm}.csv.gz", index=False)

        # ---------------- validation against the production fits (fixed mode)
        def vol(folder, name):
            f = FITS / folder / name
            return C.load_ras(f, dtype=np.float64)[0].ravel()[ras_flat] if f.is_file() else None
        v = dict(arm=arm, library=lib_path.name, n_features=len(fit_triples),
                 b_values=" ".join(f"D{int(D)}b{int(b)}" for _, D, b in fit_triples), n_lib=len(kios),
                 n_vox=len(rows))
        rmap = vol(f"{arm}_map", "residual_map.nii.gz") if validate else None
        if rmap is not None:
            d = np.abs(res["fixed_best_sse"] - rmap)
            v.update(map_resid_max_abs_diff=float(d.max()),
                     map_resid_max_rel_diff=float(np.max(d / np.maximum(rmap, 1e-12))),
                     map_rho_frac_equal=float(np.mean(np.isclose(
                         res["fixed_best_rho"], vol(f"{arm}_map", "rho_map.nii.gz"), rtol=1e-5))))
        for par in ("kio", "rho", "V"):
            ref = vol(f"{arm}_bayes_sigopt", f"{par}_mean.nii.gz") if validate else None
            if ref is None:
                continue
            rel = np.abs(res[f"fixed_post_{par}"] - ref) / np.maximum(np.abs(ref), 1e-12)
            v[f"bayes_{par}_max_rel_diff"] = float(rel.max())
            v[f"bayes_{par}_med_rel_diff"] = float(np.median(rel))
        valid.append(v)
        print(f"[A] {arm}: validation {json.dumps({k: (round(x, 8) if isinstance(x, float) else x) for k, x in v.items()})}",
              flush=True)

        # ---------------- summary per region x mode x point
        for reg in REGIONS:
            s = df.region == reg
            for mode in modes:
                base = dict(arm=arm, region=reg, mode=mode, n_vox=int(s.sum()),
                            med_best_chi2=float(np.median(df.loc[s, f"{mode}_best_sse"]) / SIGMA_M ** 2),
                            med_post_kio=float(df.loc[s, f"{mode}_post_kio"].median()),
                            med_post_rho_1e6=float(df.loc[s, f"{mode}_post_rho"].median() / 1e6),
                            med_post_V=float(df.loc[s, f"{mode}_post_V"].median()))
                for k in ("amp", "fw"):
                    for stat in ("best", "post"):
                        col = f"{mode}_{stat}_{k}"
                        base[f"med_{stat}_{k}"] = float(df.loc[s, col].median()) if col in df else np.nan
                for name in POINTS:
                    dc = df.loc[s, f"{mode}_{name}_box_dchi2"]
                    dn = df.loc[s, f"{mode}_{name}_near_dchi2"]
                    base.update({
                        f"{name}_frac_box_dchi2_lt4": float(np.mean(dc < 4)),
                        f"{name}_med_box_dchi2": float(dc.median()),
                        f"{name}_frac_near_dchi2_lt4": float(np.mean(dn < 4)),
                        f"{name}_med_near_dchi2": float(dn.median()),
                        f"{name}_med_box_post_mass": float(df.loc[s, f"{mode}_{name}_box_mass"].median()),
                        f"{name}_mean_box_post_mass": float(df.loc[s, f"{mode}_{name}_box_mass"].mean()),
                    })
                    for k in ("amp", "fw"):
                        col = f"{mode}_{name}_box_{k}"
                        base[f"{name}_med_box_{k}"] = float(df.loc[s, col].median()) if col in df else np.nan
                summary.append(base)
        print(f"[A] {arm} done in {time.time() - ta:.0f}s", flush=True)

    pd.DataFrame(summary).to_csv(OUT / f"test_a_summary{sfx}.csv", index=False)
    pd.DataFrame(valid).to_csv(OUT / f"test_a_validation{sfx}.csv", index=False)
    pd.DataFrame(boxinfo).to_csv(OUT / f"test_a_boxes{sfx}.csv", index=False)
    print(f"[A] all done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
