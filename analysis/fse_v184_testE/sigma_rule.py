"""Adaptive sigma_m rule for the FSE-DWI (v184 testE) MADI fits.

Adapted from analysis/cdmd_delta_comparison/sigma_check.py, with one change of estimator.
residual_map (scripts/fit_data.py --method map, fixed S0, linear residual) is the squared L2 distance
||m - lib||^2 of the best library entry over the FITTED shell columns only (the b0 volume is the S0 normaliser and
is not a column): n_cols = len(fit_triples) from the fit sidecar (4 for one Delta, 8 for two).
dof = n_cols - 3.  For a correct model SSE/sigma^2 ~ chi2(dof) (a little less, since the best of many library entries
is chosen), so the median-unbiased scale is
    sigma_res = sqrt(median_tissue(SSE) / chi2.ppf(0.5, dof)).
CDMD's median(sqrt(SSE/dof)) is biased low at small dof (0.67 at dof = 1) and is recorded only as `cdmd_form`.
Rule: sigma_res > 1.5 * sigma_noise -> sigma_m = sigma_res (branch "residual"), else sigma_noise (branch "noise").
Tissue = brain mask & tissue_class in {1, 2, 3} & finite SSE.
"""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import chi2

THRESH = 1.5
CLASS_NAMES = {1: "GM-like", 2: "WM-like", 3: "intermediate"}


def load3d(p):
    return np.asarray(nib.load(str(p)).dataobj)


def sig5(x: float) -> float:
    return float(f"{x:.5g}")


def read_sidecar(map_dir: Path):
    js = [j for j in sorted(Path(map_dir).glob("*.json")) if j.name != "timing.json"]
    if len(js) != 1:
        raise RuntimeError(f"expected one fit sidecar json in {map_dir}, found {[j.name for j in js]}")
    rec = json.loads(js[0].read_text(encoding="utf-8"))
    triples = rec["fit_configuration"]["fit_triples_delta_Delta_b"]
    return len(triples), triples, js[0].name


def compute(map_dir, prep_dir, sigma_noise: float) -> dict:
    map_dir, prep_dir = Path(map_dir), Path(prep_dir)
    n_cols, triples, sidecar = read_sidecar(map_dir)
    assert all(t[2] > 0 for t in triples), "b0 column among the fitted columns"
    dof = n_cols - 3
    assert dof >= 1
    mask = load3d(prep_dir / "brain_mask.nii.gz") > 0
    cls = np.rint(load3d(prep_dir / "tissue_class.nii.gz")).astype(int)
    sse = load3d(map_dir / "residual_map.nii.gz").astype(np.float64)
    sse = np.clip(sse, 0.0, None)        # m2 + l2 - 2 m.l can be a tiny negative number
    valid = mask & np.isfinite(sse)
    tissue = valid & np.isin(cls, (1, 2, 3))
    c50 = float(chi2.ppf(0.5, dof))

    def stats(sel):
        s = sse[sel]
        return {"n_voxels": int(sel.sum()), "median_sse": float(np.median(s)),
                "sigma_res": float(np.sqrt(np.median(s) / c50)),
                "cdmd_form": float(np.median(np.sqrt(s / dof)))}

    all_t = stats(tissue)
    per_class = {CLASS_NAMES[c]: stats(tissue & (cls == c)) for c in (1, 2, 3)}
    sigma_res = all_t["sigma_res"]
    thr = THRESH * sigma_noise
    if sigma_res > thr:
        branch, sigma_m = "residual", sig5(sigma_res)
    else:
        branch, sigma_m = "noise", sig5(sigma_noise)
    return {
        "n_cols": n_cols, "dof": dof, "fit_triples_delta_Delta_b": triples, "sidecar": sidecar,
        "residual_map_definition": "squared L2 distance ||m - lib||^2 over the fitted shell columns (no b0 column)",
        "chi2_median_quantile": c50, "sigma_noise": float(sigma_noise), "threshold_1p5_sigma_noise": thr,
        "sigma_res": sigma_res, "cdmd_form": all_t["cdmd_form"], "median_sse": all_t["median_sse"],
        "n_tissue_voxels": all_t["n_voxels"], "per_class": per_class,
        "branch": branch, "sigma_m": sigma_m,
        "ratio_sigma_res_over_noise": sigma_res / sigma_noise,
    }
