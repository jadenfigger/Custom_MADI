"""Summarise the 16 MADI fits of run_arms.py.

Outputs (analysis/cdmd_delta_comparison/outputs/):
  region_summary.csv           one row per arm x method x region
  delta_consistency.csv        pairwise voxelwise agreement between arms
  quicklook_<method>.png       axial thalamic slice, rows = arms
  README.md                    what was run, key numbers, caveats
and the same two CSVs with a ``_s0pos`` suffix, restricted to voxels whose
(shared) b0 volume is > 0 (sensitivity analysis, see README).

Run from the repo root:  python analysis/cdmd_delta_comparison/summarize.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_arms as RA  # noqa: E402  (arm table, paths)

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

ARMS = list(RA.ARMS)
METHODS = RA.METHODS
PARAMS = ["kio", "rho", "V", "vi"]
PARAM_LABEL = {"kio": "k_io [1/s]", "rho": "rho [cells/uL]", "V": "V [pL]", "vi": "v_i"}

REGIONS = {
    "cortical_GM": list(range(1000, 1036)) + list(range(2000, 2036)),
    "cerebral_WM": [2, 41],
    "thalamus": [10, 49],
    "caudate": [11, 50],
    "putamen": [12, 51],
    "hippocampus": [17, 53],
}
CONSISTENCY_REGIONS = ["cortical_GM", "cerebral_WM", "thalamus"]
SEG = RA.SEG_DIR / f"{RA.SUB}_{RA.SES}_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz"

FILES = {
    "map": {"kio": "kio_map", "rho": "rho_map", "V": "V_map", "vi": "vi_map",
            "residual": "residual_map"},
    "bayes": {"kio": "kio_mean", "rho": "rho_mean", "V": "V_mean", "vi": "vi_map",
              "kio_sd": "kio_std", "rho_sd": "rho_std", "V_sd": "V_std",
              "residual": "residual", "n_eff": "n_eff"},
}


def load_vol(path):
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float64)


def fit_dir(arm, method):
    return RA.FITS_DIR / f"{arm}_{method}"


def load_fit(arm, method, mask):
    d = fit_dir(arm, method)
    return {k: load_vol(d / f"{f}.nii.gz")[mask] for k, f in FILES[method].items()}


# --------------------------------------------------------------------------
# Library grid edges (candidate set = the fitter's default v_i filter, no free water)
# --------------------------------------------------------------------------
def library_edges(vi_min=0.40, vi_max=0.99):
    z = np.load(RA.LIBRARY, allow_pickle=True)
    cand = (z["vis"] >= vi_min) & (z["vis"] <= vi_max) & ~z["is_free_water"]
    vals = {"kio": z["kios"][cand], "rho": z["rhos"][cand], "V": z["Vs"][cand],
            "vi": (z["rhos"] * z["Vs"] * 1e-6)[cand]}
    return {k: (float(v.min()), float(v.max())) for k, v in vals.items()}


def at_edge(x, lo_hi, rtol=1e-6):
    lo, hi = lo_hi
    atol = 1e-9 * max(abs(hi), 1.0)
    return (np.isclose(x, lo, rtol=rtol, atol=atol) | np.isclose(x, hi, rtol=rtol, atol=atol))


def at_lower(x, lo_hi, rtol=1e-6):
    return np.isclose(x, lo_hi[0], rtol=rtol, atol=1e-9 * max(abs(lo_hi[1]), 1.0))


def at_upper(x, lo_hi, rtol=1e-6):
    return np.isclose(x, lo_hi[1], rtol=rtol, atol=1e-9 * max(abs(lo_hi[1]), 1.0))


def q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else np.nan


def med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


# --------------------------------------------------------------------------
def region_rows(arm, method, fit, region_masks, edges, keep):
    rows = []
    for rname, rmask in region_masks.items():
        sel = rmask & keep
        row = {"arm": arm, "method": method, "region": rname, "n_voxels": int(sel.sum())}
        for p in PARAMS:
            x = fit[p][sel]
            row[f"{p}_median"] = med(x)
            row[f"{p}_q25"] = q(x, 25)
            row[f"{p}_q75"] = q(x, 75)
            row[f"{p}_iqr"] = row[f"{p}_q75"] - row[f"{p}_q25"]
        for p in PARAMS:
            if method == "bayes":
                if p == "vi":   # posterior SD of v_i is not written by fit_data.py
                    row["vi_sd_median"] = np.nan
                    row["vi_relsd_median"] = np.nan
                else:
                    sd = fit[f"{p}_sd"][sel]
                    mean = fit[p][sel]
                    row[f"{p}_sd_median"] = med(sd)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rel = np.where(mean > 0, sd / mean, np.nan)
                    row[f"{p}_relsd_median"] = med(rel)
            else:
                row[f"{p}_sd_median"] = np.nan
                row[f"{p}_relsd_median"] = np.nan
        row["residual_median"] = med(fit["residual"][sel]) if method == "map" else np.nan
        row["bayes_weighted_residual_median"] = med(fit["residual"][sel]) if method == "bayes" else np.nan
        row["n_eff_median"] = med(fit["n_eff"][sel]) if method == "bayes" else np.nan
        for p in PARAMS:
            x = fit[p][sel]
            n = max(x.size, 1)
            row[f"{p}_frac_at_lower_edge"] = float(at_lower(x, edges[p]).sum() / n)
            row[f"{p}_frac_at_upper_edge"] = float(at_upper(x, edges[p]).sum() / n)
            row[f"{p}_frac_at_edge"] = float(at_edge(x, edges[p]).sum() / n)
        rows.append(row)
    return rows


def consistency_rows(fits, region_masks, keep):
    pairs = [("A1_D19", "A2_D49"), ("A3_mixA", "A4_mixB")] + \
            [(a, "A8_all") for a in ("A1_D19", "A2_D49", "A3_mixA", "A4_mixB")]
    rows = []
    for method in METHODS:
        for rname in CONSISTENCY_REGIONS:
            sel = region_masks[rname] & keep
            for a, b in pairs:
                for p in PARAMS:
                    x = fits[(a, method)][p][sel]
                    y = fits[(b, method)][p][sel]
                    ok = np.isfinite(x) & np.isfinite(y)
                    if p == "kio":
                        metric, dev = "median_abs_diff", np.abs(x - y)
                    else:
                        ok &= (x > 0) & (y > 0)
                        metric, dev = "median_abs_ln_ratio", np.abs(np.log(x / y))
                    xs, ys = x[ok], y[ok]
                    rho_s = spearmanr(xs, ys).statistic if xs.size > 2 else np.nan
                    rows.append({"method": method, "region": rname, "arm_a": a, "arm_b": b,
                                 "param": p, "metric": metric,
                                 "median_deviation": float(np.median(dev[ok])) if ok.any() else np.nan,
                                 "spearman": float(rho_s), "n_voxels": int(ok.sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def quicklook(method, fits, mask, z_idx, ref_img):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = fits[("A8_all", method)]
    lims = {p: (q(ref[p], 2), q(ref[p], 98)) for p in PARAMS}
    cmaps = {"kio": "viridis", "rho": "magma", "V": "cividis", "vi": "plasma"}
    fig, axes = plt.subplots(len(ARMS), 4, figsize=(11, 2.25 * len(ARMS)), squeeze=False)
    # sparse index -> volume once per arm
    idx = np.flatnonzero(mask.ravel())
    shape = mask.shape
    for i, arm in enumerate(ARMS):
        for j, p in enumerate(PARAMS):
            vol = np.full(mask.size, np.nan)
            vol[idx] = fits[(arm, method)][p]
            sl = vol.reshape(shape)[:, :, z_idx]
            ax = axes[i, j]
            im = ax.imshow(np.rot90(sl), cmap=cmaps[p], vmin=lims[p][0], vmax=lims[p][1])
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(PARAM_LABEL[p], fontsize=10)
            if j == 0:
                ax.set_ylabel(arm, fontsize=9)
            if i == len(ARMS) - 1:
                cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, fraction=0.06)
                cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"{method.upper()} fits, axial slice z={z_idx} (thalamus); color limits = "
                 f"A8_all 2nd-98th pct in mask", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / f"quicklook_{method}.png", dpi=130)
    plt.close(fig)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    if abs(x) >= 1e4:
        return f"{x:.3g}"
    return f"{x:.{nd}g}"


def md_table(df, cols, headers):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) if isinstance(r[c], str) else fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    maskimg = nib.load(str(RA.MASK))
    mask = np.asarray(maskimg.dataobj) > 0
    seg = np.asarray(nib.load(str(SEG)).dataobj).astype(int)
    region_masks = {r: np.isin(seg, labs)[mask] for r, labs in REGIONS.items()}
    # shared b0 (both Delta files carry the same b0 mean as volume 0)
    s0 = np.asarray(nib.load(str(RA.SOURCES[19]) + ".nii.gz").dataobj)[..., 0][mask]
    keep_all = np.ones(mask.sum(), bool)
    keep_pos = s0 > 0

    edges = library_edges()
    print("library candidate edges:", edges)

    fits = {(a, m): load_fit(a, m, mask) for a in ARMS for m in METHODS}

    for suffix, keep in (("", keep_all), ("_s0pos", keep_pos)):
        rows = []
        for (a, m), f in fits.items():
            rows += region_rows(a, m, f, region_masks, edges, keep)
        rs = pd.DataFrame(rows)
        # fraction of region voxels dropped by `keep` and original region size
        rs["arm"] = pd.Categorical(rs["arm"], ARMS, ordered=True)
        rs["region"] = pd.Categorical(rs["region"], list(REGIONS), ordered=True)
        rs = rs.sort_values(["method", "arm", "region"]).reset_index(drop=True)
        rs.to_csv(OUT / f"region_summary{suffix}.csv", index=False)
        dc = consistency_rows(fits, region_masks, keep)
        dc.to_csv(OUT / f"delta_consistency{suffix}.csv", index=False)
        if suffix == "":
            rs_main, dc_main = rs, dc
        else:
            rs_pos, dc_pos = rs, dc

    # S0 <= 0 fractions by region
    s0frac = {r: float((~keep_pos)[m].mean()) for r, m in region_masks.items()}
    s0frac["all_mask"] = float((~keep_pos).mean())

    # slice through thalamus
    thal = np.isin(seg, REGIONS["thalamus"]) & mask
    z_idx = int(np.argmax(thal.sum(axis=(0, 1))))
    print("thalamus slice z =", z_idx)
    for m in METHODS:
        quicklook(m, fits, mask, z_idx, maskimg)

    # timing table
    trows = []
    for a in ARMS:
        for m in METHODS:
            t = json.loads((fit_dir(a, m) / "timing.json").read_text(encoding="utf-8"))
            trows.append({"arm": a, "method": m, "wall_time_s": t["wall_time_s"],
                          "peak_rss_gb": t["peak_rss_gb"]})
    timing = pd.DataFrame(trows)
    timing.to_csv(OUT / "runtime_memory.csv", index=False)

    # ----- README -----
    def key_table(rs, region):
        out = []
        for a in ARMS:
            mp = rs[(rs.arm == a) & (rs.method == "map") & (rs.region == region)].iloc[0]
            by = rs[(rs.arm == a) & (rs.method == "bayes") & (rs.region == region)].iloc[0]
            out.append({
                "arm": a,
                "MAP kio": mp.kio_median, "MAP rho": mp.rho_median, "MAP V": mp.V_median, "MAP vi": mp.vi_median,
                "Bayes kio": by.kio_median, "Bayes rho": by.rho_median, "Bayes V": by.V_median, "Bayes vi": by.vi_median,
                "relSD kio": by.kio_relsd_median, "relSD rho": by.rho_relsd_median, "relSD V": by.V_relsd_median,
            })
        d = pd.DataFrame(out)
        return md_table(d, list(d.columns), list(d.columns))

    parts = []
    parts.append("# cdmd sub-001: multi-Delta MADI arm comparison\n")
    parts.append("""## What was run

16 fits (8 arms x {MAP, Bayes}) of `scripts/fit_data.py --fit` on the shell-averaged,
real-valued DWI of sub-001/ses-01 (two acquisitions, Delta = 19 and 49 ms, delta = 8 ms),
against `data/libraries/madi_cdmd_d8_D19-49.npz` (18,820 entries, 2 (delta, Delta) pairs,
b = 0, 1500, 2300, 2400, 3450, 4250, 4750, 6000, 6750, 9850). `fit_data.py` has no option to
restrict the fitted (delta, Delta, b) triples, so `run_arms.py` writes one subset NIfTI per arm
and Delta (volume 0 = the shared b0 mean, plus the selected shells) to
`data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi/arms/`. Fits are in
`data/subjects/cdmd/derivatives/madi-fits/sub-001/ses-01/<arm>_<method>/` together with the exact
`command.txt`, `driver_stdout_stderr.log` and `timing.json`.

| Arm | Delta=19 ms shells (b) | Delta=49 ms shells (b) | n |
|---|---|---|---|""")
    for a, d in RA.ARMS.items():
        b19 = ", ".join(map(str, d.get(19, []))) or "-"
        b49 = ", ".join(map(str, d.get(49, []))) or "-"
        parts.append(f"| {a} | {b19} | {b49} | {sum(len(v) for v in d.values())} |")
    parts.append("""
## Fixed settings (identical in every fit)

- Real-valued data, brain mask (187,195 voxels), fixed S0 = the b0 volume (no `--fit-s0`), no `--avg-s0`.
- `--direction-scheme prescanner_averaged`, no b-vectors; `--device cpu`; `--voxel-chunk` default (2000).
- Linear residual (no `--log_space`), vi limits 0.40-0.99 (defaults), no `--include-free-water`, no Rician correction.
- Bayes: `--method bayes --sigma-m 0.007` (fixed; no `--target-n-eff`). MAP: `--method map`.
- Regions: FreeSurfer aparc+aseg in DWI space, restricted to the brain mask
  (cortical GM 1000-1035 and 2000-2035; cerebral WM 2, 41; thalamus 10, 49; caudate 11, 50; putamen 12, 51; hippocampus 17, 53).
- Quick-look slice: axial z = %d (most thalamus voxels).
- Edge fractions use the candidate library (v_i 0.40-0.99, no free water): lower/upper edge values
  k_io %s, rho %s, V %s, v_i %s. A voxel counts as "at an edge" if its estimate equals the edge value (rtol 1e-6).
  Bayes posterior means are off-grid, so this fraction is near 0 by construction for Bayes.
""" % (z_idx, edges["kio"], edges["rho"], edges["V"], edges["vi"]))

    for region in ("cortical_GM", "cerebral_WM", "thalamus"):
        parts.append(f"## Key numbers: {region} (medians over voxels; relSD = median posterior SD / posterior mean, Bayes)\n")
        n = int(rs_main[(rs_main.arm == ARMS[0]) & (rs_main.method == "map") & (rs_main.region == region)].n_voxels.iloc[0])
        parts.append(f"N voxels = {n}. Units: k_io 1/s, rho cells/uL, V pL.\n")
        parts.append(key_table(rs_main, region) + "\n")

    parts.append("""## Files

- `region_summary.csv`, `delta_consistency.csv`: full tables (all regions / pairs / parameters, both methods).
- `region_summary_s0pos.csv`, `delta_consistency_s0pos.csv`: same, restricted to voxels with b0 > 0 (see caveats).
- `quicklook_map.png`, `quicklook_bayes.png`: axial slice, one row per arm, shared color limits per parameter
  (2nd-98th percentile of A8_all within the mask, per method).
- `runtime_memory.csv`: wall time and peak process-tree RSS per fit.

## Caveats

- Shell noise is not identical: b = 1500 and b = 2300 average 32 directions, all other shells 64. A single
  `--sigma-m 0.007` is applied to every column and every arm.
- b = 2300 and b = 2400 are interpolated library columns just below the validated window of the library.
- Fraction of voxels whose shared b0 is <= 0 (real-valued data): %s. Such voxels get S0 clamped to 1e-10 by the
  fitter, so S/S0 is meaningless there (MAP residuals up to ~1e23) and their estimates are not informative. These
  voxels are identical across arms, so they do not bias the arm comparison, but they are included in the main
  CSVs (per the plan); the `_s0pos` CSVs exclude them.
- `fit_data.py` does not write a posterior SD map for v_i (the CPU fitter returns `vi_std` but it is not saved), so
  v_i SD and relative SD are NaN in the CSVs. Bayes `vi_map` is the posterior mean of rho*V*1e-6.
- Bayes k_io relative SD is only defined where the posterior mean k_io > 0.
- MAP `residual_map` is the fixed-S0 squared residual of the selected entry; Bayes `residual` is the posterior-weighted mean residual.
""" % ", ".join(f"{k} {v:.1%}" for k, v in s0frac.items()))
    (OUT / "README.md").write_text("\n".join(parts), encoding="utf-8")

    # console summary for the hand-off
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 500)
    print(timing.to_string())
    print("S0<=0 fractions:", s0frac)
    for region in ("cortical_GM", "cerebral_WM", "thalamus"):
        print("\n==", region)
        cols = ["method", "arm", "n_voxels", "kio_median", "rho_median", "V_median", "vi_median",
                "kio_relsd_median", "rho_relsd_median", "V_relsd_median", "residual_median"]
        print(rs_main[rs_main.region == region][cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n== delta consistency")
    print(dc_main.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
