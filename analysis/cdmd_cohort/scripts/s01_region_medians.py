"""Step 1: regional medians for every finished fit.

Outputs  outputs/region_medians.csv           (long: one row per sub/ses/part/arm/method/region)
         outputs/session_region_arm_table.csv  (wide per session x part x region; columns <arm>_<method>_<param>)
Only fit folders whose timing.json has returncode 0 are used (*.interrupted-* / *.failed-* folders are never looked at).
Incremental: rows whose fit timing.json mtime is unchanged are reused from the previous CSV (use --force to recompute).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import common as C

BAYES_FILES = {"kio": ("kio_mean", "kio_std"), "rho": ("rho_mean", "rho_std"), "V": ("V_mean", "V_std")}
KEYCOLS = ["sub", "ses", "part", "arm", "method"]


def _med(a):
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else np.nan


def _relsd(mean, sd):
    ok = np.isfinite(mean) & np.isfinite(sd) & (mean > 0)
    return _med(sd[ok] / mean[ok]) if ok.any() else np.nan


def _load(folder, stem):
    a, _, _ = C.load_ras(folder / f"{stem}.nii.gz")
    return a.ravel()


def region_rows(sub, ses, part, arm, method, geom, a8_resid, fm, a8m):
    folder = C.fit_folder(sub, ses, part, arm, method)
    idx = geom.region_idx()
    maps = {}
    if method == "bayes":
        for p, (m, s) in BAYES_FILES.items():
            maps[p] = (_load(folder, m), _load(folder, s))
        maps["vi"] = (_load(folder, "vi_map"), None)
        resid = _load(folder, "residual")
    else:
        for p, stem in (("kio", "kio_map"), ("rho", "rho_map"), ("V", "V_map"), ("vi", "vi_map")):
            maps[p] = (_load(folder, stem), None)
        resid = _load(folder, "residual_map")
    rows = []
    for r in C.REGION_NAMES:
        ii = idx[r]
        cnt = geom.counts[r]
        row = dict(sub=sub, ses=ses, part=part, arm=arm, method=method, region=r, n_vox=cnt["n_kept"],
                   n_in_mask=cnt["n_in_mask"], n_b0_le0=cnt["n_b0_le0"], n_adc_excl=cnt["n_adc_excl"],
                   frac_excluded=(1 - cnt["n_kept"] / cnt["n_in_mask"]) if cnt["n_in_mask"] else np.nan)
        for p in C.PARAM_KEYS:
            mean, sd = maps[p]
            v = mean[ii].astype(np.float64)
            if p == "rho":
                v = v / C.RHO_SCALE
            row[f"med_{p}"] = _med(v)
            row[f"relsd_{p}"] = _relsd(mean[ii], sd[ii]) if sd is not None else np.nan
        rr = resid[ii]
        row["med_bayes_resid"] = _med(rr) if method == "bayes" else np.nan
        row["med_a8map_resid"] = _med(rr) if method == "map" else (a8_resid.get(r, np.nan) if a8_resid else np.nan)
        row["sigma_m"] = C.SIGMA_M if method == "bayes" else np.nan
        row["fit_mtime"] = fm
        row["a8map_mtime"] = a8m
        rows.append(row)
    return rows


def run(force=False, quiet=False):
    t0 = time.time()
    out = C.OUTPUTS
    out.mkdir(parents=True, exist_ok=True)
    f_long = out / "region_medians.csv"
    old = pd.read_csv(f_long) if (f_long.exists() and not force) else pd.DataFrame()
    old_idx = {}
    if len(old):
        for k, g in old.groupby(KEYCOLS):
            old_idx[k] = g
    all_rows, n_new, n_reuse, missing = [], 0, 0, []
    included = []
    for sub, ses in C.all_sessions():
        for part in C.parts_for(sub):
            if not C.geom_available(sub, ses, part):
                continue
            map_dir = C.fit_folder(sub, ses, part, "A8_all", "map")
            have_map = C.fit_ok(map_dir)
            a8m = C.fit_mtime(map_dir) if have_map else -1
            todo = []
            if have_map:
                todo.append(("A8_all", "map"))
            for arm in C.BAYES_ARMS:
                if C.fit_ok(C.fit_folder(sub, ses, part, arm, "bayes")):
                    todo.append((arm, "bayes"))
            if not todo:
                continue
            geom = None
            a8_resid = None
            for arm, method in todo:
                fm = C.fit_mtime(C.fit_folder(sub, ses, part, arm, method))
                key = (sub, ses, part, arm, method)
                g = old_idx.get(key)
                if (g is not None and len(g) == len(C.REGION_NAMES) and (g.fit_mtime == fm).all()
                        and (g.a8map_mtime == a8m).all() and "med_a8map_resid" in g):
                    all_rows.extend(g.to_dict("records"))
                    n_reuse += 1
                    included.append(key)
                    continue
                if geom is None:
                    geom = C.get_geom(sub, ses, part)
                if a8_resid is None and have_map:
                    rm = _load(map_dir, "residual_map")
                    a8_resid = {r: _med(rm[geom.region_idx()[r]]) for r in C.REGION_NAMES}
                all_rows.extend(region_rows(sub, ses, part, arm, method, geom, a8_resid, fm, a8m))
                n_new += 1
                included.append(key)
                if not quiet:
                    print(f"  {sub} {ses} {part:4s} {arm:8s} {method}", flush=True)
    df = pd.DataFrame(all_rows)
    if not len(df):
        C.note("no finished fits found; region_medians.csv not written")
        return df, included
    df = df.sort_values(["sub", "ses", "part", "method", "arm", "region"],
                        key=lambda s: s.map({r: i for i, r in enumerate(C.REGION_NAMES)}) if s.name == "region" else s,
                        kind="stable").reset_index(drop=True)
    df.to_csv(f_long, index=False, float_format="%.8g")
    # wide per-session table
    wide = None
    for (arm, method), g in df.groupby(["arm", "method"]):
        cols = {}
        for p in C.PARAM_KEYS:
            cols[f"med_{p}"] = f"{C.ARM_SHORT[arm]}_{method}_{p}"
            if method == "bayes" and p in C.RELSD_PARAMS:
                cols[f"relsd_{p}"] = f"{C.ARM_SHORT[arm]}_{method}_relsd_{p}"
        if method == "bayes":
            cols["med_bayes_resid"] = f"{C.ARM_SHORT[arm]}_{method}_resid"
        else:
            cols["med_a8map_resid"] = f"{C.ARM_SHORT[arm]}_{method}_resid"
        gg = g[["sub", "ses", "part", "region", "n_vox"] + list(cols)].rename(columns=cols)
        wide = gg if wide is None else wide.merge(gg.drop(columns="n_vox"), on=["sub", "ses", "part", "region"], how="outer")
    wide.to_csv(out / "session_region_arm_table.csv", index=False, float_format="%.6g")
    print(f"step 1: {len(included)} fits ({n_new} read, {n_reuse} reused), {df[['sub','ses','part']].drop_duplicates().shape[0]} "
          f"session-parts, {time.time() - t0:.0f}s")
    return df, included


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    run(**vars(ap.parse_args()))
