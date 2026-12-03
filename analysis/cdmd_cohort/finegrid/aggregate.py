"""Aggregate the 2x rho/V cohort refit (fit_gm_cohort.py) into the tables behind the abstract's Results and Table 1.

Input:  finegrid/fits/<sub>_<ses>_<arm>.npz (ras_idx, region, mean_* / sd_* for k_io, rho, V, v_i; rho in cells/uL).
Output: pi_update/sd_region_medians_allrois_rhoV2x.csv   same columns and units as sd_region_medians_allrois.csv
            (ses-01, 14 subjects, 7 arms, the 5 GM regions; rho in 10^6 cells/uL; per sub x arm x region: median over the
            region's voxels of the posterior mean, the posterior SD and SD / mean over voxels with mean > 0)
        abstract/table1_retest_medians_rhoV2x.csv        same schema as table1_retest_medians.csv (sub-001..007, both
            sessions; regional median of the posterior means, rho in 10^6 cells/uL)
All 147 jobs must exist, otherwise nothing final is written: --partial writes what is available with a "_partial" suffix.
region_stats() / region_medians() hold the per-region statistics (finegrid/test_aggregate.py feeds them the original fit
maps and compares with sd_region_medians_allrois.csv).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/aggregate.py [--partial]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COHORT = HERE.parent
FITS = HERE / "fits"
PI = COHORT / "pi_update"
ABSTRACT = COHORT / "abstract"
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
N_REAL, N_RESCAN = 14, 7
PARAMS = ("kio", "rho", "V")
SCALE = {"kio": 1.0, "rho": 1e-6, "V": 1.0}          # cells/uL -> 10^6 cells/uL for rho
SD_COLS = ["sub", "arm", "region"] + [f"{s}_{p}" for p in PARAMS for s in ("mean", "sd", "relsd")]


def all_jobs():
    sess = [(f"sub-{n:03d}", "ses-01") for n in range(1, N_REAL + 1)] + \
           [(f"sub-{n:03d}", "ses-02") for n in range(1, N_RESCAN + 1)]
    return [(s, ses, a) for s, ses in sess for a in ARMS]


def job_file(sub, ses, arm) -> Path:
    return FITS / f"{sub}_{ses}_{arm}.npz"


def region_stats(ras_idx, region, means, sds) -> dict:
    """Per-region statistics of one fit. ras_idx / region: per voxel (flat RAS index, index into GM); means / sds:
    {'kio'|'rho'|'V': array per voxel} in fit units (rho in cells/uL). Returns {region name: {mean_X, sd_X, relsd_X}}
    as pi_update/make_protocol_sd_allrois.py sd_table: median over the region's voxels (finite mean and SD) of the
    mean and of the SD, median of SD / mean over voxels with mean > 0; rho scaled to 10^6 cells/uL."""
    region = np.asarray(region)
    out = {}
    for k, name in enumerate(GM):
        sel = region == k
        if not sel.any():
            continue
        row = {}
        for p in PARAMS:
            mm = np.asarray(means[p], np.float64)[sel] * SCALE[p]
            ss = np.asarray(sds[p], np.float64)[sel] * SCALE[p]
            ok = np.isfinite(mm) & np.isfinite(ss)
            pos = ok & (mm > 0)
            row[f"mean_{p}"] = float(np.median(mm[ok]))
            row[f"sd_{p}"] = float(np.median(ss[ok]))
            row[f"relsd_{p}"] = float(np.median(ss[pos] / mm[pos]))
        out[name] = row
    return out


def region_medians(region, means) -> dict:
    """{region name: {p: median of the finite posterior means}} with rho in 10^6 cells/uL (table1_retest_medians.csv)."""
    region = np.asarray(region)
    out = {}
    for k, name in enumerate(GM):
        sel = region == k
        if not sel.any():
            continue
        row = {}
        for p in PARAMS:
            x = np.asarray(means[p], np.float64)[sel]
            row[p] = float(np.median(x[np.isfinite(x)])) * SCALE[p]
        out[name] = row
    return out


def load_job(sub, ses, arm):
    z = np.load(job_file(sub, ses, arm))
    return (z["ras_idx"], z["region"], {p: z[f"mean_{p}"] for p in PARAMS}, {p: z[f"sd_{p}"] for p in PARAMS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="write what is available, with a _partial suffix")
    args = ap.parse_args()
    jobs = all_jobs()
    missing = [j for j in jobs if not job_file(*j).is_file()]
    print(f"{len(jobs) - len(missing)} of {len(jobs)} jobs present")
    if missing:
        print(f"missing {len(missing)}:")
        for s in sorted({j[:2] for j in missing}):
            print(f"  {s[0]} {s[1]}: {', '.join(j[2] for j in missing if j[:2] == s)}")
        if not args.partial:
            sys.exit("refusing to write final tables with missing jobs (use --partial for *_partial files)")
    suffix = "_partial" if missing else ""
    sd_rows, rt_rows = [], []
    for sub, ses, arm in jobs:
        if not job_file(sub, ses, arm).is_file():
            continue
        ras, region, means, sds = load_job(sub, ses, arm)
        if ses == "ses-01":
            for name, st in region_stats(ras, region, means, sds).items():
                sd_rows.append(dict(sub=sub, arm=arm, region=name, **st))
        if int(sub[4:]) <= N_RESCAN:
            for name, st in region_medians(region, means).items():
                rt_rows.append(dict(sub=sub, ses=ses, arm=arm, region=name, **st))
    sd_rows.sort(key=lambda r: (r["sub"], ARMS.index(r["arm"]), GM.index(r["region"])))
    rt_rows.sort(key=lambda r: (r["sub"], r["ses"], ARMS.index(r["arm"]), GM.index(r["region"])))
    a = PI / f"sd_region_medians_allrois_rhoV2x{suffix}.csv"
    b = ABSTRACT / f"table1_retest_medians_rhoV2x{suffix}.csv"
    pd.DataFrame(sd_rows)[SD_COLS].to_csv(a, index=False, float_format="%.6g")
    pd.DataFrame(rt_rows)[["sub", "ses", "arm", "region", "kio", "rho", "V"]].to_csv(b, index=False, float_format="%.6g")
    print("wrote", a, f"({len(sd_rows)} rows)")
    print("wrote", b, f"({len(rt_rows)} rows)")


if __name__ == "__main__":
    main()
