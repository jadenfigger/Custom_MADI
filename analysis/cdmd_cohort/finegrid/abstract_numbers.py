"""Every number the abstract's Results use, from the posterior-width and retest tables.

Inputs (default, 2x rho/V refit; make with finegrid/aggregate.py):
    pi_update/sd_region_medians_allrois_rhoV2x.csv, abstract/table1_retest_medians_rhoV2x.csv
  --original: pi_update/sd_region_medians_allrois.csv (restricted to the five GM regions) and
    abstract/table1_retest_medians.csv (regression check against the numbers in the current draft)
  --partial: the *_partial files written by aggregate.py --partial
Definitions
  SD/mean range (%): per region, median over subjects of relsd_X; min-max over the five regions and the arms of a group
  ratio to the nine-shell value: per region, median over subjects of mean_X for the arm / the same for A8_all; min-max
  wCV (%): common.wcv_pairs of the ses-01 and ses-02 regional medians (pairs aligned by subject), per arm x region x
    parameter; Table 1 row = median over the five regions
  pooled SD/mean: median over subjects x five regions of relsd_X, per arm
  Table 1 top block: mean +- SD (ddof=1) over subjects of mean_X for cortex, putamen, hippocampus
Prints the numbers and writes finegrid/abstract_numbers_<tag>.json (tag: rhoV2x, rhoV2x_partial or original).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/abstract_numbers.py [--original | --partial]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PI = HERE.parent / "pi_update"
ABSTRACT = HERE.parent / "abstract"
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
PARAMS = ["kio", "rho", "V"]
SHOW = ["cortical_GM", "putamen", "hippocampus"]
G_SINGLE3, G_SINGLE_ALL = ["A1_D19", "A2_D49"], ["A6_D19_all", "A7_D49_all"]
G_MIXED, G_NINE = ["A3_mixA", "A4_mixB"], ["A8_all"]
G_D19, G_D49 = ["A1_D19", "A6_D19_all"], ["A2_D49", "A7_D49_all"]
RELSD_GROUPS = {
    "rho": {"3-shell single": G_SINGLE3, "all-retained single": G_SINGLE_ALL, "mixed": G_MIXED, "nine": G_NINE},
    "V": {"3-shell single": G_SINGLE3, "all-retained single": G_SINGLE_ALL, "mixed": G_MIXED, "nine": G_NINE},
    "kio": {"D19": G_D19, "D49": G_D49, "mixed": G_MIXED, "nine": G_NINE},
}
RATIOS = [("rho", "all four single-Delta arms", G_SINGLE3 + G_SINGLE_ALL, GM),
          ("rho", "mixed arms", G_MIXED, GM),
          ("kio", "A1_D19, A6_D19_all (putamen, hippocampus, cerebellar cortex)", G_D19,
           ["putamen", "hippocampus", "cerebellar_cortex"]),
          ("kio", "A2_D49, A7_D49_all, A3_mixA, A4_mixB", G_D49 + G_MIXED, GM)]


def rng(x, nd=0):
    return [round(float(np.min(x)), nd), round(float(np.max(x)), nd)]


def load(original, partial):
    if original:
        sd = pd.read_csv(PI / "sd_region_medians_allrois.csv")
        return sd[sd.region.isin(GM)], pd.read_csv(ABSTRACT / "table1_retest_medians.csv")
    s = "_partial" if partial else ""
    return (pd.read_csv(PI / f"sd_region_medians_allrois_rhoV2x{s}.csv"),
            pd.read_csv(ABSTRACT / f"table1_retest_medians_rhoV2x{s}.csv"))


def compute(sd, rt):
    N = {}
    med_rel = {p: sd.groupby(["region", "arm"])[f"relsd_{p}"].median() * 100 for p in PARAMS}
    N["relsd_range_pct"] = {p: {g: rng([med_rel[p][(r, a)] for r in GM for a in arms])
                                for g, arms in groups.items()} for p, groups in RELSD_GROUPS.items()}
    med_mean = {p: sd.groupby(["region", "arm"])[f"mean_{p}"].median() for p in PARAMS}
    N["ratio_to_nine"] = {}
    for p, label, arms, regions in RATIOS:
        vals = [med_mean[p][(r, a)] / med_mean[p][(r, "A8_all")] for r in regions for a in arms]
        N["ratio_to_nine"][f"{p}: {label}"] = rng(vals, 2)
    wcv = {}
    for p in PARAMS:
        for arm in ARMS:
            for r in GM:
                q = rt[(rt.arm == arm) & (rt.region == r)].pivot(index="sub", columns="ses", values=p).dropna()
                wcv[(p, arm, r)] = 100 * float(C.wcv_pairs(q["ses-01"].to_numpy(), q["ses-02"].to_numpy()))
    N["wcv_pct"] = {p: {a: {r: wcv[(p, a, r)] for r in GM} for a in ARMS} for p in PARAMS}
    N["wcv_median_over_regions_pct"] = {p: {a: float(np.median([wcv[(p, a, r)] for r in GM])) for a in ARMS}
                                        for p in PARAMS}
    N["wcv_D49_3shell_rho_pct"] = N["wcv_median_over_regions_pct"]["rho"]["A2_D49"]
    N["pooled_relsd_pct"] = {p: {a: 100 * float(np.median(sd[sd.arm == a][f"relsd_{p}"])) for a in ARMS}
                             for p in PARAMS}
    N["pooled_relsd_A2_D49_rho_pct"] = N["pooled_relsd_pct"]["rho"]["A2_D49"]
    N["table1_top"] = {}
    for r in SHOW:
        for p in PARAMS:
            N["table1_top"][f"{r} {p}"] = {}
            for a in ARMS:
                x = sd[(sd.region == r) & (sd.arm == a)][f"mean_{p}"].to_numpy(float)
                N["table1_top"][f"{r} {p}"][a] = [float(x.mean()), float(x.std(ddof=1))]
    N["n_subjects"] = int(sd["sub"].nunique())
    N["n_retest_pairs"] = int(rt["sub"].nunique())
    return N


def show(N):
    print(f"subjects {N['n_subjects']}, retest subjects {N['n_retest_pairs']}")
    print("\nPosterior SD / mean, % (min-max over 5 regions and the arms of a group; median over subjects)")
    for p, g in N["relsd_range_pct"].items():
        print(f"  {p:4s} " + "   ".join(f"{k} {v[0]:.0f}-{v[1]:.0f}" for k, v in g.items()))
    print("\nRatio to the nine-shell cohort median")
    for k, v in N["ratio_to_nine"].items():
        print(f"  {k}: {v[0]:.2f}-{v[1]:.2f}")
    print("\nwCV, % (median over 5 regions)")
    print("  " + " " * 5 + "".join(f"{a:>12s}" for a in ARMS))
    for p in PARAMS:
        print(f"  {p:5s}" + "".join(f"{N['wcv_median_over_regions_pct'][p][a]:12.1f}" for a in ARMS))
    print(f"  D49 3-shell rho wCV {N['wcv_D49_3shell_rho_pct']:.1f} %")
    print("\nwCV, % per region")
    for p in PARAMS:
        for a in ARMS:
            print(f"  {p:4s} {a:11s} " + "  ".join(f"{r[:6]} {N['wcv_pct'][p][a][r]:5.1f}" for r in GM))
    print("\nPooled SD/mean, % (median over subjects x 5 regions)")
    print("  " + " " * 5 + "".join(f"{a:>12s}" for a in ARMS))
    for p in PARAMS:
        print(f"  {p:5s}" + "".join(f"{N['pooled_relsd_pct'][p][a]:12.0f}" for a in ARMS))
    print(f"  A2_D49 rho {N['pooled_relsd_A2_D49_rho_pct']:.0f} %")
    print("\nTable 1 top block, mean +- SD over subjects")
    print("  " + " " * 24 + "".join(f"{a:>16s}" for a in ARMS))
    for k, v in N["table1_top"].items():
        print(f"  {k:24s}" + "".join(f"{v[a][0]:9.2f} +-{v[a][1]:5.2f}" for a in ARMS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", action="store_true", help="use the original-library tables (regression check)")
    ap.add_argument("--partial", action="store_true", help="use the *_partial tables from aggregate.py --partial")
    args = ap.parse_args()
    tag = "original" if args.original else "rhoV2x" + ("_partial" if args.partial else "")
    N = compute(*load(args.original, args.partial))
    show(N)
    out = HERE / f"abstract_numbers_{tag}.json"
    out.write_text(json.dumps(N, indent=1))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
