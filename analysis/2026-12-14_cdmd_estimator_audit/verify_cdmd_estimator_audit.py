"""Standalone verifier: recomputes every reported number from raw/step*/ files (never from runner summaries).

Run from the repo root:  PYTHONDONTWRITEBYTECODE=1 python analysis/2026-12-14_cdmd_estimator_audit/verify_cdmd_estimator_audit.py
Save stdout as verify_cdmd_estimator_audit_output.txt.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = json.loads((HERE / "config/audit_config.json").read_text(encoding="utf-8"))
RI = CFG["stored_region_index"]
REGIONS = CFG["regions"]
ARMS = CFG["primary_arms"]
TOL = CFG["step1"]["tolerance"]
MISS = (CFG["missing_direction_scan"]["sub"], CFG["missing_direction_scan"]["ses"])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def subs(n):
    return [f"sub-{i:03d}" for i in range(1, n + 1)]


def opposite(x, y):
    i, j = np.triu_indices(len(x), 1)
    dx, dy = np.asarray(x)[i] - np.asarray(x)[j], np.asarray(y)[i] - np.asarray(y)[j]
    return int((dx * dy < 0).sum()), int(len(dx))


def repeat_stats(first, rep):
    d = np.asarray(rep) - np.asarray(first)
    sw = np.sqrt((d ** 2).sum() / (2 * len(d)))
    return dict(n=len(d), shift=d.mean(), s_w=sw, margin=1.96 * np.sqrt(2) * sw)


def load_dir(d: Path):
    jobs = {}
    for f in sorted(d.glob("*.npz")):
        sub, ses, *arm = f.stem.split("_")
        with np.load(f) as z:
            jobs[(sub, ses, "_".join(arm))] = {k: z[k] for k in z.files}
        meta = f.with_suffix(".json")
        jobs[(sub, ses, "_".join(arm))]["_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    return jobs


def step1(mode_dir: Path):
    jobs = load_dir(mode_dir)
    print(f"\n## Step 1 replay - {mode_dir.name} - {len(jobs)} jobs")
    if not jobs:
        return
    err = np.max([np.abs(j["replay"] - j["stored"]).max(0) for j in jobs.values()], axis=0)
    rel = np.max([(np.abs(j["replay"] - j["stored"]) / np.abs(j["stored"])).max(0) for j in jobs.values()], axis=0)
    print(f"max |replay - stored|: kio {err[0]:.3e} s^-1, rho {err[1]:.3e}, V {err[2]:.3e}, vi {err[3]:.3e}")
    print(f"max relative error: kio {rel[0]:.3e}, rho {rel[1]:.3e}, V {rel[2]:.3e}, vi {rel[3]:.3e}")
    ok = err[0] <= TOL["kio_abs"] and err[3] <= TOL["vi_abs"] and rel[1] <= TOL["rho_rel"] and rel[2] <= TOL["V_rel"]
    print(f"replay within prereg tolerance: {ok}")
    nv = sum(j["_meta"]["n_vox"] for j in jobs.values())
    wall = sum(j["_meta"]["wall_total_s"] for j in jobs.values())
    peak = max(j["_meta"]["peak_mem_mb"] for j in jobs.values())
    print(f"voxels replayed {nv}, total wall {wall:.1f} s, max peak memory {peak:.0f} MB")
    print("fit_triples per arm:", sorted({(k[2], tuple(map(tuple, j['_meta']['fit_triples']))) for k, j in jobs.items()}))
    dev = []
    for k, j in jobs.items():
        for D, pc in j["_meta"]["prep_counts"].items():
            used = {f"{b:g}" for (_d, DD, b) in j["_meta"]["fit_triples"] if int(DD) == int(D)}
            for b, n in pc["shells"].items():
                if b in used and n != 64 and not (b in ("1500", "2300") and n == 32):
                    dev.append((k, D, b, n))
            if pc["n_b0"] != 50:
                dev.append((k, D, "b0", pc["n_b0"]))
    print("shell count deviations in fitted shells (expected 64; 32 at b1500/b2300; b0 50):", dev or "none")
    have = {(s, ses) for s, ses, _ in jobs}
    if not all((s, "ses-01") in have for s in subs(14)):
        print("(first-visit set incomplete: ordering statistics skipped)")
        return
    med = {(k[0], k[1], k[2], r): float(np.median(j["replay"][j["region"] == RI[r], 0]))
           for k, j in jobs.items() for r in REGIONS}
    print("\nregion | A1 vs A2 first-visit opposite pairs")
    for r in REGIONS:
        x = [med[(s, "ses-01", ARMS[0], r)] for s in subs(14)]
        y = [med[(s, "ses-01", ARMS[1], r)] for s in subs(14)]
        print(f"{r:18s} {opposite(x, y)[0]}/{opposite(x, y)[1]}")
    if mode_dir.name == "full":
        csvp = REPO / "analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv"
        rows = list(csv.DictReader(csvp.open(encoding="utf-8-sig")))
        worst = 0.0
        for row in rows:
            key = (row["sub"], "ses-01", row["arm"], row["region"])
            if key in med:
                worst = max(worst, abs(med[key] - float(row["mean_kio"])))
        print(f"full-mask first-visit medians vs stored CSV: max |diff| {worst:.2e} s^-1 "
              f"(tol {TOL['regional_median_vs_csv_abs']}) -> {worst <= TOL['regional_median_vs_csv_abs']}")
    if all((s, "ses-02") in have for s in subs(7)):
        print("\ncortical_GM repeat statistics (RDR §1 conventions), with and without", "_".join(MISS))
        r = "cortical_GM"
        for drop in (False, True):
            keep = [s for s in subs(7) if not (drop and s == MISS[0])]
            tag = "excl" if drop else "all "
            for arm in ARMS:
                f = [med[(s, "ses-01", arm, r)] for s in keep]
                g = [med[(s, "ses-02", arm, r)] for s in keep]
                st = repeat_stats(f, g)
                print(f"  {tag} {arm}: n {st['n']}, shift {st['shift']:+.3f}, s_w {st['s_w']:.3f}, "
                      f"margin {st['margin']:.3f}, repeat opposite {opposite(f, g)[0]}/{opposite(f, g)[1]}")
            a1f = [med[(s, "ses-01", ARMS[0], r)] for s in keep]
            a2g = [med[(s, "ses-02", ARMS[1], r)] for s in keep]
            a2f = [med[(s, "ses-01", ARMS[1], r)] for s in keep]
            a1g = [med[(s, "ses-02", ARMS[0], r)] for s in keep]
            print(f"  {tag} cross A1.1 vs A2.2 {opposite(a1f, a2g)[0]}/{opposite(a1f, a2g)[1]}, "
                  f"A2.1 vs A1.2 {opposite(a2f, a1g)[0]}/{opposite(a2f, a1g)[1]}")


def step2(mode_dir: Path):
    jobs = load_dir(mode_dir)
    print(f"\n## Step 2 perturbations - {mode_dir.name} - {len(jobs)} jobs")
    if not jobs:
        return
    names = [str(n) for n in next(iter(jobs.values()))["names"]]
    wall = sum(j["_meta"]["wall_total_s"] for j in jobs.values())
    print(f"interventions {len(names)}; total wall {wall:.1f} s; "
          f"max peak {max(j['_meta']['peak_mem_mb'] for j in jobs.values()):.0f} MB")
    for r in REGIONS:
        for arm in ARMS:
            ks = [k for k in jobs if k[2] == arm]
            sel = [(jobs[k]["kio"][jobs[k]["region"] == RI[r]]) for k in ks]
            sel = [s for s in sel if len(s)]
            if not sel:
                continue
            print(f"{r} {arm} (n scans {len(sel)}): signed change in regional median k_io, s^-1 "
                  f"[min / median / max over scans]")
            for c, n in enumerate(names[1:], 1):
                d = np.array([np.median(s[:, c]) - np.median(s[:, 0]) for s in sel])
                print(f"  {n:22s} {d.min():+8.3f} {np.median(d):+8.3f} {d.max():+8.3f}")


def main():
    print("# verify_cdmd_estimator_audit")
    for p in ("config/audit_config.json", "prereg.md", "src/audit_core.py", "run_step1.py", "run_step2.py"):
        f = HERE / p
        if f.is_file():
            print(f"sha256 {sha(f)}  {p}")
    for step, fn in (("step1", step1), ("step2", step2)):
        root = HERE / "raw" / step
        if root.is_dir():
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                for f in sorted(d.glob("*.npz")):
                    print(f"sha256 {sha(f)}  raw/{step}/{d.name}/{f.name}")
                fn(d)


if __name__ == "__main__":
    main()
