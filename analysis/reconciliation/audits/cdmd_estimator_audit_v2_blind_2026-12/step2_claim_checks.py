"""Step 2 companion checks (written AFTER independent_branches.json was locked, sha256 79fef92e...).

Recomputes from raw/ the few REPORT.md / DEVIATIONS.md numbers that the locked Step 1 verifier did not tabulate,
so each claim can be classified. It does not change any Step 1 verdict. Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/step2_claim_checks.py
Writes step2_claim_checks_output.txt next to this file.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RAW = REPO / "analysis/2026-12-14_cdmd_estimator_audit_v2/raw"
FITS = REPO / "analysis/cdmd_cohort/finegrid/fits"
FIRST = [f"sub-{n:03d}" for n in range(1, 15)]
REPS = [f"sub-{n:03d}" for n in range(1, 8)]
ARMS = ["A1_D19", "A2_D49"]
RIDX = {"cortical_GM": 0, "caudate": 1, "putamen": 2, "cerebellar_cortex": 4}
OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def opp(a1, a2):
    return int(sum((a1[i] - a1[j]) * (a2[i] - a2[j]) < 0 for i, j in itertools.combinations(range(len(a1)), 2)))


def shap(f):
    phi = np.zeros(3)
    bits = (4, 2, 1)
    for perm in itertools.permutations(range(3)):
        S = 0
        for p in perm:
            phi[p] += f[S | bits[p]] - f[S]
            S |= bits[p]
    return phi / 6


def load(p, keys=None):
    with np.load(p) as z:
        return {k: z[k] for k in (keys or z.files)}


# 1. reference state vs replay, voxelwise, all four outputs (deviation 1)
log("== 1. Reference state vs Step 1 replay, voxelwise (deviation 1 / DEVIATIONS.md:17-30)")
worst = np.zeros((2, 4))
n_abs_fail = 0
for folder in ("perturb", "validate", "fullmask"):
    for p in sorted((RAW / "A" / folder).glob("*.npz")):
        sub, ses, arm = p.stem.split("_", 2)
        a = load(p, ["ras_idx", "means"])
        r = load(RAW / "A/replay" / f"{sub}_{ses}_{arm}.npz", ["ras_idx", "replay"])
        loc = {v: i for i, v in enumerate(r["ras_idx"])}
        ix = np.array([loc[v] for v in a["ras_idx"]])
        d = np.abs(r["replay"][ix] - a["means"][:, 0])
        rel = d / np.abs(r["replay"][ix])
        worst[0] = np.maximum(worst[0], d.max(0))
        worst[1] = np.maximum(worst[1], rel.max(0))
        n_abs_fail += int(d.max() > 1e-9)
log(f"  worst abs (k, rho, V, vi) {worst[0]}; worst rel {worst[1]}; jobs failing an all-column abs 1e-9: {n_abs_fail}/56")
log(f"  prereg per-output tolerances (k abs 1e-6, rho/V rel 1e-9, vi abs 1e-9): "
    f"{'PASS' if worst[0,0] <= 1e-6 and worst[1,1] <= 1e-9 and worst[1,2] <= 1e-9 and worst[0,3] <= 1e-9 else 'FAIL'}")

# 2. Stage B cortex: direction counts and |mu| < |P+pi| counts (REPORT.md:77-81)
log("\n== 2. Stage B cortex interventions: direction counts, |mu| < |P+pi| (w0.02_zero) (REPORT.md:77-81)")
rows = {}
for p in sorted((RAW / "B/perturb_cortex").glob("*.npz")):
    sub, ses, arm = p.stem.split("_", 2)
    z = load(p, ["means", "states", "cf"])
    st = [str(s) for s in z["states"]]
    for j, s in enumerate(st[1:]):
        d = np.median(z["means"][:, j + 1, 0]) - np.median(z["means"][:, 0, 0])
        phi = shap(np.median(z["cf"][:, 0, j, :], 0))
        rows.setdefault((s, arm), []).append((d, phi))
for (s, arm), v in sorted(rows.items()):
    d = np.array([x[0] for x in v])
    geo = np.array([x[1][0] + x[1][1] for x in v])
    mu = np.array([x[1][2] for x in v])
    log(f"  {s:15s} {arm}: positive {int((d > 0).sum())}/14; geometry sign = total {int((np.sign(geo) == np.sign(d)).sum())}/14; "
        f"|mu| < |P+pi| {int((np.abs(mu) < np.abs(geo)).sum())}/14")

# 3. control-region opposite ranges; cerebellar directions (REPORT.md:85-91)
log("\n== 3. Control regions (first visits, 16 interventions + reference): opposite ranges (REPORT.md:85-91)")
med = {}
for p in sorted((RAW / "B/perturb_controls").glob("*.npz")):
    sub, ses, arm = p.stem.split("_", 2)
    z = load(p, ["means", "states", "region"])
    st = [str(s) for s in z["states"]]
    for r, ri in RIDX.items():
        m = z["region"] == ri
        if m.any():
            for j, s in enumerate(st):
                med[(sub, arm, r, s)] = float(np.median(z["means"][m, j, 0]))
for r in ("caudate", "putamen", "cerebellar_cortex"):
    c = [opp([med[(s, "A1_D19", r, x)] for s in FIRST], [med[(s, "A2_D49", r, x)] for s in FIRST]) for x in st[1:]]
    cr = opp([med[(s, "A1_D19", r, "reference")] for s in FIRST], [med[(s, "A2_D49", r, "reference")] for s in FIRST])
    log(f"  {r}: interventions {min(c)}-{max(c)}; including reference {min(c + [cr])}-{max(c + [cr])}")
    if r == "cerebellar_cortex":
        for x in st[1:]:
            if x.startswith(("s0", "s1", "all")):
                d1 = np.median([med[(s, "A1_D19", r, x)] - med[(s, "A1_D19", r, "reference")] for s in FIRST])
                d2 = np.median([med[(s, "A2_D49", r, x)] - med[(s, "A2_D49", r, "reference")] for s in FIRST])
                log(f"    cerebellar {x:15s} median dA1 {d1:+.3f} dA2 {d2:+.3f} same direction: {np.sign(d1) == np.sign(d2)}")

# 4. repeat opposite ranges (REPORT.md:92-99)
log("\n== 4. Repeats (7 people, 21 pairs): opposite ranges over 16 interventions (REPORT.md:92-99)")
medr = {}
for p in sorted((RAW / "B/perturb_repeat").glob("*.npz")):
    sub, ses, arm = p.stem.split("_", 2)
    z = load(p, ["means", "states", "region"])
    st = [str(s) for s in z["states"]]
    for r, ri in RIDX.items():
        m = z["region"] == ri
        for j, s in enumerate(st):
            medr[(sub, arm, r, s)] = float(np.median(z["means"][m, j, 0]))
for r in RIDX:
    c = [opp([medr[(s, "A1_D19", r, x)] for s in REPS], [medr[(s, "A2_D49", r, x)] for s in REPS]) for x in st[1:]]
    log(f"  {r}: {min(c)}-{max(c)}/21")

# 5. non-positive shell signal (REPORT.md:149-150)
log("\n== 5. Cortical voxels with a non-positive shell signal (REPORT.md:149-150)")
fr = []
for p in sorted((RAW / "B/variants").glob("*.npz")):
    z = load(p, ["signal"])
    fr.append(float((z["signal"] <= 0).any(1).mean()))
log(f"  median {np.median(fr):.4f}, max {np.max(fr):.4f} over {len(fr)} scan-arms")

# 6. SNR association with full-mask medians (REPORT.md:189)
log("\n== 6. Baseline SNR vs A1-A2 cortical difference (REPORT.md:189)")
snr, dif = [], []
for s in FIRST:
    nz = load(RAW / "A/noise" / f"{s}_ses-01.npz", ["sigma_abs", "s0_cortex_median"])
    snr.append(float(nz["s0_cortex_median"] / nz["sigma_abs"]))
    k = []
    for a in ARMS:
        z = load(RAW / "A/replay" / f"{s}_ses-01_{a}.npz", ["replay", "region"])
        k.append(np.median(z["replay"][z["region"] == 0, 0]))
    dif.append(k[0] - k[1])
log(f"  full-mask A1-A2: Spearman {spearmanr(snr, dif)[0]:+.3f}; SNR sub-001 {snr[0]:.1f}, diff {dif[0]:+.3f}")

# 7. erosion retention, first visits only vs all 21 (REPORT.md:170-174)
log("\n== 7. Erosion retention: all 21 scans vs first visits only (REPORT.md:170-174)")
for r, ri in RIDX.items():
    for lev in (1, 2):
        ret_all, ret_first = [], []
        for p in sorted((RAW / "B/erosion").glob("*.npz")):
            e = load(p, ["region", "depth"])
            m = e["region"] == ri
            f = float((e["depth"][m] >= lev).mean())
            ret_all.append(f)
            if "ses-01" in p.stem:
                ret_first.append(f)
        log(f"  {r} depth {lev}: median all-21 {np.median(ret_all):.3f}, first-14 {np.median(ret_first):.3f}")

# 8. resources (REPORT.md:40)
log("\n== 8. Peak memory over all job JSONs (REPORT.md:40)")
pk = max(json.loads(p.read_text(encoding="utf-8")).get("peak_mem_mb", 0) for p in RAW.rglob("*.json"))
log(f"  max peak_mem_mb {pk:.0f} MB ({pk / 1024:.2f} GiB)")

# 9. V4 with NaN voxels excluded (REPORT.md:59-60, deviation 3 proposal) - Class 2, descriptive
log("\n== 9. V4 (Class 2) with s0_mag <= 0 voxels excluded (descriptive; what proposed deviation 3 would show)")
k4 = {a: [] for a in ARMS}
for s in FIRST:
    for a in ARMS:
        z = load(RAW / "B/variants" / f"{s}_ses-01_{a}.npz", ["V4_magnitude_rician", "V4u_magnitude_uncorrected",
                                                              "V4s_magnitude_rician_temporal", "s0_mag"])
        ok = z["s0_mag"] > 0
        k4[a].append((np.median(z["V4_magnitude_rician"][ok, 0]), np.median(z["V4u_magnitude_uncorrected"][ok, 0]),
                      np.median(z["V4s_magnitude_rician_temporal"][ok, 0]),
                      np.median(z["V4u_magnitude_uncorrected"][:, 0]), np.median(z["V4s_magnitude_rician_temporal"][:, 0])))
for i, n in enumerate(["V4 (excl)", "V4u (excl)", "V4s (excl)", "V4u (all, as reported)", "V4s (all, as reported)"]):
    log(f"  {n:24s} opposite {opp([x[i] for x in k4['A1_D19']], [x[i] for x in k4['A2_D49']])}/91")

# 10. step 3 unsupported-mass definitions (REPORT.md:106-107 reports 0.0042; locked Step 1 gave 0.0037)
log("\n== 10. Step 3 primary unsupported mass under alternative summary definitions")
P = {}
for s in FIRST:
    with np.load(RAW / "B/step3" / f"{s}_ses-01.npz") as z:
        m = z["region"] == 0
        for a in ARMS:
            P[(s, a)] = np.exp(z[f"{a}_w0.02_zero_logP"][m].astype(float))
S0 = {k: v.mean(0) for k, v in P.items()}
per_pair_med, pooled_all14 = [], []
pooled_pair = []
for i, j in itertools.combinations(range(14), 2):
    keep = [FIRST[x] for x in range(14) if x not in (i, j)]
    share = sum(S0[(s, a)] for s in keep for a in ARMS) / (2 * len(keep))
    sup = share >= 0.01
    um = np.concatenate([P[(FIRST[x], a)][:, ~sup].sum(1) for x in (i, j) for a in ARMS])
    pooled_pair.append(um)
    per_pair_med.append(np.median(um))
log(f"  pooled over pairs' own voxels (locked Step 1): {np.median(np.concatenate(pooled_pair)):.4f}; "
    f"median of per-pair medians {np.median(per_pair_med):.4f}")
share_all = sum(S0.values()) / len(S0)
um_all = np.concatenate([P[k][:, share_all < 0.01].sum(1) for k in P])
log(f"  all-14 reference (no leave-two-out): {np.median(um_all):.4f}")

(HERE / "step2_claim_checks_output.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
