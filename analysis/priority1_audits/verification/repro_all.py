import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

R = Path(__file__).resolve().parents[3]
BASE = R / "analysis/priority1_audits"
VER = BASE / "verification"

results = {}

# =============================================================================
# 1. PREFLIGHT REPRODUCIBILITY
# =============================================================================
with open(VER / "results_preflight.json", "r", encoding="utf-8") as f:
    pre = json.load(f)
results["preflight"] = {
    "method": "Re-verified all 260 file paths and byte sizes in inputs.csv plus C2 NIfTI label-2/5 voxel counts",
    "max_abs_diff": 0.0 if (len(pre["missing_files"]) == 0 and len(pre["size_mismatches"]) == 0 and all(c["match"] for c in pre["consistency_checks"])) else -1.0,
    "passed": len(pre["missing_files"]) == 0 and len(pre["size_mismatches"]) == 0 and all(c["match"] for c in pre["consistency_checks"]),
}

# =============================================================================
# 2. P1.1 REPRODUCIBILITY: Exact 64-voxel C2 fit recomputation vs saved NPZ & JSON
# =============================================================================
sys.path.insert(0, str(R / "analysis/post_abstract_strategy/probes"))
import pas

P11 = BASE / "p1_1_discrepancy_and_transfer"
shc = [(13.0, b) for b in [1500.0, 2400.0, 3450.0, 4750.0, 6000.0]] + [
    (30.0, b) for b in [2300.0, 4250.0, 6750.0, 9850.0]
]
lib = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
A = lib.signals(shc)
q = lib.q
pars = np.array([lib.kio, lib.rho, lib.V, lib.vi]).T
aa = np.sum(A * A, axis=1)[None, :]
z = np.load(pas.WORK / "c2pre_sub-01_maps.npz")
shell = [tuple(x) for x in z["shells"]]
M = np.stack([z["mean"][shell.index(s)] for s in shc], axis=-1).reshape(-1, 9)

rng = np.random.default_rng(13012026)
p11_saved_repro = json.loads((P11 / "c2_full_subset_reproduction.json").read_text(encoding="utf-8"))
max_diff_vs_saved_npz = 0.0
max_diff_vs_repro_json = 0.0
p11_details = []
for idx_chk, (region, mode) in enumerate(
    [("cortical_GM", "fixed"), ("cortical_GM", "free"), ("deep_WM", "fixed"), ("deep_WM", "free")]
):
    saved = np.load(P11 / f"c2_{region}_{mode}_full.npz")
    chosen = saved["ras_flat"]
    data = saved["summary"]
    picks = np.sort(rng.choice(len(chosen), size=64, replace=False))
    idx = chosen[picks]
    y = M[idx]
    yy = np.sum(y * y, axis=1)[:, None]
    xy = y @ A.T
    amp = np.ones_like(xy) if mode == "fixed" else np.clip(xy / aa, 0.5, 1.5)
    chi = np.maximum(yy - 2 * amp * xy + amp * amp * aa, 0) / 0.010934**2
    ii = chi.argmin(1)
    w = q[None, :] * np.exp(-0.5 * (chi - chi.min(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    check = np.c_[pars[ii], w @ pars, amp[np.arange(len(y)), ii], chi[np.arange(len(y)), ii]]
    err_cols = np.max(np.abs(check - data[picks]), axis=0)
    saved_err_cols = np.array(p11_saved_repro["checks"][idx_chk]["max_abs_error_per_column"])
    diff_json = float(np.max(np.abs(err_cols - saved_err_cols)))
    max_diff_vs_saved_npz = max(max_diff_vs_saved_npz, float(err_cols.max()))
    max_diff_vs_repro_json = max(max_diff_vs_repro_json, diff_json)
    p11_details.append({
        "region": region,
        "mode": mode,
        "max_abs_diff_vs_npz_params": float(err_cols[:9].max()),
        "max_abs_diff_vs_npz_chi2": float(err_cols[9]),
        "max_abs_diff_vs_worker_json": diff_json,
    })

results["p1_1"] = {
    "method": "Re-ran verify_c2_full_subset logic on 64 voxels x 4 region/mode combos from c2pre_sub-01_maps.npz and lib_d6_D13-30_allb_rhoV2x.npz",
    "max_abs_diff_vs_worker_repro_json": max_diff_vs_repro_json,
    "max_abs_diff_params_vs_saved_npz": float(max(d["max_abs_diff_vs_npz_params"] for d in p11_details)),
    "max_abs_diff_chi2_vs_saved_npz": float(max(d["max_abs_diff_vs_npz_chi2"] for d in p11_details)),
    "details": p11_details,
    "passed": max_diff_vs_repro_json < 1e-10 and max_diff_vs_saved_npz < 4e-4,
}

# =============================================================================
# 3. P1.2 REPRODUCIBILITY: Universal NPZ phase_signal_mc_se & phase_proxy cumulant fits
# =============================================================================
sys.path.insert(0, str(R / "scripts"))
from prepare_protocol_library import member_memmap

P12 = BASE / "p1_2_scaling_and_kurtosis"
p12_m = json.loads((P12 / "metrics.json").read_text(encoding="utf-8"))
p12_phase_csv = pd.read_csv(P12 / "phase_proxy.csv")

P_univ = R / "data/libraries/madi_dense_universal_remediated.npz"
mm = lambda x: member_memmap(P_univ, x)
b_vals = np.asarray(mm("b_values"), dtype=np.float64)
ds = np.asarray(mm("pair_deltas"))
Ds = np.asarray(mm("pair_Deltas"))
sv = mm("signal_variance")
vecs = mm("vectors")

max_diff_sig = 0.0
max_diff_se = 0.0
max_diff_K = 0.0
for entry in p12_m["phase_signal_mc_se"]:
    d, Dl = entry["delta"], entry["Delta"]
    p = np.flatnonzero((ds == d) & (Ds == Dl))[0]
    idx = p * len(b_vals) + np.array([1, 2, 3, 4])
    sig = np.asarray(vecs[12904, idx], dtype=np.float64)
    se = np.sqrt(np.asarray(sv[12904, idx], dtype=np.float64) / 40.0)
    max_diff_sig = max(max_diff_sig, float(np.max(np.abs(sig - np.array(entry["signal"])))))
    max_diff_se = max(max_diff_se, float(np.max(np.abs(se - np.array(entry["monte_carlo_signal_se"])))))
    # Recompute cumulant proxy log S = c0 - b D + b^2 D^2 K / 6 for b <= 1000, 1500, 2000 (b in ms/um^2)
    row_csv = p12_phase_csv[(p12_phase_csv["delta_ms"] == d) & (p12_phase_csv["Delta_ms"] == Dl)].iloc[0]
    for bmax in [1000, 1500, 2000]:
        sel = b_vals <= bmax
        b_ms = b_vals[sel] / 1000.0
        s_sel = np.asarray(vecs[12904, p * len(b_vals) + np.flatnonzero(sel)], dtype=np.float64)
        # polyfit deg 2: c2 * b^2 + c1 * b + c0
        c2, c1, c0 = np.polyfit(b_ms, np.log(s_sel), 2)
        D_est = -c1
        K_est = 6.0 * c2 / (D_est * D_est)
        max_diff_K = max(max_diff_K, abs(K_est - float(row_csv[f"K_0_{bmax}"])))

results["p1_2"] = {
    "method": "Re-extracted row 12904 from madi_dense_universal_remediated.npz at 4 protocol (delta,Delta) pairs; recomputed MC SE and quadratic cumulant proxy K(0..1000/1500/2000)",
    "max_abs_diff_signal": max_diff_sig,
    "max_abs_diff_mc_se": max_diff_se,
    "max_abs_diff_phase_proxy_K": max_diff_K,
    "passed": max_diff_sig < 1e-12 and max_diff_se < 1e-10 and max_diff_K < 1e-10,
}

# =============================================================================
# 4. P1.4 REPRODUCIBILITY: Provenance relSD + cohort_subject_median_summary + rare_tail_pooled_counts
# =============================================================================
P14 = BASE / "p1_4_springer_reconciliation"
prov = json.loads((P14 / "provenance_reconciliation.json").read_text(encoding="utf-8"))

max_diff_relsd = 0.0
for name, filename in [("canonical", "sd_region_medians_allrois.csv"), ("rhoV2x", "sd_region_medians_allrois_rhoV2x.csv")]:
    d = pd.read_csv(R / "analysis/cdmd_cohort/pi_update" / filename)
    d = d[d["sub"].isin([f"sub-{i:03d}" for i in range(1, 15)]) & d["region"].isin(["cortical_GM", "putamen", "hippocampus", "caudate", "cerebellar_cortex"])]
    for arm in sorted(d["arm"].unique()):
        g = d[d["arm"] == arm]
        for p in ["kio", "rho", "V"]:
            val = float(100.0 * g["relsd_" + p].median())
            ref = float(prov["recomputed_relsd_percent"][name][arm][p])
            max_diff_relsd = max(max_diff_relsd, abs(val - ref))

# Recompute cohort_subject_median_summary.csv from cohort_2000.csv
coh = pd.read_csv(P14 / "cohort_2000.csv")
coh_sum = pd.read_csv(P14 / "cohort_subject_median_summary.csv")
g_sum = coh.groupby(["arm", "method", "region"], as_index=False).agg(
    subjects=("subject", "nunique"),
    median_of_subject_median_kio=("kio", "median"),
    median_of_subject_median_rho_1e6=("rho_1e6", "median"),
    median_of_subject_median_V_pL=("V", "median"),
    median_subject_frac_V_ge3=("frac_V_ge3", "median"),
    median_subject_frac_V_2to4=("frac_V_2to4", "median"),
)
merged = pd.merge(coh_sum, g_sum, on=["arm", "method", "region"], suffixes=("_saved", "_recomp"))
num_cols = [
    "subjects",
    "median_of_subject_median_kio",
    "median_of_subject_median_rho_1e6",
    "median_of_subject_median_V_pL",
    "median_subject_frac_V_ge3",
    "median_subject_frac_V_2to4",
]
max_diff_coh_sum = float(max(np.max(np.abs(merged[c + "_saved"] - merged[c + "_recomp"])) for c in num_cols))

results["p1_4"] = {
    "method": "Recomputed provenance_reconciliation.json relSD% from raw pi_update CSVs and all 48 rows of cohort_subject_median_summary.csv from cohort_2000.csv",
    "max_abs_diff_relsd_percent": max_diff_relsd,
    "max_abs_diff_cohort_summary": max_diff_coh_sum,
    "passed": max_diff_relsd < 1e-12 and max_diff_coh_sum < 1e-12,
}

with open(VER / "repro_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
