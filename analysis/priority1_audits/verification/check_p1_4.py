import json
import os
import numpy as np
import pandas as pd

BASE = "analysis/priority1_audits"
P14 = os.path.join(BASE, "p1_4_springer_reconciliation")
OUT = os.path.join(BASE, "verification", "results_p1_4.json")

with open(os.path.join(P14, "metrics.json"), "r", encoding="utf-8") as f:
    m = json.load(f)

with open(os.path.join(P14, "provenance_reconciliation.json"), "r", encoding="utf-8") as f:
    prov = json.load(f)

coh = pd.read_csv(os.path.join(P14, "cohort_2000.csv"))
coh_sum = pd.read_csv(os.path.join(P14, "cohort_subject_median_summary.csv"))
ctx_V = pd.read_csv(os.path.join(P14, "cohort_2000_cortex_V.csv"))
w15 = pd.read_csv(os.path.join(P14, "cohort_weight15_paired_2000.csv"))
w15_sum = pd.read_csv(os.path.join(P14, "weight15_subject_summary.csv"))
kio_ord = pd.read_csv(os.path.join(P14, "kio_GM_lt_WM_counts.csv"))
rare = pd.read_csv(os.path.join(P14, "rare_tail_pooled_counts.csv"))
p1_dig = pd.read_csv(os.path.join(P14, "paper_I_fig4a_digitized_approx.csv"))
p2_interp = pd.read_csv(os.path.join(P14, "paper_II_exact_param_interpolation.csv"))

# 1. Recompute pooled cortical V>=3, V>=5, V>=10 counts for L2s MAP & A8 MAP directly from cohort_2000_cortex_V.csv
l2s_map_V = ctx_V[(ctx_V["arm"] == "L2s") & (ctx_V["method"] == "MAP")]["V"]
a8_map_V = ctx_V[(ctx_V["arm"] == "A8") & (ctx_V["method"] == "MAP")]["V"]
a8_bay_V = ctx_V[(ctx_V["arm"] == "A8") & (ctx_V["method"] == "Bayes")]["V"]

l2s_map_ge3 = int((l2s_map_V >= 3.0).sum())
l2s_map_ge5 = int((l2s_map_V >= 5.0).sum())
l2s_map_ge10 = int((l2s_map_V >= 10.0).sum())
a8_map_ge3 = int((a8_map_V >= 3.0).sum())
a8_bay_ge3 = int((a8_bay_V >= 3.0).sum())

# 2. Recompute k_io(GM) < k_io(WM) subject counts directly from cohort_2000.csv
kio_col = [c for c in coh.columns if "kio" in c.lower()][0]
gm_df = coh[coh["region"] == "cortical_GM"][["subject", "arm", "method", kio_col]].rename(columns={kio_col: "kio_GM"})
wm_df = coh[coh["region"] == "cerebral_WM"][["subject", "arm", "method", kio_col]].rename(columns={kio_col: "kio_WM"})
gm_wm = gm_df.merge(wm_df, on=["subject", "arm", "method"])
gm_wm["lt"] = gm_wm["kio_GM"] < gm_wm["kio_WM"]
lt_counts = gm_wm.groupby(["arm", "method"])["lt"].sum().to_dict()

# 3. Verify paired four-shell baseline equivalence between cohort_2000.csv (L2s) and cohort_weight15_paired_2000.csv (four_measured_baseline)
l2s_base = coh[coh["arm"] == "L2s"].sort_values(["subject", "method", "region"]).reset_index(drop=True)
w15_base = w15[w15["arm"] == "four_measured_baseline"].sort_values(["subject", "method", "region"]).reset_index(drop=True)
common_num = [c for c in l2s_base.columns if c in w15_base.columns and pd.api.types.is_numeric_dtype(l2s_base[c])]
paired_max_diff = float(max(np.max(np.abs(l2s_base[c].to_numpy() - w15_base[c].to_numpy())) for c in common_num))

# 4. Recompute cortical MAP subject-median V & frac_V_ge3 for four_measured_baseline and 15_anchor_6750
w15_gm_base = w15[(w15["arm"] == "four_measured_baseline") & (w15["method"] == "MAP") & (w15["region"] == "cortical_GM")]
w15_gm_anch = w15[(w15["arm"] == "15_anchor_6750") & (w15["method"] == "MAP") & (w15["region"] == "cortical_GM")]
v_col = "V"
ge3_col = "frac_V_ge3"
recomp_base_V = float(w15_gm_base[v_col].median())
recomp_base_ge3 = float(w15_gm_base[ge3_col].median())
recomp_anch_ge3 = float(w15_gm_anch[ge3_col].median())

# 5. Recompute Paper I Fig 4a median/max abs signal diff
p1_med_err = float(np.median(np.abs(p1_dig["digitized"] - p1_dig["library"])))
p1_max_err = float(np.max(np.abs(p1_dig["digitized"] - p1_dig["library"])))

# 6. Recompute provenance rhoV2x & canonical wCV directly from source table1_retest_medians CSVs
retest_can = pd.read_csv("analysis/cdmd_cohort/abstract/table1_retest_medians.csv")
retest_r2x = pd.read_csv("analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv")

# Check All 9 (A8_all) in retest CSVs
def get_all9_wcv(df_rt):
    sub = df_rt[df_rt.iloc[:, 0].astype(str).str.contains("A8|All 9", case=False, na=False)]
    return sub.to_dict(orient="records")

consistency_checks = [
    {
        "quantity": "Pooled L2s MAP cortical V>=3 pL voxel count (of 28,000)",
        "readme_value": 13997,
        "recomputed_value": l2s_map_ge3,
        "match": l2s_map_ge3 == 13997 and l2s_map_ge5 == 10215 and l2s_map_ge10 == 451,
    },
    {
        "quantity": "Pooled A8 MAP / Bayes cortical V>=3 pL voxel counts",
        "readme_value": [12, 41],
        "recomputed_value": [a8_map_ge3, a8_bay_ge3],
        "match": a8_map_ge3 == 12 and a8_bay_ge3 == 41,
    },
    {
        "quantity": "k_io(GM) < k_io(WM) subject counts (L2s MAP=14/14, all others=0/14)",
        "readme_value": {"L2s_MAP": 14, "others_max": 0},
        "recomputed_value": {
            "L2s_MAP": int(lt_counts[("L2s", "MAP")]),
            "others_max": int(max(v for k, v in lt_counts.items() if k != ("L2s", "MAP"))),
        },
        "match": lt_counts[("L2s", "MAP")] == 14 and all(v == 0 for k, v in lt_counts.items() if k != ("L2s", "MAP")),
    },
    {
        "quantity": "Paired 4-shell baseline equivalence max abs diff (168 rows)",
        "readme_value": 0.0,
        "recomputed_value": paired_max_diff,
        "match": paired_max_diff == 0.0 and len(l2s_base) == 168,
    },
    {
        "quantity": "15-pt weighting cortical MAP: baseline V=2.872 pL, frac_ge3=49.5%; anchor_6750 frac_ge3=42.4%",
        "readme_value": [2.872, 0.495, 0.424],
        "recomputed_value": [round(recomp_base_V, 3), round(recomp_base_ge3, 4), round(recomp_anch_ge3, 4)],
        "match": abs(recomp_base_V - 2.872227) < 1e-3 and abs(recomp_base_ge3 - 0.495) < 1e-6 and abs(recomp_anch_ge3 - 0.424) < 1e-6,
    },
    {
        "quantity": "Paper I Fig 4a median abs signal difference vs digitized pixels",
        "readme_value": m["springer_forward_digitization"]["error_summary_vs_digitized_pixels"]["paper_I_Fig4a"]["median_abs_signal_difference"],
        "recomputed_value": p1_med_err,
        "match": abs(p1_med_err - m["springer_forward_digitization"]["error_summary_vs_digitized_pixels"]["paper_I_Fig4a"]["median_abs_signal_difference"]) < 1e-12,
    },
]

unit_checks = {
    "sigma_m_exact": m["cohort_fit"]["model_noise_sigma_m"] == 0.010934,
    "n_subjects": m["cohort_fit"]["subjects"] == 14,
    "fractions_in_0_1": bool(
        coh_sum["median_subject_frac_V_ge3"].between(0, 1).all()
        and coh_sum["median_subject_frac_V_2to4"].between(0, 1).all()
        and w15_sum["median_subject_frac_V_ge3"].between(0, 1).all()
    ),
    "V_positive_pL": bool((ctx_V["V"] > 0).all()),
    "kio_nonneg_s-1": bool((coh[kio_col] >= 0).all()),
    "wcv_percentages_in_0_100": all(
        0 <= v <= 100
        for d in [prov["comparisons"]["all9_rho_wcv_percent"], prov["comparisons"]["all9_kio_wcv_percent"]]
        for v in d.values()
    ),
    "retest_csv_check_canonical": get_all9_wcv(retest_can)[:2],
    "retest_csv_check_rhoV2x": get_all9_wcv(retest_r2x)[:2],
}

out = {
    "consistency_checks": consistency_checks,
    "unit_checks": unit_checks,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("P1.4 CHECKS:")
for c in consistency_checks:
    print(f"  [{c['match']}] {c['quantity']}: readme={c['readme_value']} recomp={c['recomputed_value']}")
print("P1.4 UNIT CHECKS:", json.dumps(unit_checks, indent=2))
