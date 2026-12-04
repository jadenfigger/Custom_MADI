import json
import os
import numpy as np
import pandas as pd

BASE = "analysis/priority1_audits"
P12 = os.path.join(BASE, "p1_2_scaling_and_kurtosis")
OUT = os.path.join(BASE, "verification", "results_p1_2.json")

with open(os.path.join(P12, "metrics.json"), "r", encoding="utf-8") as f:
    m = json.load(f)

surf = pd.read_csv(os.path.join(P12, "surface.csv"))
beta_best = pd.read_csv(os.path.join(P12, "beta_best.csv"))
beta_full_prof = pd.read_csv(os.path.join(P12, "beta_full_profiles.csv"))
beta_full_cases = pd.read_csv(os.path.join(P12, "beta_full_cases.csv"))
roi_sens = pd.read_csv(os.path.join(P12, "roi_mean_sensitivity.csv"))
phase = pd.read_csv(os.path.join(P12, "phase_proxy.csv"))
rep_best = pd.read_csv(os.path.join(P12, "replicated_best.csv"))
num_chk = pd.read_csv(os.path.join(P12, "numerical_checks.csv"))

# 1. Surface checks
n_rows = len(surf)
n_pairs = len(surf[["delta_ms", "Delta_ms"]].drop_duplicates())
n_tissues = int(surf["tissue_id"].nunique()) if "tissue_id" in surf.columns else int(len(surf) // n_pairs)
frac_teff = float(surf["dlnV_dlnteff"].notna().mean())
frac_delta = float(surf["dlnV_dlndelta_at_teff"].notna().mean())

# Check protocol coordinate (delta=6, Delta=13) V_median
p6_13 = surf[(surf["delta_ms"] == 6) & (surf["Delta_ms"] == 13)]
p6_13_V_med = float(p6_13["V_fit_pL"].median()) if "V_fit_pL" in surf.columns else float(p6_13[[c for c in surf.columns if "V" in c][0]].median())

# 2. Full-ROI beta primary checks from beta_full_profiles.csv + beta_full_cases.csv
prof = beta_full_prof.merge(beta_full_cases, on="case")

def summarize_region_profiles(df_reg):
    best_betas = []
    dchi2_zeros = []
    widths = []
    for cid, g in df_reg.groupby("case"):
        g = g.sort_values("beta")
        idx = g["chi2"].idxmin()
        min_c = g.loc[idx, "chi2"]
        best_betas.append(float(g.loc[idx, "beta"]))
        z = g[np.isclose(g["beta"], 0.0)]["chi2"].iloc[0]
        dchi2_zeros.append(float(z - min_c))
        le1 = g[g["chi2"] - min_c <= 1.0]["beta"]
        widths.append(float(le1.max() - le1.min()))
    return {
        "n": len(best_betas),
        "median_beta": float(np.median(best_betas)),
        "min_beta": float(np.min(best_betas)),
        "max_beta": float(np.max(best_betas)),
        "median_dchi2_zero": float(np.median(dchi2_zeros)),
        "median_width": float(np.median(widths)),
    }

gm_sum = summarize_region_profiles(prof[(prof["type"] == "human") & (prof["detail"].astype(str).str.contains("cortical_GM"))])
wm_sum = summarize_region_profiles(prof[(prof["type"] == "human") & (prof["detail"].astype(str).str.contains("cerebral_WM"))])

# 3. Replicated noisy controls check
closed_betas = rep_best[rep_best["type"] == "closed"]["beta"]
closed_in_gm = float(((closed_betas >= gm_sum["min_beta"] - 1e-9) & (closed_betas <= gm_sum["max_beta"] + 1e-9)).mean())
sticks_betas = rep_best[rep_best["type"] == "sticks"]["beta"]
sticks_in_wm = float(((sticks_betas >= wm_sum["min_beta"] - 1e-9) & (sticks_betas <= wm_sum["max_beta"] + 1e-9)).mean())

# 4. Phase proxy check at (6, 13)
ph6_13 = phase[(phase["delta_ms"] == 6) & (phase["Delta_ms"] == 13)].iloc[0]
ph_col_1000 = "K_0_1000"

consistency_checks = [
    {
        "quantity": "surface.csv rows & finite teff-derivative fraction",
        "readme_value": m["surface"]["derivative_teff_fraction"],
        "recomputed_value": frac_teff,
        "match": abs(frac_teff - m["surface"]["derivative_teff_fraction"]) < 1e-12 and n_rows == 57960 and n_pairs == 805,
    },
    {
        "quantity": "surface.csv (delta=6, Delta=13) V_median (pL)",
        "readme_value": m["protocol_coordinates"][0]["V_median"],
        "recomputed_value": p6_13_V_med,
        "match": abs(p6_13_V_med - m["protocol_coordinates"][0]["V_median"]) < 1e-12,
    },
    {
        "quantity": "Full-ROI cortical_GM median beta",
        "readme_value": m["human_full_roi_primary"]["cortical_GM"]["median_beta"],
        "recomputed_value": gm_sum["median_beta"],
        "match": abs(gm_sum["median_beta"] - m["human_full_roi_primary"]["cortical_GM"]["median_beta"]) < 1e-12,
    },
    {
        "quantity": "Full-ROI cortical_GM median delta_chi2(beta=0)",
        "readme_value": m["human_full_roi_primary"]["cortical_GM"]["median_delta_chi2_zero"],
        "recomputed_value": gm_sum["median_dchi2_zero"],
        "match": abs(gm_sum["median_dchi2_zero"] - m["human_full_roi_primary"]["cortical_GM"]["median_delta_chi2_zero"]) < 1e-9,
    },
    {
        "quantity": "Full-ROI cerebral_WM median delta_chi2(beta=0)",
        "readme_value": m["human_full_roi_primary"]["cerebral_WM"]["median_delta_chi2_zero"],
        "recomputed_value": wm_sum["median_dchi2_zero"],
        "match": abs(wm_sum["median_dchi2_zero"] - m["human_full_roi_primary"]["cerebral_WM"]["median_delta_chi2_zero"]) < 1e-9,
    },
    {
        "quantity": "Replicated noisy closed-cell fraction inside full-ROI GM beta range",
        "readme_value": m["noisy_replication"]["classes"]["closed"]["fraction_within_full_human_gm_range"],
        "recomputed_value": closed_in_gm,
        "match": abs(closed_in_gm - m["noisy_replication"]["classes"]["closed"]["fraction_within_full_human_gm_range"]) < 1e-12,
    },
    {
        "quantity": "Replicated noisy sticks fraction inside full-ROI WM beta range",
        "readme_value": m["noisy_replication"]["classes"]["sticks"]["fraction_within_full_human_wm_range"],
        "recomputed_value": sticks_in_wm,
        "match": abs(sticks_in_wm - m["noisy_replication"]["classes"]["sticks"]["fraction_within_full_human_wm_range"]) < 1e-12,
    },
    {
        "quantity": "Phase proxy (delta=6, Delta=13, b<=1000)",
        "readme_value": m["protocol_coordinates"][0]["phase_proxy_0_1000"],
        "recomputed_value": float(ph6_13[ph_col_1000]),
        "match": abs(float(ph6_13[ph_col_1000]) - m["protocol_coordinates"][0]["phase_proxy_0_1000"]) < 1e-12,
    },
]

# Unit sanity
# Check physics guard: at b=6000, delta=6, Delta=13, V=0.815 pL -> R=(3*0.815/(4*pi))^(1/3) in um (1 pL = 1000 um^3)
R_um = (3.0 * 0.8152316332441548 * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
# Check lg_over_R_b6000 formula consistency on surface.csv
# b = gamma^2 * G^2 * delta^2 * (Delta - delta/3)
gamma = 267.52218744e6  # rad/s/T
D0 = 3e-9  # m^2/s = 3 um^2/ms
b_si = 6000e6  # s/m^2
d_s = 6e-3
D_s = 13e-3
G_T_m = np.sqrt(b_si / (gamma**2 * d_s**2 * (D_s - d_s / 3.0)))
lg_um = (D0 / (gamma * G_T_m)) ** (1.0 / 3.0) * 1e6

unit_checks = {
    "delta_ms_range": [float(surf["delta_ms"].min()), float(surf["delta_ms"].max())],
    "Delta_ms_range": [float(surf["Delta_ms"].min()), float(surf["Delta_ms"].max())],
    "no_invalid_delta_gt_Delta": bool((surf["delta_ms"] <= surf["Delta_ms"]).all()),
    "b_s_mm2_used": m["support"]["b_s_per_mm2_used"],
    "noise_sd_exact_sigma_m": m["noisy_replication"]["noise_sd"] == 0.010934,
    "D_0_1000_um2_per_ms_plausible": bool((phase["D_0_1000"] > 0).all() and (phase["D_0_1000"] <= 3.0).all()),
    "D_0_1000_range_um2_per_ms": [float(phase["D_0_1000"].min()), float(phase["D_0_1000"].max())],
    "fractions_in_0_1": bool(
        0 <= frac_teff <= 1
        and 0 <= frac_delta <= 1
        and all(0 <= v["fraction_within_full_human_gm_range"] <= 1 for v in m["noisy_replication"]["classes"].values())
        and all(0 <= v["fraction_within_full_human_wm_range"] <= 1 for v in m["noisy_replication"]["classes"].values())
    ),
    "physics_guard_C2_b6000_check": {
        "G_mT_m": float(G_T_m * 1e3),
        "lg_um": float(lg_um),
        "R_um_at_0.815pL": float(R_um),
        "lg_lt_R": bool(lg_um < R_um),
    },
    "expected_na_derivatives_match_metrics": {
        "teff_na": int(surf["dlnV_dlnteff"].isna().sum()),
        "delta_na": int(surf["dlnV_dlndelta_at_teff"].isna().sum()),
        "teff_frac_match": abs(frac_teff - m["surface"]["derivative_teff_fraction"]) < 1e-12,
        "delta_frac_match": abs(frac_delta - m["surface"]["derivative_delta_at_teff_fraction"]) < 1e-12,
    },
}

out = {
    "consistency_checks": consistency_checks,
    "unit_checks": unit_checks,
    "gm_full_recomputed": gm_sum,
    "wm_full_recomputed": wm_sum,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("P1.2 CHECKS:")
for c in consistency_checks:
    print(f"  [{c['match']}] {c['quantity']}: readme={c['readme_value']} recomp={c['recomputed_value']}")
print("P1.2 UNIT CHECKS:", json.dumps(unit_checks, indent=2))
