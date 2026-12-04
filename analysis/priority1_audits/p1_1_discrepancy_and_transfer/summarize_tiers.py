"""Summarize completed LOSO tiers and thermal proxies (CPU only)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
noise = np.load(O / "subject_noise_covariances.npz")["covariance"]
subrows = []
for subject in range(14):
    for region in range(6):
        # Shell-wise marginal SDs in normalized signal units, including b0
        # denominator uncertainty as implemented in the covariance estimate.
        sig = np.sqrt(np.diag(noise[subject, region]))
        subrows.append({"subject": subject + 1, "region_id": region,
                        "thermal_proxy_sigma_median": float(np.median(sig)),
                        **{f"sigma_shell_{j+1}": float(x) for j, x in enumerate(sig)}})
pd.DataFrame(subrows).to_csv(O / "thermal_proxy_by_subject_region.csv", index=False)

summary = []
all_csv = {}
for library, fname in [("canonical", "subject_tiers_canonical.csv"),
                       ("rhoV2x", "subject_tiers_rhoV2x.csv")]:
    df = pd.read_csv(O / fname)
    all_csv[library] = df
    for region, part in df.groupby("region", sort=False):
        pivot = part.pivot(index="subject", columns="tier")
        for tier in ["T0", "T1", "T2"]:
            r = part[part.tier == tier]
            base = part[part.tier == "T0"].set_index("subject")
            cur = r.set_index("subject")
            summary.append({"library": library, "region": region, "tier": tier,
                            "subjects": int(r.subject.nunique()), "n_vox_per_subject": int(r.n_vox.median()),
            "median_kio_mean_s-1": float(r["kio_mean_median_s-1"].median()),
                            "median_rho_mean_1e6_per_uL": float(r.rho_mean_median_1e6_per_uL.median()),
                            "median_V_mean_pL": float(r.V_mean_median_pL.median()),
                            "kio_width_median": float(r.kio_90width_median.median()),
                            "rho_width_median": float(r.rho_90width_median.median()),
                            "V_width_median": float(r.V_90width_median.median()),
                            "kio_width_ratio_vs_T0": float((cur.kio_90width_median / base.kio_90width_median).median()),
                            "rho_width_ratio_vs_T0": float((cur.rho_90width_median / base.rho_90width_median).median()),
                            "V_width_ratio_vs_T0": float((cur.V_90width_median / base.V_90width_median).median()),
                            "profile_mahalanobis_median": float(r.profile_mahalanobis_median.median()),
                            "negative_disc_eigenvalues_median": int(r.negative_disc_eigenvalues.median())})
pd.DataFrame(summary).to_csv(O / "subject_tier_summary.csv", index=False)
out = {"scope": "14-subject LOSO; 100 sampled voxels per ROI/subject; A8; fixed S0",
       "subjects": 14, "regions": 6, "voxels_per_subject_region": 100,
       "libraries": ["canonical", "rhoV2x"],
       "tiers": ["T0 homoscedastic sigma_m=0.010934", "T1 b0-propagated diagonal thermal proxy",
                 "T2 b0-propagated thermal plus PSD-projected train-only residual second moment"],
       "thermal_covariance_shape": list(noise.shape),
       "thermal_proxy_median_sigma": float(np.median(np.sqrt(np.diagonal(noise, axis1=-2, axis2=-1)))),
       "tier_summary_rows": len(summary),
       "caveat": "Thermal proxy is b0 temporal SD propagated through shell-direction averaging and shared b0 normalization; residual-based PSD discrepancy is a plug-in estimate from in-sample fitted training residuals, not unbiased physical Sigma_disc. LOSO holds out subjects only for discrepancy covariance; parameter summaries are posterior means/90% marginal intervals, not empirical truth coverage."}
(O / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
