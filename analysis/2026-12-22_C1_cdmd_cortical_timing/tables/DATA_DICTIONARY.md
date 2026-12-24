# C1 tables (frozen inputs for C3)

T = ln S(49 ms) - ln S(19 ms) at matched b, S normalized to b0. Parcels: Desikan-Killiany, L = 1000+, R = 2000+. Use only `eligible == True`.
**Read T as differences between regions.** Its absolute level is not protected against gain drift or the noise floor.

| File | Rows | Content |
|---|---|---|
| `parcel_session_T.csv` | participant x session x part (real/mag) x parcel x b (2500, 5000) | T; direction-bootstrap SE; range over 3 interpolators; two independent halves; PV-corrected and anatomy-adjusted T; S19, S49; ADC; voxel count, slab-edge fraction, SNR, tissue fractions, thickness and curvature proxies, negative voxels |
| `parcel_session_shells.csv` | same x 16 native shells | normalized signal, SE, PV-corrected signal, fraction of negative voxels (no interpolation) |
| `parcel_group_map.csv` | 68 parcels | 14-person means of T, T_pvc, T_anat_adj, T_beyond_ADC_S19, covariates, per-parcel ICC, spherical centroids for spin tests |
| `parcel_definition.csv` | 68 parcels | label, eligibility, support, anatomy, centroids |
| `cv_distance_matrix_DK_hemimean.csv` | 31 x 31 | cross-validated squared distance. **Halves of one scan share scan error, so distant regions look too different** |
| `primary_and_robustness.csv`, `variance_components.csv`, `map_vs_confounds.csv` | | frozen statistics |
| `results.json` / `amendments.json`, `pv_null.json` | | frozen / exploratory results in full |
| `sub002_proxy_validation.csv` | 68 | label-based thickness and curvature vs FreeSurfer surfaces; Brodmann-area content of each parcel |

- `T_se_direction_bootstrap` (median 0.010 and 0.012) is **not** the total error: scan-rescan SD is 0.022 and 0.041.
- `T_anat_adjusted` and `T_beyond_ADC_S19` are residuals, centred within each scan. `curvature_proxy` is positive on gyral crowns (opposite sign to FreeSurfer).
- `neg_vox_frac_nearest_49ms_shell`: b = 2300 for 2500 and b = 4250 for 5000.
- CSVs are gitignored by repo rule and contain participant-level values: do not commit them.
