# C2 metric definitions for C3

Tables are in `outputs/` (git-ignored: participant-level data, do not commit).

**`parcel_timing_long.csv`**: one row per participant, visit and hemisphere parcel (sub-08 included; use `subject < 8` for the main cohort).

| Column | Definition |
|---|---|
| `T_b{b}` | **Primary metric.** Median over voxels of ln[S(b,45)/S0(45)] − ln[S(b,27)/S0(27)]. S = arithmetic mean over directions; S0 = mean b0 of the same series. T < 0 means more attenuation at 45 ms |
| `T_sh_b{b}` | Same, with the spherical-harmonic l=0 average. **Prefer this for map comparisons:** it removes the 27/45 direction-set mismatch |
| `T_pure_b{b}` | Same, in voxels with grey-matter fraction >= 0.7 and white-matter fraction <= 0.1 |
| `T_rel1000_b{b}` | T(b) − T(1000), which removes any offset common to all b |
| `gm_/wm_/csf_fraction` | Mean tissue fractions of the parcel's voxels, from T1w labels |
| `thickness_proxy_mm` | Parcel volume / GM–WM voxel-face area. Ranks thickness; **not** a surface thickness in mm |
| `adc_b1000_um2_per_ms` | Median of the mean 27 and 45 ms ADC at b = 1000 |
| `centroid_x/y/z` | Parcel centroid, native T1w world mm (not a template space) |
| `label_source` | `released`, or `regenerated` (sub-01 both visits, sub-02 ses-01) |

**`parcel_signal_long.csv`**: adds `delta_ms`, `b`, `lnE_median` (median ln S/S0), `anisotropy_power_l2` (median noise-debiased l=2 power / squared l=0 term),
and `frac_voxels_nonpositive`. b = 7350 (20 ms) is **not** 7500.
Early response at b = 2500 = `lnE_median`(27) − `lnE_median`(12). This is a difference of medians; `early_controls.json` uses the median of voxel differences.

**`results_parcel_summary.csv`**: one row per bilateral parcel and b: group mean, CI, within-person SD, repeatability coefficient, ICC(3,1), floor flags.

To combine: average hemispheres, then visits, then compare across participants.

**Use with care:** b >= 7500 (signal near the noise floor); the seven vulnerable parcels in `config.json`; any global mean T (confounded with acquisition order).
