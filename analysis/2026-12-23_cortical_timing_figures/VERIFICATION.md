# Verification summary

Run `PYTHONDONTWRITEBYTECODE=1 python -B scripts/make_all.py`. It rebuilds all figures and `verification_table.csv` in about 15 s (about 50 s the first time, while surfaces are rendered and cached in the system temp folder).

| Compared with | Agreement |
|---|---|
| Saved outputs of C1 and C2 (slopes, intervals, map correlations, ICCs, affiliation statistics) | **79 of 79** |
| Statements in `final_reconciliation.md` (listed with section in `scripts/reconciliation_statements.csv`) | **65 of 66** |

**The one difference.** C1 baseline, visual minus other, b = 5,000: recomputed 0.07492, stated 0.07493. It is a last-digit rounding difference with no consequence.

**Not independently recomputed.** Figure S1e shows control estimates and intervals read directly from C2's `early_controls.json` and `results.json`. They need voxel data, which this task does not open.

## Finding that qualifies the reconciliation

Section 3 of the reconciliation reports near-common early shares (0.776, 0.785, 0.814) at b = 2,500. The arithmetic is correct. The same calculation, on the same table, gives a different picture elsewhere:

- **b = 5,000:** 0.862, 0.700, 0.680. V1 separates from S1 and M1.
- **b = 2,500 with b = 0 pooled across series:** 0.540, 0.728, 0.752. With the noise floor subtracted: 0.570, 0.743, 0.773.

The similarity therefore depends on the b-value and on processing choices that move V1 by only about 1% of signal. The difference in response size does not.

## Sources and transformations

| Figure | Tables | Transformation |
|---|---|---|
| 1, 3 | C2 `outputs/parcel_signal_long.csv` (`lnE_median`, subjects 1–7) | Mean of hemispheres, then visits, then people; differences between Δ; % loss = 100 × [1 − exp(−loss)] |
| 3g | plus C2 `work/*_parcels.npz` (parcel medians of b = 0 ratio, *S*₀, ventricular floor) | Baseline ratio added back, or floor/*S*₀ subtracted, at parcel level. Approximate |
| 2a–c | C1 `tables/parcel_session_T.csv` (real, eligible); C2 as above | Hemisphere parcels, equal weight; reference excludes both sets |
| 2d, S2c–d | C2 `outputs/parcel_timing_long.csv` (`T_b2500`, `T_b5000`); C1 as above | Mean of hemispheres |
| S1 | C2 tissue fractions; C3 `derived/parcels_DK.csv`, `parcels_DKT.csv` | Mean of hemispheres; CDMD parcels need both sides eligible |
| S2e | C1 `parcel_group_map.csv`; C2 `results_parcel_summary.csv` | Saved ICCs, plotted unchanged |
| Surfaces | fsaverage 164k inflated, DK and DKT annotations, through C3's `c3lib.py` | One colour per parcel; border smoothing for display only |

Tolerances: half a unit in the last stated digit, or for slopes 8 × 10⁻⁴ (10⁻³/ms), the worst-case rounding of the six-digit source table. The *r* and ρ values are descriptive; no new hypothesis test, model fit or voxel analysis was run.
