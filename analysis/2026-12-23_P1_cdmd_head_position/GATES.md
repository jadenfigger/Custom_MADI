# P1 · Stage A gate results · 2026-12-23
Class 2. No MD change between sessions has been computed.

## Gate 1 · Head position is real and measurable: **PASS**
| Person | Cortex top, scan 1 -> 2 (mm above isocentre) | Shift, cortex top | Shift, registration |
|---|---|---:|---:|
| 001 | 84.6 -> 91.8 | +7.2 | +6.3 |
| 002 | 75.8 -> 84.6 | +8.8 | +9.7 |
| 003 | 85.8 -> 62.2 | -23.6 | -23.0 |
| 004 | 61.5 -> 63.1 | +1.6 | +0.9 |
| 005 | 44.2 -> 44.2 | 0.0 | -0.3 |
| 006 | 59.5 -> 49.3 | -10.3 | -9.7 |
| 007 | 57.9 -> 53.0 | -4.9 | -5.7 |

SD 11.2 mm (7.2 without sub-003). The two measures correlate at 0.998 (0.994 without sub-003) and differ by at most 0.9 mm. People 002 and 007 also moved 16 and 19 mm front-to-back. (`results/shift_table.json`)

**z = distance from isocentre.** Three lines of evidence:
1. The authors' distortion correction left curved zero-filled edges in every T1 image. Fitting them with the centre free puts its height within 0.1 mm of header z = 0 in all 14 scans, although that point moves by 34 mm across the image grid. The header was not altered. (`results/isocentre.json`)
2. That correction *assumes* the header origin is the isocentre, so I tested the assumption physically. A wrong centre would make a moved head look deformed. The pooled centre error is -1.4 mm (SE 1.3); single-person estimates range from -6.6 to +4.0 mm, ignoring sub-005, who barely moved and is uninformative. A synthetic test recovers planted 5 and 10 mm errors to within 1 mm. (`results/physical_centre_pooled.json`, `verification/verify_stageA.json`)
3. T1 and diffusion headers place the head within 1.6 mm of each other in height, despite different fields of view.

*Unexplained:* the same physical test suggests that true distortion is about 11% stronger than the correction applied. This does not move the centre and applies to every person alike.

**Correction applied.** Huang et al. warped the *images* for gradient distortion and state that released b-values are "true to the acquisition". They describe no local b-value correction. All 14 archives contain nominal b-values only, unit-length directions and no b-value map. **Local b-values are uncorrected**, so the error should be present.

## Gate 2 · Expected effect and precision: **PASS**
**Physics.** Differentiating the recovered coil field gives local b on axis: -4.6% at 40 mm, -10% at 60 mm, -18% at 80 mm, -22% at 90 mm. An independent fit gives -20.5% at 90 mm.

**L1, by height** (saved parcel MD, 26 people):

| Height above isocentre (mm) | MD change per 10 mm shift, L1 | Full coil error |
|---:|---:|---:|
| -15 | +0.8% | +1.1% |
| 2 | -0.2% | +0.1% |
| 20 | -0.9% | -0.9% |
| 37 | -1.6% | -1.9% |
| 52 | -2.4% | -2.8% |
| 66 | -2.9% | -3.7% |
| 81 | -3.2% | -4.8% |

L1 shows **0.72 of the full coil error (95% CI 0.61-0.83)**, including the reversal below isocentre. This is the expected slope. It is exploratory evidence about L1 in its own right.

**Landmark difference.** With L1's landmark definition, CDMD tops average 62 mm (40-88) against 90 mm (51-118) in L1. The predictor uses actual height, so this changes the expected effect, not the expected slope: 0.73 (0.59-0.84) when L1 is restricted to CDMD heights. Uncertainty in L1 parcel heights moves it by 0.68-0.78. Expected superior-cortex slope here: **-2.3% per 10 mm**, not -3.

**Precision** (standard error of the pooled slope; expected 0.72):

| | All seven | Without sub-003 |
|---|---:|---:|
| Within-scan noise only | 0.044 | 0.061 |
| Stress: 1.6x noise plus L1-sized unexplained drift | 0.125 | 0.145 |

| True slope | Chance of "supported" (noise only / stress) | Chance of "excluded" |
|---|---|---|
| 0.72 (expected) | 1.00 / 0.94 | 0 / 0 |
| 0 | 0 / 0 | 1.00 / 0.69 |

The test separates the expected effect from zero with or without sub-003. **Its weaker side is exclusion:** under the stress case, a true zero would be called inconclusive about 3 times in 10. The ventricle check is weak (SE about 0.2-0.4).

**Extra L1 access:** I also read the learning study's released preprocessing scripts and atlas files, but no participant images from it. Its processed folder is named `diff_Harvard_processed`, which suggests the same site; I could not confirm the scanner.
