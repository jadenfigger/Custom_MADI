# W0 WAND preparation: report (2026-12-23)

**Outcome: predictors released for W1, W2 and W3.** Operational, Class 2. No W1–W3 hypothesis was tested. How to use the tables: [HANDOFF.md](HANDOFF.md). Rules and amendments: [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## Main findings

1. **Usable cohorts:** W1 125, W2 128, W3 rest 32, W3 visual 31 people. W1 and W2 share 123; 30 of the 32 W3 people are in both. W3 is small.
2. **The primary predictor `H` is strongly affected by noise.** Between people, `H` correlates with the noise level at r = 0.75 (median over parcels; 0.46–0.83 in the visual, motor and somatosensory parcels). Removing the noise floor turns this into −0.25. W1–W3 cannot be interpreted from `H` alone.
3. **`H` has a voxel-level weakness** that affects 96 of 8,308 parcels, mostly occipital. A stable version, `H_b0w`, is supplied (Amendment D).

## Participants

| Stage | People |
|---|---:|
| IDs in total | 183 |
| Registered in the official table | 178 |
| With an imaging folder | 177 |
| CHARMED scan and T1w | 170 |
| Official corrected diffusion | 136 |
| Pass diffusion QC | **134** |
| qMT processed / pass | 167 / **158** |
| AxCaliber, all four runs pass | 163 |

- **Excluded by QC (2):** `sub-63392` (4.3% stretch, limit 4%) and `sub-30648` (cortical asymmetry 0.114, limit 0.10). The segmentation of `sub-30648` follows the cortex and the asymmetry looks real, but the limit was fixed beforehand.
- **Eddy QC is not acceptance.** For 33 people the official eddy run aborted ("all volumes in a shell have outliers"). That is a software stop, not proof of bad data. They were processed with a reduced correction and kept apart. `sub-20609` was never run.
- **Identity.** 25086/75086, 64812/68412 and 77780/77708 look like typing errors, and each pair holds complementary sessions, but no official document links them, so they were **not merged**. `sub-23634` and `sub-49618` have consistent data but are missing from the participant table. Registered without imaging: 40322, 50800, 62894, 66783, 68103, 82065.

## Data and processing

- 61,383 official files listed at GIN commit `ec6aee8`; every download checked against the official MD5 and size.
- The official `eddy_corrected_data` was confirmed to be the corrected CHARMED series (susceptibility, eddy currents, motion, outliers, rotated gradients) and reused. Shells 200–6000 and TE 59 ms were verified in all 170 people. Δ = 24 ms and δ = 7 ms come from the publication and protocol, not the image metadata.
- Gradient nonlinearity is **not** corrected in the diffusion data, contrary to the general statement in the data paper.
- Anatomy: FastSurfer 2.6.1, all 62 parcels found in all 170 people. qMT: Ramani model with T1 and B1 from the VFA scans.
- **Faulty official files:** T1w truncated in `sub-14445` and `sub-77660` (ses-03 T1w used instead); visual MEG empty in `sub-14445`; TRUST faulty in `sub-01187` and `sub-89440`; ses-07 perfusion truncated in `sub-06400` and `sub-85522`; one qMT reference stored 4 times too small in `sub-40079`, `sub-43425` and `sub-63392` (corrected). `sub-19003`, `sub-38553` and `sub-68443` have no qMT images.

## Checks

| Check | Result |
|---|---|
| Release hashes, unique keys, 62 parcels per person | pass |
| `H` recomputed from stored shell means | exact |
| Parcel values recomputed from maps with separate code (8 random people × 12 parcels) | `H_b0w` within 0.018; `H` median 0.002, max 0.062 |
| Eligibility recomputed from the supplied inventory | identical except for the faulty files above |
| Tensor/kurtosis fit against DIPY; qMT model against qMRLab | 7e-7 or better; 6e-13 |
| Reduced against official correction, 19 people | `H` r = 0.91, bias +0.028; MD 0.93; FA 0.89; **MK 0.39** |
| Left–right agreement between people | `H` 0.79, `H_b0w` 0.82, `H_rc` 0.71, MD 0.75, FA 0.69, BPF 0.66, MK 0.53 |
| Diffusion alignment figures | 136 of 136 pass |
| Source acquisitions in `data/subjects/wand` | unchanged |

The alignment figures were viewed once, by the AI agent, as contact sheets. **No person has reviewed them.** qMT alignment was judged by numeric limits only.

**Errors of mine found and fixed before release:** AxCaliber was sampled on the wrong grid for 5 runs in 2 people (Amendment C); a rule wrongly excluded people with small ventricles (Amendment B); a build error wrongly excluded the two people with a substituted T1w.

Amendments B–D were made after seeing the diffusion data, but before any W1–W3 outcome was opened.

## Not done, and what it needs

| Missing | Needs |
|---|---|
| Full eddy correction for the 33 people | FSL on Linux, and the PI's acceptance of its non-commercial licence |
| Surface thickness and curvature | FreeSurfer licence key |
| Gradient nonlinearity correction | coil file for the Cardiff Connectom scanner |
| Absolute qMT values | saturation pulse shape, B0 maps (public for one person only) |
| Regional CMRO2 for W3 | calibrated maps or physiology traces from the WAND team |
| Identity of the three ID pairs | confirmation from the WAND team |

## Sources

McNabb et al. 2025, doi 10.1038/s41597-024-04154-7 (correction 10.1038/s41597-025-05476-w); https://git.cardiff.ac.uk/cubric/wand; https://gin.g-node.org/CUBRIC/WAND.
