# W3: does visual-cortex microstructure predict the oxygen response to stimulation? (2026-12-23)

**Answer: no relation was found, and these data could only have revealed a strong one.** The metabolic data are public, correctly linked and usable. In 25 people, the high-b diffusion feature `H` did not predict visual-stimulation CMRO2 given resting CMRO2 (partial r = 0.16, 95% CI -0.38 to 0.56, p = 0.45; 0.00 once the noise floor is removed). The main obstacle is the outcome: people's visual responses differ no more than unstimulated cortex differs between the two runs.

Class 2, exploratory. **Recommendation: defer.** Plan: [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md). Changes after the freeze: [AMENDMENTS.md](AMENDMENTS.md).

## What was already known

| Source | Already answered | Left open |
|---|---|---|
| Driver et al. 2024, WAND ses-07, n = 33 | Breath-hold calibration gives repeatable CMRO2. Stimulation raises CBF 16% and CMRO2 12% in a region chosen from the CBF response | Individual differences, microstructure |
| Chiarelli et al. 2025 (abstract only; cohort not verified) | Resting-state and breath-hold calibration agree (grey-matter CMRO2 r = 0.94) | Evoked response |
| Carriero et al. 2026, preprint, WAND, n = 29 | *Resting* CMRO2 relates to soma surface-area density across regions (r = 0.29) and people (r = 0.53) | Evoked response, spatial autocorrelation, myelin, thickness |

The new question here is the **evoked response**. The resting analyses below use an overlapping cohort and are not an independent replication. The preprint used SANDI model estimates, whereas W3 uses the W0 signal measures, so they do not test the same quantity.

## Data and linkage

- **The published maps carry WAND IDs.** The W0 handoff says that no calibrated CMRO2 maps are public; that is incorrect.
- **Linkage confirmed on the images.** All 66 maps (33 people, two conditions) match their own raw run best: r = 0.66-0.92, against at most 0.40 for another person. Condition was also right in 66 of 66.
- **Conditions.** Rest is the breath-hold run on grey background; visual is a second breath-hold run with a continuous checkerboard and its own calibration. The resting-state run has no published calibrated maps and was not used.
- **The visual run always came second**, about 44 minutes later, so stimulation cannot be separated from drift without a control region.

| People | n |
|---|---:|
| Published maps | 33 |
| With W0 main-quality diffusion | 27 |
| Analysed (two removed: under 70% valid voxels in visual cortex) | **25** |

## Results

### 1. The response is real but small in the anatomical region

| Region | CBF | CMRO2 | OEF |
|---|---:|---:|---:|
| Visual cortex, anatomical (prespecified) | +5.8% | +0.7% | -4.2% |
| Control cortex | -1.5% | -3.9% | -2.4% |
| Published activation region (check, same 25) | +22% | +12% | -7% |

Relative to control cortex, visual CMRO2 rose 4.6% (95% CI 1.7 to 7.6). The published activation region lies about 99% inside the anatomical one but fills only 18% of it, so the small value is dilution. ![Response](figures/fig1_response.png)

### 2. Primary test: null

| Model | Partial r (95% CI) | p |
|---|---|---:|
| **`H`, given resting CMRO2** | **0.16 (-0.38 to 0.56)** | **0.45** |
| `H`, noise floor removed | 0.00 (-0.37 to 0.37) | 1.00 |
| `H` with noise level added | 0.10 (-0.44 to 0.49) | 0.64 |
| `H`, stable averaging | 0.11 (-0.41 to 0.51) | 0.60 |
| `H` with control-cortex change added | 0.25 (-0.31 to 0.62) | 0.26 |
| Without the person with extreme `H` | -0.07 (-0.48 to 0.36) | 0.74 |
| Published activation region (exploratory) | 0.24 (-0.41 to 0.61) | 0.25 |

The slope is 1.7 umol/100 g/min per SD of `H` (-5.2 to 5.5), or -3.4% to +3.6% of baseline. Absolute change (r = 0.12) and percent change (r = 0.15) are also null. V1 alone, both partial-volume corrections, realigned maps, restoring the two excluded people and adding the four with reduced diffusion correction do not change the result. Leaving out one person at a time gives p between 0.20 and 0.75, and the sign depends on one person. ![Primary](figures/fig2_primary.png)

### 3. The response is too noisy to rank people

| | SD of CMRO2 change across people (umol/100 g/min) |
|---|---:|
| Visual cortex | 10.2 |
| Unstimulated cortex of the same volume | 9.5 (range over region sets 7.5-11.6) |

- Estimated reliability of the individual response: **0.13** (0 to 0.47 over the region sets). Resting CMRO2 itself is reliable (0.90). The published activation region is no better (0.14).
- At this reliability, even a perfect predictor would show an observed r of only about 0.3. The smallest partial r detectable here with 80% power is 0.51.
- If the true correlation were 0.5, about **300 people** would be needed. This is a rough figure, because the reliability is itself uncertain and assumes that visual cortex drifts as control cortex does.
- Correcting for baseline error raises the slope only from 1.7 to about 2.4.

![Limits](figures/fig3_limits.png)

### 4. Secondary analyses

- **Incremental information:** adding `H` made leave-one-out prediction worse (-13%). No covariate (myelin-sensitive BPF, thickness, MD, FA, MK, CSF, position, age, sex) predicted the response or changed the result for `H`.
- **CBF and OEF:** no relation survived correction. The largest, CBF with `H`, was -0.35 (q = 0.36) and vanished without the noise floor (0.08).
- **Anatomical specificity:** nothing to localise. Visual `H` did not predict the control change, nor control `H` the visual response.
- **Resting CMRO2 across regions** (52 parcels): `H` was weakly related within people (r = 0.14), but this disappeared with partial volume, noise, thickness, myelin index and position in the model (0.02). `H` without the noise floor gave 0.05, then 0.14 adjusted. Kurtosis was the strongest diffusion measure (0.29; 0.23 adjusted), and thinner cortex had higher CMRO2 (-0.30). **None survived the spatial-rotation test after correction** (all q of 0.19 or more).
- **Resting CMRO2 across people, within regions:** no region at q < 0.10 for CMRO2, CBF or OEF.

![Resting regions](figures/fig4_rest_regions.png)

## Which explanations survive

| Explanation | Verdict |
|---|---|
| `H` strongly predicts the evoked response | Not supported. A strong *observed* correlation (above about 0.56) is outside the interval; a strong true one hidden by noise is not excluded |
| A moderate or weak relation | Cannot be tested here |
| Diffusion noise creates an `H` association | The small positive value vanishes without the noise floor |
| Calibration and vascular variation dominate the individual response | Supported. The response follows the between-run change in breath-hold CBF reactivity (r = -0.50, p = 0.013) and BOLD reactivity (0.48, p = 0.017), though both have q = 0.07. Its link with the OEF change (0.72) is partly arithmetic, since CMRO2 is computed from OEF |
| Run order or drift | Present: control cortex fell 3.9% |

## What the quantities do and do not mean

- `H` is a diffusion **signal** measure. It is not membrane surface area, cell packing or water exchange, all of which can change it.
- CMRO2 here is a **model estimate**: arterial oxygen content x OEF x CBF, with OEF inferred from breath-hold BOLD and a fixed model. It is not a measure of neural activity.
- CBF is blood supply, not consumption. It rose without a proportional CMRO2 rise.
- Nothing here bears on the sodium pump or active water transport, and a positive result would not have either.

## Checks

23 of 23 passed ([verification.csv](tables/verification.csv)). Separate code reproduced the published grey-matter means (CBF 55 against 54; OEF 0.375 against 0.37; CMRO2 137 against 138), re-extracted visual values within 0.6%, and re-derived the primary statistics (r 0.167 against 0.159). Two checks failed at first. One was an averaging convention: the authors count failed voxels as zero, and doing so leaves the primary result null (r = 0.03). The other was a small calibration mismatch in `sub-20609`, who is not analysed.

## Limits

- One session per condition in fixed order; no repeat of the visual run.
- Metabolic voxels are 3.4 x 3.4 x 7.8 mm, larger than the cortex. Published maps sit 1-2.5 mm low against anatomy; correcting this changed nothing.
- The anatomical region dilutes the response. The better-placed activation region was chosen from these same people's CBF.
- Individual breathing traces are not public. The published method uses fixed group oxygen values, so real differences in arterial oxygen are missed.
- `sub-42565` was registered directly because its T1w target is not public.
- Four people eligible in W0 have raw scans but no published maps (17726, 61880, 68412, 80344). They were not reconstructed: at most four more people would not change the verdict.
- The four figures and the registrations were checked by the AI agent, not by a person.

## Recommendation: defer

- **Observed:** a real average response, and no detectable link to `H`.
- **Independent confirmation:** not warranted, as there is no effect to confirm.
- **What a follow-up would add:** first, the repeatability of the *evoked* CMRO2 response, from repeated rest and visual runs in counterbalanced order. Without that, a larger cohort would mostly average noise.
- **Reconsider if** a repeat-run dataset shows a response reliability of about 0.5 or more, or a larger calibrated cohort appears.
- **For the campaign synthesis:** the published resting association with soma surface area needs a test against spatial autocorrelation and thickness; W3's signal measures did not pass one.

## Reproduce

Scripts run in order `s01` to `s09` with the W0 environment (`data/external/wand_w0_private/env`), then `s06_verify.py` and `s07_figures.py`. Downloads and per-person tables are in `data/external/wand_w3_private/` (outside Git).

## Sources

Driver et al. 2024, doi 10.1162/imag_a_00298 ([maps](https://owncloud.cubric.cf.ac.uk/s/UtdmuMqU80rVRY7), [code](https://doi.org/10.5281/zenodo.10695877)); Chiarelli et al. 2025, doi 10.1016/j.neuroimage.2025.121465; Carriero et al. 2026, bioRxiv 10.64898/2026.09.29.755273; WAND: McNabb et al. 2025, doi 10.1038/s41597-024-04154-7.
