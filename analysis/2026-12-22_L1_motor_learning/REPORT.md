# L1 · Motor learning and persistent microstructural change

Class 2, exploratory. 2026-12-22. Dataset: Griffa et al. 2026 (PLOS Biology, 3003861; Zenodo 20527091).

## Answer

1. **Early regional specificity of the diffusion change did not predict motor-memory retention.** Adding it to end-of-training performance changed held-out R² by **−0.043** (permutation p = 0.45, n = 27). None of the 22 secondary tests was significant.
2. **This null is weak evidence against a biological link.** The sample could reliably detect only a partial correlation of about 0.50 or more, and individual differences in the imaging measure are mostly scan-to-scan noise.
3. **The published mean diffusivity (MD) effect is heavily confounded with head position in the scanner.** Heads lay about 6 mm further along the bore at 30 min than at baseline. That shift predicts each person's MD change (motor network ρ = −0.78 at 30 min, −0.89 at 24 h). White matter and ventricular fluid show the same dependence.
4. **The confound does not account for everything.** The published M1, parietal and precuneus clusters keep about half of their 30 min MD change after adjustment. Those clusters were selected on these data, so the remainder is biased upward.

Finding 1 was frozen in advance. Findings 3 and 4 were found after seeing the data and need independent confirmation.

## 1. Reconstruction

### Sessions
| Label | MRI | Behavior |
|---|---|---|
| ses-01 | before training | 15 training blocks, day 1 |
| ses-02 | about 30 min after training | 8 retest blocks, day 2 |
| ses-03 | about 24 h after, *before* the retest | none |

Log timestamps put the two behavioral sessions 22.9–27.7 h apart. The 24 h scan is therefore concurrent with retention, not an early predictor.

### Task and laterality
Sequence 4-1-3-2-4 with the **left, nondominant** hand, so contralateral is the right hemisphere. The published M1 cluster is in the **left (ipsilateral)** hemisphere, and only 4–8% of its voxels are task-active in the released group map. Native images match the released maps better as labeled than mirrored (r = 0.73 vs 0.57, one participant).

### Cohort (`results/participants.csv`)
| Analysis | n | Excluded |
|---|---|---|
| Enrolled | 29 | |
| Released parameter maps | 28 | sub-015 (no 24 h scan) |
| **Primary test** | **27** | also sub-036 |
| Raw signal | 26 | sub-015, sub-025, sub-029 |
| Raw signal with behavior | 25 | also sub-036 |

Problems in the public release that the paper does not mention:
- **sub-015:** the retest log is a copy of sub-014's.
- **sub-036:** drifted into a wrong sequence; no correct sequence in training blocks 11–15.
- **sub-025 (baseline) and sub-029 (24 h):** raw diffusion files cannot be fully decompressed.
- **A fifth cluster, "supp-motor-cortex",** is in the released table. MD falls 4.8% at 30 min with no significant SANDI change.
- The paper gives the diffusion time as both 23 and 24 ms and lists 32 directions at b = 2400; the files contain 64.

### Acquisition point that matters
Shells were acquired in **ascending b order**, not interleaved, so scan time and b-value are confounded. MD was fitted at b = 1200 using nominal b-values.

### Reproduction
- Offline gain and cumulative micro-gains match the authors' table to rounding (n = 27).
- My region values match their cluster table to 1e-7 (1,008 values).
- The reported MD, FSOMA and FNEURITE patterns reproduce. The 24 h FNEURITE effects are fragile: in the three-session clusters, corrected p = 0.063 (parietal) and 0.077 (precuneus).
- **Not matched:** the paper reports p = 0.034 for micro-offline gains; a two-sided t-test on their table gives 0.052.
- The whole-brain SwE permutation analysis and the published mixed models were not rerun.

## 2. Frozen primary test

Plan and code were hashed before any image was opened (`ANALYSIS_PLAN.md`, `FREEZE.json`). I had already read the paper and seen the behavioral data and the group cluster tables.

- **Outcome:** log intertap interval in retest blocks 1–3, adjusted for training blocks 13–15 and training accuracy. These are the authors' windows.
- **Predictor:** 30 min change in FNEURITE, motor network minus control network, from the Schaefer atlas.
- **Motor:** dorsal sensorimotor, dorsal premotor, supplementary motor, superior parietal. **Control:** occipital, superior temporal, dorsomedial prefrontal.
- **Independent check on the choice:** 32–94% of motor voxels are task-active, against 0.1–3% of control voxels.

| | Value |
|---|---|
| Held-out R², training performance only | 0.658 |
| Held-out R², plus imaging | 0.643 |
| Change (ΔR²) | **−0.043**, permutation p = 0.45 |
| Effect per SD of imaging contrast | −2.2% interval (bootstrap 95% CI −6.6 to +1.3) |
| Partial correlation | −0.20 |

ΔR² is the proportional change in prediction error, so it is not the difference between the two R² values.

![Primary and secondary prediction tests](figures/fig3_prediction.png)

- **Closest secondary result:** the 24 h FNEURITE contrast (ΔR² = +0.095, p = 0.069, Holm p = 0.21). It was measured just before the retest.
- **Influence:** sub-007 has the lowest training accuracy and dominates the fit. Without them ΔR² = +0.027, p = 0.17.
- **Adjusted for head shift (n = 25):** ΔR² = +0.025, p = 0.18.
- **Reliability of individual FNEURITE contrast change:** 0.24 (95% CI −0.14 to 0.56), from the three-session variances. An unusual baseline scan would inflate this estimate.

## 3. Time course and topography

![Regional change](figures/fig2_regional_change.png)

| Question | Result |
|---|---|
| Motor-specific FNEURITE change at 30 min? | No: +0.04 points, p = 0.86 |
| Any atlas region surviving correction for FNEURITE or FSOMA? | None |
| MD | Falls in 94% of cortical parcels at 30 min; significant recovery by 24 h in the motor network (p = 0.019) |
| FSOMA | Brain-wide trend up at 30 min (p = 0.07), then a fall by 24 h (p = 0.007) |
| Contralateral vs ipsilateral motor MD | No difference (p = 0.19) |
| MD change vs task activation | Position in the head explains 87% of the group map; activation adds 0.1% |

The BOLD comparison uses only the released, thresholded group map. Individual activation was not modeled.

## 4. What produces the MD change?

**Within-scan drift: not supported.** Signal at b = 0 falls about 3% per scan, but equally in every session (30 min vs baseline p = 0.98). Correcting it leaves the MD change intact.

**Compartment change: not required for the average signal.** In the motor network, one 2.6% reduction in effective diffusion weighting or diffusivity describes 96% of the seven-shell change (uncentered R²). This does not prove that compartments are unchanged. The two explanations cannot be separated from these data alone.

**Head position: strongly supported.**

![Head position](figures/fig5_head_position.png)

| 30 min MD change | Measured | Adjusted to zero head shift (95% CI) |
|---|---|---|
| Motor network | −2.9% | −1.1% (−2.3 to +0.1) |
| Control network | −1.0% | 0.0% (−0.7 to +0.7) |
| Motor minus control | −1.9 | −1.1 (−1.8 to −0.4) |
| Published M1 | −4.3% | −2.2% (−3.5 to −0.9) |
| Published parietal | −4.6% | −2.7% (−4.1 to −1.3) |
| Published precuneus | −4.0% | −2.4% (−3.7 to −1.0) |
| Published hippocampus | −1.6% | −1.1% (−2.4 to +0.2) |
| Superior white matter | −2.0% | −0.4% (−1.4 to +0.7) |
| Ventricular fluid | −1.7% | −0.8% (−1.7 to +0.2) |

n = 26, vertex landmark. Registration-based position in the 22 people with good alignment gives similar but slightly smaller remainders.

Attempts to break this result:
- Two independent position measures agree (r = 0.99).
- It appears in untouched native images, with no atlas, registration or released map (ρ = −0.81 and −0.89).
- It appears in tissue with no expected learning response.
- SANDI fractions are less affected. The motor-network FNEURITE change also tracks head shift (ρ = 0.56 at 30 min, 0.65 at 24 h).

**Likely mechanism, not tested:** gradient nonlinearity. Far from the magnet's center the true diffusion weighting differs from nominal, most strongly on very-high-gradient systems. The released scripts correct image distortion but show no voxelwise b-value correction. Testing this needs the scanner's gradient coefficients, which are not public.

**What survives**
- A smaller motor-over-control MD fall at 30 min. A linear adjustment may leave some position effect behind.
- The parietal FNEURITE rise at 30 min (+0.7 points adjusted, p ≤ 0.009), in a cluster selected from the same data.
- The hippocampal MD rebound from 30 min to 24 h (+2.7%, p < 0.001), which does not depend on head position. The same selection caveat applies.

## 5. Limits

- There was no no-learning control group here, so session effects cannot be attributed to learning. Time in the scanner, time of day and repositioning all change with session. The authors cite an earlier controlled study on a different scanner; it does not address positioning in this one.
- Signal fractions are model estimates. Nothing here shows cell swelling, neurite growth or synaptogenesis.
- Baseline and change are correlated (r = −0.63 for the primary contrast), consistent with regression to the mean. Adjusting for baseline did not rescue prediction.
- Head motion could only be approximated from b = 0 stability, because motion parameters were not released.
- Raw-to-atlas alignment was moderate (mean r = 0.74). A strict-quality subset (n = 18) gave the same signal results.
- This is not a washout or relearning-savings experiment.

## 6. Recommendation: **revise**

- **Observed:** no predictive value for retention, and a large, previously unreported dependence of MD change on head position.
- **Surviving explanations:** a position-related measurement error for much of the MD change, plus a smaller remainder that could be physiological, learning-related or residual artifact.
- **Worth confirming independently:** the position effect, because it could affect any longitudinal study on this type of scanner.
- **Do not advance** the retention hypothesis on this dataset.

**Would a prospective learning, washout and relearning experiment answer an important open question?** Yes in principle. Whether a tissue change persists after behavior returns to baseline, and predicts faster relearning, is important, and this dataset cannot address it. It would not be informative yet, because the measure is neither reliable enough within individuals nor protected from head position. Three things would have to be shown first: repeat-scan reliability without learning, control or correction of position-dependent diffusion weighting, and a no-learning comparison. No such study is designed or proposed here.

## Reproducing this

`scripts/`: `remote_zip.py` (download), `behavior.py`, `extract_rois.py`, `predict.py` (frozen test), `functional.py`, `secondary.py`, `reliability.py`, `gradient.py`, `raw_shells.py`, `raw_rois.py` (needs ANTs), `raw_analysis.py`, `position.py`, `position_checks.py`, `figures.py`. Checks: `verify.py` (7/7 pass) and `verify_position.py`. Changes after the freeze are in `AMENDMENTS.md`. Participant-level intermediates are in `work/` (untracked).
