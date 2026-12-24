# W1 report · Does high-b diffusion in visual cortex explain visual gamma frequency? (WAND)

2026-12-23 · Class 2, exploratory · [frozen plan](ANALYSIS_PLAN.md) · [status](STATUS.md)

## Answer

**No, not detectably.** In 97 people, the high-b diffusion feature `H` in visual cortex carries no measurable information about peak gamma frequency beyond the other measures: partial r = 0.02 (95% interval −0.22 to 0.26, p = 0.83). Adding it makes prediction in left-out people slightly worse. The hypothesis is **not supported**.

- The gamma measurement itself is good, so an unreliable outcome does not explain the null.
- Age is the only measure clearly related to gamma frequency (r = −0.44). The WAND team had already published this (r = −0.49).
- The data exclude a strong independent effect of `H`. They do **not** exclude a small one (|partial r| below about 0.25).

## 1. Measured: gamma peaks

![MEG peaks](figures/fig1_meg_peaks.png)

| Step (`tables/exclusion_flow.csv`) | People |
|---|---:|
| W0 main list for W1 | 125 |
| MEG–MRI alignment file does not match the person's own scan | −2 |
| Fewer than 30 usable trials | −1 |
| No detectable peak | −8 |
| Several peaks | −8 |
| **One clear peak** | **106** |
| Myelin scan failed or missing | −9 |
| **Primary analysis** | **97** |

- Peak frequency is 55.7 ± 6.7 Hz (range 37–72.5). No peak was forced or imputed.
- **Reliability within the session:** odd/even halves r = 0.78, Spearman–Brown 0.88 [0.70, 0.97]; first/second halves 0.92. The gate (0.70) was passed before any MRI value was opened. Stability across days cannot be tested.
- **Independent check:** MNE's beamformer, a different head model and a multitaper spectrum give r = 0.90 in 20 random people; median difference 1.5 Hz, largest 5.5 Hz.
- The speed change in each trial raises gamma frequency, so only data before it were used. The published window, which includes it, gives nearly the same peaks (r = 0.98).

## 2. Association

![Primary result](figures/fig2_primary.png)

| Version of the feature (full model, n = 97) | Hz per SD | Partial r [95%] | p |
|---|---:|---|---:|
| **`H` (primary)** | 0.29 | **0.02 [−0.22, 0.26]** | **0.83** |
| `H_b0w` (stable normalisation) | 0.26 | 0.03 [−0.21, 0.26] | 0.82 |
| `H_rc` (noise floor removed) | −0.21 | −0.03 [−0.25, 0.21] | 0.81 |

- An approximate Bayes factor (BIC) favours "no effect of `H`" by about 10 to 1.
- **Over-adjustment is not the reason.** The full model leaves only 22% of the variance of `H` unique, but with age and sex alone the result is the same: r = 0.03 for `H`, 0.06 for `H_rc`.
- No planned sensitivity analysis found an association ([figure](figures/fig3_sensitivity.png), `tables/associations.csv`). Leaving out any one person keeps partial r between −0.05 and 0.12.
- The 29 reduced-correction people, analysed separately, also show nothing (r = −0.16 [−0.49, 0.26]).

## 3. Prediction

| Model (same 97 people) | R² in the fit | R² in left-out people |
|---|---:|---:|
| Age, sex | 0.18 | **0.14** |
| M1: + technical measures | 0.22 | 0.11 |
| M2: + MD, FA, MK, thickness, volume, CSF | 0.25 | 0.00 |
| M3: + myelin-sensitive (BPF, R1) | 0.25 | −0.06 |
| M4: + `H` | 0.25 | −0.10 |

`H` changes left-out R² by −0.043 [−0.103, −0.012]. No imaging block improves on age and sex.

## 4. Regional specificity

None. Visual `H` does not differ from any control region. The largest value is in motor cortex (−0.21 [−0.40, 0.00]), the wrong place for the hypothesis; with 18 control tests, this is what chance can produce.

## 5. Secondary results (uncorrected)

- **Gamma amplitude:** unrelated to `H` (−0.06) or `H_rc` (−0.03).
- **Other diffusion features** (high-b curvature, S2400, S6000): no association. No qualified diffusion-time estimate exists for WAND, so none was tested.
- **Occipital GABA+** (110 of 111 scans pass; split-half 0.83 relative to creatine): not related to gamma frequency, partial r = 0.02 [−0.16, 0.21], n = 91. Before adjustment r = 0.20 (p = 0.07); it disappears with age and technical covariates, as in Robson 2015. Adding GABA+ does not change the `H` result.
- **Glx** (split-half 0.63, poor fit): no association; treat as weak.
- **Published structural effects:** thickness (+1.0 Hz/SD) and volume (−0.9 Hz/SD) have the signs reported by van Pelt 2018, but both intervals include zero. The published sex difference is absent (55.6 Hz women, 55.9 Hz men).

![Spectroscopy](figures/fig5_spectroscopy.png)

## 6. Interpretation

**Strongest biological interpretation (a hypothesis, not a finding).** Differences in gamma frequency between healthy adults follow age-related change in circuit physiology that this diffusion signal does not capture. Synaptic time constants and excitation–inhibition balance can change without a visible change in regional high-b signal. Nothing here measured either.

**Strongest remaining competing explanation.** The measurement, not the biology. At b = 6000 the cortical signal is near the noise floor, `H` follows the noise level (W0), and WAND has no repeat scan, so its reliability between days is unknown. It is averaged over four large regions, while the gamma source is a small patch. A real but small or local relation would be missed: simulated power at n = 100 was 51% for partial r = 0.2.

Not claimed: anything about inhibitory activity, cell density, or membrane properties.

## 7. Amendments and problems

1. **Bug found after the first run.** The frozen code let 7 people with failed myelin-scan QC into the primary model (n = 104), against the plan. It was corrected to n = 97. The first run is kept in `tables/first_run_n104/`; it gave partial r = 0.005, p = 0.96. The conclusion is the same.
2. **50 Hz mains (post hoc, seen in figure 1).** Almost no peaks fall at 50–52 Hz, so mains interference pushes some peaks away from 50 Hz. Bridging the spectrum did not fix this. As a bound, all 36 peaks between 45 and 55 Hz were redrawn at random 1000 times: partial r for `H` stayed between −0.01 and 0.12. Individual peaks near 50 Hz can be wrong by a few Hz; the null does not depend on them. A second post-hoc check, removing those people (r = 0.20, p = 0.18), selects on the outcome and is not informative.
3. **Before the link:** alignment exclusions, planned but missing from the code, were added; weak alignments got one retry; headshapes stored in inches are handled. `PRE_LINK_STATE.json` lists the script hashes at that point.
4. **Spectroscopy code was written after the plan was frozen**, and its fit was tuned on three scans' spectra without looking at gamma. GABA+ is not corrected for tissue fractions.
5. **Two official WAND alignment files** (sub-23042, sub-45644) do not match the person's own T1w. They are not swapped with each other. Worth reporting to the WAND team, as are the inch-unit headshapes of several people whose automatic alignment failed.

## 8. Verification

| Check | Result |
|---|---|
| Plan and W0 inputs unchanged since the freeze | pass |
| Primary partial r recomputed by separate code from W0's long table | identical (1e-14) |
| Left-out R² change, scikit-learn | −0.0425 against −0.0433 |
| Custom MEG file reader against MNE (one recording) | 7e-9 relative |
| False positives in simulation (150 runs) | 6% |
| Human review of figures or QC | **not done** |

Overlap: the WAND team's 2026 paper (doi 10.1162/imag.a.1136) used the same recordings for gamma against age and visual discomfort. I found no published WAND test of gamma against diffusion, myelin or spectroscopy.

## 9. Recommendation

| Question | Answer |
|---|---|
| Observed | Reliable gamma peaks; age effect reproduced; no association with `H`, conventional diffusion, myelin-sensitive measures or GABA+ |
| Surviving explanations | No relation; or a small or local relation hidden by noise and regional averaging |
| Independent confirmation warranted? | No. There is no effect to confirm |
| What a follow-up would add | Little with `H`. A useful test would need repeat diffusion scans and a predictor sampled at the gamma source |
| **Decision proposed** | **Abandon this hypothesis for `H`. Defer the wider question** until a cortical diffusion measure with known repeatability exists |

The gamma estimates and their QC are reusable for other questions.

## Reproduce

Environment: `data/external/wand_w1_private/env` (co-registration: W0 environment). Participant-level data are private and untracked.
Order: `s01_reduce`, `s00_headshapes`, `s02_coreg`, `s03_gamma`, `s04_meg_gate`, `s05_link run`, `s07_mrs stream` then `fit`, `s10_secondary`, `s12_mains_bound`, `s13_exclusions`, `s08_figures meg|link|mrs`, `s09_verify_meg 20`, `s11_verify_link`.

## Sources

[WAND, McNabb 2025](https://doi.org/10.1038/s41597-024-04154-7) · [WAND gamma and visual discomfort 2026](https://doi.org/10.1162/imag.a.1136) · [van Pelt 2018](https://doi.org/10.1016/j.neuroimage.2018.06.005) · [Schwarzkopf 2012](https://doi.org/10.1523/jneurosci.4771-11.2012) · [Gregory 2016](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4928794/) · [Robson 2015](https://doi.org/10.1111/joa.12339) · [Kujala 2015](https://doi.org/10.1038/srep16347) · [Magazzini 2016](https://doi.org/10.1002/hbm.23283). Muthukumaraswamy 2009 and Cousijn 2014 are cited from search summaries and later papers; I did not read them in full. Robson and Schwarzkopf: abstracts only.
