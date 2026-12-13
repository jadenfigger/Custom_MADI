# What changes when MADI reports permeability instead of outward exchange?

**13 December 2026 · Exploratory research note for independent reconciliation**

**My judgment.** Keep both quantities in play. The short-time cortical ranking depends substantially on which quantity we summarize. Reporting permeability weakens the striking disagreement between protocols, but also weakens the short-time ranking across visits. Losing reproducible subject differences could explain the apparent improvement. We have no human ground truth that tells us which order is better. I would investigate this dependence before designing a more elaborate fitter or interpreting a successful change detector as a membrane transport assay.

This note supplements the [research decision record](research_decision_record.md), [first estimator investigation](estimator_brainstorm/brainstorm.md) and [second investigation](estimator_brainstorm/round2/round2.md). It leaves their results and decisions intact. The permeability analyses were proposed after seeing the exchange results. They are development evidence.

## 1. What exactly changed?

MADI assigns a simulated geometry $g$ a calibrated ensemble surface-to-volume factor $a_g=\langle A/V\rangle_g$ in µm⁻¹. Under the [simulator's Eq. 5 convention](../../../madi/walker_gpu.py),

$$
\kappa_i=1000\,p_{p,i}\sqrt{D_0/(6\Delta t)},\qquad k_{io,i}=\kappa_i a_{g_i}.
$$

Here $p_p$ is a dimensionless crossing probability, $D_0=3$ µm²/ms and $\Delta t=0.001$ ms in the original bank. The factor 1000 gives permeability in µm/s and outward rate in s⁻¹. This is the permeability implied by the simulator calibration. Independent physical validation remains open. See the [calibration notes](../../../docs/deviations_from_paper.md) on why mean area-to-volume ratio, ratio of means and inverse mean residence time differ.

I retained the original dictionary, quadrature weights, cellular support, fixed baseline, Gaussian width 0.010934 and existing ADC mask. I transformed each candidate before averaging. This is a change of **reported quantity under the same fitted posterior**. The predicted signals, likelihood and evidence available to the fitter are identical. In particular,

$$
E[k_{io}\mid S]=E[\kappa\mid S]E[a\mid S]+\mathrm{Cov}(\kappa,a\mid S).
$$

Dividing posterior means generally misses the covariance. Taking regional medians adds another nonlinear step. The three regional medians need not satisfy the candidate-level identity. The geometry factor comes from the model calibration and has no independent anatomical measurement here.

**Why the choice matters physically.** Two cells can have the same membrane permeability and different water exit rates because one has more membrane per unit volume. A geometry change that alters efflux is part of the biological effect if efflux is the question. It can confound a claim about membrane transport per unit area. Local soma and neurite environments may have different rates even with common permeability. Connected compartments also challenge a simple independent-cell interpretation. For a mixture, specify whether the intended summary weights cells, water volume or baseline signal, and whether the desired effect concerns individual components or their changing proportions. None of these choices follows from a good fit alone.

## 2. The human result worth explaining

The [first-visit sample](../../../analysis/cdmd_cohort/kappa_comparison/sampled_cortex.csv) contains 14 participants with phase-corrected real data. The [repeat sample](../../../analysis/cdmd_cohort/kappa_comparison/sampled_repeats.csv) contains seven. Each session used 2,400 randomly sampled eligible cortical GM voxels per person, the same voxels for A1 and A2 within a visit, separately sampled across visits. Each subject contributes a median of voxel posterior means. A1 uses 19 ms and A2 uses 49 ms. They also differ in weightings and direction counts, so this does not isolate diffusion time.

| Comparison | Outward rate, Spearman / reversals | Permeability, Spearman / reversals |
|---|---:|---:|
| A1 versus A2, first visit | −0.785 / 73 of 91 | −0.279 / 54 of 91 |
| A1 between visits | +0.893 / 2 of 21 | +0.393 / 8 of 21 |
| A2 between visits | +0.857 / 3 of 21 | +0.893 / 2 of 21 |

Of the 91 pairs, 25 switched from discordance to agreement and six went the other way. Neither direction establishes a correction. Pairs share participants. Seven repeat subjects and independently sampled voxels make these estimates sensitive to individual subjects and sampling. The previous full-mask refined-grid result of 76/91 reversals and −0.824 is a separate reference. Compare 73 with 54 to isolate the change of summary within this sample.

| First-visit rank correlation across people | A1 | A2 |
|---|---:|---:|
| Outward rate vs fitted $a$ | 0.886 | 0.516 |
| Permeability vs fitted $a$ | 0.191 | 0.455 |
| Outward rate vs permeability | 0.530 | 0.969 |

**Working explanation.** A1 may constrain a relatively reproducible geometry-related signal while leaving permeability uncertain. The product then inherits a stable ranking. A2 preserves almost the same ordering under both summaries. An alternative is that the A1 posterior compresses between-person differences in permeability enough for voxel sampling and visit effects to dominate. Mathematical coupling, geometry-dependent prior support and acquisition-specific model errors can generate this pattern without true anatomical differences. The correlations cannot apportion causal responsibility. The first distinction to check is whether A1 loses between-person spread, gains within-person error, or both.

### Why the image alone would have misled me

![Same A8 posterior shown as outward rate, permeability and permeability SD, using separate scales](../../../analysis/cdmd_cohort/kappa_comparison/comparison.png)

In sub-002, session 01, nine-shell A8, the two maps rank voxels very similarly across the retained brain (0.992), within cortical GM (0.958) and within cerebral WM (0.993). Recomputed outward rates matched the archived map to within 0.000008 s⁻¹ across 176,900 retained voxels. This checks implementation. It cannot validate permeability.

| Region | Median outward rate, s⁻¹ | Median permeability, µm/s | Median voxel posterior SD of permeability, µm/s |
|---|---:|---:|---:|
| Cortical GM | 71.6 | 104.7 | 22.4 |
| Cerebral WM | 21.6 | 25.7 | 2.7 |

Cortical-to-white-matter contrast rises from 3.31 to 4.08 as a ratio of medians. The image compares large tissue differences within one person under A8. The ranking experiment compares much smaller cortical differences across people under A1 and A2. Both observations can hold simultaneously. Posterior SD describes uncertainty inside the assumed model and excludes model inadequacy. [Regional table](../../../analysis/cdmd_cohort/kappa_comparison/regions.csv) · [Permeability NIfTI](../../../analysis/cdmd_cohort/kappa_comparison/sub-002_A8_kappa.nii.gz) · [SD NIfTI](../../../analysis/cdmd_cohort/kappa_comparison/sub-002_A8_kappa_sd.nii.gz)

## 3. Which previous interpretations change?

**Phase 1 remains valid for its stated target.** In all 312 increasing-packing edges at a common 60 s⁻¹, implied permeability increases by 1.15–1.53%, with an unweighted median of 1.43%. Those are genuine equal-outward-rate controls. They are not exact equal-permeability controls. The shift is small compared with the 16.7% increase from 60 to 70 at fixed geometry. Its impact on calls is untested. Do not extrapolate that small shift to remote volume rivals. A fixed-geometry step preserves its direction and percentage under either label, but a common absolute rate step maps to different absolute permeability steps across geometries.

The [original screen](phase1_dictionary_screen/reports/final.md) and [post hoc bounds](phase1_interpretation_check.py) constrain the specified label task, observation law and weights. Redefining the null requires rebuilding the comparisons and bounds. Renaming the estimates cannot create additional signal information. The promising ADC-defined subset likewise requires prospective testing because the screen uses a measured shell sensitive to both geometry and exchange.

**The mixture problem persists in a precise sense.** Reusing the [first investigation's six-geometry weights](estimator_brainstorm/interior.csv) gives the following baseline-signal-weighted mean permeabilities under its independent-environment, fixed-weight assumptions.

| World | Sample 1, U at 60 | Sample 2 | Change |
|---|---:|---:|---:|
| Same composition, all rates increase | 118.45 | U at 70, 138.19 | +16.7% |
| Composition changes, all rates stay at 60 | 118.45 | V at 60, 116.29 | −1.8% |

The four-shell signals match to numerical precision in the stored example. Even the sign of this particular weighted permeability difference is ambiguous. The second world is a small decrease, so a practical equivalence margin could classify it as negligible. This example does not establish an exact equal-permeability null, a physical prevalence or the sign of a cell-weighted mean. The [round-two 5% redistribution example](estimator_brainstorm/round2/round2.md) uses different weights. Its 55.3% bound should not be transferred to a permeability task without recalculation.

**The estimator question remains live.** The first investigation improved worst correct calls from 19.7% to 45.9% on a single-geometry panel. That demonstrates a recoverable decision loss on that panel. The off-grid and mixture failures limit transfer. A better directional decision for $k_{io}$ does not by itself establish quantitative recovery of either parameter.

## 4. A prior issue that can masquerade as physics

With a conditionally uniform continuous rate prior on [0,130], the induced density is proportional to $a_g$ over $0\leq\kappa\leq130/a_g$ at fixed geometry. The finite quadrature grid approximates this relationship. For $a_g=0.5$ and $2$ µm⁻¹, maximum allowed permeabilities are 260 and 65 µm/s. Large parts of the physical range are consequently available only to some geometries.

An important correction to a tempting experiment follows. At fixed geometry the mapping is linear. **Uniform conditional priors in either coordinate on exactly the same mapped interval are identical after normalization.** Merely renaming a uniform axis cannot test prior sensitivity. A uniform joint density in geometry and permeability on the transformed wedge instead changes the geometry marginal. A common permeability interval across geometries changes support. Keep these interventions separate.

First verify that transforming coordinates with the correct Jacobian preserves predictions and posterior summaries. Then vary geometry weights on fixed support, or vary the conditional permeability density with a justified nonuniform alternative while holding geometry weights fixed. Test common-support truncation separately and report lost cases. A change driven by a boundary is evidence about the fitter's assumptions.

## 5. What I would spend the next increment on

For the original **between-person CDMD question**, I would first repeat the paired comparison on the full eligible cortex of all 14 first visits and seven repeats, holding the original bank, mask and weights fixed. This is a targeted diagnostic using existing data. It cannot settle biological accuracy.

1. Preserve the original rates as a positive reproduction check. Save posterior means of permeability, $a$, their product and covariance per voxel. Verify the identity before regional aggregation. If decomposing regional differences, reaggregate after each change. Products of regional medians can mislead.
2. Compare full-mask ranks, raw differences within each quantity's units, relative between-person spread, visit bias and within-person scatter. Include equal-size resampling and leave-one-person-out checks. Keep visits together. Report small-gap pairs rather than hiding them. If the A1 effect disappears with full masks, downgrade the sampled finding.
3. If the asymmetry survives, compare the two targets under separately constructed fixed-permeability and fixed-rate controls at matched geometries, paired noise and declared effect sizes. Verify off-grid cases independently before relying on interpolation. Use the simple posterior direction rule and the row-calibrated comparator from the brainstorming reports. Check adverse geometry families and all abstentions.
4. If the apparent advantage disappears under plausible priors or A1 simply loses repeatability, retain the original ranking anomaly and withhold a permeability ranking. If one target survives repeated measurements and independent nuisance challenges, advance that target for the demonstrated domain only.

For a **controlled within-specimen perturbation**, the second investigation's low-b proposal addresses a different question. Its value depends on independent evidence that composition and differential signal bias stay within its narrow tolerances. For a **general impossibility claim**, prioritize independent simulation of a frozen mixture witness and justification of its physical assumptions. Neither experiment by itself explains human rankings. The independent reviewer should decide which use matters most before choosing between these investments.

My preferred broader question is whether the observations constrain permeability, geometry, their product or another combination, and whether that answer changes with the acquisition. A useful outcome could be a reliable limit on interpretation. A new fitter earns priority only where the measurements support a consequential decision that simpler inference misses.

## Reproduction and provenance

Run [kappa_record_check.py](kappa_record_check.py) with Python, NumPy, pandas and SciPy to reproduce the correlations, pair transitions, geometry-edge changes and mixture arithmetic from saved inputs. It reads the original bank and saved tables without refitting. [Estimator](../../../analysis/cdmd_cohort/kappa_comparison/estimate.py) · [Map and regional summaries](../../../analysis/cdmd_cohort/kappa_comparison/display.py) · [First visits](../../../analysis/cdmd_cohort/kappa_comparison/ranking.py) · [Repeats](../../../analysis/cdmd_cohort/kappa_comparison/repeat.py) · [ADC mask implementation](../../../analysis/cdmd_cohort/scripts/common.py). The map and cohort calculations use the original grid. The historical refined-grid results remain in the decision record. No new human fits, forward simulations or physical measurements were performed for this note.
