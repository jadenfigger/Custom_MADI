# Exchange identifiability — independent synthesis of the Voyager reviews

16 December 2026 · Design assessment and proposed PhD portfolio

**Recommendation.** Continue the research program. Ask when an MRI-derived exchange measurement preserves a meaningful physical difference despite variation in tissue composition, and which independent observation would expose a failure.

| Order | Experiment | Decision | What would change the research strategy? |
|---|---|---|---|
| 1 | E-COH · Cohort inversion | **Revise** | Can the existing estimator and a simple population law produce repeatable but opposing rankings? |
| 2 | E-WIN · Window crossing | **Replace** | At what point do physical escape, MRI signal and inferred rate cease to order specimens alike? |
| 3 | E-RES · Residual versus ranking | **Revise** | Can a measurable warning precede a consequential ordering error? |

I reviewed the [original proposals and funding logic](../../../MADI_research_prompts_2026-12-16.md), [common packet](../review_packet.md), all six reports, relevant code, saved outputs, archive headers and selected primary literature. I assessed each argument against its assumptions and evidence. The reviewers' numerical toy sweeps were not independently rerun. No new fits or experiments were performed.

The [accepted decision and Hold](../../../../research_decision_record.md#L388-L400) stand. The cortical A1/A2 inversion and the local geometry-mediated response to a high-b perturbation remain observations. The specific packing-band attribution was unstable. Neither arm establishes biological ordering.

## What the reviews got right and wrong

| Review | Keep | Correct or reject |
|---|---|---|
| [R1 · Mathematics](../reviews/R1_mathematical_validity.md) | Separate instantaneous hazard from cumulative escape. Limit flexibility in the population laws. | The proposed bound on true rate variation mixes a Pearson identity with Spearman data, assumes independent errors and converts a fitted loading to a biological spread without a response model. A one-factor model is a useful example, not an acceptance criterion. |
| [R2 · Physics](../reviews/R2_diffusion_physics.md) | Distinguish thermal noise from visit variation. Check interpolation, finite pulses, restriction, relaxation and unequal diffusivities. | A flux conversion measured in a sphere lattice cannot calibrate all Voronoi geometries or turn a rate label into a first-exit hazard. Mixing signals preserves finite-pulse exchange within each constituent. It excludes exchange between constituents. |
| [R3 · Identifiability](../reviews/R3_identifiability.md) | Broad likelihood profiles and low-residual failures deserve attention. | True geometry differs from common geometry weights. A mixture lies on a chord, generally off the single-rate signal curve. Known constituents need not be estimated from scratch. Profile widths alone cannot settle population ranking accuracy. |
| [R4 · Prior work](../reviews/R4_prior_work_overlap.md) | Restore the earlier H2 truth-referenced endpoint. Reuse implementation checks and compare against prior controls. | The earlier conditional fit used estimated geometry and different arms. Cached simulation draws cannot be treated as independent paired visits. The weight-only negative control is useful precisely because its expected result is known. |
| [R5 · Scientific value](../reviews/R5_scientific_value.md) | Emphasize effect size, direction of model error and decisions that could change. | Fitted geometry is no independent calibration of true geometry. Small minimax excess does not imply small absolute residual. A toy crossing frequency under arbitrary sampling cannot exclude a biological mechanism. |
| [R6 · Adversarial](../reviews/R6_adversarial.md) | Isolate persistent normalization error and distinguish it from visit noise. Limit the number of population laws. | Perturbing an existing inversion does not demonstrate its generation. Synthetic covariance needs no participant inputs. Projecting a post-fit residual onto a fitted derivative can remove the very effect being sought. |

### Evidence that changes the design

**Geometry and ranking.** R3 interprets the packing control as nearly explaining the human inversion. R4 predicts near-random cross-arm agreement. The control compared synthetic regional medians drawn from the low and high halves of packing. Neither the marginal false-gap fractions nor the voxelwise packing correlations determine the joint ordering across people. See the [regional calculation](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2.py#L638-L670) and [executed controls](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L714-L729).

The [earlier conditional fits](../../../../analysis/two_delta_hypotheses/s4_delta_consistency.py#L12-L19) used A6/A7 conditioned on a geometry estimated from A8. The [fixed-weight comparisons](../../../../research_decision_record.md#L85-L95) assigned a common geometry distribution. Neither supplies each synthetic voxel's generating geometry. The [profile table](../../../../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv#L44) also contradicts the claim of full-support A2 spans in every region. Its entries are [medians of voxel summaries](../../../../analysis/two_delta_hypotheses/s1b_summarize.py#L29-L41). A3 is a [mixed three-shell arm](../../../../analysis/two_delta_hypotheses/core.py#L38-L43).

**Cached controls and normalization.** The [audit runner](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py#L260-L285) restarts the [noise generator](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/src/controls.py#L53-L70) with the same seed for both arms. Matching array indices would couple standardized shell errors as well as baseline noise. The primary V0 arrays are in [controlsA](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py#L450-L459). The [older calibration simulation](../../../../analysis/two_delta_hypotheses/s3_calibration.py#L158-L197) saved per-truth summaries, not longitudinal observations. The packet already lists that simulation in §8 and reports the packing control in §4.

The audit's [intervention code](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py#L48-L60) distinguishes `s0` and `s1` (individual diffusion shells) from `baseline` (the normalization denominator). A common perturbation can change arm levels in opposite directions without creating between-person ranks. Independent visit errors also struggle to explain [crossed-visit persistence](../../../../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L52-L61).

**Residuals.** For additive block losses, R1's minimax bound applies to the *excess* above separate minima. Those minima can themselves be large. A full covariance with cross-block terms also breaks simple additivity. The [historical compatibility analysis](../../../../analysis/independent_review_2026_12_06/audit.py#L99-L131) used regional mean signals. The [stick probe](../../../../analysis/two_delta_hypotheses/s9_stick_probe.py#L104-L114) summarized voxel minima by medians. These results cannot establish that every voxel fails or that residual magnitude has no predictive range.

The [solver-error projection](../../../../analysis/astra_campaign/reports/post_campaign_ideas.md#L109-L121) uses a known reference signal at truth. At an interior least-squares optimum, the whitened residual is orthogonal to the fitted tangent directions. A post-fit projection can therefore vanish despite substantial parameter bias. V0 is a posterior mean, so that exact orthogonality need not hold. Its warning performance remains an empirical question.

## Proposed Track 0 sequence

Keep the original wall-time caps as ceilings. Use local CPU, small synthetic calculations and saved simulation inputs. Log the choices before inspecting outcomes, include a quick sanity check per probe, and reduce cases before cutting controls. No participant inputs, new walkers, closed-study reruns, frozen decision-rule tests or protocol recommendations. Each sprint needs a separate trigger under the [exploratory workflow](../../../agent_workflows/exploratory_sprint.md). Findings are Class 2 only.

### 1. E-COH — Revise · 90 minutes

The new contribution is the joint distribution of repeat reliability, contrary cross-arm rankings, spread and accuracy against known truth. The [earlier H2 proposal](../../../../analysis/reconciliation/working_notes/lit_synthesis/opus_madi_connected.md#L114) anticipated a related comparison.

Use original-bank truths and fits first, then a small refined-bank sensitivity check. Keep V0 and its working width fixed. The [refinement code](../../../../analysis/cdmd_cohort/finegrid/build_interp_library.py#L109-L143) preserves original signal vectors and recomputes quadrature weights. An interpolated bank is not independent validation.

Use a small set of laws chosen before examining ranks.

| Law | Persistent differences between people |
|---|---|
| A | Geometry alone at constant rate |
| B | Rate alone at fixed geometry |
| C | Relative baseline normalization error alone at fixed tissue |
| D | Independent variation in rate and geometry |
| E, if affordable | Correlated rate and geometry, with both signs represented |

Retain the proposed cohort and repeat design. Hold latent voxels fixed initially. Give each visit fresh shell noise, independent across arms, with a shared baseline error. Distinguish persistent relative gain, visit offsets and partial voxel resampling. A gain common to numerator and denominator cancels. Include noiseless and zero-offset comparisons, a voxel-count sensitivity and a direct posterior check.

Report the joint cohort distribution of within-arm repeats, crossed visits, cross-arm reversals, ties, signal range, between-person spread and repeat error. Compare each arm with true regional rate where it varies. For constant truth, report spurious gaps. Repeat decisive examples with true geometry supplied and examine conditional likelihood width. Use human summaries as descriptive landmarks only.

| Result | Next investment |
|---|---|
| Geometry reproduces the pattern and known geometry removes it | Independent structural constraints and constrained inference. |
| Inversion survives known geometry or occurs with rate variation alone | Conditional rate sensitivity, shrinkage, priors and precision. |
| Persistent normalization error is sufficient | Independent measurement of relative baseline stability. |
| Only extreme populations or near-ties reproduce it | Park the mechanism pending independent population calibration. |
| No tested law reproduces it | Give more attention to tissue mixtures, acquisition effects and omitted physics. |

A positive establishes sufficiency under that law. A negative cannot establish missing biology. Neither identifies the cause in people.

### 2. E-WIN — Replace with a linked physical comparison · 60 minutes

The original exponential survival toy and the Voronoi dictionary do not describe the same stochastic process. Keep the toy as a short mathematical check. At fixed component rates, changing weights alone preserves hazard and cumulative-average ordering. Matching the initial mean controls the starting hazard only. Opposite initial-mean and slow-rate order guarantees an eventual crossing, without locating it in the proposed windows.

**Use the saved permeable sphere-lattice simulations as a synthetic library.** I verified that the [local archive](../../../../analysis/connected_cell_validation/sol_returns/unpacked/out/ccv_v1_merged.npz) contains first-exit histograms, crossing tallies, whole-sample signals and signals separated by starting compartment. The [simulation code](../../../../analysis/connected_cell_validation/ccv/simulate.py#L205-L215) records them from the same runs. The [timing and b-value grid](../../../../analysis/connected_cell_validation/ccv/units.py#L26-L62) supports matched-b comparisons. The [existing lattice table](../../../../analysis/connected_cell_validation/stage2/out/tables/lattice.csv#L1-L5) reports flux, selected survival values and fitted summaries.

In a separate sandbox, form a few noncommunicating mixtures from the saved components, including pure endpoints and a weight-only control. Check normalization and the impermeable limit. Weight survival by initial intracellular water, flux by intracellular exposure, and MRI signals by baseline contribution. State when these weights coincide. Combine survival curves before computing escape rates.

Compare measured outward flux, empirical first-exit survival, interval-average escape, matched-b PGSE differences and fitted single-rate order. Use disjoint early and late intervals as the primary physical comparison. Report cumulative averages separately. PGSE separation is not a literal survival observation. Check the effect of changing shell lists separately from timing. Use a fixed geometry proxy and free geometry for MADI, identifying the lattice-to-Voronoi mismatch. Use saved batch variation to flag unresolved signs.

| Result | Next investment |
|---|---|
| Physical escape order reverses and the fit tracks it | Window-specific exchange observables and a new discriminating time point. |
| Physical reversal is missed | Alternate encoding or an independent physical readout. |
| Physical order is stable but the fit reverses | Model mismatch, shell weighting and inference. |
| Neither reverses, or uncertainty dominates | Park this mechanism for the tested lattice family or identify the missing precision. |

The lattice covers limited geometry. No result settles neuronal exchange. If the saved inputs cannot support a clean comparison, use the [finite-pulse two-pool equations from Study B](../../../../analysis/astra_campaign/B_solver_audit/prereg.md#L29-L47) for a self-contained synthetic alternative.

### 3. E-RES — Revise · 75 minutes

Ask whether detectable model failure precedes consequential ordering damage as a perturbation grows. The [earlier mixture work](../../../../analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md) supplies exploratory rival examples. The novelty is following damage and warning on the same cases.

Use the original equal-rate and known-step pairs. Sweep a few baseline-signal fractions from zero with same-rate geometry mixtures, swapped and equal fractions, a normalization perturbation, free water and a sham. Retain paired pure controls with identical noise draws. Separate pre-existing errors from additional damage. A known-constituent fit can fix geometry and fraction and vary only the common rate.

Compare absolute residuals in each arm and the six-shell union, then nine-shell fit and timing compatibility. **Predict the unused shells from the six-shell fit before refitting all nine.** Preserve continuous scores, signed gap changes and ties. Estimate false alarms on fresh pure synthetic cases, with direction-count-dependent noise and common baseline covariance. Report missed warnings and harmless alarms. Use known perturbation directions for mechanistic interpretation only.

| Result | Next investment |
|---|---|
| Ordering fails before residuals warn | Seek an independent observable that separates the specific rivals. |
| Residual consistently warns first | Test whether the warning transfers to unseen perturbations. |
| Large residuals coexist with preserved ordering | Prioritize target-specific accuracy over global fit quality. |
| Withheld prediction outperforms fitted residuals | Develop independent measurement-based validation. |
| Results depend strongly on noise or geometry | Establish the range of applicability before developing a warning rule. |

A successful warning applies only to the tested perturbations. Human regional repeatability margins cannot determine the resolution of a synthetic voxel or a physical hazard difference.

## PhD portfolio

The suggested allocation is a planning judgment. A viable thesis should retain scientific value even if MADI's current rate label fails as a biological marker.

| Aim | Effort | Direction |
|---|---:|---|
| Identifiability and inference | 35% | In Year 1, establish when repeatable rankings fail against known truth. Compare MADI with an independent estimator family such as SMEX. Separate avoidable estimator error from information limits. |
| Physical interpretation | 40% | In Years 2–3, vary geometry and permeability independently in controlled systems. Compare first exits, outward flux, two-way exchange and MRI-derived rates. Include impermeable connected structures and heterogeneous mixtures. |
| Experimental discrimination | 25% | In Years 3–5, test measurements chosen to separate specific rival explanations. Consider waveform sensitivity, structural constraints and relaxation contrast. Pursue prospective human transfer only after a discriminating prediction and separate authorization. |

Prior work limits the novelty of demonstrating window dependence alone. [Kiselev and Li](https://arxiv.org/abs/2601.20657) examine geometric contributions to FEXI recovery. Chakwizira and colleagues developed [waveform-based restriction and exchange sensitivity](https://pubmed.ncbi.nlm.nih.gov/36075110/) and [tested it in the human brain](https://pubmed.ncbi.nlm.nih.gov/37839729/). Locally, [Study A](../../../../analysis/astra_campaign/A_shared_clock/reports/final.md) showed preparation-dependent recovery in sealed structures, [Study B](../../../../analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/final.md) addressed solver error and [Study C](../../../../analysis/astra_campaign/C_neck_wall/reports/review01/final.md) left membrane specificity unresolved.

Four worthwhile alternatives remain open. Derive limits on recovery under heterogeneous composition. Develop window-specific descriptors if a scalar fails. Prioritize simulation accuracy according to the downstream inference task. Investigate how to discriminate geometric exchange from membrane permeation using independently controlled systems.

**Portfolio decision after the sprints.** Select at most two findings that identify a concrete rival explanation, a measurement on which the rivals disagree and a clean test with independent truth. If all outcomes remain ambiguous, prioritize the missing calibration with the greatest ability to change the decision. Human replication can validate a predicted measurement pattern. Biological accuracy requires an independent reference.
