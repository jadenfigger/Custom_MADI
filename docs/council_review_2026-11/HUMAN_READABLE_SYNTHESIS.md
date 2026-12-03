**MADI after the abstract: what is established, what remains uncertain, and the next decisive experiments**

*Scientific memo · 17 November 2026 · first draft by GPT-6 Astra, co-authored and revised by Claude Opus 5.5*

This memo gives the most weight to the Tier-3 v2 assessment and the Tier-2 syntheses. Their conclusions were checked against all twelve worker reports and the underlying project artifacts. Two requested files are absent: `.council/FINAL_MASTER_REPORT.md` and `.council/tier2_frontier/astra_6_0_synthesis_v2.md`. Their available counterparts, `FINAL_MASTER_REPORT_v0.md` and `astra_6_0_synthesis_v0.md`, were read instead. Where an earlier assessment says a report was missing, that describes the archive when it was written, not its present contents. [Root: `.council/FINAL_MASTER_REPORT_v2.md`; `.council/FINAL_MASTER_REPORT_v0.md`; `.council/tier2_frontier/opus_5_5_synthesis_v2.md`; `.council/tier2_frontier/astra_6_0_synthesis_v0.md`; `.council/tier1_workers/04_terra_code_audit.md` through `15_haiku_translational.md`.]

Here, **established** means supported by inspected code, stored results, or identified literature. It does not mean independently validated biology. **Interpretation**, **hypothesis** and **recommendation** mark conclusions that go beyond those observations.

Astra independently reproduced the two principal cortical volume minima and their profile spans from the stored signals and libraries. [Root: `analysis/post_abstract_strategy/cortical_decay_figures/shell_signals_and_residuals.csv` → `analysis/post_abstract_strategy/probes/pas.py::Lib.signals` → `analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz` and `lib_d6_D13-30_allb_rhoV2x.npz`; calculation corresponding to `analysis/post_abstract_strategy/cortical_decay_figures_v2/make_figures_v2.py::chi2_all`.] Opus then confirmed that every file path cited here exists and re-read the key tables. This pass checked the numbers it adds against `FINDINGS.md`, `preproc_test_ratios.csv`, `time_dependence.log`, `crossmodel.md`, `E_alpha_profile_sub-002.csv`, `roi_model_parameters.md` and `R3_cdmd_side_analyses.md`.

Neither author re-ran image reconstruction, acquired new data, or ran new Monte Carlo simulations. Where the two authors read the evidence differently, both readings are given and labelled, rather than averaged into one.

---

**The short version**

- **What is solid.** Within the closed-cell model, mixing two diffusion times shrinks the cell size-versus-count ambiguity by roughly an order of magnitude. Single-time density spans are 1.2–2.0 decades; mixed-time spans are 0.26–0.59. This survives the noise, cost and coordinate-artefact challenges. It shrinks, but survives, when diffusivity and amplitude are freed. [Root: `analysis/two_delta_hypotheses/FINDINGS.md` → "Verdict" and "Status table".]
- **What is not yet solid.** The model does not fit cortex to within thermal noise, and its parameters do not transfer between acquisitions. Its exchange rate is substantially inflated by geometric mismatch. Precise and meaningful are separate achievements, and only the first has been demonstrated. [Root: `FINDINGS.md` → "What the data showed…"; `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md` → section B.]
- **The physical fact underneath both.** At fixed b, the measured cortical signal barely changes with diffusion time: about a 16% fall over a fourfold increase. A closed cell without exchange predicts roughly a twofold *rise* over CDMD's two timings. Much of what the model reports as "exchange" and "volume" is the price it pays to flatten its own restriction physics (§1).
- **The live scientific disagreement.** Is the cross-dataset volume shift (0.82 → 0.40 pL) a *window effect*, meaning the fitted cell tracks the probed length scale? Or is it a *dataset effect* from scanner, echo time and selection? Two unrelated model families, MADI and SMEX, both fail to keep their parameters fixed across the datasets. The two authors draw different lessons from that (§1, "Two readings").
- **The cheapest decisive steps.** First, a discrepancy-aware refit, which takes hours. Second, a fit within CDMD of how volume changes with time; because pulse width is fixed in CDMD, the two candidate scaling laws there predict volume ratios of about 4.8 and 2.2. Third, MADI fits of signals simulated from a tissue *without finite closed somas* at both protocols' timings (§2, §5).
- **The paper.** A methods paper on *conditional identifiability and cross-acquisition prediction* is defensible now, conditional on the provenance and calibration checks. Whether its second half is "a mechanism" or "a warning" depends on the no-closed-soma simulation, so run that first (§5, closing).

---

**1. Where the project actually stands: the measurements constrain the model more clearly than they establish its biological meaning.**

The project has a substantial scientific result: the tested acquisitions that combine diffusion times sharply reduce the ambiguity between modelled cell size and cell density. It also has a substantial warning: the resulting parameters remain sensitive to assumptions and do not consistently predict the other dataset when frozen. These findings belong together. They show why identifying a parameter precisely and demonstrating what it measures are separate achievements. [Root: `analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html` → "Three different tests of a model", Figures 3–5 and 12–17; `.council/FINAL_MASTER_REPORT_v2.md` → "Executive assessment and durable value to diffusion literature".]

**What the model assumes.** The model imagines tissue as a collection of finite, irregular, membrane-bounded spaces separated by extracellular gaps. Simulated water molecules wander through that geometry and sometimes cross membranes. Their positions during the gradient pulses determine the signal. The library labels each simulated tissue by mean cell volume \(V\), density \(\rho\), and a nominal exchange parameter \(k_{io}\). The inspected implementation uses one intrinsic diffusivity on both sides of the membrane. These are explicit properties of the simulated world; whether they correspond to the same quantities in cortex is the question the experiments must answer. [Root: `madi/walker_gpu.py` → module documentation, `_walk_kernel`, `_reduce_kernel`, `pp_to_kio_eq5`; `analysis/post_abstract_strategy/probes/pas.py::D0`; explainer → "What one MADI library entry represents".]

**Size versus count.** Imagine filling the same space with fewer large objects or more small ones. One million modelled cells per microlitre at 0.8 pL each, and two million at 0.4 pL each, both give 80% packing. At one diffusion time, many such combinations look similar; a second timing changes which ones remain plausible. In the archived analysis, the improvement is almost entirely along this **size-versus-count trade-off**, \(\ln(\rho/V)\), and not along packing, \(\ln(\rho V)\). Mixing timings at three shells does not tighten packing at all; only nine shells do. [Root: explainer → "Packing and size versus count", Figure 5; `analysis/two_delta_hypotheses/core.py::entry_params`; `analysis/two_delta_hypotheses/s1_tier1.py::voxel_stats`, variables `sdlog_sum` and `sdlog_diff`; `FINDINGS.md` → "Explanation 2".]

There is a mechanism behind this, and it is worth stating because it is the most reusable idea in the project. Each single diffusion time leaves a one-dimensional ridge of equally good fits, and the two ridges lie at different orientations:

- **At Δ19**, fixing the exchange rate collapses the density uncertainty from 68–86% to 10–18%. At this timing it is exchange that hides geometry.
- **At Δ49**, the loose direction lies along the constant-packing hyperbola, so the other timing contributes geometric information directly.

Mixing timings intersects two differently oriented ridges. [Root: `FINDINGS.md` → "Explanation 1", "Mechanism (A5, A1)"; `analysis/two_delta_hypotheses/figures/` (`a1_joint_example.png`); surfaced in Tier-2 Opus v2 §I.]

**The size of the gain.** Across five regional summaries from 8,400 sampled voxels in 14 subjects, the allowed density spans were about 1.21–2.00 decades for three-shell single-time acquisitions. For the tested three-shell mixed-time acquisitions they were 0.26–0.59 decades. In ordinary terms, that is roughly sixteen- to hundredfold density ambiguity versus roughly two- to fourfold.

The paired comparisons used equal shell counts. However, they changed the allocation of both diffusion weighting and timing, and shell count is not volume count (192 versus 160 volumes). They therefore establish the advantage of these particular mixed protocols; they do not isolate timing as the sole cause. Re-costing at equal volume budgets left the ranking unchanged. [Root: `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv` → `pl95pt_rho`, arms `A1_D19`, `A2_D49`, `A3_mixA`, `A4_mixB`; `FINDINGS.md` → "Explanation 1" and "Explanation 5"; fold ranges calculated as \(10^{\mathrm{span}}\); checked by Tier-2 Astra (v0).]

**What those spans mean.** The calculation asks which library entries remain within a specified fitting tolerance of the best entry. It does not give a calibrated 95% probability statement about anatomical cell density. The result depends on the allowed library domain, on which nuisance parameters are fixed or free, and on the error model. Calling the profiles "prior-free" is appropriate only in the limited sense that they use no prior weights; their permitted parameter range still restricts the answers. [Root: `analysis/two_delta_hypotheses/s1_tier1.py::CHI` and `voxel_stats`, profile-set calculation; `analysis/two_delta_hypotheses/core.py::candidates`; explainer → "How a prior-free range is computed".]

**The uncertainty problem.** The shared fitting tolerance, \(\sigma_m=0.010934\), is 2.2 times the cohort's measured shell-average thermal noise of about 0.0050. It is a misfit tolerance, set to the median best-fit residual. Residuals also have structure across diffusion weightings. A visually close curve can therefore still leave discrepancies larger than random noise alone would produce: at thermal noise the nine-shell χ² is 18–37 over nine shells.

The older assertion that *every* single-time fit is statistically rejected is too strong. A score of 4.4 on two degrees of freedom gives \(p\approx0.11\); only Δ49's 6.6 on one degree of freedom, \(p\approx0.01\), is individually significant. Formal rejection also depends on whether the assumed noise covariance and degrees of freedom are appropriate. [Root: `analysis/two_delta_hypotheses/core.py::SIGMA_M`; `FINDINGS.md` → "Explanation 3" and "Explanation 4"; `analysis/two_delta_hypotheses/s3_calibration.py`; correction surfaced by Tier-1 #05 and retained in `.council/FINAL_MASTER_REPORT_v2.md`.]

**Two assumptions push the advantage in opposite directions, and both should be reported.** Astra's draft emphasised the assumption that weakens the result, which is the right instinct for a skeptic. The archive also contains one that strengthens it.

*What weakens it:* uncertain intrinsic diffusivity lets cell size compensate, because a slower-moving molecule meets boundaries over a smaller distance. The implemented scaling couples diffusivity and geometry through \(V'\!=\alpha^{3/2}V\), with a matching change in density and evaluation at \(\alpha b\). This is a transformation of the forward model; it does not prove that refitting human data must preserve a particular volume ratio. In one subject, freeing amplitude and diffusivity reduced the average mixed-time density-width advantage from 2.38-fold to 1.55-fold. The nine-shell volume posterior coefficient of variation rose from 0.122 to 0.304. In cortex, diffusivity is essentially unidentified: with amplitude fixed its plausible scale factor spans 0.5–1.2, and with amplitude free it spans the whole grid.

*What strengthens it:* replacing \(\sigma_m\) with measured per-shell noise and a matching likelihood narrows the mixed and nine-shell posteriors about threefold. The single-time posteriors barely move, because a ridge, not noise, limits them. In simulation the mixed-time advantage then grows from 2–4× to about 6–9×.

The honest summary is that the *direction* of the advantage is robust, while its *magnitude* currently spans about 1.5× to 9× depending on which assumptions are made. That range belongs in the paper. [Root: `analysis/post_abstract_strategy/probes/pas.py::Lib.signals`, `Lib.true_params`, `posterior_moments`; `analysis/post_abstract_strategy/probes/cdmd_one_subject.py` → section D; `analysis/post_abstract_strategy/work/one_subject/run_sub-002.log` → posterior-width tables; `analysis/post_abstract_strategy/work/one_subject/E_alpha_profile_sub-002.csv` → `cortical_GM` rows, `alpha_lo`/`alpha_hi`; `FINDINGS.md` → "Explanation 3", "Effect on the comparison"; explainer Figure 10.]

**Several within-CDMD questions are already settled, and the next phase should not reopen them.** The Tier-2 and Tier-3 roadmaps propose "test a held-out timing" and "check whether the two times disagree about exchange" as future work. The 2 November analysis already did both within CDMD:

- **The two timings agree on exchange.** Conditional on the nine-shell geometry, Δ19-only and Δ49-only exchange rates match the nine-shell rate within 0.5–2%. The apparent 1.6–2.0× Δ19 rate excess reappears when the data are generated by the model itself, so it is an estimator bias on a degenerate ridge, not evidence of time-dependent exchange.
- **Held-out prediction fails, but because of degeneracy, not inconsistency.** Predicting one Δ from the other's posterior fails (χ² 115–354). Yet the nine-shell parameters fit those same shells at χ² 6–23.
- **Two timings make geometry robust to small model changes.** Adding a non-exchanging stick compartment moves single-time volume estimates 1.3–23×, but moves nine-shell density and volume by at most 1.2×. This is an argument for mixed timing that the abstract never made.

[Root: `FINDINGS.md` → "Explanation 4" ("Rate agreement", "Held-out Δ", "The Δ19 k_io excess") and "What the data showed that none of the five explanations covers"; `analysis/two_delta_hypotheses/outputs/c3_heldout_delta.csv`, `a4_conditional_kio.csv`, `b6_stick_probe_summary.csv`.]

**The most important physical fact in the archive** — *Opus's emphasis; Astra's draft records the pieces but not the juxtaposition.* Look first at the signal itself, before any model. Class-median signals at \(b=4250\) are 0.106, 0.103, 0.091 and 0.090 at effective diffusion times of 11, 16, 28 and 46 ms. Those times come from two scanners, so scanner and echo-time offsets of a few percent are mixed in. Even so, a fourfold increase in time changes the high-b signal by only about 16%, and *downward*.

Now look at the model. At a representative cortical geometry with zero exchange, the closed-cell library predicts that the long-time signal is 2.01 times the short-time signal at the same \(b\), across CDMD's two timings. To bring a predicted twofold rise down to the observed slight fall, the model needs \(k_{io}\approx50\) s⁻¹ before any genuine exchange is considered.

Consistent with this, no single library entry describes all four timings at once. The joint fit costs χ² ≈ 19 against ≈ 2.6 for separate fits with amplitude fixed, and ≈ 14 against ≈ 2.0 with one amplitude per dataset (all in \(\sigma_m\) units).

Everything else in this section — the large rates, the volume shift, the failed transfer — reads most naturally as a closed-cell model straining to reproduce a signal that is nearly time-independent at fixed \(b\). Section 5 asks *why* the model wants the rise (Hypothesis A) and whether the tissue lacks it for structural reasons (Hypotheses B and D). [Root: `analysis/post_abstract_strategy/work/time_dependence.log` → "1. signal versus diffusion time at fixed b", row `all rule voxels sub-02 4250`; `analysis/post_abstract_strategy/work/time_dependence_jointfit.csv` → `chi2_joint`, `chi2_separate`; `analysis/post_abstract_strategy/probes/time_dependence.py` docstring; `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md` → section A, GM-like node, `kio=0` and `kio=50` rows.]

**The cross-dataset volume difference survives direct checking.** The cortical examples prefer about 0.815 pL for CDMD and 0.402 pL for Connectome 2.0. Their nominal volume-node profile spans, 0.596–0.955 and 0.271–0.551 pL under the specified cutoff, do not overlap. That is stronger evidence than two different winning entries, because density and exchange cannot compensate freely across the intervening volume range.

But the comparison changes participant, scanner, pulse width, echo time, signal processing and voxel selection. It establishes that these datasets prefer different model volumes. It does not yet show that changing timing in identical tissue causes the shift. [Root: `analysis/post_abstract_strategy/cortical_decay_figures_v2/derived_v_profile.csv`; `analysis/post_abstract_strategy/cortical_decay_figures/roi_model_parameters.md` → "Voxel selections in figures 2 and 3"; `analysis/post_abstract_strategy/cortical_decay_figures_v2/make_figures_v2.py` → volume-profile calculation; independently reproduced by Astra.]

**The original window-tracking test.** Its rule required both a volume ratio below 0.65 and a rate ratio above 1.3, with fixed and free amplitude reported side by side.

- **Amplitude fixed:** class fits cross the volume gate but remain ambiguous under the joint rule.
- **Amplitude free:** the two corrected treatments for the original Connectome subjects cross both numerical gates, because the CDMD reference rate moves from 75 to 60 s⁻¹.

So neither "the rule never passed" nor "window tracking was confirmed" describes the record accurately. **The numerical classification depends on amplitude treatment, and the physical cause remains unresolved.** [Root: `analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md` → "Comparison" and "Decision rule"; `analysis/post_abstract_strategy/work/preproc_test_ratios.csv` → `level=class median`, `mode`, `V_ratio`, `k_ratio`; Tier-3 v2 correction of earlier worker verdicts.]

There is an additional reason for caution that the Tier-3 report did not carry forward. **The test's outcome is quantised by the library grid.** Across all thirty class-median variants, the Connectome volume takes only two values, 0.3717 and 0.4020 pL, which are adjacent grid nodes. Exchange moves in 5 s⁻¹ steps.

With amplitude fixed, the best rate ratio is 95/75 = 1.267; one grid step higher, 100/75, would be 1.333 and would pass. The CDMD comparator in every row is a single fit to one subject. "Robust across preprocessing and floor treatments" therefore partly means "perturbations smaller than half a grid cell leave the fit on the same node."

Judgement: the *direction* of the volume shift is robust, but its *size* and the rate-gate verdict are not resolved at grid precision. Grid-continuous ratios with a voxel bootstrap, and a comparator built from all 14 CDMD subjects, would fix this cheaply. [Root: `analysis/post_abstract_strategy/work/preproc_test_ratios.csv` → column `V` for `level=class median` (values 0.37168–0.40210), `kio`, `V_CDMD`, `kio_CDMD`; surfaced in Tier-2 Opus v2 §II.B(a).]

**The later preprocessing test** adds useful sensitivity evidence but cannot be described as an unqualified preregistered success. Its prespecified CSF validity check failed, resting on a single voxel in the preprocessed fallback selection. A replacement selection was introduced after fitting.

The later volume-only endpoint was written before the new images were examined, but after the earlier joint-test results were known. The accurate account is that the volume difference persisted in exploratory sensitivity analyses following a failed prespecified validity check. [Root: `analysis/post_abstract_strategy/work/PREPROCESSED_TEST_PREREGISTRATION.md` → opening chronology and "Uninterpretable if"; `analysis/post_abstract_strategy/agent_reports/P3_preproc_fits.md` → section 4, items 1–4; `analysis/post_abstract_strategy/agent_reports/T5_redteam_preproc.md` → section B.]

**The clearest challenge to exchange specificity** comes from the synthetic controls. Practically non-exchanging SMEX signals, with an exchange time of \(10^6\) ms, produce MADI posterior-mean rates of about 27–45 s⁻¹. At a representative fixed MADI geometry, impermeable cells predict a long-time signal about twice the short-time signal at \(b=4250\), so substantial modelled exchange is needed just to cancel that rise.

Across all 18,819 library entries, \(k_{io}\) has a Spearman correlation of 0.68 with one model-free number, the fixed-\(b\) timing drop. This establishes that structural mismatch can generate apparent exchange. It does **not** establish what percentage of the human fitted rate is compensatory, and it cannot separate passive from metabolically coupled transport. [Root: `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md` → line 7 Spearman summary, sections A and B, `tex=1e+06` rows; `analysis/post_abstract_strategy/probes/outputs/d0_probe2_run.log` → restriction sweep; explainer Figure 11; `.council/FINAL_MASTER_REPORT_v2.md` → exchange-compensation qualifications.]

**Nor does SMEX emerge as a biologically validated winner.** Its whole-brain transfer scores improve substantially over MADI's, but its cortical advantage is modest. When one parameter set must fit both cortical datasets, the scores are 12.19 for MADI and 12.56 for SMEX.

SMEX's parameters also fail to stay fixed. Its cortical exchange time falls from 46.5 ms to its 1 ms lower bound between datasets, and its neurite fraction moves from 0.29 to 0.76. In five of its six archived fits, the intra-neurite diffusivity sits at the 3.5 µm²/ms upper bound, above free water at body temperature. SMEX is therefore a valuable challenger that predicts better partly by using physically implausible parameters. The scores are tolerance-scaled residual sums, not calibrated probabilities that one model is true. [Root: `analysis/post_abstract_strategy/cortical_decay_figures/model_scores.csv` → cortical and archived whole-brain rows; `analysis/post_abstract_strategy/cortical_decay_figures/roi_model_parameters.md` → all six SMEX rows, "Fit bound" column; explainer Figure 13; surfaced in Tier-2 Opus v2 §I and §II.B(f).]

**Two readings of the fact that neither model keeps its parameters.** This is the main interpretive disagreement between the two authors. Both readings are coherent, and the archive does not yet decide between them.

- *Reading 1 (Opus): the window effect is general.* Two unrelated model families, one built from closed cells and one from sticks with exchange, both move their parameters sharply between datasets. That is what happens when a fixed-scale compartment model is fitted to a medium whose effective description changes with the length scale probed. This is Novikov's coarse-graining, made visible in two models at once. On this reading, parameter *invariance across acquisitions* should become a model-selection criterion, and neither current model passes.
- *Reading 2 (Astra): the shared failure points at the data, and that includes the confounds.* If two very different models both shift, the most economical inference is that the two *signals* differ systematically. The CDMD–Connectome contrast bundles timing with scanner, echo time (77 versus 53 ms), pulse width, processing and voxel selection. Any of these can make the datasets differ without any window physics. On this reading, the shared failure says nothing about mechanism until the confounds are removed.

The two readings make different predictions within one scanner. Reading 1 predicts that parameters drift with timing *inside* CDMD as well. Reading 2 predicts that, once scanner, echo time and selection are held fixed, much of the drift disappears.

The within-CDMD evidence so far cuts slightly toward Reading 2. Forcing one parameter set across Δ19 and Δ49 costs only about 15–20 χ² at thermal noise on 3 degrees of freedom, which is about 2.5–3.8 in \(\sigma_m\) units. That cost is real but modest, even though the effective time changes 2.8-fold within CDMD. That is more than the 1.6-fold change in geometric-mean time between the two datasets. It is not decisive, because single-time ridges are broad enough to absorb some drift. The β-fit in §5, Hypothesis B, is the test that settles it. [Root: `FINDINGS.md` → "Explanation 4", "At the measured noise"; `roi_model_parameters.md`; `analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md` → known confounds; effective times \(t=\Delta-\delta/3\): CDMD 16.3/46.3 ms, Connectome 11.0/28.0 ms, from `analysis/post_abstract_strategy/probes/time_dependence.py::T`. Literature: [Novikov, Fieremans, Jespersen and Kiselev, NMR Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481929/), coarse-graining.]

---

**2. Recommended next steps: find out which conclusions survive uncertainty, then design measurements that can tell their explanations apart.**

**First, make every central result reproducible as one clearly defined calculation.** Each figure should identify:

- the subject or cohort, and the anatomical or signal-based selection;
- real or magnitude signal, and the floor treatment;
- the library version, estimator, nuisance assumptions and score units.

This would resolve several apparent contradictions without changing valid results. For example, the initial diffusivity probe's cortical volume change of 0.756 → 0.462 pL is present in its original per-voxel log. The later 0.882 → 0.422 pL result comes from fitting region-mean signals on a refined library. They are different analyses. Neither is evidence that the first numbers were fabricated, and neither should overwrite the other. [Root: `analysis/post_abstract_strategy/probes/outputs/d0_probe2_run.log` → "A8 / amplitude fix: per-voxel best alpha"; `analysis/post_abstract_strategy/probes/d0_probe2.py` → coarse-grid declaration; `analysis/post_abstract_strategy/probes/cdmd_one_subject.py` → section E; `analysis/post_abstract_strategy/work/one_subject/E_alpha_profile_sub-002.csv`; Tier-3 v2 correction of Tier-2 Opus.]

The numerical audit should follow the actual generating artifacts. The inspected libraries identify the remediated parent, exact full-facet classification, finite-pulse encoding, and 40 ensembles of 50,000 walkers. Historical geometry defects therefore cannot be assigned automatically to the current figures.

The live concern is narrower. Geometry interpolation contributes many fitting entries, and the extracted libraries omit the parent's simulation-variance arrays. Interpolation error has been measured only at twice the production spacing (median 0.07 σ_m, but 99th percentile 4.6 σ_m in the grey-matter box). Monte Carlo error is small, about 0.03 σ_m. The next step is to simulate about 50 held-out points near the preferred volumes and the boundaries of the plausible sets, then test sensitivity to timestep, geometry seed and interpolation. Adding interpolated grid points alone does not provide that validation. [Root: `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz::build_metadata_json`, fields `protocol_subset`, `rhoV_refinement`, `uncertainty`; corresponding metadata in `analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz`; `FINDINGS.md` → "Step 0", item 0e, and "Blocked or not done"; `.council/tier2_frontier/astra_6_0_synthesis_v0.md` → section II.2.]

**Second, calibrate uncertainty rather than simply enlarging error bars.** The cheapest high-value step in the whole roadmap comes first: a **discrepancy-aware refit**. It uses measured per-shell noise plus a per-shell discrepancy variance estimated across voxels, then reruns the seven-protocol comparison. It needs hours of CPU and no new code risk, and it makes the paper's widths defensible.

Then extend the amplitude/diffusivity analysis across the cohort, account for shared baseline normalisation and shell covariance, and test the whole inference procedure on repeated synthetic measurements. The present discrepancy estimate subtracts the same full-data prediction from both halves and uses the absolute residual cross-product in the variance. Astra's analysis shows how shared fitting can itself induce residual anticorrelation, and taking its magnitude can turn that artefact into an apparent positive discrepancy. How large this effect is here remains to be measured. [Root: `FINDINGS.md` → "Revised priority list", item 1; `analysis/post_abstract_strategy/probes/cdmd_one_subject.py` → section C, variables `pred`, `rA`, `rB`, `disc2`, and section D likelihood construction; `.council/tier2_frontier/astra_6_0_synthesis_v0.md` → section III.E.]

The existing synthetic coverage experiment is a useful starting point. It generates data from known library entries and reports about 90–93% coverage for nominal 90% density intervals in mixed and nine-shell fits. But its truths are on-grid, so it is internal calibration. Even with the noise model right, single-time posterior means are biased by +38% to +126% in density.

The next experiment must ask a harder question: does coverage survive independent simulation seeds, off-grid parameters, unequal compartment diffusivities, alternative geometry and realistic signal processing? Report bias and coverage alongside narrowing. A method can become more precise while becoming more confidently wrong. [Root: `analysis/two_delta_hypotheses/s7_cost.py::main` and `fit_summ`; `FINDINGS.md` → "Calibrated simulation"; recommendation developed in `.council/tier1_workers/09_terra_benchmarks.md` and the Tier-3 v2 roadmap.]

**Third, run the most informative mechanism test using the existing infrastructure.** Generate one fixed alternative substrate under both CDMD and Connectome timings, then fit both signals with MADI. Start with neurite-exchange models, including practically zero exchange, and broaden the diffusivity and relaxation assumptions.

The target is simultaneous reproduction of four observations: the volume shift, the apparent exchange, the timing-dependent residuals, and the amplitude sensitivity. Matching only a volume ratio near one-half would show a possible mimic, not identify the mechanism operating in humans. [Root: `analysis/cdmd_cohort/nexi_comparison/crossmodel.py`; `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md` → section B; `analysis/post_abstract_strategy/probes/window_null_sims.py::TRUTHS` and `CONT`; Tier-2 Opus §III.6, qualified by Tier-3 v2 section B.]

This alternative substrate should be called "without finite closed somas", not "cell-free": neurites are cellular structures. For simulations with unequal intracellular and extracellular diffusivities, the membrane-transition rule must also be reconsidered, so that different step lengths do not introduce an unintended equilibrium bias. That makes this a forward-physics extension (roughly one to two days of development), not merely another parameter sweep through the existing equal-diffusivity library. [Root: `madi/walker_gpu.py::_walk_kernel`; `FINDINGS.md` → "Blocked or not done" (B4 row) and "Single most valuable next experiment"; `.council/FINAL_MASTER_REPORT_v2.md` → alternative-substrate proposal.]

*Where the authors weigh priorities differently.* `FINDINGS.md` ranks an unequal-diffusivity library slice first, because it targets the cortical misfit directly. The council reports rank the no-closed-soma simulation first, because it targets the cross-dataset shift and the exchange inflation.

Opus's view is that the no-closed-soma simulation should come first. It needs no new walker physics: the analytical SMEX/NEXI forward models already exist, and the earlier `crossmodel.md` §B experiment covered only CDMD timings. It also answers the question the paper's framing hangs on.

Astra's draft emphasises that the unequal-diffusivity slice is needed anyway, both for credible coverage tests and for the membrane-rule issue above. Both should run; the disagreement is only about order.

**Fourth, strengthen transfer before interpreting its failure biologically.** Transfer the full range of source-supported parameters, with uncertainty, rather than only the winning entry. Use fixed anatomical selections, and predict voxel by voxel before aggregating errors. A vector built from a separate median at each shell need not describe any one voxel or fixed tissue mixture. Signal-dependent selection can also change the sampled population when the acquisition changes.

These controls would show whether failure belongs to the model, to one selected estimate, or to the way the comparison was built. [Root: explainer → "What the candidate curve and its band mean" and "What was held out"; `analysis/post_abstract_strategy/cortical_decay_figures/roi_model_parameters.md` → voxel selections; `.council/tier2_frontier/astra_6_0_synthesis_v0.md` → section III.F.]

**Fifth, decide what to do about packing and low b.** The fits use only \(b\ge1500\) (Δ19) and \(b\ge2300\) (Δ49). Extracellular water is largely attenuated by then, so the intracellular fraction is set mainly by the intercept. That intercept depends on amplitude, CSF partial volume, perfusion and echo time. This is the most plausible reason amplitude treatment flips the rate verdict.

The archive already shows the sensitivity. In one subject's cortex, adding the low-\(b\) shells moves the best diffusivity scale from 0.55 to 0.75, and the intracellular fraction from 0.48 to 0.69. Either run the planned low-\(b\) refit, or state plainly that packing is not identified under the \(b\ge1000\) design. [Root: `analysis/post_abstract_strategy/work/one_subject/E_alpha_profile_sub-002.csv` → `cortical_GM`, `a=1`, rows `nine (b>=1500)` versus `nine + low b (12)`; `FINDINGS.md` → "Blocked or not done", "B5 low-b refit"; Tier-2 Opus §III.4. The b≥1000 design choice is a recorded project decision.]

**Sixth, make the next acquisition a controlled test of invariance and mechanism.** Scan the same people on the same scanner, keep fixed anatomical regions, and acquire overlapping diffusion weightings at several timings. Match echo time where feasible, and include a deliberate echo-time comparison. Reserve an entire timing for prediction.

Crucially, vary pulse width independently of effective diffusion time, adjusting pulse separation and gradient strength to match. That manipulation can distinguish explanations that the present pair of protocols cannot.

One further design hint comes from the kurtosis analysis. Kurtosis falls from Δ19 to Δ49 in most subjects, which places the kurtosis peak at or below about 14–18 ms. That points to adding a *shorter* timing (Δ ≤ 12 ms), not a longer one. [Root: explainer → "The paired human data test"; `.council/FINAL_MASTER_REPORT_v2.md` → mechanism A and "Concrete execution roadmap"; `analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md` → known confounds; `FINDINGS.md` → re-derived "t_peak" row and "Revised priority list", item 3; `analysis/two_delta_hypotheses/outputs/b2_cumulant_ratios.csv`. Literature: Lee et al., Magn Reson Med 2025;93:1329, as cited in `FINDINGS.md`.]

Protocol selection must respect the scanner's gradient and slew limits, attainable echo time, signal floor, angular sampling and total acquisition time. The archived adaptive design explicitly omitted a gradient ceiling. One selected combination — \(b=2500\), \(\delta=2\) ms, \(\Delta=50\) ms — needs about 420 mT/m under the rectangular-pulse relation. Its value is as a design calculation, not as a ready-made protocol for an unspecified scanner. Prefer measurements where plausible models make different predictions *after* nuisance uncertainty is included.

The universal library already spans δ 1–30 ms and Δ 1–80 ms. Much of this design work, including the pulse-width-at-fixed-effective-time idea, can therefore be done in silico before any scanning. [Root: `analysis/adaptive_protocol/COMPLETION_REPORT.md` → "Exact experiment" and "Best protocols"; `.council/tier1_workers/08_terra_acquisition_design.md`; `analysis/phase2_multi_delta_core.ipynb` → "Choose and compute", acquisition-limit settings; `FINDINGS.md` → "Revised priority list", item 3.]

**A correction to Opus's own Tier-2 proposal.** The Opus synthesis suggested an "hour-long" check: look up the pulse timings in Springer's MADI-II study. The idea was that a long effective time might explain his much larger grey-matter cells (about 6 pL) by the same scaling. The archive already answers this, and the answer is no.

His protocol used a single apparent diffusion time of 36 ms, which lies *inside* CDMD's 16–46 ms range. The project's simulation of his protocol, with this project's grey-matter truths, returns volumes of 0.5–0.8 pL, not 6. The only mechanism the archive found that reaches his values is 20–30% unmodelled CSF signal at high SNR, about 48 or more; it disappears at the estimated SNR of about 12.

So the Springer discrepancy is a forward-model or data difference, not a timing-scaling effect. The proposal should be dropped from the roadmap. One caveat: an exact bipolar-waveform treatment has not been simulated. [Root: `analysis/post_abstract_strategy/agent_reports/R3_cdmd_side_analyses.md` → §4, "Reference" line and "Protocol simulation" bullets; `analysis/cdmd_cohort/springer_protocol_sim/README.md`; `analysis/cdmd_cohort/springer_protocol_sim/outputs/sim_tables.md`, table 1; `analysis/cdmd_cohort/springer_discrepancy/README.md`; retracts Tier-2 Opus §III.1 item 4 and §V P0 item 2.]

**An external opportunity beyond the archive.** The public reduced-NEXI dataset now describes eight participants, seven of them with scan–rescan sessions. It merits a feasibility check for independent repeatability and held-out-measurement analyses. Its documented design does not show that it supplies the specific paired-protocol experiment the project wants, and that distinction must stay explicit. [Literature/data: Uhl et al., *Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner*, Imaging Neuroscience, 2026; [dataset README, study design and acquisition summary](https://github.com/OpenNeuroDatasets/ds008771).]

---

**3. Where this fits in the literature: the strongest contribution is a test of what parameters mean as the measurements become more informative.**

The field already knows two things: compartment models can have multiple plausible solutions, and varying diffusion time can improve estimation. Jelescu and colleagues demonstrated distinct plausible minima and extended flat regions in diffusion-model parameter space. NEXI explicitly uses multiple diffusion weightings and times, and considers exchange alongside soma contributions and structural disorder. More recently, Uhl and colleagues developed a reduced multi-time NEXI protocol. Dong and colleagues fitted SANDIX with exchange to *the same CDMD subjects and diffusion times* and flagged limited exchange-time sensitivity.

The project therefore needs a more specific contribution than "two times are better." [Literature: [Jelescu et al., NMR Biomed 2016, "Degeneracy in model parameter estimation…"](https://pubmed.ncbi.nlm.nih.gov/26615981/); [Jelescu et al., NeuroImage 2022, NEXI](https://pubmed.ncbi.nlm.nih.gov/35523369/); [Uhl et al., Imaging Neuroscience 2026, reduced NEXI protocol](https://pubmed.ncbi.nlm.nih.gov/42866636/); Dong et al., NeuroImage 2025;314:121258, as cited in `analysis/two_delta_hypotheses/FINDINGS.md` → "References to add".]

The distinctive opportunity is to follow a complete scientific chain:

1. identify which size–density ambiguity the acquisition reduces, and why — the two-ridge mechanism;
2. quantify how nuisance freedom and noise calibration change that reduction;
3. test whether the resulting parameters predict measurements outside the fitted acquisition.

The exchange controls add an unusually concrete failure mechanism: the wrong geometry can demand nonzero exchange even when the generating signal has essentially none. A paper built on that chain would make a useful methodological contribution even if a literal cell-size interpretation ultimately fails. [Root: explainer Figures 3–5 and 10–13; `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv`; `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md` → section B; `.council/FINAL_MASTER_REPORT_v2.md` → ranked durable contributions.]

**The soma-size literature is the nearest neighbour, and the draft's literature map lacked it.** SANDI estimates soma radius and fraction in grey matter using an impermeable sphere compartment. SANDIX and related work add exchange. MADI's fitted cells, 0.4–0.8 pL with diameters of about 9–12 µm, sit right where SANDI-type soma estimates would place them.

The project's own analytical sphere-plus-exchange model, on the same CDMD signals, lands at 9.2–10.9 µm diameters and 0.40–0.68 pL. In contrast, when sticks *and* a soma are fitted together (SANDIX), the soma shrinks to a radius of 1–5 µm with a 3–11% fraction. The archived report calls it "a dot, not a soma."

Two readings are again possible:

- *Reading 1:* two independent restricted-sphere implementations converge on soma-scale compartments, which is mild evidence for real soma-scale restriction.
- *Reading 2 (Opus's leaning):* any closed-compartment model fitted at these times will find objects about as large as the distance water diffuses during the measurement, \(\sqrt{D_0 t}\approx6\)–12 µm. Once neurites are available to carry the signal, the soma compartment collapses.

The second reading predicts that the fitted size should move with timing. That makes it Hypothesis B, below, and it is testable. [Root: `analysis/post_abstract_strategy/agent_reports/R3_cdmd_side_analyses.md` → §3, "Fitted sphere geometry" and "SANDIX" bullets; `analysis/cdmd_cohort/sphere_exchange_comparison/README.md`. Literature: Palombo et al., NeuroImage 2020;215:116835, SANDI; Olesen, Østergaard, Shemesh and Jespersen, NeuroImage 2022;251:118976, "Diffusion time dependence, power-law scaling, and exchange in gray matter"; [Novikov et al., NMR Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481929/).]

**The direct ancestor is Springer's MADI.** This project's library descends from MADI I (metabolic/cytometric modelling and simulation) and MADI II (human brain mapping). Both papers and their supplements are already in the repository. The direct comparison is stark. At Springer's published cortical grey-matter point, this project's forward model predicts 1.2–4.5 times less signal than measured at every \(b\ge350\). Every arm containing Δ19 rejects the point (median Δχ² 389 for the nine-shell arm), and it is compatible only with a tissue baseline 1.9–3.7 times the measured one.

The papers should be cited as the origin of the framework, and the discrepancy reported as an open forward-model question, not a refutation in either direction. [Root: `docs/papers/` → MADI I and II PDFs and `nbm4781`/`nbm4782` supplements; `analysis/post_abstract_strategy/agent_reports/R3_cdmd_side_analyses.md` → §4, Test A table and "Stated conclusion"; `analysis/cdmd_cohort/springer_discrepancy/README.md`. Literature: Springer et al., NMR Biomed 2023, MADI I and MADI II (e4781, e4782).]

**Coarse-graining offers an interpretation, not a shortcut to proving one.** As the measurement samples motion over longer distances, some fine structural details become represented through effective transport properties. A model parameter may then summarise several kinds of structure rather than one anatomical object. Applied here, this motivates treating \(V\) as an *effective* closed-cell parameter until its invariance and specificity are demonstrated. It does not establish that the observed volume shift follows a universal law. [Literature: [Novikov, Fieremans, Jespersen and Kiselev, NMR Biomed 2019, "Quantifying brain microstructure with diffusion MRI: Theory and parameter estimation"](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481929/), coarse-graining framework; project inference: `.council/FINAL_MASTER_REPORT_v2.md` → mechanism and publication assessments.]

**Anatomical plausibility concerns the whole representation, and it fails in two opposite directions at once.** Volumes of 0.4–0.8 pL correspond to equivalent sphere radii of about 4.6–5.8 µm; the worker report giving tenfold smaller radii was mistaken. Yet a plausible radius alone does not validate the model's cell count or water allocation.

- **Too many cells.** The two cortical fits have densities of about 1.18 and 2.15 million/µL. For context, Garcia-Marin and colleagues report about 165,000 total cells/mm³ in human V1, roughly seven- to thirteenfold lower than those fits. This is a plausibility warning, not a matched histological validation: region, preparation, counting definitions and MRI water weighting all differ.
- **Too little membrane.** The library's membrane area per tissue volume at these geometries is roughly 0.5 µm⁻¹. That is about an order of magnitude *below* what fine neuropil processes provide (≈13 µm⁻¹ for 0.3 µm-diameter neurites; a hand estimate in the Opus synthesis).

The model therefore has more objects than cortex has cells, and far less membrane than cortex has. The natural explanation is that it tiles the neuropil into effective compartments about 10 µm across and assigns all the hindrance to their walls. Because the walker uses \(D_0=3\) µm²/ms inside every cell, it has no other way to represent hindrance from structure finer than the diffusion length. [Root: `analysis/post_abstract_strategy/cortical_decay_figures/roi_model_parameters.md` → cortical cell-library rows; radius from \(R=(3V/4\pi)^{1/3}\), with 1 pL = 1,000 µm³; `FINDINGS.md` → "Physics consistency" (⟨A/V⟩·V^{1/3} a function of packing alone); `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → §III.3 (membrane-area hand estimate, marked "to verify"); Tier-3 v2 correction. Literature: [Garcia-Marin, Kelly and Hawken, Cerebral Cortex 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10839852/), Table 1 and "Glia to neuron ratio".]

**Several tempting directions should be deprioritised.**

- **A two-point high-\(b\) signal slope cannot establish a structural-disorder exponent.** Lee and colleagues tested linked time dependence of diffusivity and kurtosis; the project's high-\(b\) slope is a different observable.
- **A short-time surface-to-volume ratio is out of reach with these data.** That analysis requires the acquisition to be in the short-time regime. For the fitted cells, the slowest intracellular mode relaxes in about 1.6–2.6 ms. Every pulse width (5–8 ms) and every effective time (≥ 11 ms) used here is longer, so these protocols sit in the long-time, motional-narrowing regime. Oscillating-gradient data at roughly 100 Hz or more would be needed, subject to a proper feasibility calculation.

[Root: explainer → "Why a decay exponent was estimated"; `.council/FINAL_MASTER_REPORT_v2.md` → section C and acquisition qualifications; `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → §II.B(c), hand calculation \(\tau_1=R^2/(\mu_1^2D_0)\). Literature: [Lee, Papaioannou, Novikov and Fieremans, NeuroImage 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736473/), joint \(D(t)\) and \(K(t)\) analysis.]

**WAND cannot supply the proposed four-time fixed-\(b\) curve by interpolation alone.** Its measured ranges run 2200–4400, 4000–8000, 5800–11600 and 7750–15500 s/mm², so no single \(b\)-value lies inside all four. Corrected late-time signals also reach zero in the archived analyses. WAND remains useful for constrained comparisons and sensitivity studies. Calling it an already-available, model-free four-time discriminator would overstate the data. Opus accepts this correction to its Tier-2 proposal. [Root: `analysis/post_abstract_strategy/agent_reports/X1_wand_run.md` → "Shells and volumes" and class-median signal tables; `.council/FINAL_MASTER_REPORT_v2.md` → section C.]

**Keep the analytical-model result narrow.** The tested compact Kärger surrogate recovered a median fitted-to-assigned rate ratio of 0.0025, with an interquartile range of about 0.0005–0.41. That is a genuine failure to preserve the library's assigned rate. But the surrogate uses constant pool diffusivities and an effective encoding time, so it does not retain the full restricted spatial dynamics. With equal intra- and extracellular diffusivities, the Kärger rate becomes nearly invisible, and the fitted rate drifts toward its bound. The result rules out this replacement as a parameter-preserving shortcut; it does not rule out geometry-aware analytical modelling in general. [Root: `analysis/interp_to_equation_probe.py::karger` and `karger_fits`; `analysis/outputs/interp_to_equation/probe_output.txt` → section 4; explainer Figure 14; Tier-2 Opus §II.A, worker-13 row.]

**Two existing research strands should be used more intelligently.**

- **The Springer-protocol study** already explores pulse-width approximations, noise, matching and CSF contamination. Its simulations do not reliably carry the project's grey-matter truths into the reported Springer-like regime, and recovery itself deteriorates under the tested single-time conditions. The remaining gaps are Springer's original forward library and exact bipolar encoding; the protocol study itself has been done. [Root: `analysis/cdmd_cohort/springer_protocol_sim/README.md` → "Setup", "Results" and scope qualifications; `analysis/cdmd_cohort/springer_protocol_sim/outputs/sim_tables.md`; Tier-3 v2 correction of earlier reports.]
- **Pathology data are already present.** The edema refit records ten subjects, 100 maps and 1,052,700 fitted voxels, with edema and contralateral ROI inputs. These offer an existing stress test of whether contrasts survive free-water, normalisation and model assumptions. They do not validate cell size or establish pathological specificity.

The rat work also remains acquisition-development evidence. Its reconstruction correction improves behaviour at lower \(b\), but high-\(b\) artefacts persist. [Root: `analysis/outputs/edema_refit_rhoV2x/cohort_verification.json` → `n_subjects`, `n_maps`, `n_voxels_fitted`; `analysis/outputs/edema_refit_rhoV2x/roi_profile_inputs.json` → `tissue=edema/contra`; `analysis/fse_v184_testE/README.md` → "Refit on the per-volume echo-phase recon" and "Open issues".]

---

**4. How Novikov, Springer and Jelescu may view the work — make their strongest scientific questions part of the paper.**

These are forecasts grounded in their publications, not statements of their actual opinions. Their perspectives overlap: Novikov and Jelescu co-authored both the degeneracy study and NEXI, so they should not be presented as opposing "disorder" and "exchange" camps. [Literature: author lists in [Jelescu et al., 2016](https://pubmed.ncbi.nlm.nih.gov/26615981/) and [Jelescu et al., 2022](https://pubmed.ncbi.nlm.nih.gov/35523369/).]

**Novikov would likely ask what physical structure the measurement can resolve in this regime.** He will find the explicit relationship between acquisition and remaining parameter ambiguity attractive. The vulnerable step is assigning a closed-cell length to cortex without showing why that geometry governs the observed signal.

The project's best card with him is one it already holds but has not played: **non-invariance is not unique to MADI.** SMEX's parameters move just as much across the two datasets. Presenting "parameter invariance across acquisitions" as a model-selection criterion, failed by both models, speaks his language directly.

A convincing response would predict the timing dependence of diffusivity, kurtosis and high-\(b\) signal together, using actual waveforms and an explicit structural-disorder alternative. Agreement with one fitted exponent or one volume ratio would not carry that argument. [Root: `.council/FINAL_MASTER_REPORT_v2.md` → peer-reception assessment; `roi_model_parameters.md` → SMEX rows; explainer Figures 5, 8 and 16. Literature basis: [Novikov et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481929/) and [Lee et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736473/).]

**Springer would likely insist on separating exchange kinetics from sensitivity to exchange.** His diffusigraphic shutter-speed framework explains how changing the diffusion encoding can change the apparent exchange regime even when the underlying kinetics stay fixed. The response should begin with a faithful account of the waveform, the modelled compartments and the rate convention.

The code explicitly defines its ensemble rate label through permeability and surface-to-volume geometry, and distinguishes it from the inverse mean intracellular lifetime. Neither a "hundredfold exchange-time discrepancy" nor a replacement "fivefold lifetime discrepancy" follows from mechanically converting that label. The two models also partition water differently: SMEX's "outside" pool contains the somas, while MADI's "cell" pool contains nearly everything. [Root: `madi/walker_gpu.py::pp_to_kio_eq5` and module documentation; `.council/FINAL_MASTER_REPORT_v2.md` → section D; Tier-2 Opus §II.B(e). Literature basis: [Lee and Springer, Magn Reson Med 2003, "Effects of equilibrium exchange…: the diffusigraphic 'shutter-speed'"](https://pubmed.ncbi.nlm.nih.gov/12594747/).]

He will also ask, reasonably, why his own grey-matter point is rejected so strongly. The project should show its work: the Test A rejection table, the S₀ incompatibility, and the CSF-contamination route that reproduces his values only at high SNR. It should then state the two open readings plainly: either his library maps the same signal to different parameters, or his data contain a feature absent from both simulations. A digitised comparison of his decay curves would decide between them. [Root: `analysis/post_abstract_strategy/agent_reports/R3_cdmd_side_analyses.md` → §4 (iv)–(v); `analysis/cdmd_cohort/springer_discrepancy/README.md`.]

To make the rate comparison persuasive:

- measure simulated crossing flux and residence distributions in simple geometries;
- document the averaging conventions and test timestep convergence;
- compare original and current model predictions under matched encoding.

Echo-time sensitivity belongs in the same analysis. Using the disputed fitted rate to declare relaxation effects negligible would assume the conclusion: if the true rate is fast, echo-time reweighting is suppressed, and if it is slow, reweighting may be substantial. These are proposed controls, not evidence that the current rate definition is an implementation mistake. [Root: `madi/walker_gpu.py` → rate-label convention and membrane acceptance rule; `analysis/cdmd_cohort/springer_protocol_sim/README.md` → forward-model limitations; `.council/tier2_frontier/astra_6_0_synthesis_v0.md` → section III.B; `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → §II.B(d); `.council/FINAL_MASTER_REPORT_v2.md` → sections D–E.]

**Jelescu would likely ask whether the extra measurements remove plausible alternatives or merely sharpen a constrained answer.** The profile analysis addresses that concern directly, which is a strength. Three archived results answer her better than the headline narrowing does:

- the collision census, which shows the degeneracy is structural and predicts each voxel's width;
- the demonstration that the Δ19 rate excess is estimator bias;
- the finding that nine-shell geometry moves at most 1.2× when a stick is added.

Her likely sharpest objection is that the coverage test is an inverse crime: on-grid truths fitted with the same library. The answer is the off-grid, mismatched-substrate coverage work in §2, not a defence of the current test. Her degeneracy work shows why a convincing minimum is not enough when other plausible solutions or long flat directions remain. [Root: `analysis/two_delta_hypotheses/s1_tier1.py::voxel_stats`, profile and boundary-mass outputs; `FINDINGS.md` → "Collision census (C2)", "Explanation 4", "Calibrated simulation"; explainer Figures 3–7 and 10; `.council/FINAL_MASTER_REPORT_v2.md` → peer-reception assessment. Literature basis: [Jelescu et al., NMR Biomed 2016](https://pubmed.ncbi.nlm.nih.gov/26615981/).]

**The strongest way to address all three is to show how the conclusion changes under each test.**

- A fitted parameter should predict a genuinely withheld acquisition, with source uncertainty propagated.
- A proposed geometric measurement should track independently measured geometry.
- A proposed transport measurement should track independently measured transport.

Better prediction would strengthen the model's usefulness; biological specificity would still need its own experiment. [Root: explainer → "Three different tests of a model" and "What would make the tissue interpretation stronger?"; `.council/FINAL_MASTER_REPORT_v2.md` → validation roadmap.]

---

**5. Key hypotheses and open bets: the most promising ideas now have clear ways to fail.**

**Hypothesis A: finite-pulse restriction (motional narrowing) helps explain why the closed-cell model needs large exchange and changes its fitted volume.** This is Opus's strongest mechanistic proposal, appropriately downgraded from explanation to hypothesis by the master report.

The physical intuition is that confined water repeatedly samples a limited space during a sufficiently long gradient pulse. Its phase accumulation then depends on pulse duration and cell geometry, not only on the total \(b\)-value. Under suitable motional-narrowing and Gaussian-phase conditions, the attenuation of a restricted compartment scales as

\[
-\ln S_i \propto \frac{bR^4}{D_0\,\delta\,t},
\qquad t=\Delta-\delta/3.
\]

At fixed \(b\), a longer pulse or a longer time lowers the gradient amplitude, so the closed-cell signal *rises*. That is exactly the twofold zero-exchange rise described in §1.

Two pieces of archived evidence fit this picture. First, in the zero-exchange library the log of the long/short signal ratio divided by \(b\) is nearly constant across \(b\): 1.73, 1.64 and 1.55 × 10⁻⁴ per s/mm². That is the expected fingerprint of Gaussian-phase attenuation. Second, the project's Gaussian-phase sphere approximation agrees with Monte Carlo spheres of radius 5.5 µm to within 0.033 in signal, even at the highest \(b\).

Neither establishes that permeable Voronoi cells plus extracellular water satisfy the approximation throughout the fitted domain. [Root: `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → §III.1; `.council/FINAL_MASTER_REPORT_v2.md` → section A; `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md` → section A, `kio=0` row (ratios 1.49/2.01/2.54 at b 2300/4250/6000); `analysis/post_abstract_strategy/agent_reports/R3_cdmd_side_analyses.md` → §3 "Validation" bullet; `analysis/cdmd_cohort/sphere_exchange_comparison/README.md`. Literature: [Grebenkov, Rev Mod Phys 2007, "NMR survey of reflected Brownian motion"](https://pmc.polytechnique.fr/pagesperso/dg/publi/2007_01.pdf), restricted diffusion and motional narrowing.]

**The transfer residuals show the expected signature — two readings.** When the CDMD-fitted cell predicts Connectome data, the residuals are +2.3 to +3.5 σ_m in all five short-time shells, but −1.0 to +1.1 σ_m in the four long-time shells. This pattern holds in every floor treatment, including no correction.

The Connectome short-time block has about half CDMD's \(\delta t\), so the closed cell predicts much more narrowing attenuation there. The tissue does not show it; it keeps more signal than predicted.

- *Opus's reading:* this is the narrowing signature. The tissue behaves like sticks or Gaussian compartments, whose fixed-\(b\) signal barely depends on timing, not like finite closed cells.
- *Astra's and the master report's reading:* the pattern does not exclude echo-time and mixture-weight effects. Echo time differs between the datasets, and changing compartment weights can reshape the decay differently in the two blocks.

Both are right that the block pattern alone cannot decide. The no-closed-soma simulation in §2 can, if it reproduces this block pattern *and* the volume shift from a substrate with no echo-time difference. [Root: `analysis/post_abstract_strategy/agent_reports/P3_preproc_fits.md` → §2e, "Table (f), out of sample", `residuals/sigma_m` rows; `.council/FINAL_MASTER_REPORT_v2.md` → section E.]

If the compartment's attenuation is held roughly constant, the attenuation scaling implies

\[
V_{\mathrm{fit}}\propto(D_0\,\delta\,t)^{3/4}.
\]

The decisive test is a predicted surface across pulse width, effective time and diffusion weighting, evaluated on unseen combinations. At fixed \(b\), \(t\) and \(D_0\), the approximation predicts that fitted volume depends on pulse width. If the full library or the alternative-substrate experiments fail to follow that prediction, the mechanism's relevance is limited. A near-match to the existing two-protocol volume ratio is much weaker evidence. [Root: derivation from the preceding attenuation scaling; `.council/FINAL_MASTER_REPORT_v2.md` → section A, proposed \(V_{\mathrm{fit}}(\delta,t,b)\) test; `analysis/post_abstract_strategy/probes/window_null_sims.py` → protocol definitions.]

**Hypothesis B: the fitted volume follows a diffusion-window similarity law.** The familiar \(V\propto t^{3/2}\) argument comes from keeping the diffusion length proportional to cell size. But finite-pulse similarity requires scaling pulse duration and separation together, with matching changes in length, gradient encoding and permeability.

The library obeys that similarity exactly. Scaled "twin" entries agree to a median of 0.05 σ_m, at the Monte Carlo level, while wrong-scaling controls miss by 1.5–2.5 σ_m. So the question is only whether *tissue* obeys it.

The CDMD and Connectome protocols do not follow one exact common scaling. Moreover, if \(\delta\) and \(t\) both scale by the same factor, the narrowing expression above also gives a 3/2 volume exponent. The two ideas can therefore agree under one manipulation and disagree under another. [Root: `FINDINGS.md` → "Physics consistency (`s8_scaling_collapse.py`)"; `analysis/two_delta_hypotheses/outputs/b1_collapse.csv`; `.council/tier2_frontier/astra_6_0_synthesis_v0.md` → section III.A, dimensionless similarity groups; `.council/FINAL_MASTER_REPORT_v2.md` → section A; `analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md` → protocol timings and predictions.]

**A sharper within-CDMD test than the archive has noticed.** *This is Opus's addition, and it partly disagrees with the master report's view that a two-timing fit "cannot decisively distinguish" the laws.* Inside CDMD the pulse width is fixed at δ = 8 ms, while the effective time changes from 16.3 to 46.3 ms, a 2.84-fold increase. Under that specific manipulation the two laws come apart:

- **Window law,** \(V\propto t^{3/2}\): fitted volume should differ by a factor of about **4.8** between timings.
- **Narrowing law at fixed δ,** \(V\propto t^{3/4}\): about **2.2**.
- **A genuine tissue property:** **1**.

Those predictions differ by more than a factor of two, the test needs no new data, and it uses 14 subjects with one scanner, one echo time and fixed anatomy. It replaces the confounded one-subject-against-three cross-scanner comparison.

The master report's caution still applies to *how* it is run. With only two timings, different \(b\)-coverage and broad single-time ridges, a free exponent can absorb existing model discrepancy. So first calibrate the exponent's null distribution on fixed-volume simulations, profile the exponent β rather than reporting only its best value, and treat a result near 1 as "not resolved" unless its interval excludes 2.2. The modest within-CDMD joint-fit cost reported in §1 is a hint that β may come out low; it is not yet evidence. [Root: arithmetic \(2.84^{3/2}\approx4.8\), \(2.84^{3/4}\approx2.2\), with \(t\) from `analysis/post_abstract_strategy/probes/time_dependence.py::T` and δ = 8 ms from `FINDINGS.md` → "Step 0", item 0d; `FINDINGS.md` → "Explanation 4"; `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → §III.5; limitations in `.council/FINAL_MASTER_REPORT_v2.md` → section G.]

**Hypothesis C: relaxation, normalisation, packing and omitted compartments contribute substantially to the parameter shift.** This is physically plausible because changing echo time changes the relative signal contributions of compartments with different relaxation properties. Dividing by the baseline does not generally remove that reweighting.

The route Opus considers most underrated runs through CSF. Its long T₂ gives it about 1.3 times more relative weight at Connectome's shorter echo time than at CDMD's longer one (53 versus 77 ms). That changes the \(b=0\) normalisation, and it lands on precisely the amplitude parameter whose treatment flips the rate verdict. It also connects to §2's packing point: without low-\(b\) data, packing is set mostly by that same intercept.

The amplitude-dependent rate verdict makes all of this an important competing explanation, but it does not establish its size. A timing-block residual pattern does not rule it out, because changing mixture weights can alter the shape of the decay. Test it with an exchange–relaxation forward calculation and deliberately varied echo time, keeping anatomy fixed. [Root: `analysis/post_abstract_strategy/work/preproc_test_ratios.csv` → amplitude-dependent rate ratios; `analysis/post_abstract_strategy/work/one_subject/E_alpha_profile_sub-002.csv` → low-b rows; `analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md` → "Known confounds" (TE 53 vs 77 ms); explainer → paired-data echo-time discussion; `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → §II.B(d) CSF estimate and §III.4; `.council/FINAL_MASTER_REPORT_v2.md` → section E, correcting the claim that echo-time effects merely scale all shells.]

**Hypothesis D: structural disorder and exchange both contribute to the timing dependence, and the current observables cannot separate them.** The two physical alternatives make different statements about how water motion becomes more nearly Gaussian as observation time increases. A falling high-\(b\) signal alone cannot select one of them. In a valid cumulant regime, the signal depends on both diffusivity and kurtosis,

\[
\ln S \approx -bD(t)+\frac{b^2D(t)^2K(t)}6,
\]

so a signal slope mixes their changes. At high \(b\), even that truncated expression needs validation.

Within CDMD, region-mean kurtosis falls 8–21% from Δ19 to Δ49 while diffusivity falls 0–8%. That is consistent with either mechanism. The productive experiment measures overlapping low-, moderate- and high-\(b\) signals across timings, and asks each mechanism to predict them jointly. [Root: explainer → "Why a decay exponent was estimated"; `FINDINGS.md` → re-derived "D nearly flat, K down 3–10%" row; `analysis/two_delta_hypotheses/outputs/b2_cumulants.csv`; `.council/tier2_frontier/astra_6_0_synthesis_v0.md` → section III.C. Literature: [Lee et al., NeuroImage 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736473/), diffusivity–kurtosis time dependence; Olesen et al., NeuroImage 2022, power-law scaling versus exchange in grey matter; [Jelescu et al., NeuroImage 2022](https://pubmed.ncbi.nlm.nih.gov/35523369/), competing grey-matter contributions.]

**Hypothesis E: useful structural information survives even if literal cell size does not — but the obvious candidate is mostly arithmetic.** The archive reports that membrane area per tissue volume, derived from the library, is less ambiguous than density in single-time fits (0.43–0.74 against 1.15–2.00 decades) and improves further with mixed timing. Astra's draft kept this as an open bet.

Opus's view is that most of the advantage is a change of variables. The library's own consistency check shows that \(\langle A/V\rangle V^{1/3}\) is a function of packing alone, to 0.14%. So the membrane-area quantity is essentially a packing function times \(V^{-1/3}\). A cube root compresses a volume span by a factor of three, and the reported spans match that almost exactly. Single-time volume spans of 1.11–2.22 decades map to membrane-area spans of 0.43–0.74, and nine-shell spans of 0.10–0.21 map to 0.05–0.10.

Better identification of this quantity is therefore not new information, and it does not validate membrane area independently. The membrane-area values are also an order of magnitude below neuropil values (§3). The bet worth keeping is narrower: test whether *any* derived combination predicts withheld acquisitions or tracks controlled structural perturbations better than \(V\), \(\rho\) and packing do. [Root: `analysis/two_delta_hypotheses/core.py::surface_to_volume` and `entry_params`, variable `SV`; `FINDINGS.md` → "Explanation 1" table (V and S_V decade rows) and "Physics consistency" (⟨A/V⟩·V^{1/3} statement); `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv` → `pl95pt_SV`.]

**Hypothesis F: protocol-matched changes may become useful biological markers before absolute cellular interpretation is established.** The existing edema–contralateral comparisons provide a place to test robustness. But a change in fitted volume could reflect altered free water, composition, relaxation or geometry. A controlled swelling experiment becomes persuasive only if independent measurements establish what changed and whether exchange changed with it. Conversely, an exchange perturbation must monitor geometry. The goal is specificity across perturbations, not just a parameter map that changes after an intervention.

Cortical between-session signal variance is about 12 times the thermal prediction, dominated by registration and partial volume in thin cortex. Any marker claim in cortex needs that solved first. [Root: `analysis/outputs/edema_refit_rhoV2x/roi_profile_inputs.json`; `FINDINGS.md` → "Between-session component"; `.council/FINAL_MASTER_REPORT_v2.md` → pathology correction and biological-validation roadmap; explainer → independent size/exchange validation proposal.]

**What would change our minds: the decisive tests at a glance.**

| Test | Cost | Result favouring the window/coarse-graining view (Opus's lean) | Result favouring the dataset-confound view (Astra's caution) |
|---|---|---|---|
| Discrepancy-aware refit (§2) | Hours, existing code | Mixed-time advantage stays large, near 6–9×, under honest widths | Advantage shrinks toward the ~1.5× nuisance-free floor |
| Within-CDMD β profile (Hyp. B) | Days, existing data | β interval includes ~2.2 or ~4.8 and excludes 1 | β interval centred near 1 (volume invariant within one scanner) |
| No-closed-soma substrate through both protocols (§2) | Days | MADI recovers the ~0.5 volume ratio *and* the short-block residual pattern, without any echo-time difference | Volume ratio does not reappear; shift needs echo-time, CSF or selection effects |
| Echo-time–varied acquisition at fixed timing (Hyp. C) | New scan | Fitted volume stable across echo time | Fitted volume or rate moves with echo time |
| Pulse width varied at fixed effective time (Hyp. A) | New scan | Fitted volume moves roughly as δ^{3/4} | Fitted volume unchanged |

[Root: each row's sources are cited in the section indicated; the predictions follow from the hypotheses stated above and are extrapolations.]

---

**Publication recommendation and the claim to carry forward**

Both authors recommend developing a methods paper now, with completion of the numerical-provenance and uncertainty checks as conditions for defending its central quantitative claims. Its central proposition can be stated plainly: **the tested mixed-time acquisitions substantially reduce size–density ambiguity within MADI, while nuisance sensitivity, transfer tests and alternative-model controls show why that precision cannot yet be equated with cellular accuracy.** A demonstrated physical explanation of those limitations would strengthen the paper further. Validated cellular or metabolic mapping remains a later evidentiary threshold. [Root: `.council/FINAL_MASTER_REPORT_v2.md` → "Publication decision and the claim to carry forward"; `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv`; `analysis/post_abstract_strategy/work/one_subject/D_tiers_arms_sub-002.csv`; `analysis/post_abstract_strategy/cortical_decay_figures/model_scores.csv`; `analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md`.]

**Where Opus would push differently on sequencing.** Write the Methods and the identifiability Results now. Hold the Discussion and the title until the discrepancy-aware refit, the within-CDMD β profile and the no-closed-soma simulation are in; together they take days, not months. Their outcome decides the paper's second act:

- If the no-closed-soma substrate reproduces the volume shift and the residual pattern, the paper gains a mechanism. A title in the spirit of the Opus synthesis — *"A second diffusion time is necessary but not sufficient: identifiability, motional-narrowing compensation, and acquisition-dependent parameters"* — becomes defensible.
- If it does not, the master report's more conservative title, *"Conditional identifiability and cross-acquisition prediction in a closed-cell diffusion MRI model"*, is the right one. The paper becomes a clean, well-controlled warning.

Both papers are worth publishing. Writing the Discussion before the cheap tests are run risks having to rewrite it. [Root: `.council/tier2_frontier/opus_5_5_synthesis_v2.md` → "Recommended paper framing"; `.council/FINAL_MASTER_REPORT_v2.md` → "Publication decision and the claim to carry forward".]
