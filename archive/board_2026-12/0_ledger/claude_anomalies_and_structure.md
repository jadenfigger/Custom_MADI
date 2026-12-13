# Claude Stage-0 Ledger — Anomalies and Structure (Custom_MADI)

Compiled 2026-12-10 from read-only sweeps of `docs/`, `madi/` and `analysis/`. Paths are repo-relative. Numbers are as recorded in the source files; nothing was re-run.

---

## 1. Core project map

**What it is.** A GPU Monte Carlo simulator plus library-matching fitter for MADI (Metabolic Activity Diffusion Imaging), a quantitative diffusion MRI method. Water random-walks through contracted Poisson-Voronoi cell ensembles with semipermeable membranes. Simulated PGSE signals are stored in a dense library. Voxel signals are then matched to the library to estimate three parameters: k_io (intracellular efflux rate constant, s⁻¹), ρ (cells/µL) and V (mean cell volume, pL). Derived quantities are v_i = ρV·10⁻⁶, k_io·V and efflux 0.042⟨k_io V⟩ (`docs/fitting_methods.md`, `madi/biomarkers.py`).

**Simulation chain.**
- `madi/config.py` holds constants: D0 = 3 µm²/ms in every compartment, step time t_s = 1 µs, walk length T = 128 ms, γ.
- `madi/ensemble.py` builds the geometry:
  - full-facet SI Eq. S2 classifier;
  - κ = 0.9 contraction with the Eq. S7a cubic;
  - finite Eq. S8 domain (W = 554 µm, 0.4W source cube); any walker escape is fatal.
- `madi/walker_gpu.py` runs the walk:
  - endpoint-label crossing count m ∈ {0, 1, 2}, accepted with probability p_p^m;
  - p_p comes from Eq. 5 using the ⟨A/V⟩ of a 5×10⁶-cell reference table.
- `madi/signal.py` computes finite rectangular-lobe phase, dM = Y(δ) + Y(Δ) − Y(Δ+δ).
- `madi/library.py` holds the v5 library:
  - 1,245 (δ, Δ) pairs × 25 b-values (0–12,000 s/mm²) = 31,125 columns;
  - 369 (ρ, V) pairs × 51 k_io values + 1 free-water entry = 18,820 entries;
  - v_i mask 0.40–0.99;
  - nearest-column matching, no interpolation.
- A 2× ρ/V interpolated refinement (127×127 grid, about 74,664 entries) is used for the human fits.
- `madi/fitters.py` and `madi/fitters_gpu.py` provide MAP, Bayes (σ_m-weighted) and AMICO elastic-net fits, with free-S0 variants. `scripts/fit_data.py` is the command-line entry point.
- Analysis modules: `madi/fisher_crlb.py` (finite-difference Fisher information with S0 marginalisation, preregistered in `madi/fisher_crlb_preregistration.json`), `madi/volume_pathology.py` and `madi/biomarkers.py`.
- Compute runs on ASU Sol A100s. Common random numbers (CRN) are keyed only to the ensemble index. An exact-cache classifier is 5–10× faster and bit-identical (`docs/provenance/v5_fast_classifier_launch_readiness.md`).

**Deviations from the source method** (`docs/deviations_from_paper.md`):
- finite-lobe phase instead of narrow-pulse;
- dense log-grid instead of v_i hyperbolae;
- 128 ms walk instead of 80 ms;
- Eq. 5 with untrimmed ⟨A/V⟩ (no residence-time calibration);
- full-facet geometry (the two-nearest shortcut over-states v_i by 0.029 at v = 0.40);
- fatal-escape boundary;
- CRN seeding;
- 30 s/mm² and 1.5 ms acquisition snapping kept.

**Data.**
- CDMD (MGH Connectome): δ 8 ms, Δ 19/49 ms, TE 77 ms, 26 subjects, 14 part-real plus 7 rescans.
- Connectome 2.0 (C2): ds007739 sub-02/03 and ds006181 sub-01; δ 6 ms, Δ 13/30 ms, TE 53 ms.
- WAND: Δ 18/30/42/55 ms.
- Mayo glioma sub-125 and an edema cohort: single Δ, δ/Δ 20/50 ms.
- 9.4 T rat FSE-DWI: Δ 15/40 ms.
- Literature comparator: Springer et al. 2023 (MADI II), single-subject GM and WM values.

**Analysis threads.**
1. Fisher Phases 0–4 (`docs/fisher_phases/`).
2. CDMD cohort arms A1–A8 (`analysis/cdmd_cohort/`).
3. `analysis/two_delta_hypotheses/`.
4. Cross-protocol window and preprocessing tests (`analysis/post_abstract_strategy/`).
5. Alternative substrates: soma-free stick+exchange and 3D neuropil phantoms.
6. `analysis/priority1_audits/` P1.1–P1.4.
7. `analysis/neuropil_waveform_pilot/`.
8. `analysis/connected_cell_validation/`.
9. `analysis/phisoma_transect_validation/`.
10. Rat FSE (`analysis/fse_v184_testE/`).
11. `analysis/adaptive_protocol/`.

---

## 2. Findings inventory

**Identifiability and protocol design**
- **F-01.** No single-Δ protocol arm (0/3,820) has a finite minimax relative CRLB. The binding parameter is log ρ. Two Δ raise the identifiable node fraction from 34–37% to 67–73% (`docs/fisher_phases/fisher_phase2.md`).
- **F-02.** After profiling out k_io, the sloppy (ln ρ, ln V) direction lies 2.95° (median) from the constant-v_i hyperbola. Packing is identified; size versus count is not. With unknown S0 the angle becomes 15.6° (`docs/fisher_phases/fisher_phase3.md`).
- **F-03.** Human profile-likelihood 95% ρ sets (decades): single-Δ 1.15–2.0, mixed three-shell 0.26–0.59, nine-shell 0.12–0.23. V follows the same pattern (14 subjects × 5 GM regions; `analysis/two_delta_hypotheses/FINDINGS.md`, `a2_profile_sets.csv`).
- **F-04.** Posterior relative SD by arm is A1 60%, A2 84%, A3 24%, A4 21%, A8 11%. Test-retest wCV is lowest in the single-Δ arms (36/36 cells, p≈0.0003). Single-Δ ρ posterior/prior SD is about 1.06–1.10 (`analysis/cdmd_cohort/report.md`, `outputs/prior_shrinkage_summary.md`).
- **F-05.** Mixed-Δ narrowing persists at equal volume budget. A modelled shorter-TE gain cuts the advantage by at most about 30% (`two_delta_hypotheses` C1; `agent_reports/F2_factcheck_explainer.md`).
- **F-06.** An adaptive common-TE search finds marginal score 1.62 at N=16 and 0.59 at N=128. The best single-timing designs score 11.66 and 4.48, and a balanced two-timing design 2.25 and 0.79 (`analysis/adaptive_protocol/COMPLETION_REPORT.md`).

**Human tissue values and time dependence**
- **F-07.** A8 cortical GM (part-real, n=14): k_io 68.6±5.2 s⁻¹, ρ 1.15×10⁶/µL, V 0.757 pL, v_i 0.885. WM: k_io 22.3, V 0.519 (`analysis/cdmd_cohort/report.md`).
- **F-08.** Model-free S(Δ49)/S(Δ19) at b=4250 is 0.903 in GM and 0.994 in WM. A three-shell convexity contrast is negative in 14/14 first scans and 7/7 rescans (`analysis/cdmd_cohort/nexi_comparison/README.md`; findings index #045, `within.csv`).
- **F-09.** Conditioned on geometry, k_io agrees across Δ blocks within 0.5–2%. The Δ19-only k_io excess (1.6–2.0× the nine-shell value) is reproduced by fitting simulated data, so it is an estimator bias (`two_delta_hypotheses/FINDINGS.md`).
- **F-10.** Restriction offset: S49/S19 = 2.014 at k_io = 0, and about 50 s⁻¹ is needed to cancel it. About 80% of the rate needed for a 0.90 ratio is already needed for 1.00 (findings index #066).
- **F-11.** MADI k_io correlates with NEXI r_ie across 9 regions (Spearman 0.87). Noise-free NEXI signals with no exchange return MADI k_io 27–45 s⁻¹ (`analysis/cdmd_cohort/nexi_comparison/README.md`).
- **F-12.** Magnitude versus part-real reconstruction biases GM k_io by −21% to −35% (`analysis/cdmd_cohort/report.md`).

**Cross-protocol (window) behaviour**
- **F-13.** Fitted GM V is about 0.75–0.82 pL at CDMD timings and 0.37–0.40 pL at C2 timings. The ratio is 0.42–0.58 across variants and the k_io ratio 1.46–2.25. The preregistered tracking rule (V ratio < 0.65 and k ratio > 1.3) is met as written (`work/WINDOW_TEST_PREREGISTRATION.md`; `agent_reports/BRIEF3_window_result.md`, `X5`).
- **F-14.** On preprocessed C2 sub-01 data, V is 0.3717 pL in all 6 variants (ratio 0.42–0.49) (`work/PREPROCESSED_TEST_STATUS.md`).
- **F-15.** Three-model race, out-of-sample χ² from CDMD to C2:

  | Model | Out-of-sample χ² | Joint χ² | Separate χ² |
  |---|---|---|---|
  | Cell library | 50.4 | 16.4 | 1.23 |
  | Cell + stick | 50.4 | 8.7 | — |
  | SMEX | 5.6 | 3.3 | — |

  Frozen CDMD→C2 transfer excess is 99.1 in GM and 414.9 in WM (`agent_reports/X6_matched_models.md`; `priority1_audits/SUMMARY_REPORT.md`).
- **F-16.** Median transfer scores (forward/reverse): copy-the-source-signal 2.60/2.60, neuropil 4.42/4.26, Voronoi 45.97/22.29 (findings index #082, `transfer.csv`).

**Known-truth substrates**
- **F-17.** In 72 noise-free soma-free stick+exchange tissues, the median V ratio is 0.58 (below 0.65 in 62/72). Non-exchanging tissues (t_ex = 10⁶ ms) receive k_io 20–90 s⁻¹ (`alternative_substrate_comparison/REPORT.md`).
- **F-18.** Across 1,024 Sobol 3D neuropil phantoms:
  - cortical-like substrates give V ratio 0.53–0.58 and k_io 8–18 s⁻¹ at zero permeability;
  - the V ratio rises to about 1.08 at φ_soma ≥ 0.8 (crossover 0.6–0.7).
  - Of 105 window-agreeing soma-rich phantoms, only 51 recover sphere V within ±20% (`neuropil_phantom_validation/REPORT.md`; findings index #065).
- **F-19.** An identical stick+ball target fits V 0.318–0.508 pL and efflux 24–45 s⁻¹ depending on timing pair (findings index #067).
- **F-20.** Connected impermeable cells, a soma with six processes:
  - true V rises from 1.11 to 3.93 pL while fitted V falls from 0.70 to 0.43 (CDMD) and from 0.71 to 0.30 (C2);
  - the l-slope β is −0.36 (CDMD) and −0.68 (C2);
  - every connected cell rejects k_io = 0 (ΔL > 3.84) with zero membrane crossings.

  Sources: `connected_cell_validation/REPORT.md`, `stage2/out/summary_tables.md`.
- **F-21.** A permeable lattice recovers k_io near 10/30/60 s⁻¹. The measured flux-to-Eq. 5 label ratio is 1.382 ≈ √(6/π), and it is geometry-specific (`REPORT.md` E9; `docs/provenance/physics_fidelity_audit.md`).

**Waveform, neuropil and anatomy**
- **F-22.** At 80 mT/m with 180 volumes, median κ relative CRLB is 49% for the optimised design, 88% for LTE/STE/FEXI and 104% for PGSE (criterion 30%). Specificity suppression is ≥ 3× for both candidates (`neuropil_waveform_pilot/PILOT_DECISION_REPORT.md`).
- **F-23.** Neuropil fits improve raw loss in 63.1% of C2 voxels but pass a +4 AIC penalty in only 3.4%. SMEX beats neuropil on joint loss in 7 selected pairs (findings index #080–081).
- **F-24.** φ_soma test-retest ICC is 0.924–0.957. Its 9-ROI GM rank correlation with histology is −0.083 (`phisoma_transect_validation/REPORT.md`).

**Simulator and numerics**
- **F-25.** The CPU/GPU golden check passes (max |ΔY| 5.7e-14). P0-A full-facet geometry and the P0-B reference pass (`docs/provenance/p0_sol_execution.md`, `p0a_*`, `p0b_*`).
- **F-26.** Finite-lobe and narrow-pulse signals differ at 20/50 ms by 12.5% at b=1000 and 228% at b=6000 (`docs/provenance/physics_fidelity_audit.md`).
- **F-27.** With 40 ensembles, CRN adjacent-row correlation is 0.961 for k_io but only 0.361 for ρ and 0.506 for V (`docs/provenance/v5_stencil_probe.md`).
- **F-28.** Off-grid interpolation error is at most 0.49 σ_m, an upper bound since MC SE exceeds it. A 20-component PCA basis generalises from δ 8 to 6 ms. A Kärger 4-parameter equation fits at 1.02 σ_m but does not recover library k_io (median ratio 0.0025) (`priority1_audits/p1_3_*/README.md`; `analysis/outputs/interp_to_equation/probe_output.txt`).

**Pathology fits and rat data**
- **F-29.** In glioma sub-125, 24.0% (MAP) and 20.3% (Bayes) of voxels have V > 20 pL. Of these:
  - 79.9% sit on one entry (V 41.79 pL, lowest-ρ node);
  - their residuals are 16.6× noise, against 0.34× elsewhere;
  - 21.9% decay faster than free water (`docs/fisher_phases/fisher_phase4.md`).
- **F-30.** Rat FSE: per-volume echo-phase reconstruction cuts the dorsal/ventral log ratio from 0.525 to 0.097 and the k_io split from +46 to −6.9 s⁻¹ (`analysis/fse_v184_testE/README.md`).
- **F-31.** Rat both-Δ posterior relative SD is about 0.11–0.15, against 0.43–0.98 for single Δ (`agent_reports/R2_postsubmission_fse_rat.md`).

---

## 3. Friction, contradictions and anomalies

### Model adequacy
- **A-01.** *Model is rejected at measured noise.*
  - Expected: a well-specified model fits at thermal noise.
  - Observed: every arm is rejected, including single-Δ. Nine-shell cortical χ²_min is 23.6 on 9 shells. σ_m = 0.010934 is about 1.6–2.2× thermal noise (`two_delta_hypotheses/FINDINGS.md`; `cdmd_cohort/report.md`).
- **A-02.** *Inconsistent noise yardstick.*
  - σ_m is 1.6–1.7× noise-implied σ (cohort), 2.2× thermal RMS (two-Δ) and 1.3–1.8× shell noise (R3).
  - FSE validation uses σ_m = 0.0037, which matches no arm. The sub-001 README lists 0.007 while its tables use 0.010934.
  - Per-region noise differs more than 2× (cortex 0.020, hippocampus 0.047), yet one global σ_m is used (`cdmd_delta_comparison/outputs/README.md`; `agent_reports/F1_factcheck_section12.md`).
- **A-03.** *b = 50 excess.* Measured signal at b=50 lies above every tissue library entry (+0.011, 3.2σ), and adding low-b shells doubles χ² (39.5 vs 5.9). The cause is unexplained. Free water, CSF and perfusion tests changed nothing (`springer_discrepancy/README.md`).
- **A-04.** *Δ19 residual block.* The Δ19 residuals sit below the Δ49 residuals in 14/14 subjects (Wilcoxon p=1.2e-4), with residuals structured in b. The misfit is systematic, not random (`two_delta_hypotheses/LOG.md`).
- **A-05.** *Amplitude above 1.*
  - CDMD free amplitude is 1.11±0.06, while C2 is 0.92–0.97 (median 0.926, with 9.1% at the 0.5 bound).
  - Synthetic substrates give about 1.15–1.2 on both protocols, so the human asymmetry is not reproduced.
  - α (diffusivity scale) and amplitude are near-substitutes: χ² falls from 23.4 to 13.6 with α free and to 13.8 with amplitude free.
  - Sources: `priority1_audits/p1_4_*/provenance_reconciliation.json`; `agent_reports/T2_redteam_free_D0.md`.
- **A-06.** *D_i < D_e worsens the fit.*
  - Expected: a detailed-balance walk with lower intracellular diffusivity would cut the low-b misfit.
  - Observed: fixed-S0 χ² rises monotonically from 15.26 to 119.76, and every pair hits the k_io = 70 grid ceiling (`p1_3_*/db_README.md`).
- **A-07.** *Lateral FOV edge.* Cortical v_i at the left/right FOV edge exceeds the interior in 21/21 part-real and 33/33 magnitude sessions. Gradient nonlinearity is suspected but cannot be tested (`cdmd_cohort/report.md` caveat 13).

### Repeatability versus identifiability
- **A-08.** *Lowest wCV comes with widest posteriors.*
  - Expected: more information gives better repeatability.
  - Observed: single-Δ arms have the lowest wCV (36/36) yet the widest posteriors. Split-retest/posterior variance ratios run from 0.005 to 0.20, and between-session cortical variance is about 12× thermal (`cdmd_cohort/outputs/discriminability.md`; `two_delta_hypotheses`).
- **A-09.** *Prior-dominance metrics disagree.* The cohort calls single-Δ ρ "prior-dominated" (posterior/prior SD 1.06–1.10). The two-Δ analysis finds a 90% interval of 0.9–1.7 decades against a 2.7-decade prior, "not prior-like". The metrics differ and are not reconciled.
- **A-10.** *Anti-correlation.* Single-Δ A1 cortical k_io correlates at r = −0.92 with A8 across subjects (`agent_reports/R3_cdmd_side_analyses.md`).

### Cross-protocol volume shift
- **A-11.** *The window effect matches neither prediction.*
  - Expected: V ratio 1 (tissue property) or about 0.51 (pure window tracking; 0.553 and 0.470 per Δ).
  - Observed: 0.42–0.58, with the k ratio 0.93–1.20 when amplitude is fixed and noise-corrected (fails > 1.3) but 1.33–2.25 otherwise.
  - The NEXI t_ex ratio is 0.25–0.27, against 0.64 (tracking) or 1.0 (tissue).
  - Sources: `agent_reports/F1_*`, `X4_nexi_window_test.md`, `T4_redteam_window_result.md`.
- **A-12.** *Null band and red-team verdict.* The null band is noise-free and not conditioned on the CDMD fit. T4 rates the result "UNSUPPORTED as stated": one cell plus a 12.5% stick fits both protocols at joint χ² 5.6 (two separate cells give 2.6). k_io sits at the 120–130 grid boundary.
- **A-13.** *CDMD denominator depends on voxel selection.* The 379-voxel class gives V 0.815, k 45; the whole brain gives V 0.754, k 75. Control 1 failed its own 5% check (29% deviation at b=9850), but Controls 2–3 were reported without caveat (`X3`, `X5`).
- **A-14.** *Preprocessed-test status versus its criterion.* The preregistration reads out-of-sample χ² ≥ 25 as persistent failure. The observed 38–46 meets that, yet the status file says "survives".
  - The CSF clause failed on the prespecified set (2.52–2.64) and was redefined after fitting (2.97–3.12).
  - F = 0.81 falls in an undefined branch.
  - The denominator choice moves the ratio from 0.493 to 0.456 (`PREPROCESSED_TEST_STATUS.md`; `T5_redteam_preproc.md`).
- **A-15.** *WAND reverses the tracking direction.*
  - Expected: V(18+30)/V(30+42+55) ≈ 0.40.
  - Observed: about 4 (0.344/0.083).
  - k_io sits at the 130 bound, half-split σ is 2.5–4× the CSF-floor σ, and registration shifts of 7.6–10 mm are unexplained (`X1_wand_run.md`).
- **A-16.** *Unreconciled CDMD V.* The same subject gives nine-shell V 0.766 and 0.422 in different sections. The lowest-b −ln(S)/b sits below the next shell (`X2_one_subject_digest.md`).
- **A-17.** *Short-b agreement, high-b divergence.* C2/CDMD signals agree at matched short-Δ b (0.905–1.005) but the ratio is 0.55 at b=9850. The volume profile has two non-overlapping wells, 0.596–0.955 and 0.271–0.551 pL (`cortical_decay_figures_v2/README.md`).
- **A-18.** *Same-person identity undetermined.* The same-person check between C2 and CDMD is inconclusive (affine scale deviations 5.8–41%), so the comparison is between subjects (`P5_same_person.md`).

### Apparent exchange without exchange
- **A-19.** *Positive k_io with zero membrane crossings.*
  - Observed in impermeable phantoms (8–19 s⁻¹), soma-free non-exchanging tissue (20–90), connected cells, capped twins and caps_iso.
  - The noise rule fires in 56.5–57.5% of C2 trials for two shapes, while combined designs show 0 null detections. The specificity claims are inconsistent (F-17, F-18, F-20; findings index #075, #093).
- **A-20.** *Connected volume runs backwards.*
  - Expected: V_app tracks whole-cell volume.
  - Observed: E1 fails (r_cell −0.46 to −2.58). The E2 slope is negative and falls outside every preregistered category. A 1.67 pL cell fits 0.50–0.56. Forcing V within 1.25× of truth raises the loss from 1.2 to 243–301.
- **A-21.** *Connectivity in the signal but not in V_app.* Connected and capped signals differ by up to 9.7σ_m (χ² 434), yet E3 calls V_app connectivity-blind. Capped-twin truth is ambiguous: count-mean truth gives +0.79, volume-weighted truth −0.04.
- **A-22.** *Compact-sphere positive control fails.* Small spheres R4–R6 are undersized by −0.28 to −0.60. R8 and the matched sphere exceed the χ² limit (35.4 > 16.9) (`connected_cell_validation/REPORT.md` E6).
- **A-23.** *1.382 rate factor.* The Eq. 5 RMS-step factor and the per-axis Gaussian planar flux differ by √(6/π). This is unresolved globally and appears in the lattice calibration (`physics_fidelity_audit.md`).

### Springer / MADI II discrepancy
- **A-24.** *About 10× gap.*
  - Expected (published GM): k_io 6.6, ρ 0.11×10⁶, V 6.0.
  - Observed: 69, 1.15, 0.76.
  - Springer's GM point is rejected in every arm containing Δ19 data (median Δχ² 389; needs 9.9× σ inflation) but accepted by Δ49-only in 44% of voxels.
  - Simulating Springer's own protocol at SNR 12 does not recover his point. Only 20–30% CSF at SNR ≥ 48 moves the fit there (`springer_discrepancy/`, `springer_protocol_sim/`).
- **A-25.** *High-V branch is estimator-specific.* An unweighted single-Δ49 MAP puts 49.99% of cortical voxels at V ≥ 3 pL, against 15.16% for Bayes and 0.04% for A8 MAP. The 14/14 k_io(GM) < k_io(WM) ordering holds only in the L2s MAP arm (`p1_4_*/README.md`).
- **A-26.** *Source inconsistencies.* MADI II caudate ρ·V = 0.08 falls below the v_i floor, a likely typo. GM v_i reference is 0.66 in one file and about 0.8 in another; the cohort gives 0.885 (`literature_expected_values.md`).

### Fisher / CRLB
- **A-27.** *Debiasing collapses identifiability.* Subtracting Var(Ĵ) changes the Fisher diagonal by only 0.03–0.6%, yet the single-Δ identifiable fraction falls from 63–80% to 32–37% and minimax goes from finite to ∞. PD nodes fall to 1.57% in the Phase 4 acquisition.
- **A-28.** *Wrong binding parameter.* The preregistration expected k_io to be weakly determined at single Δ. Log ρ binds instead. The 3D sloppy vector is 43.8° from the predicted direction; only the profiled 2D version matches.
- **A-29.** *Phase 4 hypotheses failed.*
  - H1 ridge was not supported; a post-hoc geometric null gives p = 0.43–0.60.
  - H1 predicted low residuals for blow-ups, which instead have the highest.
  - H3 fails at the 20 pL cut.
  - Fisher has no matrix at 98.1% of blow-up voxels.
  - Posterior SD on log V is about 1/40 of the CRLB, capped by the candidate set (`fisher_phase4.md`).
- **A-30.** *Fisher defects found mid-stream.*
  - Var(Ĵ) normalisation inflated β 60–1000×.
  - The column domain was silently restricted to 300 mT/m (−22.5% of columns).
  - 5.7×10⁶ stored high-b values are negative.
  - The W4 independent-seed replicate was never run (`fisher_domain_audit.md`).

### Simulator / provenance
- **A-31.** *Impermeable-sphere validation fails.* It sits about 13% below the 2R²/5 plateau. This is attributed to the test script but not verified (`docs/universal_library.md` §8).
- **A-32.** *Step-size non-convergence.*
  - Narrow cleft: ts = 1 µs gives a +0.0408 bias (3.7σ_m, z = 19.6); ts = 0.5 still leaves 0.0133.
  - Connected-cell G9 fails at 0.0044–0.0072 against a 0.0022 gate.
  - Soma-to-process transfer scales as ts^−½, so no ts can pass. The junction endpoints were demoted to exploratory post hoc (A17–A19).
- **A-33.** *Finite-geometry gate failed and was then redefined.* It failed on 30 low-density shards (0.005711 > 0.005). The gate was redefined with a batch-means SE after the failure, and acceptance of the failed shards is not shown (`finite_geometry_acceptance.md`).
- **A-34.** *CRN contradiction.* The pilot k_io correlation is 0.313 and the probe's 0.961. The heuristic predicts 0.077 for a 0→20 step, against 0.468 observed. The launch document's β values (4.8e-5) do not appear in the stencil report (ρ median 6.8e-3, V 0.148).
  - Walker allocation is 40×100,000 in the stencil GO verdict but 40×50,000 in the launch document.
  - The 1/√N floor assumes independent axes, yet 7.9% of columns exceed nominal SE (up to 1.46×) (`v5_stencil_probe.md`, `v5_crn_diagnostic.md`).
- **A-35.** *Library bookkeeping mismatches.*
  - The k_io grid is reported as {0, 1–30, 35–130} (code) and as 1–125 (Fisher docs); presence of k_io = 0 in production is unverified.
  - Entries are 18,820 in some files and 18,819 in others.
  - The file is 15.2 GB, against about 2.3 GB of signal arithmetic.
  - The golden SHA changed without a Sol rerun.
  - The audited pre-remediation library was deleted.
- **A-36.** *Fitter defects.*
  - The `--fit-s0` likelihood divided by candidate S0², inflating variance 170–1000×; fixed 2026-12-03. Springer Test B traced to it (S0 13–18× b0).
  - Bayes `vi_map` is a product of means: 55.8% of voxels fall outside [0.40, 0.99], up to 15.2. AMICO and GPU Bayes still write products of means.
  - A legacy "glioma" output folder actually contains edema data.
- **A-37.** *Refinement not audited.* The R3/R5 audits used the pre-refit library. The 2× ρ/V refit (`_rhoV2x`) outputs were not re-audited. The old library railed at the V lower edge in 26–45% of GM voxels and differed by 0.46–0.74× in single-Δ ρ and k_io.

### Validation-study failures
- **A-38.** *Precision fails but specificity passes.*
  - Every protocol, including the Connectome reference (~40%), fails the 30% κ criterion C1.
  - Better Fisher precision did not give better recovery: 70.4% coverage of a nominal 90% interval, and RMSE 0.0155 against 0.0131 for PGSE.
  - The legacy 45 s⁻¹ false positive is not reproduced; the worst case is 21.7.
  - Surrogate equilibrium flags 30 points, while the report text says 54 are expected (`PILOT_DECISION_REPORT.md`).
- **A-39.** *φ_soma transect.*
  - The primary 9-ROI test is null (ρ = −0.083) and the Dice gate failed (cortical GM 0.52, sGM 0.00).
  - A "confirmed" gradient rests on a 5-ROI subset, and the V-ratio rank rises from 0.50 to 0.83 only after V1 is removed or ROIs eroded.
  - A shared-draw null alone produces r = 0.60.
  - Sobol-predicted magnitudes are missed: dense-GM Δχ²_tr 98–107 against a predicted 14–21.
- **A-40.** *Rat FSE residuals.*
  - A residual dorsal/ventral split of 0.16–0.21 persists at b ≥ 4000.
  - Registration alone did not fix the band.
  - The 29 Oct scan had about 5× lower SNR with no known cause.
  - S40/S15 > 1 at low b under one mask and < 1 under another.
  - Reconstruction writes nominal b (`R2`).

---

## 4. Implicit assumptions and open questions

**Physics embedded in the library**
1. One D0 = 3.0 µm²/ms inside and outside cells. WM intra-axonal values are 2.0–2.5. Measured CSF diffusivity of 2.8–3.2 implies a b-scale or D0 offset of about 6%.
2. No T2/T1 in the simulator. CDMD (TE 77) and C2 (TE 53) are compared as if compartment T2 were equal; about 8% per 10 ms ΔTE is estimated but not measured.
3. Closed, convex, contracted Voronoi cells: no neurites, spines, glia, myelin, disorder or polydispersity beyond the Voronoi distribution. Membrane crossing is endpoint-only.
4. Rectangular PGSE lobes with no ramps (0.1–0.3 ms ramps are 10–30% of δ_min). TRSE is treated as PGSE. Prescanner direction averaging is treated as the powder mean.
5. The Eq. 5 k_io label uses nominal v_i and the reference ⟨A/V⟩, not the realised geometry. ⟨A/V⟩ is linear in v_i.
6. The three Cartesian axes and the ensembles are independent samples (the nominal SE floor).

**Inference**
7. A Gaussian i.i.d. likelihood with one global σ_m (an empirical residual, not thermal noise), equal across shells (32 vs 64 directions), regions and subjects.
8. A uniform prior in physical (k_io, ρ, V) with a hard 0.40 ≤ v_i ≤ 0.99 band. Results are prior-sensitive: the soma-volume ratio is 1.00, 1.12 or 1.41 depending on the size prior.
9. S0 is fixed to the b0 mean. The b=0 reference is assumed true, and b=50 is extrapolated mono-exponentially.
10. Nearest-column matching and PCHIP interpolation in log b: 7 of 9 fitted b-values are interpolated. Interpolation error at production spacing has not been measured.
11. Nominal b-values are used, and gradient nonlinearity is not corrected in any dataset.

**Datasets**
12. It is unknown which optional steps (MP-PCA, Rician) were applied to the C2 preprocessed file. CDMD is real-valued and C2 is magnitude.
13. C2 and CDMD subjects are unpaired, so cohort, scanner, TE and reconstruction all differ alongside timing.
14. A single CDMD subject serves as the window-test denominator (cohort spread 0.754±0.033 pL).

**Open questions (factual gaps)**
- **Q1.** Is the CDMD→C2 V shift caused by timing, TE/T2, preprocessing, the noise floor, or subject identity? No same-subject, same-TE data exist in the repository.
- **Q2.** What causes the b=50 excess and the amplitude asymmetry (1.11 vs 0.93)?
- **Q3.** What local length scale does V_app measure? Connected-cell results show it is neither whole-cell nor soma volume.
- **Q4.** What signal feature produces nonzero k_io at zero permeability, and can any PGSE-only design separate it from true exchange?
- **Q5.** Does the k_io excess over NEXI and SMEX come from the restriction offset, the rate definition (the 1.382 factor), or real exchange?
- **Q6.** Is the step-size bias at narrow clefts and junctions convergent at any feasible t_s?
- **Q7.** Does the stored signal_variance match an independent-seed replicate (W4, never run)?
- **Q8.** Do the refined-library (`_rhoV2x`) numbers reproduce under audit?
- **Q9.** Why does the lateral-FOV v_i elevation appear in 100% of sessions?
- **Q10.** Why does Springer's protocol, simulated on his own GM truth, fail to return his published point?
