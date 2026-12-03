# R4: Fisher / CRLB, protocol optimisation and simulator capabilities

Read-only assignment. Repository root: `C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI`
(abbreviated `CM/` below). Nothing in the repository was modified. Evidence labels: **[doc]** = stated in a document, **[code]** = read in source, **[transcript]** = read in the condensed transcript, **[inf]** = my inference, **[unverified]** = could not confirm.

Scope note: I read the headline and conclusion sections of the Fisher phase documents, not every table. Numbers quoted are as written in those documents.

---

## 1. Universal library

**Axes and ranges** [code `CM/madi/config.py`; doc `CM/docs/universal_library.md` §7 lines 127-137]

| axis | stored range | grid | source |
|---|---|---|---|
| delta | 1-30 ms | 30 values, step 1 ms | `config.py:64` (`SMALL_DELTAS_MS`) |
| Delta | 1-50 ms, then 55-80 ms | 56 values (1 ms steps to 50, 5 ms steps 55-80) | `config.py:67` (`BIG_DELTAS_MS`) |
| pairs | Delta >= delta (triangular) | **1245 valid (delta, Delta) pairs** | `config.py:149` (`valid_delta_pairs`) |
| b | 0-12000 s/mm^2 | 25 values, step 500 s/mm^2 | `config.py:92-93, 135` |
| k_io | 0-30 s^-1 step 1; 35-130 s^-1 step 5 | 51 values | `CM/docs/interpolation_to_equation_review.md` lines 13-30 (table) |
| rho | 1e4-1e7 cells/uL | 64 log-spaced nominal; production uses 64x64 (rho, V) grid masked to 0.40 <= rho*V*1e-6 <= 0.99 | same doc, deviations doc lines 34-56 |
| V | 0.01-200 pL | 64 log-spaced nominal | same doc |
| v_i | derived, 0.40-0.99 | mask only | `CM/docs/deviations_from_paper.md` lines 44-47 |

Time/grid constants: H_MS = 1 ms storage stride (`config.py:61`), T_MAX_MS = 128 ms (`config.py:72`), ts = 1 us MC step (`SimConfig.ts`, `config.py:184`). Integer-ms alignment is enforced by `assert_grid_alignment()` (`config.py:297-298`).

**Entries, walkers, storage** [doc `CM/docs/deviations_from_paper.md` lines 44-50; `config.py:76-82`; `CM/docs/bookkeeping_2026-09-26/project_state_report.md` A1 line 11]
- Production artifact `data/libraries/madi_dense_universal_remediated.npz`: **18,820 entries** = 369 canonical (rho, V) groups x 51 k_io values + 1 free-water atom. Each entry stores a 31,125-column vector (1245 pairs x 25 b).
- Walkers: 50,000 walkers per ensemble x 40 ensembles x 3 harvested Cartesian axes = 6,000,000 axis-walks per entry (`config.py:76-82`).
- File size: 15,242,165,309 bytes (project_state_report A1, line 11).
- **[unverified / discrepancy]** `universal_library.md` line 137 gives per-entry storage of 31,125 float32 (~124 KB), i.e. about 2.3 GB for 18,820 entries, while the file is 15.2 GB. I did not find a reconciliation in the documents read (the file may hold extra members, or be float64 with additional arrays). Needs checking before quoting a storage number.
- Walk duration 128 ms (not the 80 ms of MADI I). Walk per 1 us step, RMS step sqrt(6 D0 ts) = 134 nm (`deviations_from_paper.md` lines 58-72).
- A 2x-refined rho/V library exists (`madi_cdmd_d8_D19-49_rhoV2x.npz`, referenced in the 27-Oct option-1 doc and the ISMRM memory note); not characterised further here.

**Changes relative to Springer et al. (MADI I/II)** [doc `CM/docs/deviations_from_paper.md`, the authoritative ledger, lines 15-204]
1. Finite rectangular gradient lobes: phase = Y(delta)+Y(Delta)-Y(Delta+delta) with Y(t)=integral x dt, not the narrow-pulse endpoint form (lines 15-32). Quantified: up to 12.5% signal difference at b=1000 in restricted tissue (prior audit, quoted there).
2. Dense masked log(rho), log(V) grid with analytic quadrature weights and a free-water atom, replacing MADI II's discrete v_i hyperbolae (lines 34-56).
3. Walk duration 128 ms and Eq. S8 domain W = 554.256 um at D0 = 3 um^2/ms (lines 58-72).
4. Eq. 5 k_io calibration from an untrimmed 5-million-cell SI reference table (kappa = 0.9); residence-time calibration removed (lines 74-101).
5. Full-facet contracted-cell classification (SI Eq. S2) instead of the SI S.IV.a two-nearest shortcut; quantified v_i excess of 0.02870 at target 0.40 and 0.00113 at 0.90 (lines 103-140).
6. Finite simulation boundary: walker escape raises an error, no escape-conditioned averaging (lines 142-159).
7. Common random numbers across neighbouring entries; optional Bayesian/NNLS/Rician fitters (lines 161-173). Consequence: entries are correlated, so 1/sqrt(N) is not a valid per-entry uncertainty (line 170-171).
8. Retained 30 s/mm^2, 1.5 ms snapping and direction-scheme provenance (lines 175-186).
9. Source-document inconsistencies listed, not implemented (lines 188-204).

**Known limitations** [doc `CM/docs/universal_library.md` §§8-9 lines 139-195; `deviations_from_paper.md`]
- Finite ramp time: preclinical ramps of 0.1-0.3 ms are 10-30% of the smallest delta. Rectangular-lobe assumption may bias small-delta columns; trapezoidal Y-accumulators deliberately not built (`universal_library.md` lines 164-168).
- Stored grid deliberately exceeds hardware: 7,044 of 31,125 columns need > 300 mT/m, 21,126 need > 80 mT/m, up to about 15.9 T/m (lines 175-180). No hardware model in the library; any G_max mask is an analysis-time choice.
- Waveform is PGSE only, TRSE approximated as PGSE (line 181-182).
- Validation (`universal_library.md` §8 lines 139-160): free diffusion PASS; grid convergence PASS; permeation dt diagnostic PASS (crossing probability <= 0.056); **impermeable sphere FAIL, about 13% low vs 2R^2/5 plateau**, attributed by the authors to the test script's boundary handling, not verified. Full Karger two-compartment comparison **not implemented** (line 159).
- Old (delta, Delta, b) Fisher/identifiability tooling not yet migrated to the new library format (lines 191-195).
- The build path is GPU-only: numba.cuda, no cupy (`universal_library.md` line 74).

---

## 2. Simulator capabilities and hard limits

Physics actually implemented (all in `CM/madi/`):

- **Diffusivity: one D0 for both compartments.** `D0_UM2_MS = 3.0` (`config.py:36`); `SimConfig.D0` (`config.py:183`); single step sigma = sqrt(2 D0 ts) (`config.py:271-273`); walker increments use this sigma for every walker regardless of location (`walker_gpu.py:583-585`, `_walk_kernel` at line 520). A second in-cell or out-of-cell diffusivity appears nowhere in `madi/` (grep for D_in/D_out/D_intra/D_extra returned nothing).
- **Geometry:** isotropic contracted Poisson-Voronoi cells (kappa = 0.9, `ensemble.py:495`, `ensemble.py:727`), inside a finite Omega_sim cube (Eq. S8). Full-facet membership test `_classify_full_facet` at `walker_gpu.py:272`; cached variant `:452`. Walker escape from Omega_sim raises: `walker_gpu.py:1026`, `:1125`. One ensemble is used for all three axes (`universal_library.md` §4 lines 87-94). No neurites, sticks, cylinders or spheres other than the cells themselves (grep for neurite/stick/cylinder returned nothing).
- **Membrane permeability:** a crossing of a cell boundary is accepted with probability p_p^m, where m is the number of boundary crossings in the step (`walker_gpu.py:818-822`). p_p is set from k_io by the SI Eq. 5 mapping: `kio_to_pp` at `walker_gpu.py:55-61`, `pp_to_kio_eq5` at `:50-52`. Permeability is a single symmetric crossing rule; no asymmetric or compartment-specific exchange. Discrete-time crossing probability diagnostic in `universal_library.md` lines 149-152.
- **Residence times:** not recorded. The module docstring says the residence-time and direct-k_io calibration "machinery [is] absent by design" (`walker_gpu.py:12-16`). Re-adding it means reintroducing a calibration the SI and `deviations_from_paper.md` lines 74-101 reject.
- **Signal / phase:** Y(t) accumulated by trapezoid at every 1 us step (`walker_gpu.py:828`), stored at h = 1 ms (`:834-836`); reduction over (delta, Delta, b) columns in `_reduce_kernel` (`:658`) and `_reduce_cpu` (`:954`). dM = Y(delta)+Y(Delta)-Y(Delta+delta) (`walker_gpu.py:676`). Signal is real part of the cosine average (`universal_library.md` §2-3).
- **Gradient waveform:** rectangular PGSE lobes only. `G_from_b` (`signal.py:38`) converts b to G for rectangular lobes; the docstring at `signal.py:10` states the production convention is the finite rectangular-lobe integral. `narrow_pulse` is diagnostic-only (`config.py:258`).
- **T2 / relaxation:** no T2 in the simulator (no match for T2 or relax in `walker_gpu.py`, `signal.py`, `ensemble.py`). T2 enters only in the Fisher/CRLB layer as a per-column weight: `te_noise_sigma` at `madi/fisher_crlb.py:509-512` with `T2_ms = 80` default and `t_epi_ms`; preregistration `madi/fisher_crlb_preregistration.json:81` (`T2_ms: 80`). The adaptive optimiser uses T2 = 40 ms (`CM/analysis/adaptive_protocol/config_aopt_brain_b1000.json`, `T2_s: 0.04`).
- **Other waveforms:** none in code (grep for OGSE, oscillat, stimulat, double-diffusion, FEXI, bipolar, TRSE returned nothing in `madi/`).
- **Noise / SNR:** not in the simulator; the Fisher layer (`fisher_crlb.py`) and the adaptive optimiser apply sigma(TE) = exp((TE - TE_ref)/T2)/SNR_ref.

Hard limits:
- Integer-ms delta, Delta only (`config.py:297-298`); Delta + delta <= T_MAX = 128 ms (`config.py:328-331`).
- b in [0, 12000] s/mm^2, step 500 (`config.py:92-93`).
- Stored Delta > 80 ms unavailable (`config.py:67`).
- No interpolation in matching; nearest stored column only (`universal_library.md` §6, lines 109-116).
- Hardware: no model (`universal_library.md` lines 175-180).

**What new physics would need new code** [inf unless marked]:

| capability | status in code | what would need to change |
|---|---|---|
| Two diffusivities (e.g. intra vs extra) | absent: one D0 (`config.py:36, 183, 271`) | Per-region step sigma in `_walk_kernel` (`walker_gpu.py:583-585`) and in the step-size conditioning; a new library build; the SI geometry and Eq. 5 mapping assume one D0 (`walker_gpu.py:50-61`). Large. |
| T2 relaxation | absent in simulator; T2 only as Fisher weight (`fisher_crlb.py:509-512`) | Simulator-level: per-column multiplicative exp(-TE/T2) is trivial at reduction if T2 is one scalar; compartment-specific T2 needs two-compartment signal. Small for one T2, medium for two. |
| Sticks / neurites / cylinders | absent (Voronoi cells only) | New geometry generator, new membrane/boundary classifier, new SI-style reference table. Large. |
| OGSE / oscillating gradients | absent (rectangular PGSE only, `signal.py:38`) | The Y(t) reduction only covers integrals of the stored x(t) weighted by a rectangular G(t). A general G(t) needs the stored trajectory x(t) at fine stride (not only the h=1 ms Y samples) and a new reduction. [inf] Medium-large. |
| Double diffusion encoding / FEXI / stimulated echo | absent | Needs two encodings and correlation between them, or a three-interval waveform; the Y-trick is single-encoding. [inf] Large. |
| Residence-time recording | removed by design (`walker_gpu.py:12-16`) | Re-adding would bring back the calibration rejected in `deviations_from_paper.md` 74-101. Would be a documented departure. |
| Ramp-time / trapezoidal lobes | absent (`universal_library.md` 164-168) | Two extra accumulators per Y (noted there as deliberately not built). Small-medium. |
| Hardware G_max | absent by design (`universal_library.md` 175-180) | Analysis-time mask only (`fisher_crlb.py` lines 517-533). Already conditional. |

---

## 3. Fisher phases 2-4: headline findings

All three phase documents were run on the 1245-pair library and the 11,417-node (rho, V, k_io) set unless stated. Two gradient scenarios (research 300 mT/m; clinical 80 mT/m) are reported separately, never pooled, by owner decision (`fisher_phase3.md` line 57-62).

**Phase 2 (`CM/docs/fisher_phase2.md`)** [verdict lines 31-79]
- **Single-Delta fails, on rho not k_io.** For every one of 3,820 single-Delta arms the binding parameter is log rho; best single-Delta identifies 34.4% (clinical) or 36.9% (research) of evaluation nodes. Two diffusion times raise that to 67-73% with a finite criterion (lines 36-47).
- **Table 3.2 (`fisher_phase2.md:365-380`, research, N = 128, size 8):** m1 (10,43) ident 0.369, minimax **inf**; m2 (4,44)+(10,10) ident 0.732, minimax 0.4831; m3 ident 0.722, 0.4649; m4 (3,75)+(4,44)+(7,21)+(10,10) ident **0.765**, minimax **0.4187**, argmax k_io.
- Clinical best two-timing size-8 design: (11,80)+(24,24), score about 1.081 (`CM/docs/bookkeeping_2026-09-26/project_state_report.md` A6a line 120).
- **Monte-Carlo debias decides the verdict.** Subtracting Var(J_hat) moves the Fisher diagonal by only 0.03-0.6%, but takes single-Delta identifiable fraction from 63-80% down to 32-37% and makes the minimax infinite (lines 48-54; section 3.4 at line 476).
- **Withdrawing the k_io <= 30 restriction did not make the minimax degenerate.** Only 0.02-0.3% of arms are within 5% of the best; k_io is argmax for 39% of finite research arms (lines 55-60).
- At matched N, fewer, better-averaged b-values beat more; subset size 8 beats 12 and 16 in every scenario (lines 61-64).
- **Greedy gap is large.** Measured greedy optimality gap at m = 2 is 35-142%; m = 1 and m = 2 are exhaustive, m = 3 and m = 4 greedy and upper bounds only (lines 72-79; section 5 at line 661).
- Inconsistency noted in the ledger: the argmax label is uninformative for single-timing arms, where every objective is infinite (`project_state_report.md` A6a lines 121-122; code `scripts/run_fisher_phase2.py:217-233`).

**Phase 3 (`CM/docs/fisher_phase3.md`)** [verdict lines 9-69]
- **Constant-v_i hyperbola confirmed in the (log rho, log V) plane.** With k_io profiled out, the least-determined direction sits **2.95 degrees** from (1,-1)/sqrt(2) at the median node; **79%** of nodes within 10 degrees, 68% within 5 degrees; random-direction median = 45 degrees (lines 19-24; table at lines 274-283).
- **Robust across nine declared domains:** median profiled angle 2.63-5.11 degrees (lines 35-41).
- **Full three-parameter sloppy eigenvector is k_io, not the hyperbola.** Its angle to the hyperbola is 43.8 degrees; only 4.8% of nodes within 10 degrees; median |k_io| component **0.683** (lines 25-34).
- **Amplitude is the one condition that moves the direction.** Marginalising an unknown S0 rotates the profiled sloppy direction to **15.6 degrees** on the full domain (35% within 10 degrees, from 79%) (lines 42-48). Noted as the largest effect Phase 3 found and "measured here, not explained" (§6.3).
- **Debias flips existence of a bound, not the direction.** Positive-definite node fraction 1.0000 -> **0.6775**; sloppy eigenvector rotates by a median 0.14 degrees (lines 49-55).
- Validation: re-forms the four Phase-2 optima by a different accumulation path; 72/72 compared quantities at zero relative difference (lines 64-68).
- Limitations (§5, lines 488-534): 6.2% of PD nodes have lambda2/lambda3 < 2; endpoint-only debias; W4 (independent-seed replicate) has not run; 136 of 369 (rho, V) pairs have no Fisher matrix; eigenvalues not comparable across domains.

**Phase 4 (`CM/docs/fisher_phase4.md`)** [verdict lines 13-88; one subject, one acquisition]
- Subject Mayo_Glioma sub-125, single-Delta five-shell clinical acquisition, SNR 25 (lines 85-88).
- **The "blow-up":** voxels with fitted V > 20 pL are **24.0%** of MAP voxels and **20.3%** of Bayes voxels (lines 18-20). Residual 16.6x their noise floor at the median vs 0.34 for the rest (MAP). ADC at b <= 1000 median 2.42 um^2/ms vs 0.92 for the rest; **21.9%** decay faster than free water, vs 0.03% of the rest (lines 20-28).
- **Corner-pinning:** 79.9% of blow-up voxels (23,685 of 29,642) map to one library entry, V = 41.79 pL; 85.3% sit on the lowest rho node (10,000 cells/uL), a node no other voxel reaches (0 of 93,959); 90% at v_i < 0.45 (lines 29-38). Only 3.0% reach the upper corner (91.6 pL).
- **H2 (out-of-model signal) supported; H1 (degeneracy ridge) not supported as cause**: the ridge-alignment null gives probability 0.43-0.60 (lines 39-47). Post-hoc geometric null added (amendment, line 537+).
- **H4 (S0 fit):** halves the moderate blow-up fraction (47% MAP, 49% Bayes above 20 pL) but raises the fraction above 50 pL by 60% (MAP) and 25% (Bayes) (lines 48-53).
- **H3 (trust floor):** removes the extreme tail (fraction above 50 pL cut 13-100%); leaves the 20-50 pL bulk (lines 54-59).
- Fisher blind where the pathology lives: 98.1% of blow-up voxels map to a node with no interior stencil; PD at 1.57% of nodes; 0 voxels with kappa < 10 for rho and V; v_i bound at 0.06%-34.5% of voxels depending on tolerance (lines 60-69). Only 179/11,417 nodes PD (`project_state_report.md` A6a line 126).
- **Defects in existing outputs** (lines 70-75): shipped Bayes `vi_map` multiplies posterior means, and **55.8%** of its voxels fall outside [0.40, 0.99] (median 1.46). `data/outputs/madi_output_glioma_v4.0/map` is the edema sub-187 fit filed beside the sub-125 Bayes run. Section 2.8 at line 357.
- Limitations (§4, lines 389-422): one subject; H2 not identified (free water vs CSF vs IVIM vs artefact); H4 untested; fits needed about 10 GB of 11 GB host memory.

---

## 4. Adaptive / optimal protocol search, 13 Oct 2026

Source: the condensed transcript is the primary record `MADI_2026-10-13_68fbaa04.txt` (session 18:02-23:17 UTC on 13 Oct; the brief is a pasted message at lines 4-228; the user turns are at lines 298-374 and 451-681 region). Code: `CM/analysis/adaptive_protocol/aopt.py`, `aopt_data.py`, `run_aopt.py`, `refine_aopt.py`, `run_brain.py`, `test_aopt.py`; configs `config_aopt_delta4.json`, `config_aopt_brain_b1000.json`. Outputs (gitignored) under `CM/analysis/adaptive_protocol/outputs/aopt_delta4/`.

**Brief as pasted (18:02, transcript lines 4-228).** Objective: L(P) = sum over Theta of tr[CRLB(theta, P)], a sum not a mean; N = 4, 8, 16 columns; unique (b, Delta) per column; delta = 4 ms fixed; TE(P) = max Delta + 14 ms (delta + 10 ms); b0 with 4 averages; SNR 50 at reference TE; noise floor; "Do not introduce alternative objectives ... without a demonstrated need" (transcript brief section 3).

**Objectives used.** The implementation (`aopt.py:1-27` docstring) minimises L = sum tr(F^-1) with fixed-S0 FIM, per-column weights a_i^2 = f^2/(f^2 + 2 sigma^2) (smooth "magnitude" noise floor, replacing a hard 3-sigma mask that made every protocol infeasible). Later three objectives (run_brain.py docstring, `config_aopt_brain_b1000.json:objectives`):
- O1 native trace (the original spec);
- O2 relative-variance trace, SD(ln rho), SD(ln V), SD(k_io)/max(k_io, 5);
- O3 D-optimal, sum log det(CRLB).
Infinite if any node in Theta is not PD (rule in `aopt.py` docstring).

**Results as reported by the worker and assistant** (final assistant message, transcript 23:17:57):

Full grid, b >= 1000, native trace, Theta = 7298, Theta* = 7094 (204 nodes excluded because non-PD at the 6 N = 4 pilot optima):
- N = 4: L = 1.2528e9, TE 62 ms, 1500@7, 1000@22, 2000@29, 1500@48 (b@Delta ms).
- N = 8: L = 3.0537e8, TE 63 ms.
- N = 16: L = 1.3928e8, TE 63 ms.
- Ratios L4/L8 = 4.10, L8/L16 = 2.19.

Brain region (3,761 nodes, from 4,248 candidate nodes; rho 3e4-3e6 cells/uL, V 0.3-10 pL, k_io 1-60 s^-1 by the assistant's README-derived definition), b >= 1000, TE 60-63 ms, from the assistant's final table:

| objective | N | TE | value | Protocol (b@Delta) |
|---|---|---|---|---|
| O2 (recommended) | 4 | 63 | 3.25e5 | 1500@6 1000@22 1000@49 2000@49 |
| O2 | 8 | 62 | 1.34e5 | 1000@4 1500@7 1000@21 1000@22 2000@47 1000@48 1500@48 2000@48 |
| O2 | 16 | 62 | 6.67e4 | 1000@4 1500@7 1500@8 1000@19 1000@20 1000@21 1000@22 1000@23 2000@46 1000@47 1500@47 2000@47 1000@48 1500@48 2000@48 2500@48 |
| O1 native | 4 | 62 | 1.394e8 | 1500@4 1000@20 2000@37 1500@48 |
| O1 native | 8 | 60 | 6.371e7 | 1500@4 1500@6 1000@20 1000@23 2000@45 1000@46 1500@46 2000@46 |
| O1 native | 16 | 61 | 3.122e7 | (16 columns, Delta 4-47, b 1000-2500) |
| O3 logdet | 4 | 63 | 25183 | 1500@7 1000@21 1000@49 2000@49 |
| O3 | 8 | 61 | 16155 | includes b = 3000 at Delta 47 |
| O3 | 16 | 62 | 8675 | includes b 3000 and 3500 at Delta 48 |

- Native trace is k_io-dominated: k_io makes 99.8-99.9% of L (final message).
- Restart agreement is poor: only 1-3 of 32 restarts reached the best L in most cells (10 for O2 N = 4). Results are "strong local optima, not proven global ones" (final message).
- Median relative SDs over Theta_R* at N = 16, O1: ln rho 0.86, ln V 1.22, k_io 1.72.
- Cortical GM preset (rho 1.12e5, V 6.3, k_io 7): k_io relative SD about 5, "effectively unidentifiable from 16 single acquisitions at this SNR" (final message).
- Full-grid N = 4 with all candidates: b >= 500 pilot gave +inf (23 of 7748 nodes non-PD at best N = 4 protocol); the assistant shrank Theta once and applied it to every N.

**High-b question (answered in the final message).** The assistant reports that turning off the SNR convention, the noise floor or the Monte-Carlo correction, alone or together, never makes high b preferable; D-optimal adds only one or two columns at b = 3000-3500. Its explanation: "At SNR ~13 (the effective SNR at TE ~62 ms), these objectives get most of their exchange information from varying Delta at moderate b, not from high b." [inference-check] My recomputation from the stated convention (SNR_ref = 50 at TE_ref = 0, T2 = 40 ms, `config_aopt_brain_b1000.json` `T2_s: 0.04`) gives SNR_eff = 50 x exp(-62/40) = about 10.6, not 13. The assistant's figure is unverified.

**The researcher's typed turns** (quotes verbatim; transcript line numbers from the condensed dump; all typed by the researcher unless marked):
- 19:18 (line 352): "im seeing a lot of 500 b values in the best protocols. why do you think this is? this is not ideal and I think it should be removed from the search space. b500 is often contaminated by bulk motion affects that MADI does not incorporate. i think this would contaminate the results. what do you think?"
- 19:20 (line 374): "i also notice the highest b-value in the optimal protocols is 2000. this is very low. is there too much penalty on the higher b-values. ideally, i would like at least the 16 acquisition column protocol to have a few higher b-values (4000-6000). though don't enforece this is legit only the lower b-values are needed. i just don't want it to be because of a constraint we are artifically imposing."
- 19:24 (line 398): "would it make sense to limit the aggregation over parameter space. im not sure if choosing a few key point in parameter space, or aggreagting over only biologically feasible values, or simply choosing one point, and finding the protocols that optimize for certian regions in parameter space. or maybe aggreagting over all of parameter space is best. what do you think?"
- 19:26 (line 424): "1. i don't have a plausible region. i know that the super high V values are not realistic. Figure this out yourself for the human brain (the README has some values). 2. try both. if you think alternative objective functions would be better too, throw those into the comparison. if this is extremely computationally expensive (...would it require 6+ hours of runtime), then don't."
- Assistant's answer on b500 (line 366): "So I agree with removing b=500. MADI has no IVIM, pseudo-diffusion or bulk-motion term."

**The "not ready" verdict.** I could not find the phrase "not ready" in any transcript I read. The only place it appears is the memory note `C:\Users\jaden\.claude\projects\...\memory\ismrm-2027-multi-delta-abstract.md` line 13: "Fisher/CRLB and protocol optimization stay out of this abstract; the user considers them not ready (see [[madi-protocol-design-choices]])." That is a paraphrase written into memory, not a researcher quote. [unverified as a verbatim quote]

**Other transcript notes.** The Oct-16 literature answer (`MADI_2026-10-16_09c25f9c.txt` line ~46) says MADI has used one diffusion time; its literature stance is not an optimiser verdict. The Oct-13 run used subagents heavily; their hand-back messages are model output and were treated as data.

---

## 5. The two 27-Oct feasibility docs

**A. `CM/docs/interpolation_to_equation_review.md` (27 Oct 2026; probe `analysis/interp_to_equation_probe.py`, output `analysis/outputs/interp_to_equation/`)**
- Question: can the library interpolation become an analytical equation? Errors are in sigma_m = 0.010934 (CDMD fit noise); SNR-50 noise SD = 0.02 = 1.83 sigma_m (lines 3-11).
- Kärger with MADI's own v_i and k_io misses the simulated signal by a median **2.7 sigma_m**, more than SNR-50 noise. Freed parameters fit better but exchange no longer tracks k_io (section 3, line 205 onward).
- 8 PCs reproduce the delta = 8 block to below 1 sigma_m; about 20 reach Monte-Carlo noise. A degree-12 polynomial on 20 PC scores (~34,000 numbers) beat the current Clough-Tocher refinement on held-out entries but became unstable on a 2x coarser lattice.
- Conclusion: keep library + Clough-Tocher/PCHIP as production (median error 0.06 sigma_m; 2x refinement moves posterior means 1-2%). Build a continuous emulator only for a concrete need (analytic derivatives for Fisher/CRLB, gradient fits, denser grids on demand), accept only if p99 held-out error < ~0.1 sigma_m including band edges. Physics-backbone Kärger plus learned correction proposed but "untested".
- Caveats (lines 289-297): only the delta = 8 block (49 Delta, b >= 500) analysed; polynomial unregularised; errors not propagated to posteriors.

**B. `CM/docs/option1_bretthorst_posterior_feasibility.md` (27 Oct 2026; script `analysis/option1_bretthorst_check.py`, seed 20261027)**
- Proposal: a Bretthorst-style posterior over the MADI library with one free amplitude and sigma integrated out (Jeffreys), instead of the fixed sigma_m Gaussian.
- Data: sub-001 ses-01 part-real CDMD, 600 voxels, five GM regions; arms A8_all (9 shells, Delta 19/49) and A2_D49 (3 shells); library `madi_cdmd_d8_D19-49_rhoV2x.npz`, 74,613 candidates.
- Formula correction: exact result L_i proportional to (s_i.s_i)^(-1/2) Q_i^(-(N-1)/2), not the brief's (Q_i/2)^(-N/2) (section header lines 18-25).
- Findings (section 1 onward): B2 (b0 as data, weighted by volume count) gives sigma-hat median 0.061 per direction (5-95%: 0.030-0.142); A8 posterior means close to production M0 (median |Delta k_io| 2.6 s^-1, |Delta v_i| 0.014); A8 SD k_io 14.7 vs 14.5, v_i 0.058 vs 0.044. Not sharper than production. With 3 shells (N = 4) sigma-hat is very noisy and biased low.
- Exposes a flaw in MADI's free-S0 Bayes weighting (M0free uses a Q/S0^2 weight).
- Unresolved: B1 and M0free returned NaN moments for some synthetic A2 voxels, "not investigated" (section 1).
- Integration options (section 4): (a) `--method bretthorst` inside MADI, 1-2 days; (b) MADI posterior core as a library model in Bayesian_MR, 1-2 weeks, "a guess: the code could not be inspected".
- **Bayesian_MR is not on this computer** (header); statements about it rest on the brief.
- Recommendation (section 5, line 165 onward): hybrid. Put the posterior core in MADI as a pure function (~1 day), add a thin Bayesian_MR adapter later. Check with "Isaac" before committing to (b).

---

## 6. Open questions, TODOs, deferred and blocked items

Repository-wide grep for TODO/FIXME returned nothing in `docs/fisher_*`, `analysis/adaptive_protocol/*.py`, and `madi/`. The items below are the explicit "open", "deferred", "not yet", "blocked" or "remains" statements.

**Fisher / protocol strand**
1. Re-search m = 3 and m = 4 exhaustively, or semi-exhaustively (top ~200 timing pairs, ~1.3e6 arms). "This is the single largest open item." `CM/docs/fisher_phase2.md` §8 item 1, line 820-.
2. Extend b-subset sizes below 8 (sizes 4 and 6). `fisher_phase2.md` §8 item 2.
3. Sweep N in {64, 256} (ranking not budget-independent: Rician mask depends on n_c; ~2 h per re-run). `fisher_phase2.md` §8 item 3.
4. Bound the greedy b-subset gap by exhaustive enumeration on a reduced subproblem, as the pre-registration asks. `fisher_phase2.md` §8 item 4; prereg `protocol_sweep.b_subset_rule`.
5. Clinical/research scenario choice "remains deferred as instructed"; the two now disagree on optimal m (clinical m = 2, research m = 4). `fisher_phase2.md` §8 item 5, line 839.
6. Run W4 (independent-seed replicate) before Phase 3; still not run. `fisher_phase2.md` §8 item 6; `fisher_phase3.md` §5 (W4 bullet); `project_state_report.md` A6f line 169.
7. Phase 3: full-stored-domain vs scenario-wide headline still unchosen (§6.1); T2 sweep 60-100 ms for column weighting (§6.2); amplitude-rotation analysis (§6.3, "measured here, not explained").
8. Phase 4: v_i defect tolerance for the §4.5 report "still pending, as pre-registered" (`fisher_phase4.md` §5 item 1); test the mechanism at a multi-Delta acquisition (sub-059 replication) (§5 item 2; §4 limitations); H2 as a model change, Phase-5 territory (§5 item 3); repair Bayes vi_map (§5 item 4); test H4 by simulation (§5 item 5).
9. Phase 4: the Fisher side is "structurally unable to speak about the pathological voxels directly" (136 of 369 (rho, V) pairs have no Fisher matrix at the boundary, `fisher_phase4.md` §4).
10. Phases 5 and 6 (protocol design / estimator efficiency; independent-seed W4 replicate and wrap-up) have no execution record (`project_state_report.md` A6f lines 165-169).
11. Preregistration: Jackson thesis entry "blocked on unrecoverable delta/Delta timing" (`madi/fisher_crlb_preregistration.json:444`).
12. Derivative/debias: endpoint-only variance, k_io=30 non-centred secant, debias overstates Var(J_hat) (`fisher_phase3.md` §5; `project_state_report.md` A9 line 202).
13. Secondary Phase-2 D metric sign/scale: `scripts/run_fisher_phase2.py:229` (`project_state_report.md` A9 line 200). Explorer field mislabel: `tools/manifold_explorer/fisher.py:349` (A9 line 201).
14. Single-Delta argmax label uninformative (A6a line 122).
15. Phase-2 INDEX date (5 Sep) vs execution record (6 Sep) (A10 line 215).

**Owner decisions named in `CM/docs/bookkeeping_2026-09-26/recommendations.md`**
16. Science target: all three parameters vs exchange vs v_i (B3 §1, line 102; decision item 1 line 172).
17. Scanner/sequence: keep both gradient scenarios until hardware chosen; measured timing/cost model needed (B3 §7 line 152; decision 2 line 173).
18. Population and acceptable failure fraction; coverage and upper-tail reporting (B3 §5 line 136; decision 3 line 174).
19. S0 acquisition: explicit b0 counts inside budget vs per-group amplitude (B3 §3 line 120; decision 4 line 175).
20. Budget: integer totals and scan-time model (B3 §8 line 158).
21. Primary objective after sensitivity results (B3 §6 line 145; decision 6 line 177).
22. Reporting tolerance for vi estimability and deletion policy (B2 line 25; decision 7 line 178). Deletion policy: "Owner decision, options" (B2 line 25).
23. Owner decisions required for optimiser: max timing pairs (1-4), max distinct columns, reference count, shared vs separate amplitude, clinical bounds on b/delta (B4 line 219). Not-recommended-by-default options (shared b set, delta fixed at hardware limit, removal of high-k_io nodes, excluding short-delta columns) need sensitivity (line 219).
24. Full-domain search runtime, UNC throughput and RAM headroom "not benchmarked" (B4 line 231).
25. Sensitivity mode: staged design; preregister grid, population and outcome before running (B4 lines 221-225; amendment `2026-09-26-optimizer-sensitivity`, PROPOSED).
26. All amendments in recommendations B4 are "PROPOSED" and not adopted (lines 259-296).

**Project-state open questions (`project_state_report.md` A11, lines 223-232)**
27. Which parameters matter (all three, exchange, or v_i).
28. Which scanner/sequence timing model.
29. Protected tissue population and acceptable failure fraction.
30. How b0/S0 is acquired and shared across timing groups.
31. Tolerated error that makes log v_i reportable in the Phase-4 singular regime.
32. Where the full-domain substrate lives on native Windows (WSL paths inaccessible to the audit account; `analysis/adaptive_protocol/config.json` uses a WSL UNC path).
33. Are nested worktrees (`.claude/worktrees/...`) still active, and do they hold unique commits?
34. Should unreferenced scratch be removed, or is no-deletion absolute (`docs/INDEX.md`)?
35. Versioning/retention of generated adaptive reports (ignored by git).
36. Which large-volume mismatch hypotheses and which additional subjects are next.

**Adaptive optimiser (Oct 13 and README)**
37. N = 4 on the full b >= 500 grid infeasible; N = 4 on b >= 1000 feasible only after excluding 204 nodes. "The Theta rule ... I could not prove that N=4 is infeasible" (13 Oct, pilot report).
38. Local optima only: "not proven global ones"; 1-3 of 32 restarts (13 Oct final).
39. Hard-coded T2 = 40 ms and offset = 14 ms: the adaptive evaluator rejects other values (`project_state_report.md` A1 line 19; `analysis/adaptive_protocol/core.py:205-206`; README "alternate TE modes/T2/offsets are rejected"). The brain config still declares T2 and offset as options.
40. O3 annealing acceptance scaled by node count (final message, numerical issues).
41. Trace-vs-inv conditioning error up to ~1e-7 at condition 1e9 (13 Oct pilot report; test asserts < 1e-8 below 1e6).
42. Preset SNR figure discrepancy (section 4 above).
43. Outputs gitignored, so the 13-Oct results are not in git; final message: "Nothing is committed."

**Library / simulator**
44. Finite ramp time and small-delta bias (`universal_library.md` §9 lines 164-174).
45. Stored grid exceeds hardware (§9 lines 175-180).
46. PGSE-only waveform (§9 lines 181-182).
47. Impermeable-sphere FAIL, ~13% low; Kärger comparison not implemented (§8 lines 153-160).
48. Fitting-stage migration: Fisher/CRLB tooling, `plot_b_space_map.py` and dev helpers still on old (Delta, b) format (§9 lines 191-195).
49. Storage size reconciliation (section 1 above).

**Interpolation / option-1 (27 Oct)**
50. Only delta = 8 block analysed; other delta and the full 31,125 columns need checks (`interpolation_to_equation_review.md`, §3 risk 4; Caveats line 290).
51. Polynomial emulator regularisation, edge handling and clipping untested (Caveats line 293-294).
52. Kärger physics-backbone-plus-correction "untested" (§3).
53. Option 1: NaN moments in B1 and M0free for some synthetic A2 voxels, "not investigated" (`option1...md` §1).
54. Bayesian_MR not inspected; check with "Isaac" before committing to route (b) (§5).
55. Free-S0 Bayes weighting flaw in MADI to be fixed in route (a) (§4).

**Documentation health** (`project_state_report.md` A10): INDEX omits combined notebook, adaptive optimiser and manifold explorer as dedicated entries; proposed rows in recommendations B5 (line 298-310), not applied.

---

## Pointers

- Docs: `CM/docs/universal_library.md`, `CM/docs/deviations_from_paper.md`, `CM/docs/fisher_phase2.md`, `CM/docs/fisher_phase3.md`, `CM/docs/fisher_phase4.md`, `CM/docs/interpolation_to_equation_review.md`, `CM/docs/option1_bretthorst_posterior_feasibility.md`, `CM/docs/bookkeeping_2026-09-26/project_state_report.md`, `CM/docs/bookkeeping_2026-09-26/recommendations.md`
- Code: `CM/madi/walker_gpu.py`, `CM/madi/config.py`, `CM/madi/signal.py`, `CM/madi/fisher_crlb.py`, `CM/madi/fisher_crlb_preregistration.json`, `CM/analysis/adaptive_protocol/{aopt.py, aopt_data.py, run_aopt.py, refine_aopt.py, run_brain.py, README.md, COMPLETION_REPORT.md, config.json, config_aopt_brain_b1000.json, config_aopt_delta4.json}`
- Transcript: `C:\Users\jaden\AppData\Local\Temp\claude\d16fc66cfaad16b4\0748e752-223d-4df3-b68b-ac66c1ea2fa3\scratchpad\transcripts\MADI_2026-10-13_68fbaa04.txt`
