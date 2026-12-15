# Preregistration · CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1–4) · 2026-12-14

**Supersedes** `analysis/2026-12-14_cdmd_estimator_audit/` (scaffold commit 6150cfd, never launched). v1 is kept
unchanged as provenance. Section 9 lists every change from v1 and its reason.

**Authority.**
- `research_decision_record.md:357-369` (PI rulings 2026-12-14, item 4) authorizes §4.1 steps 1–4.
- The specification is `research_decision_record.md:158-170`.
- The packing-band bins are at `research_decision_record.md:151`.
- Step 5 (prediction) and every later section are **not** authorized.

**Hard cap** (`research_decision_record.md:367-368`).
- Local compute only.
- Existing CDMD data and dictionaries only.
- Zero new Monte Carlo simulations. The synthetic controls in §6 feed **existing dictionary signals** through the
  estimators, with analytic Gaussian/Rician noise.
- Zero reads or fitting of ds008771.
- Read-only access to `data/subjects/cdmd/` (narrow exception, line 362).
- No width, mask, prior or setting chosen by maximizing human agreement.
- The 0.015 trust floor stays **off**. It is guarded at run time: any call raises, and the job records the call
  count. Each job also checks that the candidate count equals the full support (74,613).
- No root RDR edits, pushes or merges.

**Launch class: pause-for-approval.** Nothing beyond the smoke tests runs until the PI replies `approved, run`.
- After approval, Stage A runs, then `verify_cdmd_audit_v2.py --stage A` writes `gate/stage_A_gate.json`.
- Stage B starts only if the gate says `CONTINUE` and its hash still matches the Stage A outputs. The runner enforces
  both. There is no further routine approval.
- On a stop decision the study halts for review.
- At completion or at a stop: verify, write REPORT.md, update STATUS.md, commit locally, then run the
  zero-history PI briefing (`docs/agent_workflows/run_next_experiment.md` Step 5).

## 1. Fixed inputs

| Item | Value |
|---|---|
| Library | `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` (SHA-256 in every job's provenance) |
| Stored fits replayed | `analysis/cdmd_cohort/finegrid/fits/<sub>_<ses>_<arm>.npz` |
| Estimator V0 (saved baseline) | quadrature prior, v_i 0.40–0.99, no free water, Gaussian likelihood σ_m = 0.010934, fixed S0 (arm's averaged b=0), trust floor off. torch float64; equals `prior_explainer.posterior` to ≤ 1e-8 s⁻¹ (checked by the verifier on 64 voxels per job) |
| Scans | 14 first visits (sub-001…014 ses-01, part-real); 7 repeats (sub-001…007 ses-02) |
| Arms | A1_D19 = Δ19 b 2400/4750/6000 (64/64/64 dirs); A2_D49 = Δ49 b 2300/4250/6750 (32/64/64); A8_all only in step 3 |
| Regions | cortical_GM (primary); caudate, putamen, cerebellar_cortex (controls, line 162). Hippocampus is not in the ruling and is excluded |
| Endpoint | median over the region's voxels of the voxelwise posterior mean k_io (s⁻¹) |
| Known exception | sub-002 ses-02 A1 has 60 instead of 64 directions at b6000; any other shell-count deviation fails the verifier |

## 2. Voxel sampling and staging

**Order.** Deterministic, with no RNG.
- Each scan and region is split into 16 strata: left/right median × anterior/posterior median × 4 z-quantile slabs.
- Within a stratum, voxels are taken in base-2 radical-inverse order of their RAS-index rank, and the strata are
  interleaved round-robin.
- The order is built from the stored A1 voxel list, so `ras_idx` and anatomical labels are identical in every arm
  and intervention. The verifier re-implements the order independently and checks this.
- Prefixes are nested: 256 (RDR pilot), 1024, 4096, then the full mask.

**Resolution of the v1 discrepancy.** The v1 config said full masks and the v1 prereg said 4,096. In v2, each
quantity is computed on one stated voxel set:

| Quantity | Voxel set |
|---|---|
| Step 1 replay, all regions | full masks |
| Stage A cortical response to `hiB_add±0.001`, all 14 first visits | full masks |
| Stage A cortical response to every Stage A intervention, sub-009 and sub-012 | full masks |
| Stage A attribution (all Stage A interventions) | 4,096 cortical prefix |
| Stage B perturbations (all regions), Step 3, Step 4 variants | 4,096 prefix (whole region when smaller) |
| Mask erosion | full stored fits, re-aggregated |

The validation subjects are prospective. They were drawn with `numpy default_rng(20261214).choice(14, 2) + 1`
before any Stage A output existed, and are recorded in the config.

**Why the work prefix is 4,096 and not full masks.**
- Geometry-level attribution costs about 3 ms per voxel-state.
- Full-cortex attribution for 28 scan-arms × 7 states would take about 10 h.
- Full-cortex plain refits of the two decisive high-b states cost about 1 h, so those run on full masks.

## 3. Stage A (target ≈ 3 h; hard cap 4.5 h)

1. **Noise calibration** (21 scans): one streaming pass over the per-direction real-part source, `data/subjects/cdmd`.
   - Thermal σ = median over successive b=0 pairs of 1.4826·MAD(ΔS)/√2 in the brain mask. The real-part background
     is 94 % exact zeros, so a background estimate is impossible.
   - Checks, both of which fail the job: the streamed b=0 mean equals the prep b=0 to ≤ 1e-4 relative; the recomputed
     temporal σ/S0 reproduces the prep sidecar within 5 %. The smoke shows about a 2.5 % difference, from
     ddof/masking.
   - Rician-averaging bound for sub-009 and sub-012 on 4,096 cortical voxels (§5, V4).
2. **Step 1 replay** (21 scans × A1/A2, full masks). Tolerances:
   - max |Δk_io| ≤ 1e-6 s⁻¹, |Δv_i| ≤ 1e-9, ρ and V relative ≤ 1e-9;
   - independent numpy posterior ≤ 1e-8 s⁻¹;
   - regional medians equal the stored CSVs within 6e-5 s⁻¹, with complete coverage: 112 first-visit rows and 112
     repeat-table rows (7 participants × 2 visits × 2 arms × 4 regions);
   - cortical first-visit opposite pairs = 76/91.

   Also reported: shell order, baseline, direction counts, exclusions, the nested-prefix medians, and repeat
   statistics with and without sub-002 ses-02.
3. **Step 2, cortical first visits**, six interventions on m = S/S0: `hiB_add±0.001` (highest-b shell),
   `hiB_frac±0.01`, `baseline_frac±0.01` (shared S0 × (1 ± 0.01)).
   - Signed change of each regional median, per scan, in s⁻¹. Never a median of derivatives.
   - Opposite-pair count after each intervention.
   - Attribution (§4) on the 4,096 prefix.
4. **Full-mask confirmation:**
   - `validate/`: sub-009 and sub-012, full cortex, all six interventions;
   - `fullmask/`: the other 12 first visits, full cortex, `hiB_add±0.001`.
5. **Early dictionary controls** (§6): RDR §2 table reproduction (must match exactly), plus V0 at thermal noise and
   V0 at the temporal-σ upper bracket.

## 4. Attribution (RDR §3 bins, line 151)

**Bands.**
- Packing bands are v_i intervals of width 0.02 (primary), with 0.01 and 0.04 as sensitivities, each with zero and
  half-bin offsets. That gives six schemes on [0.40, 0.99].
- Band = floor((v_i − (0.40 − offset))/w), compacted to occupied bands.
- v_i is constant within a geometry, so each geometry is in exactly one band.

**Decomposition.**
- Voxel estimate: K = Σ_B P_B Σ_{g∈B} π_{g|B} μ_g.
  - P_B: band mass (between-band redistribution).
  - π_{g|B}: within-band geometry weights (within-band geometry redistribution).
  - μ_g = E[k | g, y]: conditional rates.
- For each intervention, all 2³ counterfactuals K(a, b, c) are computed per voxel: P from state a, π from b, μ from c.
- Shapley values over the three players (average over all 6 update orders) are applied to the **regional median**
  of each counterfactual, so they sum exactly to the change in the regional median.
- The **regional-median (aggregation) effect** is reported separately: Δ(median) minus the median of per-voxel Δ,
  next to the median of the per-voxel Shapley values.
- Also reported: band overlap Σ min(P⁰, P¹); mass-weighted within-band v_i drift; reference occupancy (bands > 1 %).

**Numerical checks** (any failure ⇒ STOP-T):
- K(000) = reference and K(111) = refit, to ≤ 1e-8;
- geometry-level means equal plain means to ≤ 1e-10;
- an independent numpy recomputation of all eight counterfactuals for 32 verification voxels, from the stored
  geometry log-posteriors and μ_g;
- independent Shapley closure ≤ 1e-8;
- band assignment equals the independent re-implementation.

The stored intermediates (counterfactuals, geometry posteriors for the verification voxels, band indices) let every
attribution be recomputed without refitting.

## 5. Stage B (projected ≈ 4.5 h; hard cap 8 h)

1. **Step 2, remainder.**
   - Cortex, first visits, 4,096 prefix, with attribution: per-shell `s0`/`s1` add ±0.001 and frac ±0.01, and the
     all-shell add ±0.001. The all-shell offset size is an agent choice: the RDR gives none, and ±0.001 matches the
     per-shell step.
   - Control regions (caudate, putamen, cerebellar cortex), first visits: all 16 interventions.
   - Repeats, all four regions: all 16 interventions.
2. **Step 3**, first visits, all four regions, 4,096 prefix.
   - Per-voxel band statistics (log P_B, M_B = E[k|B], V_B = E[v_i|B]) for A1, A2 and A8 under all six schemes.
   - **Cross-arm reference** for each of the 91 pairs:
     - Built from the first visits of the other 12 participants (A1 and A2 equal weight, same region).
     - Per band: mass-weighted conditional mean M_B and the training mass share.
     - The pair's two participants and all their visits are excluded. The function raises if a held-out participant
       contributes, and repeats never enter any reference.
     - Each voxel keeps its own P_B and takes M_B from the reference.
     - Pair scores are recomputed for every pair and opposite counts formed per pair.
   - **Support:** a band is unsupported if its training share is below the cutoff.
     - Cutoffs: 0.01 (primary), with 0.001 and 0.05 as sensitivities.
     - Unsupported mass is either **retained with the voxel's own M_B** (primary) or **dropped, with the supported
       bands renormalized** (sensitivity).
     - Median unsupported mass is reported for every combination.
   - **A8-weight check:** each voxel's own A8 geometry weights × each arm's conditional rates, Σ_g p_g^A8 μ_g^arm.
     The band-level analogue Σ_B P_B^A8 M_B^arm is also reported.
   - **Adverse control (RDR §2, §6 row 2):** full geometry freezing at the quadrature prior's geometry marginal.
     This is reported, never adopted.
   - The pairwise reference is diagnostic, not a deployable score (line 164).
3. **Step 4**, one factor at a time from V0, cortex 4,096 prefix, all 21 scans. The magnitude variants run on first
   visits only: the same 14 as the real data, with identical voxels from the real-part mask.
4. **Synthetic controls** (§6) for every variant, plus CSF mixtures.
5. **Mask erosion:** depth 1 and 2 by 6-connected erosion of each region's inclusion mask. The stored full-mask fits
   are re-aggregated, with no refit. Reported per region and level:
   - retention (median and minimum fraction kept);
   - A1/A2 opposite pairs;
   - spatial selection: ratio of retained to removed median b=0, and retained − removed median v_i.

## 6. Estimation variants and controls

**Class 1 variants** (each changes one factor from V0):

| Variant | Change | Justification |
|---|---|---|
| V1 thermal + discrepancy | Per-voxel covariance diag((σ_th/S0_v)²/n_dir,j + σ_d²) + (σ_temp²/n_b0) m mᵀ | σ_th: scan thermal σ (§3.1). n_dir,j from prep sidecars; the averaged b=0 enters only through the shared-baseline term, its variance reduced by n_b0 = 50. σ_d = √(rms_GM² − σ_th,GM²·mean(1/n_A8)), from the A8 residual RMS in `analysis/cdmd_cohort/outputs/sigma/sigma_summary.csv` (thermal part removed). log\|Σ\| depends only on the measured voxel, not on the candidate, so it cancels in the posterior |
| V2 bounded baseline | `bayes_fit(fit_s0=True, s0_posterior="fixed_sigma", a_bounds=1 ± 3·q75(σ_temp)/√n_b0)` | The bound is three standard errors of the averaged b=0 (sidecar temporal σ, upper quartile), about ±2.9 %. With bounds pinned to (1, 1) it equals V0 to 1e-9 on positive signals (test). It excludes candidates whose unconstrained amplitude is ≤ 0, which can only matter for voxels with a non-positive shell signal; their fraction is reported (smoke: 0) |
| V3 Bretthorst | `bayes_fit(fit_s0=True, s0_posterior="bretthorst")`, residual floor 1e-3 (implemented default) | RDR line 165 names the implemented option |
| V4 magnitude, Rician | Magnitude arms of the same 14 first visits, real-part voxels. Candidate signal is replaced by its Rician mean at the voxel's thermal σ_th/S0_v (σ in 2 % log bins) | Class 1 **only if** the averaging bound passes: second-order Jensen gap ½R''(ν̄)(Var_dir − σ²), 95th percentile over voxels, ≤ 0.25 × the shell-mean noise SD for every shell of A1 and A2 in both Jensen subjects. Smoke (sub-002): 0.02–0.16 ⇒ pass. The direct estimate mean_dir R(r_dir) − R(mean r) is noise-inflated (conservative, 0.16–1.34) and is reported alongside. If the bound fails, V4 is Class 2 |

**Class 2 stress tests and exploratory variants** (reported, never decisive):
- V1s: σ_d × 0.5 and × 2.
- V2s: ±5 % bound.
- V4u: magnitude data with the uncorrected V0 likelihood.
- V4s: Rician mean at the temporal σ (includes physiological variance, so an upper bracket).
- Baseline SNR (S0/σ_th per scan) against the A1−A2 cortical difference: Spearman and paired listing.

Head position and motion metadata are not available in the prep outputs, so they are not analysed. This is stated,
not imputed.

**Synthetic controls** (internal estimator validation only; same dictionary, no new MC):
- **Inputs.**
  - Every supported geometry's own three-shell dictionary signal at k_io ∈ {60, 65, 70} s⁻¹, R = 10 replicates,
    seed 20261214.
  - Noise reproduces the variant's assumptions: per-direction thermal σ (cohort median), shell means over the arm's
    n_dir, and the baseline average error ε ~ N(0, σ_temp²/n_b0) applied as m/(1 + ε).
  - The magnitude family takes the mean over n_dir directions of |S + complex noise|.
  - Each variant is fitted to data generated with its own family. V0 is also run at the temporal-σ upper bracket.
- **Region-level metrics** (decision metrics).
  - A synthetic region is 1,024 voxels drawn uniformly with replacement from the dictionary, each voxel and state
    with an independent replicate. Its value is the median voxel posterior mean.
  - 400 regions per metric.
  - Up: the same draw at 60 then 70. Down: 70 then 60, an independent realization (mirror-symmetric in expectation,
    so asymmetry flags an error).
  - Recovery = mean of the up and down correct-sign fractions; slope = median step / 10.
  - Constant-rate false gaps: |Δ median| > the RDR margin (A1 2.34, A2 2.86 s⁻¹) between two independent uniform
    draws (random), and between a low-v_i-half draw and a high-v_i-half draw (geometry shift). Both at a randomly
    chosen common rate.
  - Half steps 60→65 and 65→70 are descriptive.
- **Voxel-level metrics** (descriptive): per-geometry correct sign, median step, |ΔK| > margin across geometry and
  noise-only, and the Spearman correlation of K with v_i at fixed rate.
- **CSF mixtures:** (1 − f)·S + f·S_free-water at f ∈ {0, 0.05, 0.10, 0.20}, V0. Reported: bias against f = 0
  (voxel and dictionary-wide median), false-gap fraction, and recovery.

## 7. Decision criteria

### Stage A gate (`gate/stage_A_gate.json`, written by the verifier)

**STOP-T, technical** (halt; report; no Stage B). Any of:
- any integrity failure: replay tolerance, CSV coverage or mismatch, 76/91 not reproduced, an unexpected
  shell-count deviation, a missing or extra job, a non-finite value, a voxel-identity or region-label mismatch, a
  provenance or input-hash mismatch, a trust-floor call, a candidate count ≠ 74,613, an RDR §2 table mismatch, or an
  attribution reconstruction or closure failure;
- **sampling**: at the 4,096 prefix, max over the 28 first-visit cortical scan-arms of |median − full| > 1.0 s⁻¹, or
  the prefix opposite count differing from full by more than 5 pairs;
- **full-mask validation**, failing if any of:
  - median |Δ_prefix − Δ_full| over all full-mask comparisons > 0.10 s⁻¹;
  - for `hiB_add±0.001`, the number of first visits with the proxy-direction sign differing by more than 1 between
    prefix and full in either arm;
  - the post-intervention opposite counts differing by more than 5;
- projected Stage B wall time (from measured Stage A rates) above the 8 h cap.

**STOP-S, scientific redirect** (halt for a PI ruling):
- **Trigger:** any uniform Stage A intervention leaves ≤ 45/91 A1/A2 cortical opposite pairs. Full-mask counts are
  used for `hiB_add±0.001`, prefix counts for the others.
- **Basis:** this is RDR §6 row 1, where a reproducible calibration explanation would redirect the project. 45/91 is
  "fewer than half of the pairs opposite" (agent-proposed threshold).

**CONTINUE**: otherwise. In particular the gate continues whatever the mechanism classification is.

**Mechanism classification** (recorded; never a stop):
- M1, full masks: `hiB_add+0.001` raises the A1 cortical median and lowers A2 in ≥ 12/14 first visits each, and
  `hiB_add−0.001` does the reverse in ≥ 12/14 each.
- M2, 4,096 prefix: in ≥ 5/6 bin schemes, for both arms and both signs, the geometry share (P + π) has the sign of
  the total change and |μ| < |P + π| in ≥ 12/14 scans. This is the proxy's pattern (A1 between +1.44 vs within −0.11;
  A2 −0.60 vs −0.11).
- M3 (descriptive): the sign of the between-band term is stable across schemes in ≥ 12/14.
- Outcome: SURVIVES = M1 and M2; SIGN_ONLY = M1 only; FAILS = not M1. FAILS or SIGN_ONLY records RDR line 170
  "retract that mechanism" for the proxy explanation.

Mechanism failure is **not** failure of the broader question: whether calibration, estimation or nuisance attribution
explains the human inversion. That is Steps 3–4, so Stage B still runs, with every control.

### Stage B (reported; the study stops for review and briefing after Stage B either way, line 369)

- **Step 3 attribution unstable** if either:
  - the cortical cross-arm-reference opposite count varies by more than 15 pairs across the 6 schemes × 3 cutoffs × 2
    treatments; or
  - the primary median unsupported mass exceeds 10 %.

  Unstable feeds "retract that mechanism" (line 170).
- **Step 4, per Class 1 variant**, compared with V0:
  - *removes the inversion*: first-visit cortical opposite ≤ 45/91;
  - *improves known-change recovery*: region-level recovery gain ≥ 0.05 in both arms. If V0 recovery is already
    ≥ 0.95 (ceiling), the slope must instead rise by ≥ 25 % in both arms, without recovery dropping by more than 0.01;
  - *no increase in fixed-rate errors*: region-level max(random, geometry-shift) false-gap rate is at most 0.01 above
    V0 in both arms.
- **Line-170 branch 1** ("pursue that processing change first") is flagged only when one Class 1 variant meets all
  three. It is a recommendation to the PI, not an adoption.
- **Acquisition comparison** (line 170, "keep only if independent rate-step and nuisance controls still justify it"):
  justified for an estimator if region-level recovery ≥ 0.80 in both arms and the geometry-shift false-gap rate is
  ≤ 0.05 in both arms. These levels are taken from the RDR's own gate convention (line 321: 80 % correct, ≤ 5 % false
  per null). Agent-proposed.
- **Erosion** is interpretable (Class 1) for a region and level only if median retention is ≥ 25 %. Cortex at depth 1
  keeps about 4–7 % in the smoke, so it is Class 2 there.
- **Human-data comparisons** use leave-one-person-out ranges of the opposite count (each person removed, 78 pairs).
  No variant is selected by agreement.

## 8. Caps, resources and projected cost

| Item | Value |
|---|---|
| Wall time | Stage A ≤ 4.5 h (projected ≈ 3.2 h), Stage B ≤ 8 h (projected ≈ 4.5 h), enforced by the runner between jobs |
| Processes | 1 (RAM 15.4 GB total, ~5.5 GB available; measured peak 3.1 GB) |
| Threads | torch 8 |
| Raw disk | ≤ 8 GB (projected ≈ 3 GB; free ≈ 24 GB); the runner stops when exceeded or when free disk drops below 3 GB |
| Retries | 0. An existing output is reused only when its provenance (config, code, library, inputs) matches; otherwise the run stops |

| Stage A job | n | Measured / projected |
|---|---:|---|
| noise | 21 | 10–15 s each → 4 min |
| replay (full) | 42 | 82 s (sub-003, 83 k voxels) → 57 min |
| perturb (4,096, 7 states, attribution) | 28 | 87 s → 41 min |
| validate (full cortex, 7 states) | 4 | ≈ 5.5 min → 22 min |
| fullmask (full cortex, 3 states) | 24 | ≈ 2.6 min → 62 min |
| controlsA | 1 | ≈ 3 min |

| Stage B job | n | Projected |
|---|---:|---|
| perturb_cortex (4,096, 11 states, attribution) | 28 | ≈ 2.3 min → 64 min |
| perturb_controls (~5.7 k voxels, 17 states) | 28 | ≈ 1.6 min → 45 min |
| perturb_repeat (~9.8 k voxels, 17 states) | 14 | ≈ 2.6 min → 36 min |
| step3 | 14 | 59 s → 14 min |
| variants | 42 | ≈ 96 s → 67 min |
| controlsB | 1 | ≈ 35 min |
| erosion | 21 | 2 min |

The Stage A gate recomputes the Stage B projection from measured Stage A rates (STOP-T if it exceeds the cap).

## 9. Changes from v1 (6150cfd) and why

| v1 | v2 | Reason |
|---|---|---|
| Six coarse v_i bands (0.1 wide) | RDR §3 bins 0.02 / 0.01 / 0.04 with half offsets; occupancy, drift, overlap, unsupported mass | v1 contradicted line 151 |
| Shapley over (bands, rates, voxel weights) | P / π / μ Shapley on the regional median, plus a separate aggregation effect and median-of-voxel Shapley | Separates between-band, within-band, conditional-rate and median effects as requested |
| Config "full masks", prereg "4096" | Voxel set stated per quantity (§2); decisive responses on full masks | Resolve the discrepancy |
| One-pass steps 1–4 | Stage A, then a verified gate, then Stage B | Reviewer request; stop early on a technical or redirect result |
| σ from `estimate_noise_sigma` on the averaged-b0 background | Successive-b0-difference thermal σ from the per-direction source | The real-part background is 94 % zeros |
| σ_d grid {0.005, 0.010} set a priori | σ_d from A8 residual RMS minus thermal; ×0.5 and ×2 stress | Calibration-derived, not arbitrary |
| a_bounds (0.95, 1.05) | 1 ± 3 SE of the averaged b0 (≈ ±2.9 %); ±5 % as Class 2 | Calibration-derived |
| Rician mean applied to the direction average, unquantified | Rician-mean likelihood with a quantified averaging bound; V4 class decided by the bound | Reviewer: nonlinearity of magnitude averaging |
| Controls: σ_m Gaussian noise, voxel level | Variant-matched noise, both directions, region-level medians, geometry-shift nulls | Controls must reproduce each variant's assumptions and the endpoint's aggregation |
| Verifier mostly re-reads summaries | Independent recomputation, nonzero exit on any failure, input re-hashing, 11 tamper tests | Reviewer request |
| Full geometry freezing at the A8 node level labelled the adverse control | A8 own-weights = the A8-weight check; prior-marginal freezing = the adverse control | Matches RDR §2 / §6 row 2 |

**Pre-launch calibration disclosed.** The sampling tolerance was first proposed as 0.25 s⁻¹. Before launch, the
stored full-mask fits (which equal the replay to 1e-12; no endpoint involved) showed the 4,096-prefix cortical median
within 0.69 s⁻¹ of full (median 0.13), and the opposite count at 79 versus 76.
- Voxel SD ≈ 15–18 s⁻¹, so the sampling SE is ≈ 0.3 s⁻¹ and 0.25 was miscalibrated.
- The design was changed so that the decisive `hiB_add±0.001` responses are fitted on full masks for all 14.
- The prefix tolerance was set to 1.0 s⁻¹ (below half the A1 margin) and ±5 pairs.
- The 1,024 prefix (max 1.23, 71 pairs) would fail; that is reported.

## Deviation log

(empty; deviations after approval go to `DEVIATIONS.md` with a timestamp and reason)
