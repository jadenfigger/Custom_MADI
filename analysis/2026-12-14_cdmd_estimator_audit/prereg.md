# Preregistration · CDMD voxel-level estimator audit (RDR §4.1 steps 1–4) · 2026-12-14

**Authority.** `research_decision_record.md:357-369` (PI rulings 2026-12-14, item 4), applying the §4.1 text at
`research_decision_record.md:158-170`. Steps 5 (prediction) and later sections are **not** authorized.

**Hard cap** (`research_decision_record.md:367-368`). Local compute only. Zero new Monte Carlo simulations. Zero reads
or fitting of ds008771. Read-only access to `data/subjects/cdmd/` (narrow exception, line 362). No width, mask or
prior chosen by maximizing human agreement. The 0.015 trust floor stays **off** in every fit. Stop for review and
briefing after step 4 (line 369).

**Launch class:** pause-for-approval. Steps 1–2 are fully specified by the RDR. Steps 3–4 need specifications the
agent chose (§5 below). Nothing beyond the smoke test runs until the PI replies `approved, run`.

## 1. Fixed inputs

| Item | Value |
|---|---|
| Library | `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` (SHA-256 in `raw/step1/*/library_sha256.txt`) |
| Stored fits replayed | `analysis/cdmd_cohort/finegrid/fits/<sub>_<ses>_<arm>.npz` from `finegrid/fit_gm_cohort.py` |
| Estimator | quadrature prior, v_i 0.40–0.99, no free water, Gaussian likelihood σ_m = 0.010934, fixed S0 (arm's averaged b=0), no trust floor |
| Scans | 14 first visits (sub-001…014 ses-01, part-real) + 7 repeats (sub-001…007 ses-02) |
| Arms | primary A1_D19, A2_D49; A8_all only in step 3 |
| Regions | cortical_GM (primary); caudate, putamen, cerebellar_cortex (controls; all four patterns already known, line 162). Hippocampus is not in the ruling and is excluded |
| Endpoint | median over region voxels of the voxelwise posterior mean k_io (s⁻¹) |

## 2. Step 1 · Replay (frozen)

- **Voxel order.** Deterministic, no RNG: for each scan and region, 16 strata (left/right × posterior/anterior median
  split × 4 z-quantile slabs). Within a stratum voxels are taken in base-2 radical-inverse order of their RAS flat-index
  rank, and strata are interleaved round-robin. The same `ras_idx` is used for every arm of a scan. Prefixes are nested:
  pilot = first 256, then 1024, 4096, then the full mask.
- **Replay tolerance (pass/fail per sample).** max |Δk_io| ≤ 1e-6 s⁻¹, max |Δv_i| ≤ 1e-9, ρ and V relative ≤ 1e-9.
  Full-mask first-visit regional medians must match `analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv`
  within 6e-5 s⁻¹ (the rounding tolerance used by `analysis/astra_campaign/reports/check_ordering.py`).
- **Recorded.** fit_triples (shell order), volumes averaged per shell and baseline (madi-prep sidecars), b=0 count,
  dropped volumes, mask voxel counts, wall time and peak memory.
- **Outputs.** A1-vs-A2 first-visit opposite pairs per region; cortical repeat statistics (RDR §1 conventions: s_w,
  mean shift, margin, repeat and crossed opposite pairs) **with and without sub-002 ses-02** (60 instead of 64
  directions at b6000, `analysis/cdmd_cohort/outputs/shell_deviations.csv`).
- **Failure branch.** If the replay misses tolerance, stop: steps 2–4 do not run, and the mismatch is reported.

## 3. Step 2 · Perturb and reaggregate (frozen)

Interventions on m = S/S0 per voxel, refitted with the frozen estimator: each shell separately ±0.001 additive and
±1 % fractional; shared baseline ±1 % (S0 × (1 ± 0.01)); all-shell additive ±0.001. **Agent choice:** the RDR gives
no size for the all-shell offset; ±0.001 matches the per-shell additive step. Report the **signed change in each
regional median** (perturbed median − reference median, s⁻¹) per scan, never a median of derivatives (line 163), plus
the A1-vs-A2 first-visit opposite-pair count under each intervention.

**Voxel set (agent choice, see §6).** The nested 4096-voxel prefix per region (all voxels where a region has fewer).
Changes are paired on identical voxels. Step 1 reports how far the 4096 sample median sits from the full-mask median.

## 4. Decision branches (RDR line 170, unchanged)

- Recalibration or masking removes the A1/A2 inversion **and** improves known-change recovery **without** increasing
  fixed-rate errors → pursue that processing change first.
- Packing-band attribution unstable, or voxel results disagree with the regional proxy → retract that mechanism.
- Keep the acquisition comparison only if independent rate-step and nuisance controls still justify it.
- A biological explanation stays open even if an estimator mechanism reproduces.

No branch is decided by human agreement alone. Every variant reports all-pair counts and the positive-step and
constant-rate control results side by side.

## 5. Steps 3–4 · Specifications proposed by the agent (need PI approval)

**Step 2 decomposition (line 163).** Packing bands = v_i bands with edges 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.99.
Voxel estimate E[k] = Σ_b p_b μ_b (band mass × conditional mean rate). Components: band masses p_b, conditional rates
μ_b, and the median's voxel weights (which voxels set the regional median). Shapley allocation: average over all
3! = 6 update orders, from the reference to the intervened state and from A1 to A2.

**Step 3 · Nuisance attribution (line 164).**
- Cross-arm reference: for each test pair among the 14 first visits, build the reference conditional k-distribution
  per (region, v_i band) from the other 12 participants. The two people in the pair and all their visits are
  excluded. A1 and A2 posteriors get equal weight. Each voxel keeps its own arm's p_b, and μ_b comes from the reference.
- Support: a band is unsupported if it holds < 1 % of the reference's training posterior mass. Report overlap
  (Σ_b min(p_b^A1, p_b^A2)) and the mass placed in unsupported bands.
- A8 weights: E_arm = Σ_b p_b^A8 μ_b^arm for arm ∈ {A1, A2}. Full geometry freezing at the (ρ, V)-node level, with
  A8 node weights and each arm's node-conditional rates, is reported only as the adverse control of RDR §2.
- Voxels: 4096-prefix per region, first visits only. Pairwise reference is diagnostic only (not a deployable score).

**Step 4 · One factor at a time from the saved baseline (line 165).** Each variant changes one thing.
1. *Thermal plus discrepancy:* per-shell variance σ_th²/(S0² n_dir) + σ_d², plus the shared-baseline covariance
   m_i m_j σ_th²/(S0² n_b0) across shells. σ_th per scan comes from `fit_data.estimate_noise_sigma` on the averaged
   b=0 background. Fixed σ_d grid {0.005, 0.010} is set a priori, every value reported, none selected.
2. *Bounded baseline:* `madi.fitters.bayes_fit(fit_s0=True, a_bounds=(0.95, 1.05), s0_posterior="fixed_sigma")`.
3. *Bretthorst:* `bayes_fit(fit_s0=True, s0_posterior="bretthorst")` with its default residual floor 1e-3.
4. *Real versus magnitude:* the same 14 first visits with the magnitude arms. Shell means are modelled as the mean of
   n_dir Rician magnitudes at the library signal (σ from background), applied to the direction-averaged signal. This
   approximation is stated, not hidden.
5. *Mask erosion and partial volume:* 1- and 2-voxel 3D erosion of each region in the stored full-mask fits
   (reaggregation only, no refit). The CSF check injects free water at f ∈ {0.05, 0.10, 0.20} into dictionary entries
   (known mixtures, no MC).
6. *Baseline SNR, head position, motion:* paired plots and leave-one-person-out only where prep metadata hold them.
   No regression (14 people).
- **Controls paired with every variant (no new MC):** original dictionary entries as inputs. The constant-rate set is
  k_io ∈ {60, 65, 70} s⁻¹ across all supported (ρ, V) in the cortical packing range. The positive step is 60 → 70 s⁻¹
  at matched geometry. Gaussian noise at σ_m uses 20 replicates with seed 20261214. Report the fraction of correct
  step signs and of false gaps beyond the margin per variant.

## 6. Smoke test and cost projection

`smoke_output.txt`: sub-001 ses-01 A1_D19, cortex, 256 voxels. Replay error 1.4e-14 s⁻¹. Fit 0.5 s (≈2 ms per
voxel per fit), load 1.2 s, peak memory 0.89 GB. Step 2 smoke: 17 fits in 11.7 s.

| Step | Voxels | Projected wall (CPU, serial) |
|---|---|---|
| 1 pilot + nested 1024/4096 | ≤ ~10.5 k per job × 42 jobs | ≈ 15 min |
| 1 full masks | ~76 k per job × 42 jobs | ≈ 1.8 h |
| 2 at 4096 prefix | ~10.5 k × 17 fits × 42 jobs | ≈ 4.2 h |
| 2 at full masks (alternative) | ~76 k × 17 × 42 | ≈ 29 h |
| 3 | 4096 prefix, 14 scans × A1/A2/A8 | < 1 h |
| 4 | variants × 28 jobs at 4096 + dictionary controls | ≈ 3–6 h |

## Deviation log

(empty; deviations after locking go to `DEVIATIONS.md`)
