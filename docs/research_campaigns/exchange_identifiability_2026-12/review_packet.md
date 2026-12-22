# Common review packet · exchange identifiability design review · December 2026

**Prepared:** 2026-12-16 on branch `research/exchange-identifiability-2026-12`, base commit `3f7b119`.
**Object under review:** three proposed exploratory experiments, transcribed verbatim in §7 from
`docs/MADI_research_prompts_2026-12-16.md` at commit `1fcfdbd`.
**Status:** nothing described in §7 has been executed. This packet records no ruling, launches nothing and
authorizes nothing. It is the same for all six reviewers.

Paths are repo-relative. Numbers below are copied from the cited files with line numbers; re-derive any number
you rely on from the cited source before using it in your report.

---

## 0. How to read this packet

**What is included.** The scientific problem (§1), the mathematical objects the experiments use (§2), the
acquisition and simulation details (§3), findings already on record (§4), known limits of that evidence (§5),
the constraints any experiment must respect (§6), the three proposals verbatim (§7), and an index of prior
investigations (§8).

**What is withheld, and why.** The source document also contains (a) an instruction about the decision record
that the PI has since resolved (ruling of 2026-12-16, `research_decision_record.md:393-400`); (b) a table giving
the proposer's own view of what earlier work leaves open; and (c) a section mapping possible outcomes of the
experiments to future funding choices. Items (b) and (c) are withheld to limit anchoring. Every cited prior
investigation in (b) is listed neutrally in §8. Do not open the source document until your report is written;
see your prompt for the exact rule.

**Order carries no meaning.** The experiments are listed in source order with neutral labels **E-COH**, **E-RES**
and **E-WIN** for traceability. Each reviewer prompt assigns a different reading order. Nothing in this packet
ranks them, prefers one explanation of the human observation, or predicts any outcome.

**Evidence tiers used by this project** (from `AGENTS.md`, cite in this order): executed outputs on disk →
accepted decisions and preregistrations → agent proposals (dossiers, `status: proposed` entries) → working notes
and exploratory sandboxes (`analysis/reconciliation/working_notes/`, `analysis/sandbox/**`), which are
un-audited and hypothesis-generating only (Class 2). Historical archives listed in `AGENTS.md`
(e.g. `analysis/independent_review_2026_12_06/`, `analysis/post_abstract_strategy/`) are not active plans, but
their saved outputs can still be cited as evidence with that caveat.

---

## 1. The scientific problem

**Long-term question as stated in the source document:**

> Which property of exchange can an MRI experiment distinguish from changes in tissue composition, over which time windows, and what independent observation would show that the interpretation is wrong?

**Setting.** MADI estimates an apparent outward water-exchange rate $k_{io}$ (s⁻¹) by comparing normalized,
direction-averaged pulsed-gradient spin-echo (PGSE) signals with a dictionary of Monte Carlo signals simulated
in packed, permeable cells, and reporting a posterior mean over the dictionary (§2). The project's human target
is a between-person comparison: does the fitted rate order people consistently?

**The observation that motivates the review** (`research_decision_record.md:46-57`). In the MGH Connectome
Diffusion Microstructure Dataset (CDMD), 14 participants, 7 with a same-day repeat after repositioning, two
three-shell single-diffusion-time fits of the same people (arm A1 at Δ = 19 ms, arm A2 at Δ = 49 ms; §3) give:

| Cortical comparison | Opposite order | Spearman $r_s$ |
|---|---:|---:|
| A1 versus A2, first visits | 76/91 | −0.824 |
| A1 first versus A1 repeat | 1/21 | +0.964 |
| A2 first versus A2 repeat | 1/21 | +0.964 |
| A1 first versus A2 repeat | 20/21 | −0.964 |
| A2 first versus A1 repeat | 20/21 | −0.964 |

Each arm repeats well; the two arms order the same people almost oppositely. The record states plainly that
neither fit establishes the true order (`research_decision_record.md:9`).

**Explanations the record keeps open.** The accepted record lists, without ranking: stable anatomy, tissue
mixtures, subject-specific acquisition effects and the fitting rule (`research_decision_record.md:56`);
redistribution of posterior mass across geometries (accepted entry, `research_decision_record.md:388`);
and the possibility that different windows measure genuinely different mixtures (`research_decision_record.md:259`).
The accepted entry also says what is **not** established: which human ordering is biologically correct,
whether one rate applies across windows, whether missing tissue physics causes the inversion, and estimator
adequacy (`research_decision_record.md:388`). Reviewers may add explanations not on this list.

---

## 2. Definitions and mathematics

### 2.1 Measured signal

For one voxel and one arm, $y_j = \bar S_j / S_0$ is the direction-averaged signal of shell $j$ divided by a fixed
baseline $S_0$, the mean of the arm's averaged $b=0$ volumes (50 volumes in the retrospective fits;
`research_decision_record.md:44`). The human fits use phase-corrected **real** reconstructions
(`research_decision_record.md:20`). Dividing every shell by the same $S_0$ introduces a shared multiplicative
error across shells of a visit.

### 2.2 Dictionary

Each cellular candidate $c$ has a nominal cell density $\rho$ (cells/µL), nominal cell volume $V$ (pL), rate label
$k$ (s⁻¹) and intracellular volume fraction $v_i = 10^{-6}\rho V$ (`research_decision_record.md:141`).
Its stored signal vector $S_c$ has 20 columns: two $(\delta,\Delta)$ pairs, (8, 19) ms and (8, 49) ms, times ten
$b$ values {0, 1500, 2300, 2400, 3450, 4250, 4750, 6000, 6750, 9850} s/mm² (library arrays `pair_deltas`,
`pair_Deltas`, `b_values`). A free-water atom exists but is excluded from the fits used here.

| Library | File | Supported geometries | Rates per geometry | Notes |
|---|---|---:|---:|---|
| Original | `data/libraries/madi_cdmd_d8_D19-49.npz` | 369 | 51 | Monte Carlo entries |
| Refined | `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` | 1,463 | 51 | Interpolated from the original (see §3.2) |

"Supported" means $0.40 \le v_i \le 0.99$. Rate labels are 0–30 s⁻¹ in steps of 1 and 35–130 s⁻¹ in steps of 5.
In the original grid every geometry has a distinct realized $v_i$ (`research_decision_record.md:143`).

**Prior.** Candidates carry stored quadrature weights $q_c$ (array `weights`). The build metadata states
`weight_expression = rho * V * dlogrho * dlogV * dkio`, with $\rho$ and $V$ on log-spaced grids and $k$ piecewise
linear. Reviewers concerned with prior effects should verify how `madi.fitters.prepare_bayes_candidates` uses
these weights and how they were set for the refined grid.

### 2.3 The rate label

The library label is MADI I Eq. 5 (`madi/walker_gpu.py:50-52`):

$$
k_{io} = p_p \sqrt{\frac{D_0}{6\,t_s}}\;\langle A/V\rangle \times 1000\ \text{(s}^{-1}\text{)},
$$

where $p_p$ is the per-encounter membrane transmission probability, $D_0 = 3$ µm²/ms, $t_s = 1$ µs is the walker
time step, and $\langle A/V\rangle$ is an untrimmed ensemble mean surface-to-volume ratio from a separate geometry
reference (`docs/deviations_from_paper.md:74-100`). The library metadata records that the label is not the inverse
mean intracellular residence time (`residence_time_measurement`: "SI §S.IV states k_io != 1/<tau_i>").

The record's two-pool interpretation (`research_decision_record.md:22-28`): in a stationary, well-mixed two-pool
model with detailed balance, $\tau_i = 1/k_{io}$ and $t_{ex} = 1/(k_{io}+k_{oi}) = (1-f_i)/k_{io}$, with the stated
caveats that signal, geometric and relaxation-weighted fractions differ, and that the label does not identify
permeability, active transport or the filter-exchange apparent recovery rate (AXR). One executed check measured a
flux-to-label ratio near 1.382 in a permeable sphere lattice and calls it geometry- and implementation-specific
(findings index 094, `docs/MADI_findings_index.md:2246`).

### 2.4 Estimator V0

V0 is the reference estimator of the CDMD estimator audit v2
(`analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md:38`; code `src/core.py`, functions `gaussian_loglik` and `fit`). For the arm's shell
columns $J$:

$$
w_c(y) \propto q_c \exp\!\Big(-\frac{\lVert y_J - S_{c,J}\rVert^2}{2\sigma_m^2}\Big),\qquad
K(y) = \sum_c w_c(y)\,k_c ,
$$

with $\sigma_m = 0.010934$, fixed $S_0$, support $0.40 \le v_i \le 0.99$, no free water and the 0.015 trust floor off.
$\sigma_m$ is a working discrepancy width; the record states it is not a calibrated measurement standard error
(`research_decision_record.md:120`). Geometry-level quantities used in the audit: $p(g\mid y)$, the posterior mass
of geometry $g$, and $\mu_g = E[k\mid g,y]$.

### 2.5 Regional endpoint and repeatability metrics

The human endpoint is the **median over cortical gray-matter voxels of the voxelwise posterior mean** $K$
(`research_decision_record.md:20`). For each arm, with $d_i$ = repeat minus first visit for the 7 repeated people
(`research_decision_record.md:58`):

$$
s_w=\sqrt{\textstyle\sum_i d_i^2/(2n)},\qquad s_b=\text{SD of the 14 first visits},\qquad
m = 1.96\sqrt2\,s_w,\qquad R=s_b/s_w .
$$

The record notes $m$ is a descriptive screening margin, not a calibrated decision guarantee, and $R$ is not an
intraclass correlation. Values on record (`research_decision_record.md:60-66`, s⁻¹ except $R$):

| Arm | First-visit median | $s_b$ | Mean visit shift | $s_w$ | $R$ | $m$ |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 59.83 | 2.34 | +0.83 | 0.84 | 2.77 | 2.34 |
| A2 | 62.32 | 2.59 | −1.28 | 1.03 | 2.52 | 2.86 |

### 2.6 Local response and decompositions on record

From `research_decision_record.md:110-155`. For a fixed prior and support, with $L$ the likelihood or weight
function,

$$
\partial_{y_j}K = \operatorname{Cov}\!\big(k,\ \partial_{y_j}\log L \mid y\big),
$$

which for the Gaussian V0 likelihood with independent errors is $\operatorname{Cov}(k, S_j\mid y)/\sigma_j^2$.
For two cases $i,j$ with $\bar{\ }$ the two-case average and $\Delta$ their difference,

$$
K_i-K_j=\sum_g\bar p(g)\,\Delta\mu(g)+\sum_g\Delta p(g)\,\bar\mu(g).
$$

With packing bins $B$, total covariance splits the local response into rate change within geometry, geometry
change within a packing band, and shifts across bands (`research_decision_record.md:149-153`). The record notes
the split is exact for chosen bins and that its physical interpretation is approximate.

### 2.7 Quantities named by the proposals that have prior implementations

- **Block excess and minimax excess** (used by E-RES step 3b). In `analysis/independent_review_2026_12_06/audit.py:99-139`
  (`within()`), for nine shells (five at Δ = 19 ms, four at Δ = 49 ms) and candidate $c$:
  $q_c = \sum_{j\in 19}((S_{cj}-y_j)/\sigma_m)^2$, $r_c$ likewise over the 49 ms shells, $u_c = q_c-\min q$,
  $v_c = r_c-\min r$, and minimax excess $\min_c \max(u_c, v_c)$. A covariance-weighted proxy version uses
  per-block Cholesky factors of a subject noise covariance. Output: `analysis/independent_review_2026_12_06/within.csv`.
- **Survival, hazard and window average** (used by E-WIN step 1) are defined only in the proposal text (§7).

---

## 3. Acquisition and simulation details

### 3.1 CDMD acquisition used in the fits

From `research_decision_record.md:30-44`. Pulse duration δ = 8 ms, echo time 77 ms. Shell entries are $b$ in s/mm²
with the number of diffusion-weighted volumes averaged per shell in parentheses.

| Arm | Δ = 19 ms | Δ = 49 ms | Nominal DWIs |
|---|---|---|---:|
| A1 | 2400 (64), 4750 (64), 6000 (64) | — | 192 |
| A2 | — | 2300 (32), 4250 (64), 6750 (64) | 160 |
| A3 | 2400 (64), 6000 (64) | 4250 (64) | 192 |
| A4 | 4750 (64) | 2300 (32), 6750 (64) | 160 |
| A6 | 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64) | — | 288 |
| A7 | — | 2300 (32), 4250 (64), 6750 (64), 9850 (64) | 224 |
| A8 | all five A6 shells | all four A7 shells | 512 |

- The full acquisition had 16 diffusion-weighted shells; the dictionaries cover only those listed.
- Baseline: 50 averaged $b=0$ volumes, reused across arms. Recorded exception: sub-002 second scan, 60 volumes at
  $b=6000$ (`analysis/cdmd_cohort/outputs/shell_deviations.csv`).
- A1 and A2 differ in timing, $b$ values and volume count; neither is a subset of the other
  (`research_decision_record.md:44`).
- The dictionaries store a Cartesian product of both separations with all ten $b$ values, so A1 shell lists at
  49 ms and A2 shell lists at 19 ms exist numerically; the record flags that 6750 at 19 ms would need about
  307.6 mT/m on a 300 mT/m platform and treats such cells as numerical only (`research_decision_record.md:188`).
- Planning TR 3.8 s (Huang descriptor), with a 4.0 s value in another record (`research_decision_record.md:186`).

### 3.2 Simulation library

From the library `build_metadata_json` (both files) and `docs/MADI_findings_index.md` entry 001:

- Contracted Poisson–Voronoi cells, finite rectangular gradient lobes, $D_0 = 3$ µm²/ms, walker step 1 µs,
  128 ms walks. Each cellular entry averages 40 ensembles of 50,000 walkers.
- **Common random numbers:** walk and geometry seeds depend on the ensemble index and are shared across
  $\rho$, $V$ and $k$. Differences between neighbouring entries therefore share Monte Carlo noise; holding out
  entries does not give independent truth (`research_decision_record.md:217`).
- **$b$ interpolation:** the columns at 2300, 2400, 3450, 4250, 4750, 6750 and 9850 s/mm² were interpolated in $b$
  (PCHIP on log signal) from a dense universal bank's 500-s/mm² grid; 3,617 entry-pair fits fell back to linear.
- **Refined grid:** per-rate Clough–Tocher interpolation of log signal in $(\log V, \log(1-v_i))$ with thin-plate
  RBF outside the hull; 55,845 interpolated entries, 1,173 of them RBF. It is a deterministic function of the
  original grid, not an independent simulation.
- Between-ensemble signal variance is recorded in the source build but not carried into these two protocol files.

---

## 4. Established findings on record

Each line names its source and tier. Numbers are as recorded; this packet adds no interpretation.

**Human data (accepted decision record, retrospective development evidence).**
- Repeat-margin screen: of pairs where both arms' gaps exceed their own margins, 27/27 reverse; 64 of 91 pairs
  are excluded by that screen (`research_decision_record.md:68-77`).
- Variations: original grid 76/91; A6 versus A7 70/91; cortical mean instead of median 65/91. A1–A2 correlation
  −0.820 caudate, −0.160 putamen, −0.235 cerebellar cortex. Magnitude reconstructions −0.851 in the same 14 and
  −0.308 in 12 additional people, without a dedicated noise-floor correction (`research_decision_record.md:79`).

**Noiseless dictionary checks (accepted record, estimator checks only).**
- Eight geometries near 1 pL at a common label of 60 s⁻¹: ordinary posterior 11/28 pairs opposite between arms;
  two fixed-geometry-weight variants 0/28 opposite with median false gaps 10.49–22.92 s⁻¹, ordered inversely to
  packing (`research_decision_record.md:83-94`).
- Rate step at fixed geometry over all 369 original geometries: for 60 → 70 s⁻¹, 301/369 positive (median
  +1.25) in A1 and 344/369 (median +1.84) in A2; 68 A1 and 25 A2 responses ran backwards
  (`research_decision_record.md:96-104`). Generation and fitting use the same Monte Carlo signals.

**Regional-median proxy (accepted record).** Fitting regional median signals rather than summarizing voxel fits,
the local response to +0.001 at the highest shell has opposite sign between arms (A1 at 6000: +1.332; A2 at 6750:
−0.704 s⁻¹ per 0.001, first-visit medians), with the between-geometry term switching sign
(`research_decision_record.md:118-127`). The two-term identity gave 81/91 opposite with the full proxy and 11/91
with only the first term on the refined grid (`research_decision_record.md:135`). Width sensitivity: 79–81/91 for
widths 0.005–0.020, 62/91 (refined) and 41/91 (original) at 0.001 (`research_decision_record.md:137`).

**CDMD estimator audit v2 (executed outputs; accepted entry `research_decision_record.md:382-391`).**
Verifier output: `analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt`.
- Voxel-level V0 on the cortical nested sample: 79/91 first-visit opposite, Spearman −0.868 (line 795).
  Variants V1 thermal + discrepancy 74/91, V2 bounded baseline 78/91, V3 Bretthorst 62/91 (lines 795-825;
  accepted entry line 389). None met the preregistered joint rule.
- Cross-arm packing-band attribution: 17/91 opposite at the primary setting, 0–79/91 across the frozen grid of
  bins, support cutoffs and treatments; marked UNSTABLE (line 711; section lines 525-711). The accepted entry
  retracts the claim that this attribution robustly explains the inversion and keeps the local geometry-mediated
  high-$b$ response.
- Internal dictionary controls (lines 713-776): the RDR §2 rate-step table reproduces exactly. For V0 at the
  region level, 60 ↔ 70 steps are recovered in both arms with slopes 0.262/0.264 (A1) and 0.068/0.070 (A2); a
  fixed-rate shift in $v_i$ produces false gaps in 0.998 of A1 cases versus 0.000 of A2 cases; at the voxel level
  step direction is correct in 0.660–0.733 of cases (lines 722-729). These controls generate and fit from the
  same bank.
- A separate recomputation cited by the accepted entry gives V3 an A1 fixed-rate geometry false-gap fraction of
  0.295 against a 0.05 limit (`research_decision_record.md:389`). Reviewers should note that the verifier and
  the recomputation are different calculations.
- V4 (magnitude, Rician) is invalid as computed and Class 2 only (16 non-finite integrity failures, lines 778-793).

**Earlier executed studies relevant to the proposals** (see §8 for paths).
- Index 022: with geometry fixed to the nine-shell fit, single-time rate estimates agreed within about 0.5–2%; a
  short-time rate excess reappeared when fitting data generated by the bank itself
  (`analysis/two_delta_hypotheses/FINDINGS.md:29`).
- Index 025 and 047: held-out timing errors depend on conditioning; within CDMD a shared near-best cortical
  candidate exists by the minimax-excess criterion (median 0.86, maximum 2.46 across 14 cortical means;
  `docs/MADI_findings_index.md:1156-1160`, source `analysis/independent_review_2026_12_06/within.csv`).
- Index 062–067, 093: impermeable or soma-free substrates can receive positive fitted rates; identical target
  signals fitted with different separation pairs moved apparent rate from 45 to 24 s⁻¹ (067, `docs/MADI_findings_index.md:1627-1630`).
- Study A (sealed tubes, idealized filter-exchange observations): a joint rank-and-time test rejected a shared
  recovery time far more often than separate curve fits (Δ = 0.722), exposing multiple spatial modes; the report
  states it says nothing about clinical sequences or tissue
  (`analysis/astra_campaign/A_shared_clock/reports/final.md:1-12`).

---

## 5. Limits of the evidence

- **Retrospective and small.** 14 people, 7 repeats, a selected repeat subset; pair statistics reuse people and
  are not independent trials (`research_decision_record.md:56`).
- **No ground truth for people.** No independent measurement of human exchange, ordering or composition exists in
  this project.
- **Same-bank controls.** The dictionary controls in §4 generate and fit from the same Monte Carlo signals, with common
  random numbers across entries, and without independent off-grid simulations.
- **Interpolation.** Seven of ten $b$ columns are interpolated in $b$; the refined grid is interpolated in geometry.
- **Width versus noise.** $\sigma_m$ is a working width, not the thermal noise of a voxel or of a regional median.
  The audit's V1 uses a separate thermal-plus-discrepancy covariance
  (`analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md:177`).
- **Label versus physics.** The rate label is a simulator coordinate (§2.3). Its mapping to permeability,
  residence time or two-way exchange time depends on geometry and definition.
- **Magnitude data.** Calibrated magnitude behaviour remains unresolved; V4 is invalid as computed.
- **Regional proxy versus voxel fits.** The proxy fits median signals; medians and fits do not commute.
- **Track 0 outputs.** Any result of the proposed experiments would be Class 2 (hypothesis-generating) and could
  not enter the decision record without a separate, clean confirmatory run
  (`docs/agent_workflows/exploratory_sprint.md:6-11`).

---

## 6. Constraints any experiment must respect

From the accepted record and `AGENTS.md`:

- **Hold** after the CDMD audit (`research_decision_record.md:391-400`): no new Monte Carlo, no ds008771 image
  access or fitting, no step 5 prediction, no decision-rule testing, no human protocol advice. Phase 1 and the
  refusal benchmark (Block 1 and its repeat) are closed.
- **Track 0 exploratory sprints** may explore synthetically within their fences but cannot reopen closed studies,
  run held-out predictions, test the frozen refusal rules, or supply evidence for the audit entry
  (`research_decision_record.md:400`).
- **Data access:** never `data/subjects/**`, `**/truth_secret/**`, `**/truth_cache/**`. The proposals use saved
  libraries and published project summaries only.
- A reviewer's replacement experiment may require different authority; if so, say which constraint it needs lifted.

---

## 7. The proposed experiments (verbatim)

### 7.0 Text common to all three

Each experiment is written as a launch trigger for an exploratory sprint followed by three paragraphs that are
identical across the three (source lines 48, 50 and 52 = 70, 72, 74 = 94, 96, 98):

> Follow docs/agent_workflows/exploratory_sprint.md end to end, including the branch/active-topic check before writes, STATUS.md, append-only LAB_NOTES.md, one logged physics check per probe, and a one-page TRIAGE_MEMO.md at close. Class 2 only. Skip a probe if its cap cannot support a meaningful check. No keep after a failed or skipped check. Record failed cases, actual cost and the smallest clean graduation experiment. Commit only sandbox work as directed. Stop at the memo.

> Use only local CPU, saved simulation libraries, small synthetic calculations, code and published project summaries. No participant-level inputs or fitting, data/subjects/**, truth_secret, truth_cache, adaptive_protocol/node_modules, new walker simulations, GPU, Sol, production jobs, changes to protected files or studies, step 5, refusal-rule testing, human recommendations, push or merge. Do not execute old top-level scripts that read subjects or write outside the sandbox. No new dependencies required. Use PYTHONDONTWRITEBYTECODE=1 and disable pytest caching.

> For CDMD mappings consult research_decision_record.md §1 and analysis/2026-12-14_cdmd_estimator_audit_v2/config/audit_config.json plus its src/ read-only. Inspect data/libraries/madi_cdmd_d8_D19-49.npz (original) and madi_cdmd_d8_D19-49_rhoV2x.npz (refined, interpolated). Verify units, b/Δ columns, normalized baseline, valid cellular support, prior weights and labels. Use the audit's V0 as the reference where applicable, trust floor off. Label any cheaper proxy and validate decisive examples against V0. The fit width is not the simulated measurement noise. Check for newly completed duplicates before implementing.

### 7.1 E-COH · source block 1, sprint slug `cohort-inversion`

Trigger as proposed: `start exploratory sprint: cohort-inversion [cap: 90 min total local wall time, 1 process, up to 6 CPU threads, 6 GB RAM, 200 MB new disk]`

```text
Question: How readily can correctly specified single-geometry voxels produce the combined CDMD pattern without any missing tissue physics? Earlier index 022 and audit controls tested direction and bias. This test needs repeat visits and between-person ranks jointly.

1. Make a tiny benchmark first. Generate and fit from exactly the same supported bank for the primary experiment. Use the refined bank if feasible. Otherwise use original-on-original with a small refined-on-refined check. Keep every truth in the fit support. Do not use refined-versus-original differences as independent biological validation.
2. Before seeing rankings, log a few simple population laws. Include constant rate with geometry varying across people, rate varying independently of geometry, and a rate-only positive control at fixed geometry. Use modest and broad geometry spread. Describe sampling in realized packing and size, avoiding accidental prior changes from grid density. If affordable add a correlated change stress case with both signs. No hand selection of reversing pairs or tuning to human rankings.
3. Simulate cohorts of 14 people, with 7 selected independently for a repeat. Represent each person by a persistent distribution of single-node voxels. Keep latent voxels fixed across visits first. Redraw measurement noise across visits. Use the same latent voxel and a shared baseline error across A1/A2, with arm-specific shell averaging. Start noiseless, then use a stated aggregate thermal scale and a sensitivity to visit-wide offsets or partial voxel resampling. Keep assumptions distinct. Use small batches and many independent cohort draws where feasible. If caching responses, ensure independent errors and report reuse. Check sensitivity to doubling the voxel count. Label small-region results as scale dependent.
4. Compute each person's median voxel posterior mean. For each cohort jointly report within-arm repeat ordering, between-arm and crossed-visit reversals, ties, spread, repeat error and separation relative to that error. Compare with RDR §1 as descriptive landmarks only. Show the joint distribution, not separate best examples. If counting joint hits, state thresholds up front and report counts over cohorts, never 91 independent trials. Show whether the signal range and spread are remotely comparable before calling it human-like.
5. To locate the failure, repeat a small subset with true voxel geometry supplied and the same rate prior conditional on geometry. Include a noiseless forward lookup check for the generating node, check ties and verify one posterior by direct summation. Do not require a posterior mean to equal truth.

Decision: distinguish robust reproduction, reproduction only at extremes or near-ties, and no reproduction in the tested range. A positive case shows sufficiency under that law. A negative cannot prove missing biology. Recommend one way to falsify the strongest explanation.
```

### 7.2 E-RES · source block 2, sprint slug `residual-rank`

Trigger as proposed: `start exploratory sprint: residual-rank [cap: 75 min total local wall time, 1 process, up to 6 CPU threads, 6 GB RAM, 150 MB new disk]`

```text
Question: Is a detectable failure to fit the signal a useful warning that the fitted exchange ordering is wrong? Index 025/047 already looked for compatible candidates. Index 063 tested contaminants. analysis/astra_campaign/reports/post_campaign_ideas.md projected solver error onto rates. The new comparison is the paired change in absolute fit, compatibility and ordering on the same known cases.

Use the following starting design and simplify the case count before cutting controls.

1. Choose an outcome-independent spread of original bank geometries. For each make pairs at equal rate and at a known 60 to 70 per second step. Start with matched geometry, then allow different geometries. Use the same pairs, same draws and paired noise for all counterfactuals. Score noiseless first. For noisy checks distinguish the thermal signal model including shared baseline covariance from the V0 fitting width.
2. For each pure voxel make a synthetic mixture by replacing a small b0 signal fraction with a second geometry at that voxel's SAME rate. Change the fraction unequally across members and swap which receives more. Also test equal contamination. Include a different perturbation such as a coherent normalization error and a null sham. Compare perturbations at similar signal distance where possible. A signal mixture assumes noncommunicating populations with fixed weights. It changes the single-geometry assumption without changing the common rate label.
3. Compare three quantities for each case. (a) Absolute best common nine-shell residual after refitting, scaled by stated measurement errors. (b) Excess loss of the best compromise over separate timing minima, with the same nine observations split by timing as in within() in analysis/independent_review_2026_12_06/audit.py. (c) A1 and A2 V0 fitted gaps, changes in gaps versus pure controls, false ordering on steps and spurious gaps on nulls. Also score (a,b) on the six A1/A2 shells to isolate the role of extra observations. Account for correlated errors in the joint score. When comparing separate block scores use marginal covariances and state that the minimax excess is diagnostic.
4. Use independent noisy pure-node cases to give the residuals an empirical reference range and check the false alarm rate on fresh pure draws. Use matched shell counts, grid and noise settings. Avoid nominal chi-square claims. Keep continuous scores and ties. Tabulate high/low residual versus preserved/damaged order, separating pre-existing V0 failures from damage caused by the perturbation. Check an example of each occupied cell by direct refit. Inspect whether an apparent ordering change is vanishingly small. Use one thermal-scale sensitivity.
5. Checks include zero mixing recovering the exact original vector, zero noiseless minimum at a supported truth and feasible nonnegative mixture weights. For one consequential case compare a fit permitting the known two constituents with the single-node fit. Report any ambiguity remaining in rate.

End with what physical perturbation, if any, merits an independent experiment. Do not infer that an error seen here caused the CDMD inversion. If residuals and rank damage decouple, specify what extra observable would distinguish the rivals.
```

### 7.3 E-WIN · source block 3, sprint slug `window-crossing`

Trigger as proposed: `start exploratory sprint: window-crossing [cap: 60 min total local wall time, 1 process, up to 4 CPU threads, 4 GB RAM, 100 MB new disk]`

```text
Question: Can two specimens genuinely change their relative escape behavior between observation windows, and can a single-rate fit distinguish that from a reversal introduced during inference? RDR §4 and §5 raise this possibility. Study A used preparation-dependent recovery in sealed tubes. This is a different toy problem with known outward-rate distributions and matched-b signals.

1. Start with an explicit idealization. Two noncommunicating subpopulations have constant one-way first-exit hazards k_fast and k_slow in s^-1. For an initially intracellular ensemble define survival P(t) = w exp(-k_fast t) + (1-w) exp(-k_slow t), t in seconds. Use the instantaneous conditional hazard -P'(t)/P(t) and window average -log(P(t))/t separately. Verify the single-rate limit and the sign of the hazard derivative. These are toy observables. Neither is a PGSE signal or automatically the physical interpretation of a MADI label.
2. Compare specimen pairs from a compact grid of supported labels and fractions chosen before inspecting fits. Vary weights alone with the same two rates as a negative control for hazard crossing. Then vary component rates and heterogeneity between specimens. Include a matched-initial-mean control. Compare order at 19 and 49 ms. Plot any crossing curve and show its sensitivity to neighboring weights and rates. Keep exact ties separate. Report all denominators and avoid interpreting grid frequency as biological prevalence.
3. Bridge to a distinct synthetic signal experiment. Form convex combinations of normalized bank signals from the same geometry at the two labels, first keeping geometry common across specimens. Explicitly state when the b0 signal fractions equal the intracellular starting fractions. Verify equal labels and pure endpoints. Treat the library label as nominal. Do not claim the library follows exponential first-exit kinetics. Use a common b triplet present at both separations before comparing the actual A1/A2 shell lists. These are numerical comparisons only. Keep pulse duration fixed. Compare at least one other common triplet where available.
4. On identical pairs tabulate (i) toy hazard and window-average order, (ii) noiseless pairwise signal differences by matched shell, (iii) fitted single-rate order with geometry known and free. Where the single-rate forward response is monotone, orient shell differences using its local sign at a common reference. Flag weak or nonmonotone shells. A raw intensity crossing alone cannot identify exchange. Add a small noise check only after noiseless cases are understood.
5. Show examples with and without alignment across those levels. For a fit reversal without hazard crossing, locate whether changing shell weights or freeing geometry was necessary in that example. For a genuine toy crossing that fits miss, identify a third time or independent physical readout that could discriminate the competing descriptions. Do not extrapolate the bank to unmeasured times.

End with a proposed falsifier for the assumption that one scalar rate should order specimens identically across windows. If the toy-to-bank link is weak, say exactly which residence or flux measurement a future walker study would need. No new walkers in this sprint.
```

### 7.4 Inputs named by the proposals

| Input | Exists at base commit | Used by |
|---|---|---|
| `data/libraries/madi_cdmd_d8_D19-49.npz` | yes | all |
| `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` | yes | all |
| `analysis/2026-12-14_cdmd_estimator_audit_v2/config/audit_config.json`, `src/` | yes | all (V0 reference) |
| `analysis/independent_review_2026_12_06/audit.py` (`within()`) | yes | E-RES |
| `analysis/astra_campaign/reports/post_campaign_ideas.md` | yes | E-RES |
| `analysis/sandbox/` (any earlier sprint on these topics) | no such folder or `sandbox/*` branch at base commit | all |

---

## 8. Prior investigations

Neutral index of work the proposals cite or that bears on them. "Tier" follows §0.

| Item | What it contains | Path | Tier |
|---|---|---|---|
| Decision record | Human observation, dictionary checks, proxy decomposition, accepted entries and rulings | `research_decision_record.md` | accepted |
| CDMD estimator audit v2 | Voxel replay, perturbations, packing-band attribution, V0–V4, dictionary controls | `analysis/2026-12-14_cdmd_estimator_audit_v2/` (`REPORT.md`, `prereg.md`, verifier outputs) | executed |
| Audit v2 reconciliation | Stage 2 dossier and checks | `analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/` | proposal (accepted in part) |
| Ordering checks | Voxel indices, regional summaries, simplified posterior, decomposition | `analysis/astra_campaign/reports/check_ordering.py`, `check_decision.py` | executed code |
| Index 022 | Conditional single-time rates; bank-generated short-time excess | `analysis/two_delta_hypotheses/FINDINGS.md`; `outputs/a3_simulation.csv`, `a4_conditional_kio.csv`, `a4_geometry_compat.csv` | executed (historical) |
| Index 024 | Library dimension and near-collisions | `analysis/two_delta_hypotheses/outputs/b2_library_pca.csv`, `c2_collisions.csv` | executed (historical) |
| Index 025, 047 | Held-out timing, block excess, shared near-best candidates | `analysis/two_delta_hypotheses/s10_heldout_delta.py`, `analysis/independent_review_2026_12_06/within.csv`, `audit.py` | executed (historical archive) |
| Geometry compatibility | Geometry profiles across timings | `analysis/two_delta_hypotheses/s4b_geometry_compat.py` | executed (historical) |
| Stick probe | Added nonexchanging stick; absolute residuals by arm and region | `analysis/two_delta_hypotheses/outputs/b6_stick_probe_summary.csv` (row 14: A8, cortical GM) | executed (historical) |
| Index 062–067 | Soma-free and impermeable substrates, contaminants, crossed timing | `docs/MADI_findings_index.md:1508-1650` and links there | executed (historical) |
| Index 077–082 | Relaxation and extracellular bias; neuropil and SMEX comparisons; transfer scores | `docs/MADI_findings_index.md:1861-2000` | executed (historical) |
| Index 093–097 | Impermeable cells, permeable lattice flux, locality, process-dominated shapes | `docs/MADI_findings_index.md:2223-2335` | executed (historical) |
| Study A | Shared recovery time in sealed tubes; joint versus separate tests | `analysis/astra_campaign/A_shared_clock/reports/final.md` | executed, sealed |
| Study B, Study C | Solver audit; neck–wall allocation | `analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/final.md`, `analysis/astra_campaign/C_neck_wall/reports/review01/final.md` | executed, sealed |
| Mixture working notes | Composition-swap rivals that mimic a rate step | `analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md` | working notes (Class 2) |
| Solver-error projection | Projection of forward-model error onto fitted rate | `analysis/astra_campaign/reports/post_campaign_ideas.md` | agent proposal with calculations |
| Phase 1 screen | Allocation screen (closed) | `analysis/reconciliation/phase1_dictionary_screen/MANIFEST.md` | executed, closed |
| Refusal Block 1 | Runtime benchmark (closed) | `analysis/2026-12-14_refusal_block1/`, `..._repeat/` | executed, closed |
| Literature | Primary text for decisive claims; the distilled corpus is an index only | `docs/papers/extracted/`; `docs/literature/` (local-only) | literature |

---

## 9. Glossary

- **Arm:** a fixed list of shells used for one fit (§3.1).
- **Shell:** measurements sharing nominal $b$ and timing.
- **Label / $k$:** the library's Eq. 5 outward rate coordinate (§2.3).
- **Geometry $g$:** a $(\rho, V)$ pair; **packing** refers to $v_i$.
- **V0:** the reference estimator (§2.4).
- **Opposite pair:** a pair of people ordered differently by two fits; ties are counted separately where reported.
- **Class 1 / Class 2:** evidence that may / may not support a decision-record verdict.
- **Track 0:** the exploratory sprint workflow; outputs are Class 2.
