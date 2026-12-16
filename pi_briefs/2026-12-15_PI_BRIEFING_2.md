# The CDMD estimator audit has finished. The packing explanation fails, no processing fix qualifies, and the result now needs a blind audit

## 1. Bottom line

- The voxel-level estimator audit on the human CDMD data (the MGH Connectome Diffusion Microstructure Dataset) has finished its second and last stage, Stage B. It took 4.04 hours against an 8-hour cap. All four steps you authorized on 2026-12-14 have now run.
- Under the frozen preregistered rules there are three results. The nuisance-attribution test is **UNSTABLE**: across its 36 settings the cortical count of opposite pairs ranges from 0 to 79 of 91. **No preregistered change to the estimator removes the inversion** (the best leaves 62 of 91 pairs opposite). **No preregistered estimator's controls justify comparing the two acquisitions.** The checking program therefore records the decision record's instruction to "retract that mechanism".
- **The biggest shift.** The two acquisitions disagree because each spreads posterior weight differently among cell geometries that have almost the same packing. The disagreement does not come from packing, and it does not come from the rate assigned to a given geometry. If both arms are given the same geometry weights, the inversion almost disappears (2 of 91 pairs). The decision record already warns that agreement produced this way is no evidence of correctness. Separately, in the 19 ms arm a packing difference alone, at a fixed true rate, produces gaps larger than that arm's margin.
- The checking program reports 16 integrity failures. All of them are in one exploratory (Class 2) magnitude-data variant. That variant returns missing values (NaN) at voxels whose magnitude baseline is exactly zero. No preregistered (Class 1) number is affected.
- **Classification: major phase.** These results would retract a claimed mechanism, answer the decision record's step 4.1 decision, and change its ledger row on whether packing or size reweighting explains the voxelwise result. That calls for a blind audit, then a reconciliation, before the decision record changes. It is not an operational check-in.
- **Go / no-go waiting on you:** rule the 16 failures Class 2 only, with no change to the checking program and no refit, and launch the Stage 1 blind audit of this study. The alternatives are to authorize a third logged correction to the checking program first, or to hold.

## 2. How the current tests work

The framework is the same as in this morning's Stage A briefing. Stage B adds three new kinds of test, so the primer is repeated here in full.

**The human puzzle.** The CDMD has phase-corrected, real-valued diffusion data for 14 people. Seven of them were rescanned the same day. Two three-shell subsets of the same acquisition were fitted with the MADI dictionary. MADI is the project's simulation-based model of a cell population that exchanges water.

- **A1** uses a 19 ms pulse separation at b = 2400, 4750 and 6000 s/mm², with 64 directions per shell (192 volumes).
- **A2** uses a 49 ms separation at b = 2300, 4250 and 6750 s/mm², with 32, 64 and 64 directions (160 volumes).
- **A8** is the reference fit to all nine shells (512 volumes). It is used here only as a common reference.

The endpoint is the median, across a region's voxels, of each voxel's posterior-mean outward exchange rate (k_io, in s⁻¹). In cortex, A1 and A2 put 76 of the 91 possible pairs of people in opposite order. Rescans keep each arm's order (1 of 21 pairs flips). Screening "margins" of 2.34 s⁻¹ (A1) and 2.86 s⁻¹ (A2) come from the rescan differences. They serve as the threshold for calling two people different.

**The estimator (V0, the saved baseline).** For each voxel, it compares the three direction-averaged shell signals, normalized by the baseline (b = 0) signal, against 74,613 dictionary candidates: 1,463 cell geometries × 51 rates. It uses a Gaussian likelihood with a fixed width of 0.010934, a fixed baseline and quadrature prior weights. The intracellular volume fraction, called packing here, is limited to 0.40–0.99, with no free-water component. A 0.015 "trust floor" in the code would discard every A1 and A2 diffusion column, so it stayed off. The software guarded it and counted zero calls.

**What the estimate is made of.** A voxel's rate estimate has three parts:

- how much posterior weight falls in each **packing band** (slices of packing 0.02 wide; widths 0.01 and 0.04 and shifted edges are sensitivity checks);
- how weight is shared **within a band**, among geometries that have nearly the same packing but different cell size and density;
- the **conditional rate** each geometry implies.

These are called the between-band, within-band and conditional-rate parts. Stage A showed that a high-b signal change acts mostly through the within-band part.

**Working sample.** Stage B works on a fixed, spatially stratified sample of 4,096 voxels per scan, or the whole region when it is smaller. Stage A showed this sample tracks the full cortex closely. On this sample the baseline estimator gives 79 opposite pairs of 91, not the full-mask 76.

**New in Stage B.**

1. **Nuisance attribution (step 3).** Each arm's geometry-related information is replaced by a shared one, and the test asks whether the inversion survives. Three versions are used:
   - A **cross-arm reference**: each voxel keeps its own band weights, but its within-band rate is replaced by an average learned from the other 12 people, pooling both arms. Both people in the pair being compared are left out of that average. A band counts as "unsupported" if the reference has too little weight there. The cutoffs are 0.01 (primary), 0.001 and 0.05. Unsupported weight is either kept with the voxel's own value (primary) or dropped and the rest renormalized.
   - An **A8-weight check**: both arms use the same geometry weights, taken from the voxel's own 512-volume A8 fit, but each keeps its own conditional rates.
   - The **adverse control**: every voxel's geometry weights are frozen at the prior. The decision record shows this can make the arms agree perfectly while being wrong.
2. **One-factor estimator variants (step 4).** Each variant changes one thing from V0:
   - **V1** replaces the fixed width with measured thermal noise plus a separate model-discrepancy term.
   - **V2** lets the baseline scale float within about ±2.9 %, three standard errors of the averaged baseline.
   - **V3** (the "Bretthorst" option) lets the baseline float and averages over an unknown noise level instead of fixing it.
   - **V4** fits magnitude images instead of real-valued ones, with a model of how magnitude noise adds a positive bias (Rician noise).

   Class 2 stress versions (V1s, V2s, V4u, V4s) are reported separately.
3. **Synthetic controls.** These are internal checks of the estimator using the dictionary's own signals with simulated noise. They use no new physics and no new Monte Carlo simulation. A synthetic "region" is 1,024 voxels, and there are 400 regions per test.
   - **Recovery**: how often the regional median moves in the right direction for a true 60 ↔ 70 s⁻¹ step.
   - **Slope**: how far the median moves per 1 s⁻¹ of true change.
   - **False-gap rate**: how often two regions at the *same* true rate differ by more than the arm's margin. Either the two regions are random draws, or one draws from the lower-packing half of the dictionary and the other from the higher-packing half (a "geometry shift").
4. **Mask erosion and free-water mixtures.** One or two voxel layers are removed from each region's boundary, and the stored fits are re-summarized. Separately, known fractions of free-water (cerebrospinal fluid, CSF) signal are mixed into dictionary signals.

**Output classes.** Class 1 results come from the frozen preregistered pipeline and can support decisions. Class 2 results are exploratory and can only suggest hypotheses.

**The frozen Stage B rules.**

- Step 3 is **unstable** if the cortical opposite count varies by more than 15 pairs across 6 band schemes × 3 cutoffs × 2 treatments, or if more than 10 % of the posterior weight is unsupported at the primary setting. Instability triggers "retract that mechanism".
- A step 4 variant qualifies as a **processing change** only if it meets all three of these conditions:
  - it leaves 45 or fewer of the 91 pairs opposite;
  - it improves recovery, or raises the slope by at least 25 % in both arms when recovery is already at ceiling;
  - it adds no more than 0.01 to the false-gap rate in either arm.
- The **acquisition comparison** is justified for an estimator only if recovery is at least 0.80 and the geometry-shift false-gap rate is at most 0.05, in both arms.

## 3. What we tested recently

**Since the last briefing.** You replied "Approve and continue for stage B". That authorized the logged correction (deviation 1): one identity check in the checking program now uses the preregistration's own per-output tolerances. Stage A was re-checked from saved outputs, with no refit, and its gate became CONTINUE with integrity passing. You then asked to "also fix the verifier" (deviation 2). That removed a divide-by-zero warning, made failure messages state their size, and added a read-only re-check option. No decision rule changed, and the study's 36 tests pass. At your request Stage B was paused after 126 of 148 jobs (12,281 s). It was later resumed, and the last 22 jobs took 2,276 s. Total Stage B time was 14,557 s (4.04 h), peak memory 2.9 GB, and new outputs 1.7 GB. None of these three instructions is yet recorded in the decision record (see Decision 2).

### A. Do the other shells, the control regions and the rescans behave like the high-b shell?

**Why we ran it.** Stage A showed that a small change on the highest-b shell moves A1 and A2 in opposite directions in all 14 people, but cannot reorder them. Stage B asks three things. Is this specific to the highest shell? Does it appear in regions where the arms already agree more? Does it repeat on the second visits?

**How it worked.** The same small signal changes were applied to every voxel, now on the lowest and middle shells and on all three shells together (+0.001 added to the normalized signal). The regional median was refitted for every person and arm, and the opposite-pair count was recomputed. This was done in cortex, in three control regions (caudate, putamen, cerebellar cortex), and on the 7 rescans in all four regions.

**What came out (Class 1).** Cortex, first visits, 4,096-voxel sample. The table shows the +0.001 change; −0.001 mirrors it.

| Change (all voxels, all 14 people) | A1 change, s⁻¹ | A2 change, s⁻¹ | Opposite pairs after |
|---|---|---|---:|
| Lowest shell +0.001 | −0.54 to −0.87 | +0.46 to +0.55 | 78 |
| Middle shell +0.001 | +0.36 to +0.68 | −0.73 to −0.82 | 79 |
| All three shells +0.001 | +0.73 to +1.04 | −0.82 to −0.92 | 80 |

- Every per-shell change (±0.001 added or ±1 % scaled) and both all-shell offsets moved A1 and A2 in opposite directions in 14 of 14 people. The opposite count stayed between 75 and 80.
- In the split into parts, the geometry share (between-band plus within-band) had the sign of the total change in 14 of 14 people for every change and arm. The within-band part was the largest. For example, the all-shell change in A1 totals +0.936 s⁻¹, made of between-band −0.150, within-band +1.710 and conditional rate −0.614.
- There is one exception: A2 under the all-shell offset. There the conditional-rate part (−0.570 of −0.888) is larger than the geometry share in all 14 people.
- Almost no posterior weight crossed packing bands (overlap 0.982–0.996).
- **Control regions.** Caudate stayed at 72–74 opposite pairs, putamen at 45–54 and cerebellar cortex at 52–57. These sit around each region's unperturbed level on the same sample (73, 51 and 57). In cerebellar cortex, the lowest-shell, middle-shell and all-shell changes moved *both* arms the same way in all 14 people, so there the arms respond alike.
- **Rescans.** Cortex stayed at 17–19 of 21 pairs opposite under every change, with directions matching the first visits in 7 of 7 people. Caudate stayed at 15–18, putamen at 8–12 and cerebellar cortex at 5–9.

**Why it changes our thinking.** The opposite-sign response is not peculiar to the highest shell. In cortex and caudate the two estimators read *every* shell in opposite directions, through the within-band redistribution Stage A found. But a uniform error moves everyone together. In every region and in the rescans, uniform per-shell or all-shell offsets of this size leave the ordering of people essentially unchanged. This extends Stage A's conclusion: a uniform calibration offset does not explain the inversion. It still says nothing about errors that differ between people.

### B. Is the inversion carried by packing, by within-band geometry, or by the rates themselves? (step 3)

**Why we ran it.** The decision record asks whether the A1/A2 disagreement can be attributed to a nuisance, meaning differences in fitted geometry rather than in exchange. It also asks whether that attribution is stable. Its rule says: if the packing-band attribution is unstable, retract the mechanism.

**How it worked.** For the 14 first visits in each region, the three replacements described in Section 2 were applied. After each one, the A1 and A2 regional medians were recomputed and the opposite pairs counted. For the cross-arm reference, each of the 91 pairs got its own reference, built without either person in that pair.

**What came out (Class 1), cortex.**

| What the two arms are forced to share | Opposite pairs of 91 |
|---|---:|
| Nothing (each arm's own fit, 4,096 sample) | 79 |
| Band weights only, from A8; each arm keeps its own within-band rates | 66–75 across the 6 band schemes |
| Within-band rates, from the cross-arm reference; each voxel keeps its own band weights (primary setting) | **17** (unsupported weight 0.4 %) |
| Geometry weights from A8; each arm keeps its own conditional rates | **2** |
| All geometry weights frozen at the prior (adverse control) | 10 |

The control regions behave the same way:

| Region | Own fits | Cross-arm reference (primary) | A8 geometry weights | Adverse control |
|---|---:|---:|---:|---:|
| Caudate | 73 | 20 | 4 | 8 |
| Putamen | 51 | 20 | 0 | 6 |
| Cerebellar cortex | 57 | 26 | 4 | 10 |

**The stability test.** Across all 36 settings, the cortical cross-arm count ranges from **0 to 79**. That is far beyond the 15-pair limit, so the frozen rule says UNSTABLE. The primary unsupported weight (0.4 %) is well under its 10 % limit, so the verdict rests on the range alone. My breakdown of the same 36 numbers:

- **Cutoff 0.001:** 12–15 opposite pairs in every band scheme and treatment.
- **Cutoff 0.01:** 13–49. The two high values (44 and 49) come from the 0.01-wide bands with "keep own value", where about 4 % of the weight is unsupported.
- **Cutoff 0.05:** 0–79. In the 0.01- and 0.02-wide schemes, 94–100 % of each voxel's weight then counts as unsupported. Keeping the voxel's own value reverts to the original fit (79), and renormalizing leaves almost nothing (0–6).

**Why it changes our thinking.** Read together, the replacements locate the disagreement.

1. Sharing only the band weights leaves most pairs opposite. So **packing does not carry the inversion**. This agrees with Stage A, where the between-band part even opposed the total in A1.
2. Sharing geometry weights while keeping each arm's own conditional rates removes it (2 of 91). So **the conditional rates do not carry it either**.
3. What remains is how each arm divides weight **among geometries of nearly the same packing**, which in effect is a trade between cell size and density. Sharing the within-band part (17 of 91) removes most of the inversion, consistent with this.

This is my reading of descriptive numbers, not a preregistered decision.

Two cautions keep this from becoming a positive finding.

- **Low counts are not evidence of correctness.** The decision record's noiseless counterexample showed that forcing common geometry weights made the arms agree on all 28 pairs, while every ordering ran opposite to packing, although the true rate was identical in all cases. Low counts here only show *where* the arms differ. They say nothing about which ordering, if either, is right.
- **The frozen rule says unstable.** Retracting the mechanism is therefore the recorded outcome. It has not been tested whether the instability reflects the mechanism, or only how thin support becomes at higher cutoffs and narrower bands. Choosing a cutoff now, after seeing the counts, would be exactly the after-the-fact tuning the rules forbid.

### C. Does any single estimator change fix the inversion without breaking the controls? (step 4)

**Why we ran it.** The decision record's first branch says: if a recalibration or masking change removes the inversion, improves known-change recovery and adds no false differences, pursue that processing change first.

**How it worked.** Each variant was fitted to the 4,096-voxel cortical sample in all 21 scans; the magnitude variants used the 14 first visits only. Each variant was also run through synthetic controls generated under its own noise assumptions.

**What came out (Class 1 variants).**

| Variant | Opposite of 91 (leaving one person out, of 78) | A1/A2 rank correlation | Slope A1 / A2 | Worst false-gap rate A1 / A2 |
|---|---|---:|---|---|
| V0 baseline | 79 (66–71) | −0.868 | 0.263 / 0.069 | 0.998 / 0.000 |
| V1 thermal + discrepancy | 74 (61–67) | −0.785 | 0.283 / 0.076 | 0.995 / 0.000 |
| V2 bounded baseline | 78 (65–70) | −0.851 | 0.258 / 0.065 | 0.995 / 0.000 |
| V3 Bretthorst | 62 (49–57) | −0.473 | 0.205 / 0.181 | 0.290 / 0.000 |

- Recovery was 1.000 in both arms for every variant.
- **No variant meets the processing-change test.** None reaches 45 or fewer opposite pairs, and none raises the slope by 25 % in both arms.
- **No variant justifies the acquisition comparison.** All fail on A1's geometry-shift false gaps, which are 0.290–0.998 against a 0.05 limit.

**Why it changes our thinking.** V3 comes closest. It cuts A1's packing-driven false gaps from 0.998 to 0.290 (the median false shift falls from −5.57 to −1.85 s⁻¹) and raises A2's slope from 0.069 to 0.181. But it lowers A1's slope and still leaves 62 pairs opposite.

The controls expose two different weaknesses:

- **A1** reads a packing difference at a fixed true rate as a large rate gap.
- **A2** is safe from packing but barely moves: with V0, a true 10 s⁻¹ change shifts its regional median by about 0.7 s⁻¹, far below its 2.86 s⁻¹ margin.

So neither arm's regional rate, under any preregistered estimator, can be trusted to rank people. That is why the rule says the A1-versus-A2 acquisition comparison is not justified.

What this strictly proves is limited to the dictionary's own signals and these one-factor changes. It does not rule out other estimator families, multi-time fitting or independent physics.

### D. Free-water contamination and mask erosion

**Why we ran it.** Cerebrospinal-fluid (CSF) partial volume at the cortical edge could bias the two arms differently, and so could the voxels at a region's boundary.

**What came out.**

- **Free water (dictionary only, V0).** Mixing in 5, 10 and 20 % free water raised the typical voxel's rate by +0.39, +0.78 and +1.58 s⁻¹ in A1, and by +0.15, +0.32 and +0.72 s⁻¹ in A2. Regional recovery stayed 1.000 throughout. Free water biases A1 two to three times as much as A2.
- **Erosion (Class 1 where at least 25 % of voxels remain).** Removing one boundary layer left:
  - caudate at 71 opposite pairs (from 73), with 32 % of voxels kept;
  - putamen at 64 (from 51), with 41 % kept;
  - cerebellar cortex at 50 (from 52), with 56 % kept.
- **Cortex** keeps a median of only 8.1 % of its voxels after one layer (78 opposite pairs; Class 2), and is empty after two.

**Why it matters.** Wherever erosion is interpretable, it does not remove the inversion. In cortex, the region that matters, a cortical ribbon is too thin to test erosion. Free water could contribute to differences between people only if their CSF fractions differ. That was not measured.

### E. Exploratory results and the integrity failures

**V4, magnitude data with a Rician model.** Stage A had already made V4 exploratory: its averaging check came out at 0.251 against a 0.25 limit on one shell of one subject. In Stage B, both arms of 8 of the 14 first visits contain 1 to 72 voxels, out of 4,096, where V4 returns NaN. A read-only diagnostic added after the run found three things:

- At every such voxel the magnitude baseline and the magnitude shell signal are exactly zero. V4's noise level is defined relative to that baseline, so it is undefined there.
- The affected voxels are the same in A1 and A2.
- Every other variant is finite at those voxels.

Because 8 people have a NaN median, only 15 of the 91 pairs can be compared. The V4 summary row ("10 of 91 opposite, removes the inversion") is therefore meaningless. This produces the 16 integrity failures, one per affected job. Why the magnitude images are zero inside the real-data cortical mask was not traced, because that would mean reading the subject data.

Two points limit the damage:

- V4's synthetic controls do not involve those voxels. They already fail two of the three processing-change conditions: the slope falls in A1 (0.083), and the false-gap rate rises in A2 (0.343). V4 could not have qualified, whatever its human count.
- V4 is Class 2 regardless.

**Other Class 2 results** (never decisive):

- Halving the discrepancy term gives 82 opposite pairs and passes the slope test.
- Doubling it gives 74.
- A ±5 % baseline bound gives 78.
- Magnitude data with the uncorrected model gives 80. Its controls would pass the acquisition-comparison test (A1 recovery 0.897, geometry-shift false gaps 0.033 / 0.005). But this model ignores the magnitude noise floor and treats the zero-signal voxels as data.
- The Rician model at the larger scan-to-scan noise level gives 85.
- Baseline signal-to-noise ratio is moderately rank-correlated with the A1 − A2 difference (−0.578, 14 people). Head-position and motion data were unavailable.

## 4. What is settled and what is still open

**Settled.** These are executed Class 1 results, recomputed by the study's independent checking program. I re-ran that program read-only for this briefing and it reproduced its saved output. None of this is blind-audited yet; that is what the decision below would start.

- In every region and in the rescans, uniform per-shell, all-shell and baseline errors of the tested sizes leave the A1/A2 ordering essentially unchanged. They do not explain the inversion.
- Packing-band weights do not carry the inversion. Sharing them leaves 66–75 of 91 cortical pairs opposite.
- By the frozen rule, step 3 is UNSTABLE (0–79 of 91), so "retract that mechanism" is recorded.
- No preregistered one-factor estimator change qualifies as a processing fix. The best, V3, leaves 62 of 91 opposite.
- No preregistered estimator's synthetic controls justify the A1-versus-A2 acquisition comparison. A1 confuses packing with rate (false-gap rate 0.290–0.998), and A2 barely responds to a true step.
- Boundary erosion does not remove the inversion where it is interpretable.
- The 16 integrity failures are confined to the exploratory magnitude variant.

**Still open,** with what would settle each:

- **Whether step 3's instability reflects the mechanism or thin support.** A blind audit and reconciliation would judge it. A clean answer would need a preregistered follow-up with one frozen external reference.
- **Whether the within-band trade between size and density has a physical meaning.** An independently checked transect of cells at constant packing would settle it.
- **Why a true step barely moves A2's regional median while single voxels move more.** A targeted aggregation analysis would settle it. None is authorized.
- **What a valid magnitude-data fit says about the human ordering, and why some magnitude voxels are zero.** This needs deviation 3, or a read of the subject data. It is exploratory either way.
- **Whether CSF fractions differ between people enough to matter.** Subject-level partial-volume estimates would settle it.
- **Which ordering of people, if either, is right, and whether any estimator predicts new data.** Step 5, prediction, would be needed. It is not authorized.

## 5. Decisions needed from you

### 1. Accept Stage B as executed and send the study to the blind audit? (the go / no-go)

**The question.** There are two parts. Should the 16 integrity failures be ruled Class 2 only, with V4 recorded as invalid as computed and no change to the checking program? And should the study then enter the two-stage milestone review, before anything in the decision record changes?

**Why this needs your judgment.** The preregistration has no rule for an integrity failure confined to an exploratory variant, and any change to the checking program after outcomes are seen needs your authorization. Whether these results count as a milestone is also your call. Under the project's routing, a result that retracts a claimed mechanism and changes ledger rows is a milestone. The affected items are the ledger row "Does packing or size reweighting explain the voxelwise result?" and the step 4.1 processing decision. A milestone must pass a blind audit and a reconciliation before the decision record changes. No further run can settle either question.

**Context.**

| Item | Value |
|---|---|
| Integrity failures | 16, all in V4 (Class 2); NaN at 1–72 zero-baseline voxels in 8 people |
| Class 1 arrays failing | none |
| Can V4 change a decision? | No. It is Class 2, and its synthetic controls already fail two of three conditions |
| Frozen-rule outcome | step 3 UNSTABLE, no processing change, acquisition comparison not justified, "retract that mechanism" recorded |
| Compute used | Stage A 3.06 h of 4.5 h; Stage B 4.04 h of 8 h; no new Monte Carlo; no ds008771 access |

**Options.**

| Choice | What it enables | Main risk |
|---|---|---|
| **1. Go.** Rule the failures Class 2 only. Launch the Stage 1 blind audit, then the Stage 2 reconciliation. | An independent check of every Stage A and Stage B conclusion, and a proposed decision-record update you can accept or reject. | The magnitude comparison stays uninformative. |
| **2. Go after deviation 3.** First let the checking program drop zero-baseline voxels from the three magnitude variants. Re-check Stage B from saved outputs with no refit, then audit. | A usable exploratory magnitude row. | A second correction made after outcomes are visible. It also changes two magnitude rows that are already finite, and still cannot change any decision. |
| **3. No-go / hold.** Leave the study stopped and unfolded. | Nothing new. | The step 4.1 decision stays unrecorded. The next item in the decision order, comparing designs at 192 volumes, would rest on unaudited conclusions. |

Folding the results into the decision record without the blind audit is not offered. The routing rules reserve that path for operational check-ins.

**Recommended default: option 1.** The failures sit in a variant that was already exploratory and could not have qualified. A further correction to the checking program buys no decision-relevant information. The audit is the step the project's rules require before a mechanism is retracted. This is my judgment.

**Override conditions.**

- Choose **option 2** if you want the magnitude-data comparison as an exploratory input to later planning, for example the held-out human data.
- Choose **option 3** if the step 4.1 question is no longer a priority, or if you want to discuss the step 3 instability before any audit.

**If left undecided.** Nothing runs. The study stays stopped, with integrity marked failed, and is not folded into the decision record.

### 2. Record today's study-level instructions in the decision record?

**The question.** Should three of today's instructions be entered as PI rulings through the sign-off workflow? They are the approval of deviation 1 with continuation to Stage B, the request to fix the checking program (deviation 2), and the Stage B pause and resume.

**Why it matters.** At present they appear only in the study's own deviation log. A blind auditor checking authority will find a gate change after the fact with no ruling on record. **Default: yes.** It is record-keeping only and changes no result. If left undecided, the auditor will flag the gap.

**Sign-off checklist** (copy the lines you want):

- [ ] `record PI ruling: CDMD estimator audit v2 Stage B accepted as executed; the 16 integrity failures in the magnitude Rician variant (V4) are ruled Class 2 only (V4 invalid as computed; no verifier change, no refit). Treat the outcome as a milestone: run the Stage 1 blind audit, then Stage 2 reconciliation; no decision-record change before accept RDR update.`
- [ ] `record PI ruling: authorize deviation 3 (the verifier excludes voxels with a zero magnitude baseline from V4, V4u and V4s), re-verify Stage B from existing outputs without refitting, then run the Stage 1 blind audit.`
- [ ] `record PI ruling: hold the CDMD estimator audit v2 after Stage B; no audit and no decision-record change for now.`
- [ ] `record PI ruling: enter the 2026-12-15 instructions (deviation 1 approval and Stage B continuation, deviation 2, Stage B pause and resume) as PI rulings.`

## 6. What the agents will do next

**Under option 1:**

1. Record your ruling through the sign-off workflow and update the study status.
2. Hide the routing notes and memory, which carry conclusions, from the auditor's session.
3. Launch a fresh **Stage 1 blind audit**. It re-derives the results from the preregistration, the raw outputs and the checking program, without access to this briefing, the report or the decision record's conclusions.
4. Restore the hidden notes.
5. Run the **Stage 2 reconciliation**, if possible on a different model family. It compares the blind audit with the study's report and the active plan, and writes a dossier and a *proposed* change to the decision record.
6. Commit those two files untouched, re-execute their calculations in a separate session, and write a fresh briefing.

The exit branches are:

- **The audit confirms the results.** You receive a proposed update, for example "packing explanation retracted", "no processing change qualifies" and "acquisition comparison not justified by the A1 controls". You accept it, or not, with `accept RDR update`.
- **The audit finds a defect or disagrees.** It is reported to you, and nothing changes in the decision record.

**Under option 2:** log the deviation, change only the magnitude-variant handling in the checking program, run the tests, re-check Stage B read-only, then proceed as in option 1.

**Under option 3:** update the study status. Nothing runs.

**Forbidden without explicit approval, under every option:**

- refitting or rerunning any part of Stages A or B;
- re-running step 3 with a cutoff or band width chosen after seeing these counts;
- editing the preregistration or configuration;
- any new Monte Carlo simulation;
- reading or fitting ds008771;
- reading the CDMD magnitude images to trace the zero voxels;
- enabling the trust floor;
- choosing widths, masks or priors by agreement with the human data;
- step 5 predictions;
- human protocol recommendations;
- direct edits to the decision record;
- pushing or merging.

**Housekeeping note.** The local agent-permission file still has the uncommitted change that narrows the read-block on all subject data to ds008771 only. You may want it restored once the audit no longer needs CDMD access.

## 7. Sources and receipts

Paths are relative to `pi_briefs/`. Citation keys:

- **B:n** is line n of [verify_cdmd_audit_v2_stageB_output.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt).
- **A:n** is line n of [verify_cdmd_audit_v2_stageA_output.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageA_output.txt).
- **D2:n** is line n of [diagnose_v4_nonfinite_output.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/diagnose_v4_nonfinite_output.txt).
- **R:n** is line n of [../research_decision_record.md](../research_decision_record.md).

**Method.** This is not a blind audit. I re-ran [verify_cdmd_audit_v2.py](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2.py) with `--stage B --no-gate` (Stage B never writes the gate file). It ran in 229 s, exited 1 (the 16 failures), and its stdout was byte-identical to the saved B output (compared with `diff`; the copy was kept outside the repo). The gate file hash was unchanged and no bytecode was written. Stage B job times and peak memory were re-summed from [run_log_stageB.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/run_log_stageB.txt) and [run_log_stageB_resume.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/run_log_stageB_resume.txt): 148 jobs, 12,281 + 2,276 s, peak 2,947 MB. The raw output size (1.7 GB) was measured on disk. Opposite-count breakdowns by cutoff in 3B are my arithmetic on B:531–570.

**Section by section.**

- **Section 1.** B:711, B:795–806, B:858, B:860, B:778–793; D2:9–42; routing: [milestone_reconciliation.md](../docs/agent_workflows/milestone_reconciliation.md), "When to use this workflow" (lines 12–17); ledger rows R:269–272; decision rule R:170.
- **Section 2.**
  - Human data and endpoint: R:18–77.
  - Counterexample: R:81–93.
  - Estimator and design: [prereg.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md) §1 (lines 32–43), §2 (sample, lines 45–73), §4 (bands, lines 104–122), §5 (Stage B, lines 135–169), §6 (variants and controls, lines 171–214), §7 (Stage B rules, lines 255–278).
  - Classes: [MANIFEST.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/MANIFEST.md).
  - 79/91 on the sample: B:527, B:795.
  - Bretthorst option: [../madi/fitters.py](../madi/fitters.py), lines 259–264.
  - Shell order of "lowest" and "middle": [run_stage.py](../analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py), lines 45–60.
- **Section 3, since the last briefing.** [DEVIATIONS.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/DEVIATIONS.md) (PI quotes, deviations 1–2, pause and resume, proposed deviation 3); Stage A gate A:265–271; 36 tests in [tests_after_deviation2.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/tests_after_deviation2.txt). The decision record has no entry after R:357–369. Previous briefing: [2026-12-15_PI_BRIEFING.md](2026-12-15_PI_BRIEFING.md).
- **3A.**
  - Cortex: B:97–127.
  - Attribution: B:130–169 (lowest shell B:131/133, middle B:147/149, all shells B:163/165).
  - Controls: B:173–321.
  - Rescans: B:325–523.
- **3B.**
  - Cortex: B:527–571.
  - Caudate: B:573–580.
  - Putamen: B:619–626.
  - Cerebellar cortex: B:665–672.
  - Verdict: B:711.
  - Rule: prereg lines 257–262.
  - Counterexample: R:81–93; "retire" rule R:12; "agreement cannot validate truth" R:319.
  - Pairwise reference built without the pair: verify script lines 910–942.
- **3C.**
  - Results: B:795–806.
  - Controls: B:722, B:726, B:732–737, B:754–759.
  - Criteria logic: verify script lines 954–1022.
  - Non-positive signals: B:794.
- **3D.**
  - CSF: B:750–753, B:772–775.
  - Erosion: B:844–855; retention rule prereg lines 275–276.
- **3E.**
  - V4: B:778–793, B:807–809, B:738, B:760; D2:9–42; averaging bound B:31–45.
  - Class 2 variants: B:810–824, B:740–749, B:762–771.
  - SNR: B:826–841.
  - Diagnostic script: [diagnose_v4_nonfinite.py](../analysis/2026-12-14_cdmd_estimator_audit_v2/diagnose_v4_nonfinite.py).
- **Section 4.** As above.
- **Sections 5–6.**
  - Authority: R:357–369.
  - Ledger row: R:271.
  - Step 4.1 text: R:158–170.
  - Milestone path: milestone_reconciliation.md lines 12–17 and "After Stage 2" (lines 158–172).
  - Sign-off: [pi_signoff_and_sync.md](../docs/agent_workflows/pi_signoff_and_sync.md).
  - Proposed deviation 3: DEVIATIONS.md, last entry.
  - Cost: [REPORT.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/REPORT.md) table re-derived from the run logs (see Method).
  - State: [../AGENTS.md](../AGENTS.md).
  - Permission file: working-tree diff of `.claude/settings.json`.

**Claims checked, not used as sources.** [REPORT.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/REPORT.md) and [STATUS.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/STATUS.md). Every number in them matched the B, A or D2 lines or the run logs. There are two qualifications:

1. REPORT's reading that "within-band conditional rates, not band occupancy" carry the difference is imprecise. The A8-weight check (B:528, 2/91) keeps each arm's own geometry-level conditional rates and removes the inversion. The carrier consistent with both checks is therefore the within-band *geometry weighting*. REPORT labels its reading descriptive, and so does this briefing.
2. STATUS says the gate reads CONTINUE "after the PI approved deviations 1–2". The gate changed with deviation 1 only. Deviation 2 left it byte-identical, according to DEVIATIONS.md.
