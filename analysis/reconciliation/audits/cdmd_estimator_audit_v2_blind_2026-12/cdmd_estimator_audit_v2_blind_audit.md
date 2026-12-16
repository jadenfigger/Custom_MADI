# Blind audit · CDMD voxel-level estimator audit v2 (`analysis/2026-12-14_cdmd_estimator_audit_v2/`) · 2026-12-15

**Bottom line.** Every Class 1 branch the study reports reproduces independently:
- Stage A gate: CONTINUE.
- Mechanism: SURVIVES.
- Step 3 attribution: UNSTABLE, so "retract that mechanism" is recorded.
- Step 4: no Class 1 variant meets all three criteria, so line-170 branch 1 is not flagged.
- The acquisition comparison is not justified by any Class 1 estimator.
- V4 is Class 2.
- Stage B INTEGRITY FAIL (16): all 16 are NaN in the Class 2 V4 arrays.

I found no DISCREPANT Class 1 number. Small differences are explained by summary definitions or by Monte Carlo
noise in region draws. The substantive caveats are about how robust two verdicts are, not about whether they were
computed correctly:
- The Step 3 UNSTABLE verdict comes from two corners of the preregistered sensitivity grid.
- The V4 Class 2 call rests on 0.2505 against a 0.25 limit.

Abbreviations used for citations:
- `S/` = `analysis/2026-12-14_cdmd_estimator_audit_v2/`.
- `VO:n` = `verify_output.txt` line n, in this folder: the locked Step 1 run.
- `C2:n` = `step2_claim_checks_output.txt` line n, in this folder: written after the lock.
- `V:n` and `A:n` = the study's Stage B and Stage A verifier outputs, `S/verify_cdmd_audit_v2_stage{B,A}_output.txt`.
- `P:n` = `S/prereg.md` line n.

## 1. Scope and deviations from the audit brief

- **Step 1 read set.**
  - Files read: `S/MANIFEST.md`, `S/prereg.md:1-334` (stopping at the deviation log heading, P:335), `S/config/`,
    `S/src/`, `S/run_stage.py` and the job JSON provenance records.
  - Also read: the allowed library, stored fits, reference CSVs, sigma CSV and the reused code (`common.py`,
    `prior_explainer.py`, `madi/`).
  - Not read before the lock: REPORT, STATUS, DEVIATIONS, README, figures, `gate/`, the study verifier and the
    tests' source.
- **Lock.** `independent_branches.json` was written by the Step 1 run at 15:33, sha256
  `79fef92e1b8bb344a4d2700849ec60fd73444c8381f015a30231c9b1be65a6e4`. It has not been edited since.
- **Blindness disclosure: context shown to me before Step 1 that I did not open.**
  - The session context showed three things automatically before I began:
    - the text of `CLAUDE.md`;
    - the auto-memory index (`MEMORY.md`);
    - `git status` / recent commit subjects.
  - Among them were outcome hints:
    - a memory index line saying "Stage B accepted, V4 Class 2 only";
    - the commit subject `84c8036 … verify B INTEGRITY FAIL (16, Class 2 V4 NaN)`;
    - a pause at 3.41 h.
  - `git ls-files` in Step 1 also listed the file name `diagnose_v4_nonfinite.py`.
  - I did not open any forbidden file.
  - My Step 1 rules came from the prereg text alone:
    - the V4 class comes from my own Jensen computation (VO:62);
    - the NaNs come from a generic finiteness scan of every array (VO:19-50).
  - The reader should still treat the V4 and integrity findings as **not fully blind**. Every other branch had no
    outcome hint.
- **Deviations from the brief.**
  1. **Not opened (forbidden path).** `data/subjects/**` was never opened. Its inputs are hash-checked only for
     consistency across jobs, not against the files.
  2. **Class 3 claim diff in a separate script.** It lives in `step2_claim_checks.py`, written after the lock, so
     that the locked verifier stays unchanged.
  3. **Draft run.** One draft run of the verifier, with `--draft-dir`, went to the scratchpad before the locked run.
     It was used to fix crashes and add diagnostics; it did not change any rule.
  4. **Tests.** The study's tests ran twice: once by hand and once inside the verifier. No `__pycache__` or
     `.pytest_cache` was created. The repo-root `.pytest_cache` dates from 2026-12-03.
- **Write scope.** Nothing outside this folder was written. Nothing was committed.

## 2. Input integrity

| Check | Result | Source |
|---|---|---|
| Jobs present vs expected (13 folders, 289 jobs) | 289/289, no extras | VO:4-16 |
| `npz_sha256` in every job JSON vs file | all match | `verify_cdmd_estimator_audit_v2.py` `check_integrity` |
| Library sha256 `f51d845f…` in every job | match | VO:4-16 |
| Run-code sha `d6db1ab8b6` (src + run_stage) | identical in all 289 jobs and equal to the current code | VO:4-18 |
| Config sha `47f8ba62…` | identical in all jobs and current. STATUS:7 reproduced | VO:18 |
| Prereg sha | `ed0fe97a…`, STATUS:6 reproduced | `sha256sum` |
| Stored fits, sigma CSV, original library, noise npz recorded hashes | match | `check_integrity` |
| Run code unchanged since 6531f8f (src, run_stage, config, prereg) | `git diff --stat 6531f8f HEAD`: only `tests/` changed (+24 lines, deviation 2) | git |
| `data/subjects/**` inputs | 1,183 hash records over 322 (scan, input) keys. Internally consistent, but **not re-hashed against the files** (UNVERIFIABLE; forbidden) | VO:17 |
| Trust floor | guard active, 0 calls in every fitting job | `check_integrity` |
| Candidates | 74,613 in every job. My own count from the library is 74,613 | VO:51 |
| Gate binding | `gate/stage_A_gate.json` `stage_A_outputs_sha256` equals the current `raw/A/*.json` hash | Step 2 check |
| Non-finite arrays | Only `V4_magnitude_rician` in 16 variants jobs (8 subjects × 2 arms); every other array, Class 1 included, is finite | VO:19-50 |

## 3. Tests

`python -m pytest -q -p no:cacheprovider analysis/2026-12-14_cdmd_estimator_audit_v2/tests` gives 36 passed
(VO:55; 248 s). The tests are Class 3 and I did not audit their content.

## 4. Step 1: independent branch evaluation (locked)

Independence:
- Candidates were rebuilt directly from library arrays; the build matched `madi.fitters.prepare_bayes_candidates`
  exactly.
- The posterior uses direct-difference SSE in numpy.
- The voxel order was re-implemented. The grid was inferred from the stored order itself, and the solution was
  unique: (·, 108, 108).
- Attribution counterfactuals and Shapley values (explicit 6-order averaging) were recomputed.
- The Step 3 reference was rebuilt.
- Synthetic-control region metrics use my own region draws.
- V2/V3 are the one exception: there I reproduced `madi.fitters.bayes_fit` on 8 voxels rather than implementing it
  independently.

| Branch (prereg) | My verdict | Key numbers | Source |
|---|---|---|---|
| Validation subjects (P:67-68) | sub-009, sub-012 ✓ | `choice(14,2,replace=False)+1` gives [12, 9]. The prereg's literal `choice(14,2)` gives [13, 9]: see issue 7 | VO:59 |
| Noise calibration (P:77-83) | PASS | streamed-b0 check ≤ 5.96e-8; temporal vs sidecar ≤ 2.87 % | VO:58 |
| V4 averaging bound (P:180) | **FAIL → V4 Class 2** | worst q95(gap / shell noise) **0.2505** (sub-009 D19 b6000), limit 0.25 | VO:62 |
| Replay (P:84-89) | PASS | max k_io error 1.56e-11; v_i 4.0e-13; ρ, V rel 5.9e-13; independent numpy 9.2e-13; CSV 112/112 + 112/112, max 4.98e-5; cortex 76/91; only shell exception sub-002 ses-02 A1 b6000 = 60 | VO:65-67 |
| Voxel order | reproduced for 21 scans × 4 regions | VO:71 |
| Sampling (P:225-226) | PASS | max |median₄₀₉₆ − full| 0.687 (≤ 1.0); opposite pairs 79 vs 76 (≤ 5) | VO:70, 80 |
| Full-mask validation (P:227-231) | PASS | 72 comparisons, median |Δ| 0.023 (≤ 0.10), max 0.130; proxy sign 14/14 in both arms, both signs, prefix and full; opposite pairs 76/78 and 77/79 | VO:81-87 |
| Attribution numerics (P:124-130) | PASS | K000 6e-13, K111 1.3e-12, numpy counterfactuals 1.3e-13, geometry posteriors 4.7e-9, closure 2e-16, band assignment identical | VO:76, 123 |
| RDR §2 table | PASS, 8/8 exact | VO:112-113 |
| Projected Stage B time (P:232) | PASS | my model gives 3.76 h (study 5.99 h); actual 4.00 h of job time | VO:116-117 |
| STOP-S (P:234-238) | no redirect | min 76/91 (> 45) | VO:88 |
| **Stage A gate** | **CONTINUE** | VO:119 |
| **Mechanism (P:242-250)** | **SURVIVES** | M1 14/14 in every arm and sign; M2 6/6 schemes (14/14 throughout); M3 14/14 | VO:89-97 |
| Stage B integrity | **FAIL (16)**, all `V4_magnitude_rician` (Class 2). Cause: NaN rows occur exactly where `s0_mag ≤ 0` | VO:19-50, `independent_branches.json` B3 `v4_nonfinite_cause` |
| Step 2 remainder | descriptive | cortex opposite 75-80/91 under s0/s1/all interventions | VO:126-135 |
| **Step 3 (P:257-262)** | **UNSTABLE → "retract that mechanism"** | cortex range 0-79 over 36 combinations (span 79 > 15); primary 17/91; unsupported 0.0037 (≤ 0.10); A8-weight 2/91; adverse 10/91 | VO:145-185 |
| **Step 4 (P:263-270)** | **no variant meets all three** | V0/V1/V2/V3 opposite 79/74/78/62 (none ≤ 45); V0 at ceiling (recovery 1.000) and no slope gain ≥ 25 % in both arms | VO:191-194, 204-243 |
| Acquisition comparison (P:271-274) | **not justified** for V0-V3 | A1 geometry-shift false gaps V0 1.000, V1 1.000, V2 1.000, V3 0.295 (> 0.05) | VO:204-208, 243 |
| Erosion (P:275-276) | Class 1 only at depth 1 for caudate, putamen and cerebellum | opposite 71, 64, 50; cortex depth 1 retention 0.077 → Class 2 | VO:248-257 |

## 5. Step 2: claim-by-claim audit

REPRODUCED means my independent value equals the claim, or is within rounding or Monte Carlo noise where stated.

| # | Claim (location) | Class | My value / note |
|---|---|---|---|
| 1 | Stage A gate CONTINUE, INTEGRITY PASS after deviation 1 (REPORT:21-22; A:269-271) | REPRODUCED | VO:119. Under the prereg's per-output tolerances the original STOP-T does not arise (C2:2-3) |
| 2 | Mechanism SURVIVES; M1 on full masks; M2 6/6 (REPORT:69; STATUS:31) | REPRODUCED | VO:89-97 |
| 3 | Replay within tolerance; CSV 112/112 + 112/112 (REPORT:70-71) | REPRODUCED | VO:65-66 |
| 4 | 76/91 cortical pairs on full masks (REPORT:72) | REPRODUCED | VO:67, also from the stored CSV |
| 5 | Prefix 0.687 s⁻¹, 79/91 (REPORT:73) | REPRODUCED | VO:70 |
| 6 | Stage B s0/s1/all interventions: opposite directions 14/14; opposite pairs 75-80 (REPORT:77-78) | REPRODUCED | C2:6-25; VO:126-135 |
| 7 | Geometry share has the total's sign 14/14; \|μ\| < \|P+π\| in 10-14/14, except A2 all_add at 0/14 (REPORT:79-82) | REPRODUCED | C2:6-25 |
| 8 | Control-region opposite ranges: caudate 72-74, putamen 45-54, cerebellum 52-57 (REPORT:85-89) | REPRODUCED | C2:28-30 |
| 9 | Cerebellar s0/s1/all interventions move both arms the same way (REPORT:91) | REPRODUCED | C2:31-40 (10/10) |
| 10 | Repeat ranges 17-19, 15-18, 8-12, 5-9 of 21 (REPORT:94-99) | REPRODUCED | C2:43-46 |
| 11 | Step 3: ordinary 79, A8-weight 2, adverse 10, primary 17/91 (REPORT:103-107) | REPRODUCED | VO:145, 185 |
| 12 | Primary median unsupported mass 0.0042 (REPORT:107; V:533) | REPRODUCED (definition) | The prereg does not define the summary (P:156). The study takes the median of per-(pair, participant, arm) medians, which reproduces 0.0042. The pooled-voxel median is 0.0037 (VO:185, C2:75) |
| 13 | Range 0-79 → UNSTABLE; 12-49 at cutoffs 0.001/0.01 alone; cutoff-0.05 rows 94-100 % unsupported (REPORT:108-115) | REPRODUCED | VO:146-185; `independent_branches.json` B2 `cortex_range_without_cutoff_005` = [12, 49] |
| 14 | Control-region primary 20/20/26 and A8-weight 4/0/4 (REPORT:116-122) | REPRODUCED | `independent_tables.json` step3 combos and a8 |
| 15 | "The carrier is the within-band geometry weighting…" (REPORT:124-130) | OUT-OF-SCOPE (post hoc interpretation inside a Class 1 section) | It is labelled descriptive, and it is logically supported by the A8 check (own μ_g, A8 weights → 2/91) and the primary check (own P_B → 17/91). It is not a preregistered test, and at w0.01 cutoff 0.01 retain-own (44, 49/91) it is weaker. See issue 1 |
| 16 | Step 4 table: opposite / LOPO 79 (66-71), 74 (61-67), 78 (65-70), 62 (49-57) (REPORT:136-141) | REPRODUCED | VO:191-194 |
| 17 | Step 4 recovery, slope, false gaps (REPORT:138-141) | REPRODUCED (Monte Carlo) | Recovery 1.000 everywhere. Slopes: A1 0.259/0.280/0.255/0.206 vs 0.263/0.283/0.258/0.205; A2 within 0.002. Max false gaps: A1 1.000/1.000/1.000/0.295 vs 0.998/0.995/0.995/0.290. Decisions identical (VO:204-243) |
| 18 | Branch 1 not flagged; acquisition comparison not justified (REPORT:143-145) | REPRODUCED | VO:243 |
| 19 | V3 A1 geometry false gap 0.998 → 0.290; A2 slope 0.069 → 0.181 (REPORT:146-148) | REPRODUCED (Monte Carlo) | 1.000 → 0.295; 0.068 → 0.183 |
| 20 | Non-positive shell signal: median 0, max 0.0007 (REPORT:149) | REPRODUCED | C2:49 |
| 21 | RDR §2 8/8 (REPORT:154) | REPRODUCED | VO:112-113 |
| 22 | CSF bias A1 +0.39/+0.78/+1.58 and A2 +0.15/+0.32/+0.72; recovery 1.000 (REPORT:156-164) | REPRODUCED | VO:215-218, 230-233 |
| 23 | Erosion depth 1: caudate 71 (0.322), putamen 64 (0.410), cerebellum 50 (0.560); cortex 8.1 %, 78/91, Class 2 (REPORT:166-174) | REPRODUCED (definition) | Opposite counts are identical. Retention medians reproduce over the 14 first visits (C2:55-62). Over all 21 scans they are 0.328/0.407/0.572/0.077. Classes are unchanged |
| 24 | V4 Class 2 because the bound failed, 0.251 vs 0.25 (REPORT:61) | REPRODUCED (not fully blind; see §1) | 0.2505 (VO:62). See issue 2 |
| 25 | 16 NaN failures at `s0_mag = 0` voxels; same voxel set in A1 and A2 (REPORT:46-53) | REPRODUCED | NaN rows equal `s0_mag ≤ 0` rows in all 16 jobs (`independent_branches.json` B3) |
| 26 | The V4 verifier row (10/91, "removes inversion True") is an artefact (REPORT:54-60) | REPRODUCED | Excluding `s0_mag ≤ 0` voxels, V4 gives 74/91 and does not remove the inversion (C2:68) |
| 27 | V4u/V4s at zero-magnitude voxels "not assessed" (REPORT:63-65, 197) | Now assessed (Class 2) | Excluding those voxels leaves V4u at 80/91 and V4s at 85/91 (C2:69-72) |
| 28 | Class 2: V1s 82 and 74; V2s 78; V4u 80; V4s 85 (REPORT:180-188) | REPRODUCED | VO:196-200 |
| 29 | V4u controls "would justify" acquisition: 0.897, 0.033/0.005 (REPORT:185-186) | REPRODUCED in verdict; DISCREPANT within Monte Carlo | Mine: recovery 0.917; geometry false gaps 0.045/0.018, which still pass ≤ 0.05 but sit within noise of the limit. Class 2 |
| 30 | SNR Spearman −0.578 (REPORT:189) | REPRODUCED (definition) | With full-mask medians: −0.578 (C2:52). With the 4,096 prefix: −0.543 (VO:201). The prereg does not fix the voxel set |
| 31 | Stage A 11,023 s; Stage B 12,281 + 2,276 = 14,557 s; part times (REPORT:21-38) | REPRODUCED | Run-log tails. Summed job times match to rounding (VO:116-117) |
| 32 | Peak RSS 2.9 GB; raw disk 1.7 GB + 843 MB (REPORT:40) | REPRODUCED | 2,947 MB (C2:65); `du` |
| 33 | Gate projection 5.99 h (REPORT:28) | REPRODUCED (value read); my model gives 3.76 h | Both are under 8 h, and actual job time was 4.0 h |
| 34 | "Retract that mechanism": True (REPORT:7; V:858) | REPRODUCED | Follows from Step 3 UNSTABLE (P:262) |
| 35 | PI rulings of 2026-12-15 (STATUS:14-18) | UNVERIFIABLE | They live in the RDR and `pi_briefs/`, which are forbidden |
| 36 | Resume watchdog of 16,400 s (DEVIATIONS:62-64) | UNVERIFIABLE | No artefact. Moot, because the total was 4.04 h |

**Deviation log vs code and timing.**
- **Deviation 1 (verifier tolerance).**
  - The diff `9553301..80df01a` changes only the two reference-vs-replay checks, as stated.
  - My voxelwise recomputation reproduces the defect: 12 of 56 jobs fail an absolute 1e-9 on all columns, because
    the ρ difference is up to 9.3e-9 on ρ ≈ 1e6 (relative 3.5e-15).
  - Under the prereg's per-output tolerances (P:85), all jobs pass (C2:2-3).
- **Deviation 2.**
  - The diff `80df01a..25d83c6` touches only the verifier and the tests: a 0/0 guard, diagnostic strings and
    `--no-gate`.
  - No decision rule changes.
  - The verifier and gate are unchanged after `25d83c6`.
- **Pause and resume.**
  - The pause came after 126 jobs, which equals 28 + 28 + 14 + 14 + 42.
  - The resume ran controlsB and 21 erosion jobs.
  - The times match the logs (`S/run_log_stageB.txt` tail, `S/run_log_stageB_resume.txt` tail).
- **Post-run diagnostics** are read-only scripts and are kept apart, as MANIFEST says.

## 6. Class separation

- REPORT keeps Class 2 apart: V4, V1s/V2s/V4u/V4s, the SNR association and erosion levels below 25 % are in their
  own section and in the integrity notes.
- V4 enters no Class 1 decision.
- The one blurred item is claim 15, a descriptive mechanism reading placed in the Class 1 Step 3 section. It is
  labelled "not a decision rule", but it reads as a conclusion.
- The study verifier's V4 row prints "removes inversion True" for a Class 2 variant. REPORT flags it correctly as an
  artefact.

## 7. Issues, ranked by severity

1. **Medium: the Step 3 UNSTABLE verdict, and with it "retract that mechanism", comes from two corners of the
   preregistered grid.**
   - **Cutoff 0.05.** In the w0.02 and w0.01 schemes it marks 94-100 % of mass unsupported (V:535-556).
     "Retain own" then reproduces the ordinary 79/91, and "renormalize" collapses to 0-6. The range criterion
     (P:257-260) is therefore failed by construction.
   - **w0.01 at cutoff 0.01, retain-own.** It gives 44 and 49/91 (V:547, V:554).
   - **Without either corner.** For w ≥ 0.02 at cutoffs ≤ 0.01, the cortex range is 12-17/91 (span 5): stable, near
     the primary 17 (VO:146-185).
   - **Agreement with Stage A.** Stage A attribution (VO:97) and the A8-weight check (2/91) point to geometry
     weighting as the carrier.
   - **How to read it.** Read "retract" as "the preregistered nuisance attribution is not robust to its
     support/binning grid". It is not evidence against geometry redistribution. REPORT:200-201 concedes this.
2. **Medium: the V4 class hinges on the third decimal.**
   - The worst-case value is 0.2505 against 0.25 (one shell, one subject; `S/raw/A/noise/sub-009_ses-01.npz`).
   - The reading of P:180 matters: a q95(gap)/q95(noise) reading gives 0.156 and passes (VO:62).
   - sub-012's b6000 gaps are exactly 0, because the directional variance is clipped at σ² (`S/run_stage.py` job_noise
     `var_nu` clip). So the bound is sensitive to the thermal-σ estimate.
   - The Class 2 call follows the most natural reading, but it is fragile.
3. **Medium (Class 2 only): V4 is invalid as computed.**
   - `fit_rician` takes log(σ/0) at voxels with `s0_mag = 0` (`S/src/variants.py:119`, called from `:141`).
   - The runner wrote non-finite posteriors without failing the job (`S/run_stage.py:236`).
   - 1-72 voxels per job are affected, with identical sets across arms.
   - Excluding them gives 74/91 (C2:68), so no conclusion changes.
   - Why magnitude S0 is 0 inside the real-part mask is untraced; that needs `data/subjects/**`.
4. **Low: deviation 1 changed a gate outcome after it was seen** (STOP-T → CONTINUE).
   - My recomputation confirms it was a verifier defect, not a replay failure, and the PI authorized it.
   - The verifier lies outside the run-code fingerprint (`S/src/core.py` `CODE_FILES`). Only git history makes
     verifier edits tamper-evident.
5. **Low: the runner's wall cap resets at every launch** (`S/run_stage.py:35`, `:485`, `:524`).
   - The resume relied on an external watchdog that left no artefact.
   - This does not matter here, because the total was 4.04 h of 8 h.
6. **Low: several summary definitions are not fixed by the prereg.**
   - Unsupported-mass summary (P:156).
   - Erosion retention population (P:166).
   - SNR voxel set (P:187).
   - Synthetic region-draw RNG stream (P:200-209).
   - Each is REPRODUCED under the study's choice. No verdict depends on them, except the Class 2 V4u acquisition
     flag, whose false gap is 0.033 vs 0.045 against 0.05.
7. **Low (documentation): the validation-draw text is inconsistent.**
   - P:67 writes `choice(14, 2)`, which draws [13, 9].
   - The locked config (`S/config/audit_config.json:25`, unchanged since 6531f8f) uses `replace=False`, which draws
     [12, 9], i.e. sub-009 and sub-012. That is what was run.
8. **Info: V4's 2 % σ bins move voxel posteriors by up to 0.72 s⁻¹ against the exact σ** (VO:188). This is as
   preregistered, and V4 is Class 2.

## 8. What I could not verify

- Signal assembly, masks, segmentations, sidecars and the per-direction noise stream. These live in
  `data/subjects/**`, which is forbidden, so the noise numbers, Jensen gaps, erosion depths and shell counts are
  taken from `raw/` and job JSONs.
- The noisy synthetic inputs. They are not stored, so I recomputed only the region-level metrics from the stored
  per-geometry posteriors.
- V2/V3 independently. I only reproduced them through `madi.fitters.bayes_fit`, on 8 voxels (difference 5.7e-14).
- The PI rulings and briefings (forbidden) and the resume watchdog.

## 9. What would change the conclusion

- **Step 3 verdict.** Dropping the cutoff-0.05 rows and w0.01 at cutoff 0.01 would make Step 3 stable (span 5),
  and "retract that mechanism" would then not be recorded. That would need a PI-ruled change to the frozen grid, not
  a reanalysis choice.
- **V4 class.** Reading P:180 as q95(gap)/q95(noise) would make V4 Class 1. Even then, V4 excluding NaN voxels gives
  74/91 and adds geometry-shift false gaps in A2 (0.300 vs 0.000; VO:224), so it would not flag branch 1.
- **Step 4 and the acquisition comparison.** These are robust.
  - The best Class 1 variant, V3, still leaves 62/91 opposite pairs against the ≤ 45 needed.
  - V0's A1 geometry-shift false gap is about 1.0 against the 0.05 limit.
- **Mechanism SURVIVES.** Robust: 14/14 in every count and 6/6 schemes.
- **Inputs.** Evidence that the `data/subjects/**` inputs differ from what the jobs hashed would reopen everything.
  I could check only that the hashes are internally consistent.

## Files in this folder

| File | What it is |
|---|---|
| `verify_cdmd_estimator_audit_v2.py` | Step 1 independent verifier (exit 1 because of the 16 Class 2 non-finite arrays) |
| `verify_output.txt` | Its log |
| `independent_tables.json` | All recomputed tables |
| `independent_branches.json` | Locked Step 1 verdicts |
| `step2_claim_checks.py` | Step 2 claim checks, written after the lock |
| `step2_claim_checks_output.txt` | Their output |
| `cdmd_estimator_audit_v2_blind_audit.md` | This report |
