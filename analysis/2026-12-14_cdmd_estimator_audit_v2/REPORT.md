# REPORT · CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1–4) · Stages A and B

**Outcome: Stage B ran to completion inside the cap, and the verifier reports `INTEGRITY: FAIL (16)` (V:860).** All
16 failures are NaN values in the Class 2 variant `V4_magnitude_rician` (V:778–793). They come from cortical voxels
whose magnitude baseline is exactly 0 (D2:9–26). Every Class 1 output is finite. Under the frozen Stage B rules,
Step 3 attribution is **UNSTABLE** (V:711). No Class 1 estimation variant removes the inversion or improves recovery
(V:795–806), so line-170 branch 1 is not flagged. The verifier records line 170 "retract that mechanism": True
(V:858). The study now stops for review and briefing (RDR line 369; prereg §7).

Citations:
- `V:<n>` is `verify_cdmd_audit_v2_stageB_output.txt` line n (this run of the verifier, 2026-12-15).
- `A:<n>` is `verify_cdmd_audit_v2_stageA_output.txt` line n (the gate-writing Stage A run after deviation 1).
- `D2:<n>` is `diagnose_v4_nonfinite_output.txt` line n. It is read-only, not preregistered, and logged in
  `DEVIATIONS.md`.

The Stage A-only report, including its STOP-T diagnosis, is at commit bead5f9 (`REPORT.md`).

## What ran and what it cost

- **Authority.** RDR lines 357–369 (PI rulings 2026-12-14, item 4) authorize steps 1–4 only. Step 5 was not run.
- **Stage A** ran from 6531f8f in 11,023 s against the 4.5 h cap. Its gate was rewritten after the PI approved
  deviation 1 and now reads CONTINUE, INTEGRITY PASS (A:269, A:271).
- **Stage B** ran under the Stage A gate CONTINUE (V:6) with unchanged run code, config and library (V:2–4).
  - It was paused on PI request after 126 jobs (12,281 s; `run_log_stageB.txt`).
  - It was resumed on 2026-12-15 and finished the remaining 22 jobs in 2,276 s (`run_log_stageB_resume.txt`). Finished
    jobs were skipped by the provenance check.
  - Total Stage B wall time was 14,557 s (4.04 h) against the 8 h prereg cap. The prereg projected about 4.5 h, and
    the Stage A gate projected 5.99 h (A:267).

  | Part | Jobs | Summed job time |
  |---|---:|---:|
  | perturb_cortex | 28 | 2,464 s |
  | perturb_controls | 28 | 2,764 s |
  | perturb_repeat | 14 | 2,495 s |
  | step3 | 14 | 757 s |
  | variants | 42 | 3,704 s |
  | controlsB | 1 | 2,202 s |
  | erosion | 21 | 6 s |

- **Resources:** peak RSS 2.9 GB. Raw disk use is 1.7 GB for `raw/B` and 843 MB for `raw/A`, against the 8 GB cap.
- **Limits:** no retries; local compute only; no new Monte Carlo; no ds008771 access. The trust floor was guarded off.
  The verifier's per-job integrity check covers guard calls and the candidate count (74,613; V:5).

## Integrity (V:778–793, V:860)

- The 16 failures are `variants/<scan>: non-finite values in V4_magnitude_rician`. They cover both arms of the first
  visits of sub-004 to sub-010 and sub-012.
- **The diagnosis (D2) reads raw/B only.**
  - Each affected job has 1–72 of 4,096 voxels with NaN V4 posteriors (D2:9–26).
  - In every one of those voxels the magnitude baseline `s0_mag` is 0 and the magnitude shell signal is 0
    (D2:9–26). V4's per-voxel noise level is σ_th/S0_v (prereg §6), so it is undefined there.
  - The voxel set is identical in A1 and A2 for each subject (D2:32–39).
  - Every other variant is finite at those voxels, including V4u and V4s (D2:9–26).
- **Effect on the V4 summary row.**
  - The verifier forms per-scan medians with `np.median`, so V4's median is NaN for 8 of the 14 first visits
    (D2:41).
  - The opposite count treats a comparison with NaN as "not opposite". Only 15 of the 91 pairs could be compared
    (D2:42).
  - The V4 row at V:807–808 (`opposite (10, 91)`, `Spearman +nan`, `removes inversion True`) is therefore an
    artefact of the NaNs and carries no information.
- **Class 1 is unaffected.** V4 is Class 2 because the Rician-averaging bound failed: 0.251 against the 0.25 limit
  (V:34, V:45). V4 enters no Class 1 decision, and no Class 1 array failed a finiteness check.
- **Not traced:** why the magnitude volume is exactly 0 inside the real-part cortical mask. This would need reading
  `data/subjects/cdmd/`, and I did not do it. V4u and V4s fit the same zero-signal voxels and return finite values;
  how much those voxels move their medians is not assessed.

## Stage A (Class 1; recorded before Stage B)

- **Gate:** CONTINUE. **Mechanism:** SURVIVES. M1 held on full masks and M2 in 6/6 bin schemes (A:265, A:269).
- **Replay:** the replay errors are within the prereg §3 tolerances (V:48). CSV coverage is 112/112 first-visit and
  112/112 repeat rows (V:49).
- **Cortical first visits:** 76/91 opposite pairs reproduced on full masks (V:53).
- **4,096 prefix:** passes the sampling criterion with max |median − full| 0.687 s⁻¹ and 79/91 opposite pairs (V:92–93).

## Stage B, Step 2 remainder (Class 1)

- **Cortex, first visits, 4,096 prefix.** Every s0/s1/all-shell intervention moves A1 and A2 in opposite directions
  in 14/14 scans each. The opposite count stays at 75–80/91 (V:98–127).
- **Attribution (`w0.02_zero`).**
  - The geometry share (P + π) has the sign of the total in 14/14 for every intervention and arm (V:131–169).
  - |μ| < |P + π| holds in 10–14/14, except in A2 under `all_add±0.001`, where it holds in 0/14 (V:165, V:169).
    There the conditional rate μ carries the A2 all-shell response.
- **Control regions, first visits, all 16 interventions.**

  | Region | Opposite-count range | Lines |
  |---|---|---|
  | Caudate | 72–74/91 | V:174–221 |
  | Putamen | 45–54/91 | V:224–271 |
  | Cerebellar cortex | 52–57/91 | V:274–321 |

  - In cerebellar cortex, the s0, s1 and all-shell interventions move both arms in the same direction (V:292–321).
- **Repeats, all four regions:**

  | Region | Opposite-count range | Lines |
  |---|---|---|
  | Cortex | 17–19/21 | V:326–373 |
  | Caudate | 15–18/21 | V:376–423 |
  | Putamen | 8–12/21 | V:426–473 |
  | Cerebellar cortex | 5–9/21 | V:476–523 |

## Stage B, Step 3 nuisance attribution (Class 1)

- **Cortex, ordinary A1/A2:** 79/91 opposite pairs at the 4,096 prefix (V:527).
- **A8-weight check** (each voxel's own A8 geometry weights × each arm's conditional rates): 2/91 (V:528).
- **Adverse control** (full geometry freezing; reported, never adopted): 10/91 (V:529).
- **Cross-arm reference, primary** (`w0.02_zero`, cutoff 0.01, retain own): **17/91**, with median unsupported mass
  0.0042 (V:533, V:711).
- **Range over 6 schemes × 3 cutoffs × 2 treatments: 0–79/91** (V:711).
  - That range exceeds the 15-pair limit, so attribution is **UNSTABLE** by the frozen rule. The primary unsupported
    mass (0.4 %) is under the 10 % limit, so the instability comes from the count-range criterion alone.
  - Most of the spread comes from the cutoff-0.05 rows, where median unsupported mass is 0.94–1.00 in the
    `w0.02` and `w0.01` schemes (V:535–556). Under "retain own" those rows revert to the ordinary count of 79; under
    "renormalize" they fall to 0–6.
  - At cutoffs 0.001 and 0.01 alone, the cortical range is still 12–49/91 (V:531–569). That also exceeds 15. The
    largest values are `w0.01` with "retain own" at cutoff 0.01: 44 and 49 (V:547, V:554).
- **Control regions, primary combination:**

  | Region | Ordinary | Primary | A8-weight check | Lines |
  |---|---:|---:|---:|---|
  | Caudate | 73/91 | 20/91 | 4/91 | V:573–580 |
  | Putamen | 51/91 | 20/91 | 0/91 | V:619–625 |
  | Cerebellar cortex | 57/91 | 26/91 | 4/91 | V:665–671 |

- **My reading (descriptive, not a decision rule).** In every region, two operations remove most of the opposite
  pairs: replacing each band's conditional distribution with the cross-arm reference while keeping the voxel's band
  masses, and applying the voxel's own A8 geometry weights. The A8-weight check keeps each arm's own conditional rates
  per geometry and still falls to 2/91 (V:528). So the carrier is the within-band geometry weighting each arm assigns,
  not band occupancy and not the rate attached to a given geometry. This was corrected after the zero-history
  briefing; the first draft said "within-band conditional rates". The frozen rule nevertheless classifies
  the attribution as unstable, because the result depends on the support cutoff and bin width.

## Stage B, Step 4 estimation variants (Class 1: V0–V3; V4 is Class 2 here)

These are first-visit cortical opposite counts at the 4,096 prefix, with region-level synthetic controls (V:795–806):

| Variant | Opposite | Leave-one-person-out | Recovery A1 / A2 | Slope A1 / A2 | False gaps, max(random, geometry-shift), A1 / A2 | Removes / improves / no extra FP |
|---|---:|---|---|---|---|---|
| V0 baseline | 79/91 | 66–71/78 | 1.000 / 1.000 | 0.263 / 0.069 | 0.998 / 0.000 | F / F / T |
| V1 thermal + discrepancy | 74/91 | 61–67/78 | 1.000 / 1.000 | 0.283 / 0.076 | 0.995 / 0.000 | F / F / T |
| V2 bounded baseline | 78/91 | 65–70/78 | 1.000 / 1.000 | 0.258 / 0.065 | 0.995 / 0.000 | F / F / T |
| V3 Bretthorst | 62/91 | 49–57/78 | 1.000 / 1.000 | 0.205 / 0.181 | 0.290 / 0.000 | F / F / T |

- **Line-170 branch 1 is not flagged:** no Class 1 variant meets all three criteria (V:796–805).
- **Acquisition comparison** (recovery ≥ 0.80 and geometry-shift false gaps ≤ 0.05 in both arms): justified for none
  of the Class 1 estimators (V:797, 800, 803, 806). It fails on A1 geometry-shift false gaps.
- **V3** lowers A1 geometry-shift false gaps from 0.998 to 0.290 (V:722, V:736) and raises the A2 slope from 0.069
  to 0.181 (V:796, V:805). It still
  leaves 62/91 pairs opposite (V:804–805).
- **Cortical voxels with a non-positive shell signal:** median 0, max 0.0007 per scan-arm, so V2/V3 amplitude
  exclusion is negligible (V:794).

## Synthetic controls and CSF (internal estimator validation only; same dictionary, no new MC)

- **RDR §2 table:** reproduced 8/8 (V:714–721).
- **V0 region-level geometry-shift false gaps:** A1 0.998 (median shift −5.57 s⁻¹); A2 0.000 (V:722, 726).
- **CSF mixtures (V0), voxel median bias against f = 0:**

  | f | A1 | A2 |
  |---|---:|---:|
  | 0.05 | +0.39 s⁻¹ | +0.15 s⁻¹ |
  | 0.10 | +0.78 s⁻¹ | +0.32 s⁻¹ |
  | 0.20 | +1.58 s⁻¹ | +0.72 s⁻¹ |

  Source: V:751–753, V:773–775. Region-level recovery stays at 1.000 at every f (V:750–753, 772–775).

## Mask erosion (Class 1 where median retention ≥ 25 %)

| Region, depth 1 | Opposite after erosion | Opposite at depth 0 | Line |
|---|---:|---:|---|
| Caudate (retention 0.322) | 71/91 | 73/91 | V:848 |
| Putamen (retention 0.410) | 64/91 | 51/91 | V:851 |
| Cerebellar cortex (retention 0.560) | 50/91 | 52/91 | V:854 |

- Cortex at depth 1 keeps a median of 8.1 % of voxels, so it is Class 2 (78/91; V:845). At depth 2 cortex is empty
  (V:846).

## Class 2 (exploratory; never decisive; kept apart)

- **V4 magnitude Rician:** invalid as computed (see Integrity).
- **V1s:**
  - σ_d × 0.5 gives 82/91 and meets the "improves recovery" test through slope (V:810–811).
  - σ_d × 2 gives 74/91 (V:813).
- **V2s ±5 %:** 78/91 (V:816).
- **V4u (uncorrected magnitude):** 80/91.
  - Its controls would justify the acquisition comparison: recovery 0.897 / 1.000 and geometry-shift false gaps 0.033 /
    0.005 (V:819–821).
  - It fits the zero-magnitude voxels as data (D2:9–26).
- **V4s (Rician at the temporal σ):** 85/91 (V:822).
- **Baseline SNR against the A1 − A2 cortical difference:** Spearman −0.578, n = 14 (V:841). Head-position and motion
  metadata are unavailable.
- **Erosion levels with retention < 25 %:** V:845–846, 849, 852, 855.

## What could not be checked

- **V4 as preregistered.** Its arrays are NaN at the zero-magnitude voxels, and its summary row is an artefact. The
  source of the zero magnitude values was not traced into `data/subjects/cdmd/`.
- **The effect of zero-magnitude voxels on V4u and V4s medians** (finite outputs from zero-signal data).
- **Head position and motion:** no metadata in the prep outputs (prereg §6).
- **Step 5 (prediction):** not authorized.
- **Whether the Step 3 instability reflects support or binning, not the nuisance mechanism.** The frozen rule does not
  separate the two, and I did not test it.

## Decision waiting on the PI

The study stops here for review (RDR line 369). Under the frozen rules the Class 1 result stands:
- Step 3 is UNSTABLE.
- No estimator processing change qualifies (branch 1 is not flagged).
- The acquisition comparison is not justified by any Class 1 estimator's controls.
- "Retract that mechanism" is recorded (V:858).

The open item is the integrity failure:

1. **Accept Stage B with the 16 failures ruled Class 2 only.** V4 would be recorded as invalid as computed. Then decide
   whether to fold the Class 1 outcome into the RDR via `pi_signoff_and_sync.md`.
2. **Or authorize deviation 3.** The verifier would exclude voxels with `s0_mag ≤ 0` from the magnitude variants (V4,
   V4u, V4s) and re-verify from the existing raw outputs, with no refitting. V4 would stay Class 2 either way.
