# REPORT · CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1–4) · Stage A only

**Outcome: the study halted at the Stage A gate with STOP-T, and Stage B was not run.** All 12 integrity failures come
from one verifier check that is stricter than the prereg. Every other Stage A criterion passed. A PI ruling is needed
before anything else runs (see "Decision waiting on the PI").

Citations: `V:<n>` is `verify_cdmd_audit_v2_stageA_output.txt` line n; `D:<n>` is
`diagnose_stopT_reference_state_output.txt` line n.

## What ran and what it cost

- **Code and authority.** Stage A ran from commit 6531f8f after the PI's `approved, run` of 2026-12-14. The prereg
  and config are locked; their hashes are in `STATUS.md` and the config hash is also at V:4.
- **Provenance:**

  | Item | SHA-256 / count | Line |
  |---|---|---|
  | Code | d6db1ab8… | V:5 |
  | Library | f51d845f… | V:6 |
  | Candidates | 74,613 | V:7 |

- **Wall time:** 11,023 s (3.06 h) against the 4.5 h cap (`run_log_stageA.txt`, last lines).

  | Part | Jobs | Wall time |
  |---|---:|---:|
  | noise | 21 | 234 s |
  | replay | 42 | 3,107 s |
  | perturb | 28 | 1,571 s |
  | validate | 4 | 1,632 s |
  | fullmask | 24 | 4,240 s |
  | controlsA | 1 | 188 s |

- **Resources:** peak RSS 2.2 GB, `raw/A` 843 MB.
- **Limits:** no retries; local compute only; no new Monte Carlo; no ds008771 access.

## Gate decision (Class 1)

**Decision:** `STOP-T`, with the reason "12 integrity failures" (V:281, V:283; also `gate/stage_A_gate.json`).

**The failing check.** Every failure is `fullmask/<scan>: reference state != replay` (V:165–176). The 12 jobs are
both arms of sub-002, -004, -007, -008, -010 and -014.

- `verify_cdmd_audit_v2.py:583` compares all four posterior-mean outputs (k_io, ρ, V, v_i) against one absolute
  tolerance of 1e-9.
- ρ has values of order 10⁶, so float64 summation-order differences exceed 1e-9 in absolute terms.

**Post-gate diagnosis.** `diagnose_stopT_reference_state.py` is not preregistered. It reads `raw/A` only and does no
fitting.

| Output | Worst absolute difference | Worst relative difference | Line |
|---|---:|---:|---|
| k_io | 3.0e-13 s⁻¹ | — | D:32 |
| ρ | 9.3e-9 | 3.5e-15 | D:33 |
| V | — | ≤ 4.1e-15 | D:34 |
| v_i | — | ≤ 4.1e-15 | D:35 |

- The differing voxels are the last 1–3 voxels of each mask (D:2–29). Their cause is not established. Some passing jobs (66,632 and 68,860 voxels)
  also end in a partial 512-voxel chunk and show zero difference.
- No regional median changes (median-change column of D:2–29).
- 0/28 jobs fail the replay tolerances preregistered in prereg §3: k_io abs 1e-6, ρ/V relative 1e-9, v_i abs 1e-9
  (D:37). 12/28 fail the verifier's absolute check (D:36).

**My reading.** The failures are a verifier specification defect, not a data or fit defect. Under the frozen rules
(prereg §7, "STOP-T … halt; report; no Stage B") the gate still stops, and I did not edit the verifier or rerun it.

**Every other gate criterion passed:**

- Sampling at the 4,096 prefix: max |median − full| 0.687 s⁻¹ (limit 1.0). Opposite pairs were 79 at the prefix vs
  76 on full masks (limit ±5). PASS (V:93–94).
- Full-mask validation: median |Δ_prefix − Δ_full| 0.023 s⁻¹ (limit 0.10), max 0.130 (V:250). Sign counts were 14/14
  at both the prefix and full masks (V:251–255). Opposite pairs after the intervention were 76 vs 78 and 77 vs 79
  (V:253, 256). PASS (V:257).
- STOP-S (≤ 45/91 opposite pairs under any uniform intervention): not triggered. Counts ranged from 76 to 79
  (V:278).
- Projected Stage B wall time: 5.99 h against the 8 h cap (V:279). This is above the 4.5 h pre-launch projection.

## Step 1 replay (Class 1)

- Max replay error (V:49):

  | Output | Max replay error |
  |---|---:|
  | k_io | 1.56e-11 s⁻¹ |
  | ρ (relative) | 5.94e-13 |
  | V (relative) | 5.94e-13 |
  | v_i | 4.01e-13 |

- CSV coverage was 112/112 first-visit rows and 112/112 repeat rows. Max |median − CSV| was 4.98e-5 s⁻¹ (V:50).
- The only shell deviation was the known one, sub-002 ses-02 A1 b6000 with 60 directions (V:51).
- First-visit A1/A2 opposite pairs (V:54–57):

  | Region | Opposite pairs |
  |---|---:|
  | Cortical GM | 76/91 (reproduced) |
  | Caudate | 73/91 |
  | Putamen | 51/91 |
  | Cerebellar cortex | 52/91 |

- Cortical repeat margins were A1 2.342 and A2 2.857 s⁻¹, matching RDR 2.34 / 2.86 (V:60–61). Excluding
  sub-002 ses-02 gives 2.521 / 2.838 (V:63–64).
- Nested sampling convergence (V:91–93):

  | Prefix | Max |median − full| | Opposite pairs |
  |---:|---:|---:|
  | 256 | 2.772 s⁻¹ | 62 |
  | 1,024 | 1.225 s⁻¹ | 71 |
  | 4,096 | 0.687 s⁻¹ | 79 |

## Step 2: does the regional-proxy mechanism survive voxelwise estimation? (Class 1, recorded, never a stop)

**Classification: SURVIVES** (V:277).

- **M1, full masks, `hiB_add±0.001`.** The proxy-direction sign holds in 14/14 first visits in both arms and both
  signs (V:251–255).

  | Intervention | Arm | Full-mask Δ range (s⁻¹) |
  |---|---|---|
  | +0.001 | A1 | +0.86 to +1.13 |
  | +0.001 | A2 | −0.50 to −0.64 |
  | −0.001 | A1 | −0.85 to −1.15 |
  | −0.001 | A2 | +0.51 to +0.64 |

  Source: V:178–249.
- **M2, 4,096 prefix.** In 6/6 bin schemes, for both arms and both signs, the geometry share (P + π) has the sign of
  the total and |μ| < |P + π| in 14/14 scans (V:120–146).

  The `w0.02_zero` medians for `hiB_add+0.001`, compared with the RDR proxy (between geometry vs within geometry):

  | Arm | Total | P | π | μ | P + π | Proxy (between / within) | Line |
  |---|---:|---:|---:|---:|---:|---|---|
  | A1 | +1.048 | −0.232 | +1.407 | −0.124 | +1.18 | +1.44 / −0.11 | V:120 |
  | A2 | −0.609 | −0.108 | −0.394 | −0.111 | −0.50 | −0.60 / −0.11 | V:127 |

- **M3.** The between-band sign is stable across schemes (V:277).
- **Aggregation effect** (Δmedian − median of voxel Δ) for `hiB_add`. Medians were +0.068 and −0.087 (A1), and
  −0.029 and −0.002 (A2). All ranges stay within ±0.23 s⁻¹ (V:119, 126, 133, 140).
- **Packing attribution (descriptive, my reading).** The geometry share is carried by the within-band term π: the
  redistribution happens among geometries in the same v_i band. The between-band term P is the v_i-packing shift
  proper.
  - In A1, P has the opposite sign to the total at every bin width (−0.19 to −0.23; V:120–125).
  - Band overlap is ≥ 0.991, with v_i drift 1.50–3.83e-5 (V:120–146).
  - So the mechanism survives as geometry redistribution, but **not** as a shift between v_i (packing) bands.
- **Baseline perturbation `baseline_frac±0.01`.** It moves A1 through the conditional rate μ: geometry has the total's
  sign in 0/14 scans (V:156, 160; μ +0.678 / −0.687). It moves A2 through geometry: 14/14 (V:158, 162).
  - Signed responses are all in the proxy direction, 14/14 (V:111–116).
  - Opposite pairs stay at 76–79 under every Stage A intervention (V:99–115, V:278).

## Dictionary controls, V0 only (internal estimator validation only, not external evidence)

- **RDR §2 table:** reproduced exactly, 8/8 rows (V:260–267).
- **Region-level V0, 1,024-voxel regions:**

  | Quantity | A1 | A2 | Lines |
  |---|---|---|---|
  | 60→70 and 70→60 correct | 1.000 | 1.000 | V:268, 272 |
  | Slope | 0.262 / 0.264 | 0.068 / 0.070 | V:268, 272 |
  | Random false gaps | 0.018 | 0.000 | V:268, 272 |
  | v_i-shift false gaps | **0.998** (median shift −5.57 s⁻¹) | 0.000 (+0.20 s⁻¹) | V:268, 272 |

  - The regional-median slope is below 1, especially in A2 (0.07, so a true 10 s⁻¹ step moves the median by about
    0.7 s⁻¹), although the median voxel step is +2.38 s⁻¹ (V:273). These outputs do not establish the cause.
  - In A1 a v_i difference between regions alone produces an apparent k_io difference beyond the margin in almost
    every pair.
- **@temporal σ:** results are similar (V:270, 274).
- **Voxel level:** 60→70 correct 0.665 (A1) and 0.733 (A2) (V:269, 273). Spearman(K, v_i) is −0.216 in A1 and
  −0.029 in A2 (V:269, 273).

## Noise calibration and V4 class

- **Noise ratio:** thermal σ/S0 is 0.025–0.038 and temporal σ/S0 is 0.043–0.063, a ratio of 0.51–0.70 (V:11–31).
- **V4 is Class 2 (exploratory), not Class 1** (V:46). The second-order Rician-averaging bound fails narrowly: 0.251
  against the 0.25 limit for sub-009 Δ19 b6000 (V:35). The other sub-009 shells are 0.209 / 0.232 / 0.214
  (V:34, 37, 38).
  - This is a preregistered outcome. The smoke (sub-002) had predicted a pass.

## Not run (Stage B), and therefore not answered

- **Not run:**
  - Step 3 cross-arm-reference attribution (schemes × cutoffs × treatments, unsupported mass).
  - Estimation variants V1–V4 and Class 2 variants.
  - Variant-matched controls in both directions, constant-rate nulls and CSF tests.
  - SNR analysis and erosion.
  - Stage B extra interventions (s0/s1, all-b).
  - Non-cortical and repeat-session perturbations.
- **Unanswered:** nuisance attribution (Step 3), and whether any estimation change improves recovery without adding
  false differences (Step 4).

## What could not be checked

- **Cause of the floating-point differences.** The diagnosis locates them in the last 1–3 voxels of six masks. Their root
  cause is not traced, and partial-chunk position alone does not explain them.
- **Verifier RuntimeWarning (V:1–2).** It is a 0/0 in a relative-error array at `verify_cdmd_audit_v2.py:317`.
  Every relative column actually reported (ρ, V) is finite (V:49), so the 0/0 sits in a column judged by absolute
  error.
- **Latent defect for Stage B.** The same all-column absolute 1e-9 comparison exists at `verify_cdmd_audit_v2.py:471`.
  It passed in Stage A, where those jobs had 4,096 rows (an exact multiple of the 512-row chunk). If uncorrected, it
  could fail on Stage B full-region perturbation jobs.

## Decision waiting on the PI

1. **Rule the 12 failures a verifier specification defect.**
   - Authorize a logged deviation (`DEVIATIONS.md`) that changes the reference-vs-replay checks
     (`verify_cdmd_audit_v2.py:471` and `:583`) to the prereg §3 per-output replay tolerances.
   - Then re-run `verify --stage A` from the existing raw outputs, with no refitting.
   - If that gate is CONTINUE, run Stage B under the frozen plan: projected 5.99 h, cap 8 h.
   - CONTINUE is expected, because every other gate field in `gate/stage_A_gate.json` passes, but it has not been
     executed.
2. **Or close the study at Stage A** with the Step 1–2 results above. Steps 3–4 would stay unanswered.
