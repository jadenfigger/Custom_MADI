# LAB_NOTES · inversion-directions (append-only)

## 2026-12-16 15:41 · launch
- **Hypothesis:** n/a (setup). Trigger: PI launch `start exploratory sprint: inversion-directions [cap: 60 min, 1 process, ≤6 threads, 6 GB, 150 MB]`.
- **Quick test:** branch `sandbox/inversion-directions-2026-12` cut from `research/exchange-identifiability-2026-12` (273a4c6; the previously checked-out `sandbox/cohort-inversion-2026-12` pointed at the same commit with no sprint commits and no sandbox folder, so no active same-topic sprint). Three modified + two untracked campaign files left untouched and unstaged.
- **Result:** folder created; STATUS from template.
- **Sanity check:** n/a (setup)
- **Verdict:** keep — setup only

## 2026-12-16 15:50 · fence note (disclosure)
- While searching for "stated synthetic per-volume SDs" I printed 4 lines of `analysis/cdmd_cohort/outputs/sigma/sigma_summary.csv` and 3 per-scan rows of the noise-calibration table in `verify_cdmd_audit_v2_stageB_output.txt` (lines 9–12). These are participant-level derived values; I stopped reading and **use none of them**. No stated synthetic per-volume SD was found in the config or RDR. Decision: report every noise distance per unit synthetic per-volume relative SD σ_vol (distances scale as 1/σ_vol), with the shell means' error σ_vol²/n_dir (A1 64/64/64, A2 32/64/64) and one shared 50-volume baseline error σ_vol²/50 entering both arms (Σ = σ_vol²[diag(1/n) + s sᵀ/50]). Illustrative σ_vol values quoted later are labelled assumptions, not calibrations.

## 2026-12-16 15:43 · P1 verify (metadata, estimator, gradient)
- **Hypothesis:** a standalone numpy V0 (fixed S0, stored q, 0.40≤v_i≤0.99, no free water, no trust floor, σ_m=0.010934) reproduces the audit core and its covariance gradient equals FD.
- **Quick test:** `python edir.py verify` (seeds 20261216 core cross-check, 7 FD), 64 + 40 library points, 16.2 s.
- **Result (`out/verify.json`):** b0 columns all 1.0; A1 cols [3,6,7] = Δ19 b 2400/4750/6000; A2 cols [12,15,18] = Δ49 b 2300/4250/6750; 18 819 candidates, 369 geometries × 51 labels (full grid), kios == nominal labels, v_i 0.4002–0.9867, q>0. **Only b=6000 is a native column; the other five shells are pchip-interpolated in b (metadata `interpolated_b_values`), so all of A2 rests on interpolation.** Core cross-check max |ΔK| 2.6e-13 (A1), 3.4e-13 (A2). Cov/σ_m² vs centred FD: max rel err 5.8e-6 (h=1e-4), 5.8e-8 (h=1e-5) both arms. Uniform gain of S0 and shells: max |Δy| = 0. Rate step 60→70 brute-force posterior loop vs vectorized: 2.8e-14.
- **Sanity check:** core replay + FD at two steps + gain invariance + direct sum — PASS
- **Verdict:** keep — estimator and gradient trustworthy for the map

## 2026-12-16 15:44 · P2 noiseless response map (orig grid)
- **Hypothesis:** some single shared change in the six shells moves A1 and A2 K in opposite directions across many geometries.
- **Quick test:** `python edir.py map orig`; all 369 supported geometries × labels {20,40,60,90} (sampling measure = every grid geometry once, equal weight; not posterior mass, not prevalence); families: rate step (+5, 60→70 for k60), packing ρ+1 index at same V, size/density trades V+1/ρ−1 and V+2/ρ−3, free water f=0.01 (library FW atom), additive +0.001 on all six DW shells, relative denominator +1%, uniform gain; finite V0 refits plus linear g·d; 35 s. Tables `out/summary_orig.json`, `out/analyze_orig.txt`.
- **Result:** rate step reproduces RDR §2 / Stage B lines 714–721 exactly (A1 301/369 positive at 60→70 med +1.25; A2 344 med +1.84; 20→25 307/331, +2.28/+3.63). Opposite signs with weaker |ΔK|≥0.1 s⁻¹ at k=60: rate step 55/369 (48 are A1↓A2↑, v_i med 0.57, V med 0.8 pL); hiB +0.001 84/369 (all A1↑A2↓, V 0.1–10 pL; majority 275 both ↓); denom +1% 27 (high v_i ≥0.85, V≤1 pL); packing ρ+1 65/319 (mixed directions); trade V+2/ρ−3 86/346. Zero ties except uniform gain (369/369 exact ties). **No opposite response at V>10 pL in any family at k=60.** No family gives opposite signs in a majority of geometries. Linear-vs-finite sign agreement 0.99+ for measurement nuisances but only 0.82–0.94 for geometry steps (steps are large: noise distance 0.09–0.3/σ_vol).
- Per unit noise distance (σ_vol=1, shared 50-vol baseline): rate step A1 +28, A2 +28; hiB offset −24/−33; denom +1% +26/+12; free water +26/+13; packing −13/−12; trade V+2/ρ−3 +29/+12 (medians).
- Residuals: ρ+1 step Δlogρ +0.110, ΔlogV ±0.003, Δv_i +0.046…+0.103; V+2/ρ−3 trade Δv_i −0.014…−0.006 (closest to fixed packing); V+1/ρ−1 Δv_i +0.02…+0.05 (not fixed packing).
- **Sanity check:** RDR §2 control counts/medians reproduced; uniform-gain exact ties — PASS
- **Verdict:** tweak — map valid; the "residual after nuisance span" column is degenerate (6 directions span ℝ⁶, so residual ≡0) → replaced in P3

## 2026-12-16 15:45 · P3a rate contrast vs nearest nuisance/geometry direction (noise metric)
- **Hypothesis (pivot from P2's degenerate span column):** the 60→70 six-shell change is distinct from single plausible nuisance or geometry directions by more than noise.
- **Quick test:** `python p3.py orig` part (a); 369 geometries at k=60; Σ = σ_vol²[diag(1/n_dir) + s sᵀ/50] (shared baseline); best least-squares coefficient per single direction and best pair; 0.3 s of the 20 s run. `out/p3_orig.json` → `a_nearest`, stdout `out/p3_orig_stdout.txt` lines 1–45.
- **Result:** rate step noise distance median 0.094/σ_vol. P2 cosines (median |cos|): denom 0.969, free water 0.970, packing ρ+1 0.964 (opposite sign), trade V+2/ρ−3 0.972, hiB 0.843. Residual / rate distance after best single direction (median, q90): packing ρ+1 0.27 (0.87) at coef −0.83 step (≈ Δv_i −0.057 at fixed V); free water 0.24 (0.38) but needs f≈0.16; denom 0.25 (0.39) but needs +15%; hiB 0.54. Best measurement pair 0.094 but coefs ~−35× (cancelling large offsets; implausible); best geometry+measurement pair 0.091 (coef −0.11). **Illustration only (σ_vol=0.03 assumed, not calibrated):** rate step = 3.1 noise SD; residual after a ~6% v_i decrease = 0.44 SD. So a small packing decrease mimics a +10 s⁻¹ rate step inside per-voxel noise for the median geometry; the measurement-only mimics need implausibly large magnitudes.
- **Sanity check:** a single-direction residual equals md·√(1−cos²) consistent with P2 cosines (packing 0.964 → 0.27) — PASS
- **Verdict:** keep — the six-shell rate direction is nearly one-dimensional and nearly collinear with packing

## 2026-12-16 15:45 · P3b reversal stability (step size, label neighbour)
- **Hypothesis:** the 48 A1↓/A2↑ rate-step reversals (weaker ≥0.1) are not a single-step artefact.
- **Quick test:** finite V0 for 60→65, 65→70, 50→60, 70→80 on all 369 geometries (same run).
- **Result:** of 48 base reversals, same pattern in 45 (60→65), 43 (65→70), 33 (50→60), 32 (70→80). Population of A1↓A2↑ stays 49–54 per step.
- **Sanity check:** 60→70 counts identical to P2 (301/344, 48) — PASS
- **Verdict:** keep — survives step-size change; label-neighbour persistence only ~2/3

## 2026-12-16 15:45 · P3c generating-geometry conditioning + mass/within decomposition
- **Hypothesis:** reversals come from posterior geometry-mass shifts, not from the within-geometry rate reading.
- **Quick test:** 8 random reversals, 8 strong both-positive, 5 weak-A1 (seed 20261216); posterior restricted to the generating geometry (q within it); symmetric decomposition ΔK = Σ Δp·μ̄ + Σ p̄·Δμ.
- **Result:** conditioned on true geometry both arms give +10.0…+12.9 for a +10 step in **every** case shown (reversals included). In reversals the mass term is −8.8…−14.9 (A1) vs −3.0…−9.7 (A2), within-geometry term +8…+10.8 both arms; the generating geometry carries only p_g 0.00–0.04 posterior mass. Weak-A1 cases: mass ≈ −within. Strong both-positive (mostly V<0.15 pL or V>6 pL): mass term small (−0.0…−3.5). Closure ≤3.6e-14.
- **Sanity check:** decomposition closure < 1e-13; conditioned K ≈ imposed +10 — PASS
- **Verdict:** keep — opposite rate responses are an estimator (geometry-reweighting) response; the raw within-geometry rate signal is distinct and same-signed

## 2026-12-16 15:46 · P4 opposite-response strength per noise unit (k=60, orig)
- **Hypothesis:** measured in noise-scaled distance, measurement nuisances produce opposite A1/A2 responses as strongly as the rate step does.
- **Quick test:** post-hoc on `out/map_orig.npy` (no new posteriors); weaker |ΔK| / noise distance among opposite cases (weaker ≥0.1). Output `out/opp_per_noise_k60.txt`. <1 s.
- **Result:** median weaker-response per unit noise distance (σ_vol=1): additive high-b offset 26.9 (q90 45.2, n=84, all A1↑A2↓); size/density trade V+1/ρ−1 8.7 (n=87); denom 8.8 (n=27); free water 8.2 (n=28); rate step 6.4 (n=55); V+2/ρ−3 trade 5.7 (n=86); packing 2.9 (q90 23.9, n=65). Illustration at assumed σ_vol=0.03: a one-noise-SD high-b offset drives opposite K shifts of ~0.8 s⁻¹ (weaker arm), ~4× the rate step's opposite cases.
- **Sanity check:** counts equal P2 table (55/84/27/28/65/86) — PASS
- **Verdict:** keep — the additive high-b offset is the most efficient opposite-sign driver per noise unit, but in a minority (84/369) of geometries; majority (275) move both arms down

## 2026-12-16 15:47 · P2-fix neighbour indexing (pivot) + regression
- **Hypothesis:** n/a (code fix). First x2 attempt failed (`KeyError` in `build_cases`, stdout overwritten later; grid metadata of the x2 library still lists the 64-value grid). Pivot: index (ρ,V) on unique nominal values present; on the refined library start only from original-grid geometries and double index offsets so steps are physically the same.
- **Quick test:** `python edir.py map orig` rerun, 35 s.
- **Result:** orig results identical (rate step pattern {++292,+-9,-+52,--16}; packing n=319; hiB opp 84).
- **Sanity check:** bitwise-equal summary counts vs P2 — PASS
- **Verdict:** keep — fix does not change orig map

## 2026-12-16 15:48 · P5 interpolation check on `madi_cdmd_d8_D19-49_rhoV2x.npz`
- **Hypothesis:** the reversals and the mass-shift mechanism are not artefacts of the coarse candidate grid.
- **Quick test:** `python edir.py map x2; python analyze.py x2; python p3.py x2`; 74 664 candidates (1 467 geometries?) used as the posterior; inputs = the same 369 original-grid geometries; 4 min 05 s. Outputs `out/summary_x2.json`, `out/analyze_x2.txt`, `out/p3_x2_stdout.txt`.
- **Result (k=60):** rate step opposite 60 (orig 55), A1↓A2↑ 54 (52); A1 301 positive (301), A2 346 (344); hiB opposite 82 (84); packing 68 (65); trade V+2/ρ−3 85 (86); denom 24 (27). Reversal stability on x2: 49/52 (60→65), 50/52 (65→70), 36/52 (50→60), 38/52 (70→80). Conditioning on true geometry again gives +10.0…+12.9 in all 8 sampled reversals; mass term −8.0…−15.0 (A1), −3.8…−9.7 (A2). Nearest-direction results identical to orig (they depend only on input signals, which are the same entries).
- **Sanity check:** uniform-gain ties 369/369; decomposition closure ≤6.2e-14 — PASS
- **Verdict:** keep — map is stable to the 2× ρ,V refinement; note both libraries share the same b-interpolated columns, so this does **not** test b interpolation (5 of 6 shells interpolated, see P1)

## 2026-12-16 15:52 · P6 candidate law: ΔK_arm ≈ a·Δk + b_arm·ΔE[v_i] (control: ΔE[log V])
- **Hypothesis:** a shared change shifts posterior packing the same way in both arms, and the arms convert it into K with opposite-sign coefficients.
- **Quick test:** `python p6.py`; all 2 485 non-gain cases at k=60 (orig), finite V0; 7 s. `out/p6_law.json`, `out/p6_stdout.txt`.
- **Result:** pooled fits weak: A1 R² 0.11 (b = −36 s⁻¹ per unit E[v_i]), A2 R² 0.23 (b = +0.7); log V control R² 0.08 / 0.24 — packing not better than size as a single law. Among 432 opposite cases, E[v_i] moves the same way in both arms in 376; K moves against E[v_i] in A1 72% and with it in A2 72%. Median ΔE[v_i] tiny (packing step: +0.0004 A1 for a true +0.069).
- **Sanity check:** fitted rate coefficient a > 0 in both arms (0.23, 0.34), matching the P2 rate-step medians/10 — PASS
- **Verdict:** tweak — qualitative arm asymmetry (A1 K anti-tracks fitted packing, A2 does not; matches Stage B Spearman −0.216 vs −0.029, verify output lines 722/726) but no simple linear law; local mass shifts are not summarized by ΔE[v_i]

## 2026-12-16 15:52 · P7 surprise follow-up: does the noiseless posterior track packing?
- **Hypothesis:** the tiny ΔE[v_i] in P6 means the posterior barely resolves packing.
- **Quick test:** `python p7.py`; 369 geometries × k∈{20,60}, noiseless self-input; 10 s. `out/p7_stdout.txt`.
- **Result:** corr(true v_i, E[v_i]) 0.61–0.75, slope 0.27–0.49; corr(log V, E[log V]) 0.94–0.99; posterior mass on generating geometry median 0.008–0.010, within |Δv_i|<0.02 0.07–0.13. Noiseless K median at true 60: 69.4 both arms; at true 20: 60.3 (A1), 48.5 (A2).
- **Sanity check:** posterior mass sums and the P2 rate-step medians unchanged (same `post`) — PASS (partial: no independent check of the cross-geometry slope)
- **Verdict:** keep (as context) — size is resolved, packing only weakly; with P3a (rate ↔ packing |cos| 0.96) this says the three-shell arms cannot separate rate from packing locally, and each arm resolves the ambiguity with different geometry mass. Unresolved: why local ΔE[v_i] (P6) ≪ cross-geometry slope × Δv_i → parked

## 2026-12-16 15:54 · correction to P5 entry
- The x2 posterior used 74 613 candidates (= config `expected_candidates` 74 613 in the Stage B output header) over 1 463 geometries, not "74 664 / 1 467?" as written at 15:48 (74 665 is the raw entry count incl. free water and out-of-range v_i). Checked with `edir.Lib(X2)`. No result changes.
- **Sanity check:** count matches audit expected_candidates — PASS
- **Verdict:** keep — bookkeeping correction only
