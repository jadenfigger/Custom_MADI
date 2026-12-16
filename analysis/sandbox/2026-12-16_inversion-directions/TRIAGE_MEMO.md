# TRIAGE MEMO · inversion-directions (E-DIR) · 2026-12-16 · Class 2 only

Scope: noiseless V0 (fixed S0, stored q, 0.40≤v_i≤0.99, σ_m 0.010934) on the original grid, all 369 supported geometries × labels {20,40,60,90}, equal grid weight (not posterior mass, not prevalence). Noise distances are per unit synthetic per-volume SD σ_vol with a shared 50-volume baseline; no calibrated σ_vol was used (fence note 15:50). Sources: `LAB_NOTES.md` entries cited by time. Checks: core replay 3e-13, FD 6e-8, RDR §2 control reproduced (15:43, 15:44).

**What moves A1 and A2 apart (k=60, weaker arm ≥0.1 s⁻¹).** No single change gives opposite signs in a majority of geometries (15:44). Opposite counts/369: high-b offset +0.001 84 (all A1↑A2↓), size/density trades 86–87, packing ρ+1 65, rate step 55, denominator/free water 27–28. None at V>10 pL. Per noise unit, the high-b offset is the strongest opposite driver (weaker-arm 26.9 vs 6.4 for the rate step; 15:46).

## Kill
- **Measurement-only mimic of a rate step** (15:45): matching the 60→70 shell change needs ~15% denominator error or f≈0.16 free water, or cancelling offset pairs ~35× the test size. These sizes are implausible.
- **One linear packing law** ΔK ≈ aΔk + bΔE[v_i] (15:52): R² 0.11 / 0.23, no better than the log-V control.

## Park (revive if …)
- **High-b additive offset as inversion driver** (15:46): efficient but minority (84/369; 275 move both arms down). Revive if independent data show offset instability of ≳0.3 σ_vol/√n_dir between people.
- **Local ΔE[v_i] ≪ cross-geometry slope** (15:52 P6 vs P7): unexplained. Revive if a candidate estimator relies on fitted v_i.
- **Label-local reversals** keep their pattern under half steps (43–50 of 48–52) but only ~2/3 under neighbouring labels (15:45, 15:48). Revive with a precision check if a narrow k-band matters.

## Candidates
**1 · Rate step ≈ packing decrease in six-shell space.** The 60→70 change has median |cos| 0.96 with a ρ+1 packing step in the noise metric. A −0.83 step (Δv_i ≈ −0.057 at fixed V) leaves 0.27 of the rate distance (q90 0.87; 15:45). The posterior resolves size (r 0.94–0.99) but only weakly resolves packing (r 0.6–0.75, slope ≈0.3) (15:52). At an *assumed* σ_vol 0.03 the rate step is ~3.1 noise SD and the residual ~0.4 SD. → **More measurements or independent structural information should come first.** *Vulnerability:* inputs are dictionary entries (shared MC noise). 5/6 shells are pchip-interpolated in b, and the x2 check (15:48) does not test that. Equal-weight grid measure; local steps only. *Smallest clean test:* fresh-seed MC at ~20 off-grid geometries, each with +10 s⁻¹ and Δv_i −0.06 partners. Compute six-shell discriminability (noise distance after the best packing match) with and without one extra native-b shell or time. Needs a PI ruling for new walkers. Rough cost: small MC batch plus minutes of CPU.
**2 · Opposite rate responses come from posterior geometry-mass shifts.** Conditioned on the generating geometry, both arms return +10.0…+12.9 for +10 in every sampled reversal. The reversals come from a mass term (A1 −8.8…−15.0 vs A2 −3.0…−9.7), while the within-geometry term is +8…+10.8 (15:45, x2 15:48). The generating geometry holds only p_g ≈0.01. → **Estimator comparisons should come first** for the rate contrast itself. *Vulnerability:* conditioning uses the same MC signal for generation and fitting; same interpolated b columns. *Smallest clean test:* refit fresh-seed MC signals at the 52 reversal geometries. Compare V0 with an estimator that marginalizes geometry differently, for example a size-only conditioned or profile rule. Report sign accuracy and false gaps under the 15:44 nuisance set. Local CPU after the MC batch.

**Suggested law for a future synthetic cohort (not launched).** The pure-rate increase gives ΔK₁−ΔK₂ < 0 (median −2.7 per noise unit). The packing decrease that mimics it gives the opposite sign (+3.7, sign-flipped from the ρ+1 increase, so this assumes local symmetry; `out/analyze_orig.txt`). **Competing control:** the near-fixed-packing size/density trade also gives +6.9, so the sign cannot tell packing from size.

Not established: population frequency, human offsets, biological ordering, or the noisy behaviour of these effects.
