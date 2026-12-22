# TRIAGE MEMO · cohort-inversion (E-COH) · 2026-12-16 · Class 2 (hypothesis-generating) only

Synthetic cohorts (14 people, 7 repeats, 128 single-node voxels each, 8 cohorts per law) fitted with verified V0 on the original grid (LAB_NOTES 16:01). Every number below is from those notes. Cohorts are counted; pairs are not pooled. Medians are A1/A2.

**Answer.** Yes, in this bank both repeatable rankings can be wrong. With **constant true rate (k = 60)** and person-to-person **cell-size** variation (L2), K showed human-scale spread with repeatable, opposing arm rankings. Every resolved gap was spurious. The pattern depends on where the population sits on A1's non-monotone K(V) map (16:17, 16:24). It met all four joint bands in only 1/8 cohorts. This shows the mechanism is sufficient in the bank. It does not establish a human cause or say which human ranking is right.

## Kill
- **Shared within-visit noise.** The shared baseline gives a person-median cross-arm noise correlation of +0.11 (−0.05 independent). It cannot create reversals (16:17).
- **Persistent denominator error (L4, SD 0.01).** Spread falls below noise (s_b 0.36/0.27, R ≈ 1) and nothing repeats (16:13).
- **Rate-only (L3), packing-only at fixed k (L1), independent rate+packing (L6).** Arm rankings point the same way (cross r_s +0.29, +0.20, +0.13). A rate truth SD of 9.2 s⁻¹ is compressed to K SD 0.38/1.09. A1 barely tracks rate (r_s 0.21) (16:13).

## Park (revival condition)
- **Persistent additive high-b offset (L5, SD 0.002).** Noiseless, it gives the cleanest inversion (cross −0.83, crossed −0.88, 8/8 joint). The spread is only 0.51/0.19, and under thermal noise it reaches 0/8 joint. This is robust to voxel doubling and to the 2× grid (16:13, 16:24). Revive only if an independent calibration (phase or noise-floor), not the human ranks, sets an offset amplitude large enough for s_b ≈ 2.5.
- **Rate correlated with packing (L7, labelled stress case).** It makes A1 anti-truth (r_s −0.72 noiseless) while A2 tracks truth (+0.84 to +0.93). One arm is wrong, not both, and A1's spread is low (16:13). Revive only with independent evidence that rate and geometry are coupled.
- **Visit variability.** Coherent offsets and 25% composition change did not raise the repeat error s_w to the landmarks without tuning (synthetic 0.25–0.8 vs 0.84/1.03) (16:13, 16:24). What produces human-size s_w is still open, alongside mixtures, acquisition effects and omitted physics (equal diffusivities, no compartmental T2).

## Candidates for graduation
**1. Cell-size heterogeneity on A1's non-monotone response (L2).**
- **Best numbers (Class 2), N1:** s_b 3.00/2.62; s_w 0.60/0.50; R 4.5/5.7; repeat r_s 0.88/0.93; cross r_s −0.43 [−0.71, +0.15]; 61.5/91 pairs opposite. Of the 42 pairs resolved in both arms, 36.5 reversed. All 57/51.5 resolved pairs per arm are spurious (16:13).
- **Mechanism:** noiseless A1 K is U-shaped in V with its minimum at 59.5 s⁻¹ near 2.6 pL. A2 rises monotonically (16:17).
- **Prediction, written before the run:** a size centre of 6 pL gives cross +0.95; 0.7 pL gives −0.42 (16:24). The pattern survives 256 voxels and the rhoV2x refit (16:24).
- **Vulnerability:** the U minimum lies on a sparse 369-geometry grid. Two of A1's three shells are b-interpolated (2400 and 4750; 6000 is exact). rhoV2x shares the same simulations, so shared MC noise and b interpolation are untested. The human −0.82 lies beyond this law's median, and the joint band was met in only 1/8 cohorts.
- **Smallest clean test (~1–2 h local CPU, new PI ruling):** fix new size-law centres (e.g. 1, 3, 4 pL) and their predicted cross-arm signs from the noiseless map, then run on fresh seeds. Separately, re-derive A1 K(V) at fixed k from exact-grid b columns and per-ensemble variance in the source library, to see whether the U shape is physics or interpolation.

**2. Marginalizing over geometry causes the inversions; conditioning fixes ordering, not bias.**
- **Best numbers (Class 2):** given each voxel's true geometry, rate laws give r_s(truth) 0.92–0.99 with slope 0.93–1.26 and cross-arm r_s 0.92–1.00. The L7 A1 correlation goes from −0.76 to +0.98. L2's spurious spread persists (conditional SD 3.8–6.4, medians 63–72 vs truth 60) (16:17).
- **Contrast:** for a 60→70 step, about 1 shell-noise SD per voxel (0.69/0.90 σ_m) but about 11–13 over 128 voxels. Contrast is weak per voxel but clear in aggregate. That points to estimator work (pooled or hierarchical rate given geometry) as much as to measurement design.
- **Vulnerability:** this used true geometry. Geometry estimated from the same shells answers a different question.
- **Smallest clean test (~1 h CPU):** on fresh synthetic cohorts, use geometry from an independent synthetic source or pooled across voxels and arms. Check whether ordering against truth survives and whether spurious spread at constant truth shrinks.

**Measurement on which the laws disagree.** L2 predicts that the sign of the cross-arm correlation follows an independent cell-size measure and flips across sizes. L5 predicts an inversion independent of size, carried in the highest-b shell.
