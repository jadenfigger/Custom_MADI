# P5: Is ds006181 sub-01 the same person as ds007739 sub-02 or sub-03?

Script: `analysis/post_abstract_strategy/probes/c2_same_person.py`
Log: `analysis/post_abstract_strategy/work/c2_same_person.log`
Figure: `analysis/post_abstract_strategy/work/c2_same_person.png`

## Method

- Images: A = b0; B = b0 * shell-mean(Delta 13 ms, b 800). Brain mask = b0 > 0.3 * P98, hole-filled, eroded 2 voxels.
- Each ordered pair (moving -> static) registered on A: dipy translation, then rigid, then 12-parameter affine (MI, 32 bins, sampling 0.3, levels [200,100,20], sigmas [3,1,0], factors [4,2,1]).
- Evaluated inside the static mask and moving A > 0: Pearson r(A), r(B), r(|grad B|), CSF Dice (B/A < 0.25). Scale = singular values of the affine linear part.
- Interpretation rule (stated before applying): sub-01 is the same person as one subject if one sub-01 pair is clearly higher on correlations and CSF Dice than the other two AND its affine scales are within 1% of 1 while the others need more. If all three pairs look alike, sub-01 is most likely a third person. Otherwise undetermined.

## Results (moving -> static)

| pair | mode | r(A) | r(B) | r(\|gB\|) | CSF Dice | sv min / mid / max | max abs(s-1) % |
|---|---|---|---|---|---|---|---|
| 01->02 | rigid | 0.812 | 0.699 | 0.547 | 0.307 | | |
| 01->02 | affine | 0.517 | 0.385 | 0.268 | 0.090 | 0.590 / 0.807 / 0.885 | 41.0 |
| 01->03 | rigid | 0.838 | 0.594 | 0.505 | 0.348 | | |
| 01->03 | affine | 0.845 | 0.630 | 0.532 | 0.390 | 0.983 / 1.035 / 1.065 | 6.5 |
| 02->01 | rigid | 0.596 | 0.380 | 0.437 | 0.278 | | |
| 02->01 | affine | 0.785 | 0.609 | 0.480 | 0.259 | 0.929 / 0.957 / 0.991 | 7.1 |
| 02->03 | rigid | 0.850 | 0.743 | 0.546 | 0.421 | | |
| 02->03 | affine | 0.822 | 0.669 | 0.498 | 0.400 | 0.974 / 1.009 / 1.058 | 5.8 |
| 03->01 | rigid | 0.668 | 0.239 | 0.380 | 0.287 | | |
| 03->01 | affine | 0.812 | 0.511 | 0.517 | 0.326 | 0.934 / 0.954 / 1.000 | 6.6 |
| 03->02 | rigid | 0.817 | 0.712 | 0.526 | 0.401 | | |
| 03->02 | affine | 0.846 | 0.758 | 0.541 | 0.417 | 0.948 / 0.977 / 1.025 | 5.2 |

Sub-02 vs sub-03 (baseline, not known to be two different people): rigid r(A) 0.85 / 0.82, affine max deviation 5.8% / 5.2%.

## Interpretation

- No pair reaches the same-person signature. Every affine result has max |s-1| of at least 5.2%, against the 1% criterion.
- The 01->02 affine is a degenerate solution (scale 0.59 to 0.89, 41% deviation; the figure shows visible distortion). Its numbers should not be used.
- Rigid r(A) for sub-01 pairs (0.81 to 0.84 forward, 0.60 to 0.67 reverse) is below the 0.9 guide for same-person rigid, and the forward and reverse directions disagree widely. This asymmetry is a sign the optimiser is not converging robustly, so the direction-level numbers are weak.
- CSF Dice for sub-01 pairs is 0.26 to 0.39 (excluding the degenerate 01->02), close to the sub-02/sub-03 baseline of 0.40 to 0.42. Sub-01 vs sub-02 is the lowest, sub-01 vs sub-03 is near the baseline.
- Applying the rule: the same-person criterion is not met by any pair. The "all alike" criterion is only loosely met, and the degenerate 01->02 solution and the direction asymmetry undermine it.

**Conclusion: undetermined.** No evidence that sub-01 matches sub-02 or sub-03. The test does not separate a third person from a poor registration, and the 2 mm data (sub-01 has 66 slices vs 70 and 72 for sub-02 and sub-03) may limit the affine fit.

**Confidence: low.**

## Caveats

- Correlation after affine registration is not the optimised quantity; the affine can lower r even when MI improves.
- The b0 correlation guides were only rough; sub-02 vs sub-03 is itself unverified.
- The sub-01 file used is `c2raw_sub-01_maps.npz`, not the preprocessed variant.
