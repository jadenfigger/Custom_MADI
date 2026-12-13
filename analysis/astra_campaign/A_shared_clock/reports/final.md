# A_shared_clock: final report

**Question.** In sealed geometries, where curves fitted one at a time rarely fail, can changing the preparation reveal multiple spatial modes? In other words, does a joint rank-and-time test beat a multiplicity-controlled separate-curve test by at least 15 percentage points?

**Verdict (frozen decision): SUPPORTED.**
- Δ = joint − separate rejection = **0.722**, with stratified paired bootstrap 95% CI **[0.718, 0.725]** (5000 resamples). This is equal-weighted over the 36 primary geometries at σ = 0.004.
- The null-size gate passes: the largest simultaneous one-sided Wilson upper bound across 2 tests × 7 strata is **0.031**, against a limit of 0.08.
- The calibrated secondary analysis agrees: Δ = 0.723.

**Scope.** The test uses idealized instantaneous filters, a linear real signal and a known baseline, over 36 fixed sealed tube geometries chosen in advance. It says nothing about a clinical FEXI sequence or measured tissue, and it does not extrapolate to any population of geometries. "Shared recovery time" is a model of the observations only.

Machine-readable outputs:
- [verdict.json](verdict.json)
- [../derived/outcomes.json](../derived/outcomes.json)
- Tidy tables: [per_case.csv](../derived/per_case.csv), [null_sizes.csv](../derived/null_sizes.csv), [sensitivity.csv](../derived/sensitivity.csv), [secondary.csv](../derived/secondary.csv)

---

## 1. Headline results

| Quantity | Value |
|---|---|
| Mean conservative joint rejection (36 cases × 1000) | 0.739 |
| Mean conservative separate-family rejection | 0.017 (max over cases 0.043) |
| Fraction of draws where only the joint test rejects | 0.723 |
| Fraction of draws where only the separate family rejects | 0.001 |
| Cases with per-case Δ > 0.15 | 32 / 36 |
| Per-case Δ, range and SD over cases | 0.032 – 0.989, SD 0.338 |
| Unresolved transients (offset-only test fails to reject) | 0 / 36 000 |
| Joint fits with k̂ at the range bounds | 0.09 % (kept in denominators) |
| Solver failures (nonfinite) | 0 |

Each sealed tube is a sum of Laplacian modes c_n c_nᵀ e^{−λ_n t}. Every term is rank one, but the terms have different loadings and rates. A single filter pair sees a sum of exponentials that one exponential plus an offset fits to within noise. The separate family therefore almost never rejects: its rate is about 1.7%, which is at or below its null size. Requiring one rate and one rank-one loading across all nine filter channels exposes the multiplicity.

[Figure 1](../figures/fig1_mode_overlap_vs_delay.png) shows why. At the first delay (4 ms) the lowest mode carries only 33–90% of the transient norm, and the noiseless transient stays 0.1–0.6 away from rank one for most of the window.

![power](../figures/fig2_power_and_size.png)

*Figure 2. Left: per-geometry rejection with 95% Wilson intervals. Right: null rejection on the independent test draws, with bars extending to the simultaneous upper bound. The red line is the 0.08 gate.*

**Power surface** ([Figure 3](../figures/fig3_power_surface.png)), means over break fraction and angle triple:

| L (µm) | D (µm²/ms) | joint | separate | withheld-filter exceedance | k̂ / λ₁ (median) |
|---|---|---|---|---|---|
| 24 | 1 | 0.874 | 0.017 | 0.80 | 2.0 |
| 24 | 2 | 0.985 | 0.026 | 0.80 | 1.6 |
| 48 | 1 | 0.694 | 0.012 | 0.32 | 4.1 |
| 48 | 2 | 0.999 | 0.027 | 0.86 | 3.1 |
| 96 | 1 | **0.115** | 0.008 | 0.06 | 10.4 |
| 96 | 2 | 0.766 | 0.014 | 0.13 | 6.3 |

Power collapses when the slowest mode is barely resolved inside 4–164 ms (L = 96 µm, D = 1: λ₁ = 1.07 s⁻¹). In that regime the visible transient comes from the faster modes, and their structure falls within σ = 0.004. The fitted "shared" rate is not λ₁. Across cases, the median k̂ is 1.1–11.7 × λ₁. **The scalar rate is an effective mixture rate. It should not be read as a lifetime or an exchange time.**

## 2. Least favorable and best scalar-fitting cases

- **Least favorable:** `P_L96_D1_b0.4_a2`. Joint rejection is 0.041 and separate 0.009, so Δ = 0.032. The four cases with Δ < 0.15 are all L = 96, D = 1.
- **Best scalar fit (sealed):** `P_L96_D1_b0.2_a2` ([Figure 6](../figures/fig6_best_scalar_example.png)). Its noiseless rank-one shared-rate residual is only **4.46 χ² units** at σ = 0.004. The 54-dof null alone averages 54, so at this noise level the scalar model is observationally indistinguishable from a sealed, zero-permeability, multi-mode tube. Its fitted k̂ = 10.2 s⁻¹ would be misread as exchange if the geometry were not known to be sealed.

![example](../figures/fig6_best_scalar_example.png)

## 3. Null calibration and sizes

[null_sizes.csv](../derived/null_sizes.csv) holds the test draws: 2000 per stratum, drawn independently of the 2000 calibration draws per stratum.

| Stratum | joint (cons.) | separate (cons.) | joint (cal.) | separate (cal.) |
|---|---|---|---|---|
| f=0.35, k=0.005 | 0.015 | 0.010 | 0.035 | 0.050 |
| f=0.35, k=0.03 | 0.018 | 0.008 | 0.038 | 0.043 |
| f=0.35, k=0.15 | 0.014 | 0.008 | 0.029 | 0.040 |
| f=0.65, k=0.005 | 0.009 | 0.010 | 0.029 | 0.043 |
| f=0.65, k=0.03 | 0.021 | 0.012 | 0.038 | 0.039 |
| f=0.65, k=0.15 | 0.015 | 0.012 | 0.037 | 0.043 |
| constant 0.5 | 0.006 | 0.013 | 0.016 | 0.052 |

- Both conservative tests are markedly conservative, with sizes of 0.6–2.1% against a nominal 5%. Their attained sizes are similar to each other, but the comparison is **not** a claim of equal power at identical attained size.
- Calibrated thresholds, taken as the worst 95th percentile over strata, are χ²-scale 67.43 (joint) and 15.01 (separate max), versus the conservative 72.15 and 19.67.
- The calibrated separate-family threshold attains about 5% in the worst stratum, as designed.

**Bound validity.** On verification draws for all 7 strata (V18), the minimized statistic never exceeded the true-parameter residual. The largest excess was −0.22 (joint) and −1.7e−4 (separate) in χ² units. This bound was also demonstrated for the whitened compensated variant (V24).

## 4. Sensitivity: smallest detectable added mode

We added α w wᵀ e^{−0.2t} to the (f=0.35, k=0.03) control, with w ⊥ Δr, and ran 2000 draws per α ([Figure 4](../figures/fig4_sensitivity.png), [sensitivity.csv](../derived/sensitivity.csv)).

| α | 0.005 | 0.01 | 0.02 | 0.04 | 0.08 | 0.16 |
|---|---|---|---|---|---|---|
| joint power | 0.018 | 0.023 | 0.037 | 0.254 | **0.995** | 1.000 |
| separate power | 0.008 | 0.010 | 0.010 | 0.019 | 0.054 | 0.576 |

The first α whose two-sided 95% Wilson lower bound is ≥ 0.80 is **0.08 for the joint test** (lower bound 0.990). For the separate family it is **none** within the grid.

## 5. Withheld preparation 3 (separate diagnostic)

The rate was estimated from preparations 1–2 only. Each detector of preparation 3 was anchored at 4 and 164 ms, and the five interior points were predicted ([Figure 5](../figures/fig5_withheld_residuals.png)). The yardstick is a per-case matched null: the case's own noiseless best rank-one approximant, given identical noise and an identical procedure. That null propagates anchor noise and rate uncertainty empirically.

- **Exceedance** of the matched-null 95th percentile of Q = Σz² follows the joint test: ≈0.80 for L = 24 and 0.04–0.09 for L = 96, D = 1. The two diagnostics use different evidence, so a prediction failure on an unseen preparation corroborates the all-channel rejection wherever the latter is strong.
- **Weaker geometries:** for L = 48, D = 1 and L = 96, D = 2, exceedance (0.08–0.50) is lower than joint power, so the withheld test is less sensitive there.
- **Rate fits:** no rate fit on preparations 1–2 was unidentifiable (wh_k_fail = 0 in every case).

## 6. Stress and model-mismatch analyses

All rows below use conservative thresholds and are equal-weighted means over cases ([Figure 7](../figures/fig7_secondary.png), [secondary.csv](../derived/secondary.csv)).

| Analysis | draws/case | joint | separate | Δ |
|---|---|---|---|---|
| σ = 0.002 | 250 | 0.953 | 0.096 | 0.857 |
| σ = 0.008 | 250 | 0.264 | 0.010 | 0.254 |
| 50:50 mixture L & 1.5L | 250 | 0.666 | 0.015 | 0.651 |
| detector relaxation, **uncompensated** (tubes) | 250 | 1.000 | 0.345 | 0.655 |
| detector relaxation, **uncompensated** (7 null strata) | 250 | **0.859** | **0.575** | — |
| detector relaxation, compensated + propagated variance (tubes) | 250 | 0.700 | 0.017 | 0.684 |
| detector relaxation, compensated + propagated variance (nulls) | 250 | 0.014 | 0.013 | — |

**Physical vs technical rejection.** Uncompensated detector-specific T decay (800/1100/1500 ms) makes the *true single-mode nulls* reject 86% (joint) and 58% (separate) of the time. That rejection is purely technical. With exact compensation and whitened fitting, null rejection returns to 1.4%, and the tube excess (0.70 vs 0.02) persists. So the primary effect is physical multiplicity, but only if detector-specific relaxation is known exactly. Under real T₂/T₁ mismatch, rejection by itself cannot tell multiplicity from mis-compensation.

**Rate range.** Widening the profiled rate range tenfold on each side ([1e−6, 20] ms⁻¹, first 250 draws per case) changed no rejection decision: the mean shift was 0.000 for both tests. The joint at-bound fraction was 0.09% under both ranges. The separate per-channel fits hit a rate bound in at least one channel in 79.5% of draws. Those fits are censored evidence about their k, which is why we never interpret per-channel k.

**Diagnostics.**
- In 92% of production draws, the second singular value of the common-rate amplitude matrix exceeds the 95th percentile from null controls.
- The normalized rank residual and the scale residual over equal-h differences are reported per case. At σ = 0.004 the scale residual is near 1 for both tubes and controls, because noisy differences dominate. It is uninformative at this SNR, and only the deliberately separated noiseless controls (V14, V15) show it working.

## 7. Uncertainty decomposition

| Source | Size |
|---|---|
| Numerical, reference generator | series tail ≤ 1.7e−11 per channel (V23); N vs 2N ≤ 6e−13 |
| Numerical, independent FV check | 1.9e−6 at 400 cells, second-order (ratios 4.00); not used for data |
| Numerical, profile optimizer | ≤ 4e−12 χ² units against a separately coded dense search + Brent (V16) |
| Monte Carlo (Δ) | bootstrap 95% half-width ≈ 0.003 |
| Monte Carlo (sizes) | Wilson upper bounds in §3 |
| Physical cases | per-case Δ SD 0.338, range 0.03–0.99; the CI is conditional on these 36 geometries |

## 8. Verification audit (local gate)

[gate/verification.json](../gate/verification.json) and [verification.csv](../gate/verification.csv) record **24/24 checks passing** on the GO attempt. The 22/24 first attempt is preserved at [gate/history/verification_20261212T094726.json](../gate/history/verification_20261212T094726.json). That attempt had two genuine defects, fixed before GO:

1. **V09 (injected sign error not caught).** The injected bug flipped every coefficient of mode 2, which cancels in c₂c₂ᵀ, so the test was vacuous. It was changed to flip a single segment's contribution, a realistic bug, and the finite-volume comparison now catches it with an error of 0.149 vs a tolerance of 2e−5.
2. **V13 (zero contrast returned a rate).** At k near 2 ms⁻¹ the expm1-based basis lost precision to cancellation. The basis now uses exp when k·t_max ≥ 1. The constant-signal control returns no identifiable rate.

Key metrics:
- Uniform, straight-tube, reciprocity, mass conservation, plateau and mode-projection checks all agree to ≤ 1.3e−14.
- t=0 identity: holds inside its explicit tail bound for N = 64, 1024 and 16384.
- Two-state analytic vs expm: 6.7e−16.
- Noiseless recovery: k = 0.03 recovered to 1.7e−8 relative.
- Median bias: −0.16% over 128 draws at σ = 0.0005.
- Adjacent-difference variance: 2.001σ², covariance −0.996σ².
- Equal-rate two-loading and collinear two-rate controls separate as required.
- Reruns are identical (0 difference); seeds are invariant to reversed task order; a corrupted shard is rejected.
- The injected inference bug (offset projection removed) is caught by V11 and V18.

**GO** ([gate/GO.json](../gate/GO.json)) is tied to the code, tests, config, prereg, environment and verification hashes, and `run` refuses without a match.

**Post-GO change (reporting only).** `src/ashared/report.py` (figures) was written after GO, so the current code tree hash differs from GO.json. No inference, generator, design or analysis module changed after GO. Every analysis number comes from code under the GO hash, applied to the GO-hashed run. report.py sha256 = c7fab02e…509d.

## 9. Executed design vs plan, costs, provenance

Everything in [prereg.md](../prereg.md) was executed as written: 243 shards, every expected case ID exactly once, all hashes matching. Re-fits of stored noisy inputs and regenerated noise in selected shards matched the stored values exactly (`check`: max abs 0.0). No stage was reduced.

**Costs:**
- Production: 85.7 s wall on 4 workers, 329 s of shard CPU.
- Benchmark: median 2.45 s and worst 2.54 s per 1000-draw shard; peak RSS 182 MB; 1.18 MB per shard; 4-worker efficiency 0.43, including process start-up.
- Verification: 66 s.
- Raw data: 170 MB.

**Environment:** [environment/environment.json](../environment/environment.json) and [requirements.lock.txt](../environment/requirements.lock.txt). Python 3.11.9, NumPy 2.1.0, SciPy 1.14.1, OpenBLAS 0.3.27, Windows 11, AMD Family 23 Model 96, 1 BLAS thread per worker.

**Run:** `raw/run_20261212T094946`, manifest sha256 15e4d691…98fa. Outcomes sha256 3afd1877…5598.

**Replay:** see [README.md](../README.md):

```
python cli.py env
python cli.py verify
python cli.py profile
python cli.py go
python cli.py run --workers 4
python cli.py check
python cli.py analyze
python cli.py report
```

## 10. What this cannot establish, and dependence on instantaneous filters

- **Instantaneous local filters.** Every conclusion depends on them. Each Laplacian mode contributes the rank-one block c_n c_nᵀ only because preparation and detection act as instantaneous multiplicative weightings with matched relaxation. With finite filter duration or diffusion during filtering, preparation and detection would become different, non-commuting operators. A single exchange process would then no longer give an exactly rank-one amplitude matrix, and the conservative null bound would not hold as derived.
- **Multiplicity, not cause.** A rejection shows that more than one separable mode is visible. It does not tell geometry-driven modes from multi-compartment exchange. Here every production tube had zero membrane transfer by construction.
- **Non-rejection does not establish one clock.** The sealed L = 96, D = 1 tubes pass the joint test 88% of the time and yield a confident-looking k̂ that is 10× λ₁.
- **Fixed generator.** Results hold at σ = 0.002–0.008, nine channels, seven delays and exact compensation of known relaxation. Under unknown detector-specific relaxation, rejection is technical (§6).
- **No tissue claim** and no population extrapolation.

**Next discriminating action.** Repeat the comparison with a finite-duration filter generator, solving diffusion during the filter blocks. That tests whether the joint test's validity and power survive non-commuting preparation and detection operators, which is the one assumption every result here depends on. Second, extend the delay grid beyond 164 ms for the L = 96 regime, to see whether the long-tube scalar adequacy is a window artefact.
