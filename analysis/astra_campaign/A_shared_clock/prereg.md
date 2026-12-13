# A_shared_clock: preregistration (frozen before production)

Study: **Can one recovery time survive a change of diffusion filter?** Root seed 614101.
Machine-readable twin: [config/config.json](config/config.json). This document and that file are hashed into the GO record ([gate/GO.json](gate/GO.json)). Any change after GO gets a new version, and later work is labelled exploratory.

Scope: we test observable modes in an idealized linear measurement. We do not simulate a clinical FEXI sequence, and we make no claim about tissue. The literature keys in the brief (kiselev_li_2026_fexi_neurons, williamson_2025_passive_bilayer_exchange) are motivation only.

## 1. Units

| Quantity | Unit | Note |
|---|---|---|
| s, L | µm | arc coordinate along the tube |
| t | ms | delay between preparation and detection |
| D | µm²/ms | longitudinal diffusivity |
| b | ms/µm² | filter weighting |
| k, λ | ms⁻¹ | multiply by 1000 to report s⁻¹ |
| signal M | dimensionless | known unit baseline, linear real signal |
| σ | signal units | iid Gaussian SD per sample |

## 2. Derivation (reference physics)

**Geometry.** We model a thin impermeable tube on s∈[0,L] with reflecting ends. Breaks at s₁=β₁L and s₂=β₂L split it into three straight segments with orientations θ₁, θ₂, θ₃. The joints have zero volume and no barrier. Membrane transfer is zero. Equilibrium density is uniform (1/L).

**Filter.** Filter i weights position by F_i(s)=exp[−b_i D cos²(θ(s)−φ_i)]. This is piecewise constant, with value F_{i,m} on segment m. Filters are instantaneous and do not mix. Preparation and detection use the same three filters: (b,φ) = (1.2,0°), (1.2,60°), (2.4,120°).

**Propagation.** After preparation the longitudinal density is u(s,0)=F_i(s), and u_t = D u_ss with u_s=0 at both ends. Detection with filter j at delay t gives M_ij(t) = L⁻¹∫F_j(s) u(s,t) ds. The Neumann eigenfunctions are orthonormal under the uniform probability measure dμ=ds/L: ψ₀=1, ψ_n=√2 cos(nπs/L), with eigenvalues λ_n = D(nπ/L)². Hence

M_ij(t) = c_{i0}c_{j0} + Σ_{n≥1} c_{in}c_{jn} e^{−λ_n t},   c_{in} = L⁻¹∫F_i ψ_n ds.

**Analytic projections.** Write a_m and e_m for the ends of segment m. Then c_{i0} = Σ_m F_{i,m}(e_m−a_m)/L, and for n≥1, c_{in} = Σ_m F_{i,m} · √2/(nπ) · [sin(nπ e_m/L) − sin(nπ a_m/L)].

**Truncation bound.** Parseval gives R_i(N) := Σ_{n>N} c_{in}² = L⁻¹∫F_i² − Σ_{n≤N} c_{in}², where L⁻¹∫F_i² = Σ_m F_{i,m}²(e_m−a_m)/L is exact. By Cauchy–Schwarz and monotone decay, |tail_ij(t)| ≤ e^{−λ_{N+1}t} √(R_i R_j). N is increased until this bound is below 1e−10 for every channel at the smallest positive delay (4 ms), and so at every later delay. A floor of 64 modes applies. Because R_i is a difference of nearly equal numbers it can carry rounding error of about 1e−16 in absolute terms. The bound therefore uses max(R_i, 0) + 1e−15.

**Identities.** M(∞) = c₀c₀ᵀ (plateau). M(0) = L⁻¹∫F_iF_j ds, which the series approaches only with an explicit t=0 tail ≤ √(R_iR_j). Reciprocity holds: M_ij = M_ji. All nine ordered channels, including both reciprocal orders, are recorded as independent measurements with independent noise.

**Independent generator (verification only).** A finite-volume heat solver uses N equal cells, exact cell averages of F (it integrates the piecewise-constant pieces exactly), two-point conservative fluxes D(u_{m+1}−u_m)/h with pairwise-antisymmetric exchange, and zero flux at both ends. It propagates exactly in time through the eigendecomposition of the symmetric tridiagonal FV operator (scipy `eigh_tridiagonal`). It shares no code with the cosine-series kernel. Detection is h/L·Σ F̄_j u_m.

## 3. Tested model (null) and inference

**Single separable mode:** M(t) = C + A e^{−kt}, where C is an arbitrary 3×3 matrix and rank(A) ≤ 1 (any sign). Equivalently, differences over equal h scale by e^{−kh}. Adjacent differences of iid samples have variance 2σ² and covariance −σ² between neighbours. Because of that correlation we fit the original channels and never noisy ratios.

**Joint (primary) statistic.** For channel ij, let y_c be the data with its temporal mean removed, e(k)=e^{−kt}−mean, and u(k)=e/‖e‖. Then a_ij(k)=⟨y_c,u⟩. For fixed k the rank-one least-squares residual is RSS(k) = Σ‖y_c‖² − s₁(a(k))², with s₁ the leading singular value of the 3×3 matrix a. We profile log₁₀k on 256 equispaced points over [1e−5, 2] ms⁻¹. Every interior local maximum of s₁² is then refined with a vectorized golden-section search on its bracketing grid cell, 60 iterations in log k. The zero-amplitude fit (RSS₀ = Σ‖y_c‖²) is included. T_joint = min(RSS₀, min_k RSS(k))/σ².

**Conservative bound.** If the true k lies in range, RSS at the true (k, A, C) is the centered noise, σ²χ²₅₄ (9 channels × 6 dof). The minimum cannot exceed it, so rejecting when T_joint > χ²₅₄(0.95) = 72.153 has size ≤ 0.05.

**Separate family.** Each channel has its own offset, amplitude and k, profiled over the same grid and refinement. Write T_ij = min(‖y_c‖², min_k ‖y_c‖²−a_ij(k)²)/σ². The family rejects if any T_ij > χ²₆(1−0.05/9) = 19.668. Bonferroni plus the same bound gives size ≤ 0.05.

**Diagnostics (not decision rules).**
- Common-rate unrestricted-rank residual: min_k Σ‖y_c‖² − Σa_ij(k)².
- Second singular values s₂ of the amplitude matrix a(k̂) and of the stacked difference matrices.
- **Rank residual** ρ_rank = ‖a − rank1(a)‖_F/‖a‖_F at the common-rate optimum k̂.
- **Scaling residual** ρ_scale = min_g √(Σ_m‖Δ_{m+1}−gΔ_m‖²)/√(Σ_m‖Δ_{m+1}‖²). Here Δ_m=M(t_{m+1})−M(t_m) over the equally spaced block t = 4…44 ms (h = 10 ms, four differences, three ratios).
- A zero denominator is reported as "unresolved" (NaN with a flag).
- **Transient unresolved flag:** the offset-only test (RSS₀/σ² > χ²₅₄(0.95)) does not reject. Such draws stay in every power denominator, and their k is not interpreted.
- **Censoring:** a fitted k within one grid step of either bound is flagged at_bound. It is kept in denominators and reported as censored.
- Per fit we record: number of local optima, second-best local optimum RSS, distance to the bounds in decades, a numerical gradient of RSS in log k at the optimum, and a failure reason (`ok`, `at_lower`, `at_upper`, `zero_amplitude`, `nonfinite`).

**Heteroscedastic variant (relaxation stress).** Detector j multiplies the signal by e^{−t/T_j}. Noise is added after relaxation.
- *Uncompensated homoscedastic:* the standard tests are run on the raw data.
- *Compensated whitened:* the data are divided by e^{−t/T_j} and the variance σ²e^{2t/T_j} is propagated. Weights depend only on (j,t), so the weighted rank-one problem becomes an exact SVD after column scaling. Per detector we use the whitened, offset-projected exponential direction u_j(k). The coefficients a_ij(k) = ⟨P⊥W^{1/2}y, u_j⟩ are rank one exactly when A is, so RSS(k) = Σ‖P⊥W^{1/2}y‖² − s₁². The same χ² bounds apply.

**Calibrated secondary analysis.** For each of the 7 null strata, 2000 calibration draws give the 95th percentiles of T_joint and of T_sep = max_ij T_ij. The calibrated threshold is the largest (worst) of those across strata. It is applied to independent test draws (seed stage differs). The conservative test stays primary.

## 4. Fixed controls (null strata and sensitivity)

**Two-state equilibrium.** State a has fraction f and responses r_a=(0.9,0.4,0.7). State b has fraction 1−f and responses r_b=(0.25,0.85,0.45). The outward rate a→b is (1−f)k and the return rate b→a is fk, so the sum is k. Then M(t) = (π·r)(π·r)ᵀ + f(1−f)e^{−kt}ΔrΔrᵀ with Δr=r_a−r_b. This is checked against scipy `expm` of the 2-state generator.

**Strata (7):** f ∈ {0.35, 0.65} × k ∈ {0.005, 0.03, 0.15} gives 6, plus the constant 0.5 (no recovery). Each stratum gets 2000 calibration draws and 2000 independent test draws.

**Sensitivity.** Add α w wᵀ e^{−0.2t} to the (f=0.35, k=0.03) control. w = unit(e₁ − (e₁·d̂)d̂) with d̂ = unit(Δr), for α ∈ {0.005,…,0.16}, 2000 draws each. We report the first α whose two-sided 95% Wilson lower bound on conservative joint power is ≥ 0.80 (and likewise for the separate family), or "none".

## 5. Design, strata and seeds

**Primary grid.** L ∈ {24,48,96}, D ∈ {1,2}, β₁ ∈ {0.2,0.4}, β₂ = 0.7, and angle triples {(0,45,100),(10,90,145),(0,20,80)}. That makes 36 equally weighted cases. Case ID format: `P_L{L}_D{D}_b{β₁}_a{triple index}`, in fixed sorted order. Each case gets 1000 draws at σ=0.004.

**Secondary analyses (each 250 draws per case at the stated noise):**
- σ = 0.002 and σ = 0.008.
- Length mixture 0.5M(L)+0.5M(1.5L) at σ=0.004.
- Relaxation T=(800,1100,1500) ms by detector, in both variants. The relaxation stress is also applied to the 7 null strata (250 draws each), to separate technical from physical rejection.

**Seeds.** Each draw gets `np.random.SeedSequence(614101, spawn_key=(stage_code, case_index, draw_index))`. Stage codes are fixed in `design.py`: verification 1, calibration 2, null test 3, production 4, noise 0.002 = 5, noise 0.008 = 6, mixture 7, relaxation 8, sensitivity 9, matched-null withheld 10, bootstrap 11, null-relaxation 12. Draws do not depend on task order. Competing methods see identical data (paired).

## 6. Primary estimand and decision rule

Δ = (1/36)Σ_c [P_c(joint conservative rejects) − P_c(separate family conservative rejects)] at σ=0.004.

**Uncertainty.** 5000 stratified paired bootstrap resamples resample noise draws within each fixed geometry case; channels are never treated as subjects. We use the two-sided 95% percentile interval [lo, hi].
- **Supported** if lo > 0.15.
- **Contradicted** if hi < 0.15.
- **Inconclusive** otherwise.

**Size gate (precondition).** For each of the 2 conservative tests × 7 strata, compute the one-sided Wilson upper bound on the test-draw rejection rate at confidence 1 − 0.05/14. If any of these exceeds 0.08, the verdict is **inconclusive** regardless of Δ.

We also report: the fraction of draws where only the joint test rejects, the separate-family rejection per geometry, the full power surface, the calibrated analysis, and all diagnostics. We make no population extrapolation, and there is no post hoc preferred geometry.

## 7. Withheld-preparation diagnostic (separate from the all-channel test)

For each draw:
1. Fit a shared k and a rank-one A on preparations 1–2 only (6 channels; same profile and refinement).
2. For each detector j of preparation 3, solve C and A exactly from the anchors t=4 and t=164 given k̂.
3. Predict t=14,24,34,44,84 and standardize the prediction errors z = (pred−obs)/σ.
4. Summarize with Q = Σz² over 15 points.

**Matched null per case.** We take the noiseless best joint rank-one fit (all 9 channels) of that case's noiseless signal and pass 1000 draws through the identical procedure. This propagates anchor noise and rate uncertainty empirically. The analytic anchor-noise variance is also reported. We report the exceedance fraction P(Q_case > 95th percentile of Q_null) per case, plus the mean standardized error per point.

**Range sensitivity.** We rerun the primary fits on 250 draws per case with the rate range ten times wider ([1e−6, 20]) and report the shift in rejection, the shift in k̂, and the fraction of fits at the bounds.

## 8. Failure handling and integrity

- Nonfinite fits are recorded as failures and count as non-rejections in the power numerator and as members of the denominator. They are reported separately.
- Shards are written atomically (tmp + rename) together with a SHA-256 manifest. `check` requires every expected case ID exactly once, hash matches, shapes, stage codes and units. It also recomputes selected summaries from raw data. Any failure blocks `analyze`.
- Earlier or failed runs are never overwritten. Each run goes to `raw/run_<timestamp>/`.

## 9. Genuine ambiguities in the brief and frozen resolutions

1. *"Seven strata":* 2 f × 3 k plus the constant gives 7. The two response triples are the two state responses (a, b), not separate strata.
2. *Calibrated separate-family statistic:* max_ij T_ij, so that calibration controls the family, not each channel.
3. *"Lower 95% bound":* bootstrap is two-sided 95% percentile. The Wilson power bound is two-sided 95%. The size gate is one-sided Wilson with Bonferroni over 14.
4. *"With and without exact compensation and propagated variance":* two variants (none; both). A naive compensated-unweighted variant is not run.
5. *Matched null for the withheld diagnostic:* the case's own noiseless best rank-one approximant (§7).
6. *Truncation bound at the first positive delay:* 4 ms is the binding case. The t=0 identity is verified with its explicit tail.
7. *Profile grid:* 256 points (≥128 required), with all interior local maxima refined.

## 10. What depends on instantaneous local filters

All of it. The rank-one structure of each Laplacian mode, c_n c_nᵀ, follows from the filter acting as a multiplicative weighting at an instant. Finite filter duration, or diffusion during the filter, would make preparation and detection operators non-commuting, and would blur the mode projections in ways not modelled here.
