# Methods (draft, 13 Nov 2026)

Built only from repository files. Each number or specific factual statement carries a tag [Mn], listed in `SOURCES_methods.md` with its file path and locator. `[TO VERIFY: ...]` marks a detail the repository does not supply.

## 2.1 Data

We used three public diffusion datasets. The primary dataset is the MGH Connectome Diffusion Microstructure Dataset (CDMD), acquired on a 3 T Connectom with 300 mT/m gradients [M1]. It has 26 healthy adults aged 22 to 72 years, 17 women and 9 men [M2]; age and sex are not public per subject [M3]. We used the 14 participants with real-valued data (sub-001 to sub-014, session 01) [M4] and the seven same-day rescans of sub-001 to sub-007 [M5]. The cross-protocol test used Connectome 2.0 `ds007739` (sub-02 and sub-03, raw) [M6] and `ds006181` (sub-01, raw and preprocessed) [M7].

**Table 1. Acquisitions.** Directions in brackets; b-values nominal, in s/mm².

| Dataset | Subjects | Scanner | δ | Δ | b-values (directions) | TE | Voxel | Preprocessing | Licence, source |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | 14 part-real, ses-01 [M4]; 7 rescans [M5] | 3 T Connectom, 300 mT/m [M1] | 8 ms [M8] | 19, 49 ms [M8] | Δ19: 50 (32), 350 (32), 800 (32), 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64) [M9]. Δ49: 200 (32), 950 (32), 2300 (32), 4250 (64), 6750 (64), 9850 (64), 13 500 (64), 17 800 (64) [M10]. 50 interleaved b0 [M11]. Fitted: Δ19 1500–6000; Δ49 2300–9850 [M12] | 77 ms [M8] | 2.0 × 2.04 × 2.04 mm, 66 slices [M13]; TR 3.8 s [M14] | Authors: gradient nonlinearity, TOPUP/EDDY, motion, rotated b-vectors [M15]. Part-real: real channel after background-phase removal [M16] | CC0, figshare; Tian et al. 2022 [M17] |
| `ds007739` | sub-02, sub-03, raw [M6] | Connectom.X, 72-channel coil [M18] | 6 ms [M19] | 13, 30 ms [M19, M20] | Δ13: 50 (32), 350 (32), 800 (32), 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64). Δ30: 200 (32), 950 (32), 2300 (32), 4250 (64), 6750 (64), 9850 (64), 13 500 (64), 17 800 (64) [M21] | 53 ms [M22] | 2 mm; GRAPPA 2; SMS 2 [M23] | Raw; rigid b0 registration only [M24] | CC0 [M25]; MGB privacy and IRB statement [M26] |
| `ds006181` | sub-01, raw and preprocessed [M7] | as `ds007739` [M27] | 6 ms [M19] | 13, 30 ms [M20] | as `ds007739`; the README's direction rule leaves b = 2300 unassigned [M28] | 53 ms [M22] | 2 mm [M23] | Raw: four AP runs and a reverse-PE b0 run. Preprocessed: one 4D file, 896 volumes [M29]. Group pipeline; MP-PCA status unknown [M30] | CC0 [M31]; IRB statement [M32] |

For CDMD we used the authors' brain masks and FreeSurfer aparc+aseg labels [M33]: cortical grey matter (1000–1035, 2000–2035), caudate (11, 50), putamen (12, 51), hippocampus (17, 53), cerebellar cortex (8, 47), cerebral white matter (2, 41), thalamus (10, 49), cerebellar white matter (7, 46) and brainstem (16) [M34]. [TO VERIFY: FreeSurfer version and settings used by the CDMD authors.]

The raw Connectome 2.0 runs received no eddy, distortion or motion correction; nominal b-values and gradient nonlinearity were not corrected [M35]. The preprocessed `ds006181` file was used as shipped. Neither Connectome 2.0 dataset says whether sub-01 is the same person as sub-02 or sub-03 [M36]. We take the stated "diffusion times" of 13 and 30 ms [M20] as Δ, with t = Δ − δ/3 [M37]. [TO VERIFY: that these equal Δ.]

Ethics: the repository holds no CDMD ethics statement or approval number [M38], and the Connectome 2.0 READMEs give only dataset-level IRB statements [M26, M32]. [TO VERIFY: approval and consent wording for each dataset.]

## 2.2 Simulation library

The library is a Monte Carlo library of contracted Poisson–Voronoi permeable cells [M39], with D0 = 3 µm²/ms inside and outside [M40] and a finite-pulse phase [M41]. Walks last 128 ms [M42] in 1 µs steps [M43], that is 128,000 steps [M44]. Each entry used 40 ensembles of 50,000 walkers, with all three Cartesian components harvested [M45]. The cells use κ = 0.90 and a source fraction of 0.40 [M46, M47]. Escape from the domain is fatal [M48].

The label k_io = ⟨A/V⟩·P_W is analytic, with ⟨A/V⟩ from a 5 × 10⁶-cell geometry reference; residence times were not measured [M49]. The grid has 64 log ρ nodes (10⁴–10⁷ cells/µL), 64 log V nodes (0.01–200 pL), and k_io of 0–30 s⁻¹ in steps of 1 and 35–130 s⁻¹ in steps of 5 [M50]. The parent library has 18,819 entries with v_i from 0.40 to 0.99 [M51], where v_i = 10⁻⁶ ρV [M52]. Each diffusion-time pair was simulated separately: (8, 19) and (8, 49) ms for CDMD [M53]; (6, 13) and (6, 30) ms for Connectome 2.0 [M54]. The waveform is monopolar PGSE, with b = (γGδ)²(Δ − δ/3) [M55].

Protocol libraries use b from 0 to 12,000 s/mm² in steps of 500 [M56], with PCHIP interpolation in log S between grid points [M57]. At a 1000 s/mm² gap, the leave-one-out p99 error is 0.16 σ_m at b = 2000 [M58].

The ρ and V axes were refined from 64 to 127 log nodes, with k_io unchanged [M59]. Each k_io slice was interpolated with a Clough–Tocher cubic in (log V, log(1 − v_i)), and a thin-plate RBF covers entries outside the hull [M60]. The refined library has 74,664 entries (18,819 original, 55,845 interpolated) [M61], and the abstract's fits used it [M62]. The leave-one-out median error at twice the production spacing was 0.068 σ_m; production spacing was not tested [M63]. The Monte Carlo standard error has a median of 0.028 σ_m [M65].

The diffusivity-scale analysis uses S(b, V, ρ, k; αD0) = S_lib(αb, Vα^−3/2, ρα^3/2, k; D0) [M64]. The abstract calls the implementation "independent" [M66]. [TO VERIFY: which code built `madi_dense_universal_remediated.npz`. The default `SimConfig` has 4 ensembles per entry; production uses 40 [M67].]

## 2.3 Bayesian inference and prior-free sets

The likelihood is Gaussian, independent across shells, on the linear normalised signal [M68]. σ_m = 0.010934 is fixed for every shell, protocol, region and subject [M69]; it is the median tissue MAP residual of the sub-001 part-real fit, √(RSS/6) [M70]. S0 is fixed to the mean of the 50 b0 volumes [M71]. The abstract rounds σ_m to 0.011 [M72].

The prior is uniform in (k_io, ρ, V) on the support 0.40 ≤ v_i ≤ 0.99 [M73], as quadrature weights ρ·V·Δlnρ·ΔlnV·Δk [M74]. The posterior is summed exactly over candidate entries. We report mean and SD per voxel [M75], and uncertainty as SD/mean [M76]. The prior SD/mean values are 58% (k_io), 157% (ρ) and 164% (V) [M77].

Prior-free sets are profile-likelihood sets, using a χ² threshold of 3.84 in σ_m units [M78]; simultaneous sets use 7.81 [M79]. [TO VERIFY: the code that computes the profile sets. That they ignore the prior is inferred from the term "profile-likelihood" [M80].] The coordinate ln(ρ/V) carries the gain from a second diffusion time; v_i does not improve at three shells [M81].

Test–retest reliability is the within-subject CV, wCV = √(mean_i[(x1 − x2)²/(2 m_i²)]) [M82], over seven pairs [M83]. The model-free check is S(Δ49)/S(Δ19) at b = 2300 and 4250 s/mm², with Δ19 interpolated by PCHIP in log S [M84].

## 2.4 Protocol comparison

We compared seven protocols [M85]: Δ19-only (2400, 4750, 6000); Δ49-only (2300, 4250, 6750); Mixed A (Δ19 2400, 6000; Δ49 4250); Mixed B (Δ49 2300, 6750; Δ19 4750); all five Δ19 shells; all four Δ49 shells; and all nine. The three-shell protocols share the same b-ranges and differ only in Δ [M86]. Δ19-only and Mixed A have 192 volumes; Δ49-only and Mixed B have 160 [M87].

Voxels were in the brain mask, had b0 > 0, and had ADC(b 0–1500, Δ19) ≤ 1.5 µm²/ms [M88]. We report five grey-matter regions (cortex, caudate, putamen, hippocampus, cerebellar cortex). White matter was excluded, because isotropic cells cannot represent fibres [M89]. Each subject and region gives a median over voxels; the cohort value is the median over 14 subjects [M90].

## 2.5 Nuisance parameters and error model

Three nuisance tiers were defined [M91]. T0 fixes a = 1 and α = 1. T1 frees a in [0.8, 1.25]. T2 also frees α, on a grid from 0.5 to 1.1 in steps of 0.1 [M92]. The single-subject analysis used 600 grey-matter voxels, 120 per region [M93].

Per-shell thermal noise is 1.4826 × the median absolute deviation of the odd–even half-differences, divided by 2 [M94]. The replicable residual comes from cross-products of odd and even half-residuals [M95]. The measured error per shell is σ_eff = √(σ_thermal² + |disc²|) [M96]. The thermal SD of the shell averages is 0.0038–0.0062 [M97], and the replicable residual is 0.74–2.97 times thermal [M98].

For the one-subject CDMD analysis the b-scale was checked on eroded lateral-ventricle CSF (FreeSurfer labels 4 and 43, eroded by one voxel, at most 200 voxels) [M99]. The Connectome 2.0 datasets have no segmentation; their CSF set is defined in section 2.6 and 2.7 (CSF-like voxels by apparent diffusivity, eroded by one voxel, after the first mask failed). The memo gives 3.0–3.2 µm²/ms as the expected free-water value at body temperature, without verifying it [M100]. σ_m is about 2.2 times the RMS thermal noise of 0.0050 [M101]: 0.010934/0.0050 = 2.19 [M102].

## 2.6 Cross-protocol test

### 2.6.1 Common pipeline

The same pipeline was applied to CDMD sub-002 (magnitude and real-valued), Connectome 2.0 sub-02 and sub-03, and sub-01 raw and preprocessed.

1. Maps: per shell, the direction mean, mean of squares and odd–even half-difference, each divided by the mean b0 [M103]. Raw Connectome 2.0 runs were rigidly registered by mutual information to the Δ13 high-b run (32 bins, 20% sampling, levels 200, 50, 10) and normalised by each run's own b0 [M104, M105]. The preprocessed sub-01 file was not registered; each of its four blocks was normalised by its own b0 [M106]. Reverse-PE b0 volumes were not used [M107].
2. Shells: volumes went to the nearest nominal shell, with a tolerance of 6% + 60 s/mm² [M108]; the window test matched Δ within 0.6 and b within 60 s/mm² [M109].
3. Mask: b0 > 0.3 × the 98th percentile, holes filled, eroded by two voxels [M110].
4. Noise: σ = √(uniform_filter(hd², 5))·√n/2, where hd is the odd–even half-difference of the b = 50 short-Δ shell and n its direction count [M111]. On a 3-D map the size-5 filter is a 5 × 5 × 5 box [M112, derived]. Each half-mean averages n/2 volumes, so the half-difference has variance 4σ²/n [M113, derived].
5. Floor corrections: second-moment, S = √max(msq − 2σ², 0) [M114]; Rician-mean inversion by table over ν from 0 to 60 [M115]; none [M116].
6. Class rule on the second-moment-corrected signals [M117]: d = −ln S(b1500, short)/1.5 in [0.55, 0.95], and S(b4750, short) in (0.04, 0.115) [M118]. The rule uses signal values, not anatomy [M119].
7. Tails: cortex-like, S(b4750) in [0.04, 0.085); striatum-like, in [0.085, 0.115) [M120].
8. Fits: the class-median nine-shell signal, amplitude fixed (a = 1) or clipped to [0.8, 1.25] [M121]. Voxel MAP and posterior-mean medians use at most 1500 voxels drawn with seed 1 [M122].
9. Primary statistic: class-median V and k_io ratios, Connectome 2.0 over CDMD [M123]. CSF-like voxels have ADC(350–800) > 2.5 µm²/ms and S(350) > 0.2 [M124].
10. Out-of-sample χ²: the CDMD best-fit entry, evaluated at the Connectome 2.0 timings, against the Connectome 2.0 class-median signals, in σ_m units [M125].

### 2.6.2 The two pre-written rules

**Rule 1 (window test)** was written after the null simulations and before any Connectome 2.0 or WAND fit [M126]. It asked whether the V and k_io ratios (Connectome 2.0 over CDMD) equal a tissue property (both 1) [M127], pure window tracking (V 0.51, k_io 1.57) [M128, M129], or neither. The simulated null band is V 0.73–1.17 and k_io 0.75–1.18 over all protocol columns [M130]; for the Connectome 2.0 protocol alone the k_io band for grey-matter-like truths is 0.89–1.18 (`work/window_null_sims.log`, report F4). V < 0.65 with k_io > 1.3 means tracking; V ≥ 0.85 with k_io ≤ 1.2 means tissue-like; anything else is ambiguous [M131]. The result is uninterpretable if the two Connectome 2.0 subjects disagree by more than the gap between predictions, if it flips between floor corrections, or if CDMD magnitude data miss the real-valued V by more than 20% [M132]. The memo gives the timings as 11.0 and 28.0 ms (Connectome 2.0) and 16.3 and 46.3 ms (CDMD) [M133]. The 17.5 and 27.5 ms in the rule are the geometric means of each pair of diffusion times (√(11.0 × 28.0) = 17.5; √(16.3 × 46.3) = 27.5; lead's derivation, 13 Nov), so the tracking prediction for V is (17.5/27.5)^1.5 = 0.51 [M134]. The red team of that test noted that averaging the per-Δ predictions gives the same values to two digits (memo §12.3).

**Rule 2 (preprocessed test)** was written at 18:57 on 12 November, after only the metadata of `ds006181` had been read. The image download had been started in parallel; the first image file completed six seconds after the rule file was saved, and no image had been opened [M135]. It asked whether the class-median V of preprocessed sub-01, divided by the CDMD value (0.754 pL with a = 1; 0.882 pL with a free) [M136], is at most 0.65 in all six variants (the shift survives), at least 0.85 in all six (raw-data artefact), or neither (ambiguous) [M137]. The six variants are three floor treatments (P-own, P-rawsig, P-none) with amplitude fixed or free [M138]. Raw sub-01 went through the same pipeline as the control [M139]. The rule also set an out-of-sample reading (≥ 25 persists; ≤ 10 largely raw-data) [M140] and a race reading (stick–exchange out-of-sample χ² at most one third of the cell library's, CDMD → Connectome 2.0) [M141]. Its uninterpretable clauses concern CSF diffusivity outside 2.8–3.5 µm²/ms, fewer than 10,000 class voxels, and floor ratios between 0.5 and 0.8 with opposite verdicts [M142]. F is the ratio of CSF means at b ≥ 6750, preprocessed over raw [M143]. The rule defines R_sigma as the median over the brain mask of σ_PRE/σ_RAW [M144]; the analysis used the ratio of mask medians, 0.926 [M145].

### 2.6.3 Three models

We fitted three models to the matched class-median signals [M146]. Model A is the cell library: one entry, amplitude fixed or free in [0.8, 1.25] [M147]. Model B adds a non-exchanging stick, S = (1 − f)S_entry + f·S_stick, with S_stick = √(π/(4bD_a))·erf(√(bD_a)), D_a = 2.0 µm²/ms, and f on a grid from 0 to 0.40 in steps of 0.025 [M148]. The stick term does not depend on Δ or δ [M149, derived]. Model C is the stick–exchange model SMEX, the repository's `smex_signal`, unmodified [M150]. Bounds: t_ex 1–150 ms, f 0.1–0.9, D_i and D_e 0.1–3.5 µm²/ms, amplitude 0.8–1.25 [M151]. Each fit used 30 bounded least-squares starts: t_ex0 ∈ {2, 8, 25, 70, 140} ms, f0 ∈ {0.25, 0.5, 0.75}, D_i0 ∈ {1.5, 3.0}, D_e0 = 0.8 [M152], with x_scale = "jac" [M153]. D_e > D_i is flagged, not enforced [M154].

Separate fits use one dataset; joint fits use 18 shells, shared parameters and one amplitude per dataset [M155]. Out-of-sample χ² applies one dataset's parameters to the other's nine shells, with amplitude fixed or free [M156]. Parameter counts are 6, 8, 8 (separate) and 3, 4, 4 (joint) [M157]. All χ² values are in σ_m units, with σ_m = 0.010934 [M158].

## 2.7 Pre-specified and exploratory

Pre-specified: Rule 1, written after the null simulations and before the Connectome 2.0 and WAND fits [M126, M159]; Rule 2, written before any `ds006181` image had been opened [M160]; and the out-of-sample and race readings, which belong to Rule 2 [M140, M141].

Outcomes. Rule 1: the volume half (V < 0.65) was met, with V ratios of 0.42–0.58 [M161]. The exchange half (k_io > 1.3) was met with amplitude free and not met with amplitude fixed and noise-corrected [M162]; we treat it as not established. Rule 2: all six primary V ratios were 0.42–0.49, against 0.65 [M163]. Its two secondary readings were also met: the CDMD-fitted cell missed the Connectome 2.0 signals with χ² 38–50 (at least 25: the cross-protocol failure persists), and the stick–exchange model's out-of-sample χ² was 0.07–0.13 of the cell library's (at most one third) (Results 3.8).

Not pre-specified:
- The sub-class (tail) split, added after Rule 1 was written [M164].
- The matched whole-brain comparison and the three-model race, added after the first look at the data [M165].
- Promotion of V and the out-of-sample χ² to primary, after k_io did not behave consistently [M166].
- Replacement of the first CSF ventricle mask (one to six voxels) by one-voxel-eroded CSF-like voxels, after the fits were known [M167].
- The R_sigma choice: 0.926 was used; 0.958 (median voxelwise ratio) gives the same fits [M168].
- The one-subject nuisance analysis (2.5) [M169].
- The main Connectome 2.0 comparison used raw data; the preprocessed sub-01 control was added on 12–13 November [M170].
- Anatomical grey-matter selection and the sub-01 identity check, exploratory extras that did not succeed [M171].

**Limitations (to move to the Discussion in the assembled paper).** One CDMD subject is on the whole-brain side [M172]. TE differs (53 versus 77 ms) [M173]. b-values are nominal and gradient nonlinearity was not corrected [M174]. χ² is relative, in σ_m units [M175]. The library grid is discrete [M176], and the voxel rule is signal-based [M177]. WAND was not usable for fits [M178].
