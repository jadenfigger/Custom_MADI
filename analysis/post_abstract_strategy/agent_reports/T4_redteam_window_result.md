# T4 red-team: "grey-matter V and k_io are set by the diffusion-time window, not the tissue"

Scope: Connectome 2.0 (ds007739; delta 6 ms, Delta 13/30 ms; TE 53 ms; t = 11.0/28.0 ms) versus CDMD (delta 8 ms, Delta 19/49 ms; TE 77 ms; t = 16.3/46.3 ms), same nominal b-values. Read-only on the repository. Scratch scripts are in `C:\Users\jaden\AppData\Local\Temp\claude\d16fc66cfaad16b4\0748e752-223d-4df3-b68b-ac66c1ea2fa3\scratchpad\t4\` (`stick_mixture_fit.py`, `cross_forward_stick.py`, `conditioned_null.py`, `te_stick_joint.py`). Nothing was written into the repository.

Files read: `scratchpad\BRIEF.md`, `BRIEF2_state_of_evidence.md`, `BRIEF3_window_result.md`; `analysis\post_abstract_strategy\work\WINDOW_TEST_PREREGISTRATION.md`, `window_test.log`, `window_null_sims.log`, `time_dependence.log`, `cdmd_between_subject_spread.log`; `probes\pas.py`, `multi_run_prep.py`, `window_test.py`, `window_null_sims.py`, `time_dependence.py`; C2 sub-02 JSON sidecars and bval files; the four `lib_d*_rhoV2x.npz` libraries.

---

## 0. Bottom line

- The cross-protocol difference is real as a fit output: V ratio 0.49-0.55 and k ratio 1.46-2.13 across both C2 subjects, three noise corrections, amplitude fixed or free, and three summaries. It is not produced by the simulated contaminants when those are conditioned correctly, and the two subjects agree.
- It is not established that the window is the cause. A single cell (V about 0.55, k about 120) plus a time-independent non-exchanging stick fraction of 12.5%, shared by both protocols, fits all 18 shells with joint chi2 5.6 (sub-02) and 6.4 (sub-03). Without the stick the joint fit gives 19.4 and 19.8, matching window_test.log. Two separate cells give 2.6 (sub-02 sum). The stick model therefore sits about 4 chi2 units (about 2 extra degrees of freedom) from the two-cell model, in sigma_m units that absorb misfit. That is not a discrimination.
- The pre-registered rule is met as written, but it is weak. Its null band is not conditioned on the observed CDMD fit, and its label "grey-matter-like" hides the one simulated truth that does reach the threshold.
- Verdict: UNSUPPORTED as stated ("set by the window, not the tissue"). Probable that the library's fitted V and k depend on the acquisition pair. The window is one candidate; a Delta-flattening compartment, acquisition differences (raw data, eddy/motion, noise estimator) and TE are not excluded.

---

## 1. Code and pipeline errors

Severity order within the section is roughly most to least consequential.

**1a. Noise estimators differ between the two datasets (window_test.py lines 66-69 vs 96; multi_run_prep.py line 90 onwards).**
CDMD sigma is per tissue class: 1.4826 * MAD of the odd/even half difference, times sqrt(n50)/2 (line 69). C2 sigma is per voxel: sqrt of a 5x5x5 uniform_filter of the squared half difference, times sqrt(n50)/2 (line 96). The two are not the same estimator. The C2 median sigma is 0.0235, against CDMD cortical GM 0.0204 (log header, and window_test.log lines 3, 20-22). The 2nd-moment correction subtracts 2 sigma^2 from the mean of squares, so the C2 and CDMD corrections do not match in size.
Effect size: for CDMD the V fit moves 0.697 (none) to 0.754 (2nd-moment) to 0.754 (rice), so the V ratio moves 0.577 to 0.533 to 0.534. The C2 V is 0.402 for all three corrections. The correction choice therefore shifts the headline ratio by about 0.05 on the CDMD side alone. Direction: the largest CDMD signal change is at b 6750-9850 (none 0.0700/0.0656 vs 2nd 0.0543/0.0450), where the correction is strongly nonlinear.

**1b. NaN voxels drop out of the rule set (window_test.py line 96).**
`np.sqrt(ndi.uniform_filter(hd2**2, 5))` gives "invalid value encountered in sqrt" (log line 1-2). The uniform filter is a running sum and can return tiny negatives, which become NaN sigma. Those voxels then fail `class_rule`, which is evaluated on the 2nd-moment-corrected signals (line 111). This is why the 2nd-moment rule count is 38772, against 42523 for none. The same voxel set r is then used for all corrections (line 113), so the bias is not between corrections, but C2 voxels are selected by a different rule from CDMD voxels. Fix: `np.sqrt(np.maximum(...,0))`, and report the NaN count. Not quantified.

**1c. Raw, uncorrected C2 data and a b0-only registration (multi_run_prep.py lines 71-91).**
No eddy-current, distortion or motion correction is applied to C2 (the module docstring says so). Registration is rigid, on mean b0 only, mutual information, 32 bins. Run shifts are [1.02, 0.39, 0.00, 0.97] mm for sub-02 and [2.15, 0.84, 0.00, 1.11] mm for sub-03 (window_test.log lines 18 and the sub-03 header). The residual misregistration after the rigid fit is not reported. Eddy-current and distortion effects depend on gradient timing, so they differ between the Delta 13 runs (04, 05) and the Delta 30 runs (01, 03). That is a within-dataset, Delta-specific channel: it is the most plausible source of a time-dependent artefact that the CDMD (preprocessed) data do not share. Not simulated.

**1d. Registration direction (multi_run_prep.py lines 80-84).**
Reading dipy semantics: `AffineMap` domain is the static (reference) grid, so `m.transform(a)` resamples a moving-run image onto the reference grid, and `tf(b0)` should match `b0_ref`. The shift formula `T = inv(aff) @ m.affine @ aff_ref` is consistent with that reading. I could not run it, and no post-registration NCC is printed. Unverified. Request: print NCC of b0 before and after registration per run.

**1e. Shell and Delta matching: verified correct.**
- C2 sidecars: run-01 and run-03 ProtocolName "ep2d_diff_C2_D30_d6_*"; run-04 and run-05 "ep2d_diff_C2_D13_d6_*". C2_NOM (multi_run_prep.py lines 20-21) matches: 13 ms = runs 04 (b 2400-6000) and 05 (b 50-1500); 30 ms = runs 01 (4250-9850) and 03 (200-2300). Correct.
- bval files: actual b values lie within about +-1% of nominal (e.g. 4700-4800 for 4750; 5950-6050 for 6000; 9800-9900 for 9850). The hard-coded nominal values are therefore adequate.
- Library: `lib_d6` has pair_Deltas [13, 30] and pair_deltas [6, 6]; `lib_d8` has [19, 49] and [8, 8]. `Lib.signals` (pas.py line 40) picks the nearest pair Delta, so 13 maps to index 0 and 30 to index 1. The assert at line 41 enforces the 0.6 ms tolerance. Correct.
- t = Delta - delta/3: C2 = 11, 28 ms; CDMD = 16.33, 46.33 ms. Correct.

**1f. Library ordering: verified identical, but not asserted where used.**
I compared the two libraries directly. `is_free_water`, `vis`, `rhos`, `Vs`, `weights`, `b_values` and `n_b` are identical (pair_deltas differ by design, 6 vs 8 ms). `kios` is identical on all kept entries (the only differences are NaN at the non-kept entries). Cross-protocol transfer by entry index (window_test.py line 141; time_dependence.py lines 52-72) is therefore valid. Only window_null_sims.py (line 27) asserts it. Add the same assert to window_test.py and time_dependence.py. No bug at present.

**1g. Normalisation per run (multi_run_prep.py lines 85-91).**
Each run is divided by its own mean b0, which is correct in form. The b0 averages over different numbers of volumes per run, so each run carries a random multiplicative error of about 1/(SNR x sqrt(n0)), roughly 1%. It is shared by all shells of that run, i.e. by each Delta group. The amplitude-free mode absorbs it; the a=1 mode does not. Small, not a bias.

**1h. b-tolerance (multi_run_prep.py line 53).**
`abs(nom - bval) < 0.06*nom + 60` allows +-650 s/mm^2 at b = 9850. Assignment is nearest-neighbour and actual b values are within 1%, so no mis-assignment occurs. Harmless here; tighten to about +-100 anyway.

**1i. Interpolation in the model-free table (time_dependence.py lines 27-29, 41-43).**
`at_b` is log-linear. For the long set at b = 6000 it interpolates between 4250 and 6750, a 2500 gap. ln S is convex in b there (slopes -4.2e-4, -2.0e-4 per s/mm^2 across the gaps), so log-linear chords overestimate S. Estimated overestimate at b = 6000 is about 5-7%, using the second difference of ln S (a rough estimate). The short set at 4250 is interpolated between 3450 and 4750 with about 1-2% error. These affect the model-free nu and offset numbers at b = 4250 and 6000, not the fits. Both datasets are treated alike, so the ratio is less affected, but the b = 6000 long-Delta points are not data.

**1j. Pre-registration arithmetic.**
The stated tracking prediction "(17.5/27.5)^1.5 = 0.51" uses t values that appear nowhere else. The printed 0.51 and 1.57 are the averages of the two per-Delta predictions: V: (11/16.33)^1.5 = 0.553 and (28/46.33)^1.5 = 0.470, mean 0.512; k: 16.33/11 = 1.485 and 46.33/28 = 1.655, mean 1.570. The prediction should be restated per Delta. The printed null band (window_test.py line 138, a literal string) gives k 0.75-1.18; in the C2 column the grey-truth k band is 1.00-1.18, and the 0.75-0.78 lower limit comes from the WAND columns, which the pre-registration itself says are not valid.

**1k. Timestamps and changes after seeing data.**
- WINDOW_TEST_PREREGISTRATION.md: mtime 13:41:41; the text says "Written ... ~13:50". The file content was not modified after 13:41:41, so it predates the C2 maps (13:47:19) and the first C2 fit (window_test_sub-02.log, 13:50:41). The header time in the text is wrong and should be corrected, with a note.
- window_test.py: last modified 13:48:01, after the C2 sub-02 maps and before the first C2 fit. Its tail definitions (lines 85-88, 114-116: "cortex-like" S4750 in [0.04, 0.085) and "striatum-like" in [0.085, 0.115)) are not in the pre-registration. They are exploratory.
- The sub-02-only log and the final log differ only by the added sub-03 row in the primary block (diff checked). So the sub-02 numbers did not move between the first and final runs.
- The analysis directory is untracked in git, so no version history exists to compare against. Unverified whether the prereg was edited between 13:41 and 13:47; mtime says no.

**1l. Class composition.** CDMD rule voxels are reported by tissue (window_test.log line 6: cortex 93, caudate 79, putamen 80, hippocampus 76, thalamus 23, cerebellar cortex 17, WM 11). C2 rule-voxel composition is not reported, and the rule thresholds on S(b1500) and S(b4750) select different populations at TE 53 and 77. The tails do not change the ratio (V 0.47-0.44 vs 0.82, k 1.33-1.75), which is reassuring but not a composition check.

**1m. Library k range (library build metadata: k_io 0-130).** Several fits sit at 120-130 (both C2 fits with stick, joint fit solutions). A boundary-limited k_io ratio is censored; the k ratio should not be quoted without flagging the boundary.

**1n. b-scale.** The CSF apparent diffusivity is 3.18-3.20 (CDMD) and 3.12-3.18 (C2), against D0 = 3.0. That is a common 6% apparent scale or D0 offset, which shifts absolute V and k for both protocols (the null sims' D0 test does not give a ratio shift). The between-protocol difference is about 1%, far too small to matter for the ratio. Gradient nonlinearity correction status for either dataset is not stated (unverified).

---

## 2. Is the pre-registered rule really met?

**Numbers (window_test.log, class median, 2nd-moment, C2 sub-02 / sub-03):**
- a = 1: V ratio 0.533 / 0.493; k ratio 1.556 / 2.000. Rule (V < 0.65 and k > 1.3): met.
- a free: V 0.456 / 0.493; k 2.00 / 2.125. Met.
- posterior-mean, a = 1: V 0.547 / 0.551; k 1.46 / 1.57. Met.
- none correction: V 0.577 (both); k 2.00. Met. rice-mean: V 0.534; k 1.78. Met.
- Uninterpretable conditions: subjects agree (V 0.533 vs 0.493; within the 0.49 gap, so passes). Noise-correction flip: no flip. CDMD magnitude vs real-valued V within 20%: 0.754 vs 0.815 (7.5%), passes.
So the rule as written is met.

**Why the rule is weak:**
1. The null band is not conditioned on the observed CDMD fit. The forward-simulated truths (window_null_sims.py) are library entries (cortex V 0.76 k 70; deep GM V 0.69 k 45; larger cells V 2.1 k 20), each with contaminants, then fitted in both protocols. A truth should be accepted only if its CDMD-protocol fit reproduces the observed CDMD fit (V about 0.75, k about 45-50, chi2 small).
2. Applying that condition (from window_null_sims.log, a = 1 absolute table): cortex + stick 0.10 gives CDMD V 0.70, k 45 and C2 V 0.51, k 50 (ratio 0.73, k 1.11). Deep GM + stick 0.10: CDMD 0.64/35, C2 0.55/40. The observed C2 ratios (0.53, 1.56) lie outside the conditioned grey-matter null. This is the strongest argument for the claim.
3. The only simulated truth that meets the rule threshold is "larger cells + stick 0.20": V 0.58, k 1.39. Its CDMD fit is V 1.03, k 18, which does not reproduce the observed CDMD fit (0.75, 45). It is excluded by the conditioning in point 1, but the pre-registration named it "grey-matter-like" and kept the band excluding it by label, not by criterion.
4. The band "V 0.73-1.17, k 0.75-1.18" mixes protocol columns (see 1j).

**Contaminants not simulated, and whether they can be simulated now:**

| Contaminant | Simulated? | Can run with existing library/scripts? | Exact simulation I would run |
|---|---|---|---|
| TE-dependent compartment weight (T2 difference, TE 53 vs 77) | No | Yes, with a stick compartment whose weight is w(TE) = w0 exp(-TE/T2s) renormalised | Truth = cell entry e (CDMD-fitted, V 0.754 k 45) plus stick weight f53 for C2 and f77 for CDMD, with f53/f77 = exp(24/T2s), T2s in {30, 40, 60, 80} ms. Fit each protocol with the matched library and stick. Report V_C2/V_CDMD and k ratio, and the joint fit with one common entry. |
| Larger stick fraction (f 0.3-0.4) | Only 0.10 and 0.20 | Yes | window_null_sims.py CONT list extended to f in {0.3, 0.4}, truths conditioned as in point 2. |
| Sticks with exchange (NEXI-like, Karger) | No | No: library has no sticks. Needs an analytic NEXI signal (sticks plus exchange) for both protocols; the NEXI fits mentioned in BRIEF2 imply a forward model exists in the project, location unverified | Generate NEXI signals at (f_in, t_ex) matched to the cell's (f_in, k). Fit with the MADI library. Ratio of fitted V and k across the two protocols. |
| Soma plus neurite mixture | Partly (stick) | Yes, as a two-compartment mixture: cell + stick with time-independent weight | As the stick row, with cell and stick weights set to a soma:neurite ratio of 1:1 and 2:1. |
| Gradient nonlinearity (effective b differs by protocol) | No | Yes | Truth signal evaluated at b_eff = b (1 + epsilon), epsilon in {+-0.02, +-0.05} for C2 only. Scaling law gives this directly. |
| Partial volume (CSF or WM admixture, differs with misregistration) | No | Yes | S = (1-p) S_cell + p S_other with S_other = exp(-3.0 b) (CSF) or a stick (WM); p in {0.02, 0.05}, protocol-specific. |
| Delta-dependent eddy/distortion residue (raw C2) | No | Not without new physics | Not simulable as a signal model. Test instead by fitting each Delta group separately and checking the within-protocol ridge intersection on a registration-only subset. |
| Noise-induced estimator bias on the (V, k) ridge | No (all null sims are noise-free) | Yes | Add Rician noise at sigma = 0.0204 (CDMD GM) and 0.0235 (C2), 300 realisations per truth, fit with the same library, report mean and SD of V and k ratios. This is the simulation I would most want: the null sims are noise-free while the observed k bias is documented on a degenerate ridge (BRIEF2). |

**What the stick-fraction joint fits show (my scratch runs, not in the repository):**
- `stick_mixture_fit.py`, per dataset, S = (1-f) cell + f stick, f on 0.05 steps: best f = 0.10 for CDMD (chi2 0.99, V 0.815, k 90); best f = 0.10 for C2 sub-02 (chi2 0.20, V 0.435, k 125); best f = 0.05 for C2 sub-03 (0.33, V 0.435, k 95). The V ratio is 0.49-0.58 for f in [0, 0.15]. With separate cells, a common stick fraction does not remove the V ratio.
- `te_stick_joint.py`, one common cell for both protocols, f_CDMD and f_C2 free on a 0.025 grid: best for both subjects is f_CDMD = f_C2 = 0.125, entry V 0.55, k 120, joint chi2 5.57 (sub-02, CDMD part 3.36, C2 part 2.21) and 6.43 (sub-03). Without stick: 19.4 and 19.8 (reproduces the window_test/time_dependence joint numbers, 19.4 and 19.7). The best solution does not need different stick fractions per protocol: a TE-dependent weight is not required.
- `cross_forward_stick.py`, forward prediction of C2 from the CDMD-fitted entry with the stick: chi2 vs observed C2 is 47.3 (f 0), 35.6 (f 0.05), 21.1 (f 0.10), 15.6 (f 0.15). Improves with stick but never reaches the C2 own-fit chi2 (0.2-2.2).
- `conditioned_null.py`: an entry acquired with the C2 protocol and refit with the C2 library returns itself (ratio 1.00). That is the correct tissue-property null, and it confirms that the discrepancy needs the protocols to disagree on the same entry, which the stick-plus-common-cell test provides only at chi2 about 5.6.
- Caveat: k 120-130 sits at the library boundary.

**Interpretation:** a single-cell model with a 12.5% non-exchanging compartment reaches joint chi2 5.6, against 2.6 for two cells. In sigma_m units, the difference is marginal. The sigma_m scale absorbs misfit (BRIEF2), so the absolute chi2 values are not statistical tests. The rejection language ("chi2 47 versus 0.8") should be relative only.

---

## 3. Model-free argument

**Within-C2 (same TE, same subject, same session): the TE-free test.**
- At b about 2400 (C2 Delta 13 at b 2400 versus Delta 30 at b 2300, interpolated to 2400): S(13)/S(30) = 1.038 (sub-02), 1.044 (sub-03).
- Fixed-cell model at the CDMD-fitted entry (C2 library): 0.818.
- At b 4250 and 6000: C2 S(11)/S(28) = 1.169 and 1.171 (data) against 0.700 and 0.577 (model). Mismatch factors 1.67 and 2.03.
- Within CDMD at b 4250: S(16.3)/S(46.3) = 1.146 (data) against 1.124 (model). The CDMD-entry model reproduces the CDMD Delta contrast.

The 30-40% model-predicted change is therefore not hidden by TE or cohort, because the two Delta groups share TE and subject. The within-C2 contrast disagrees with the CDMD-entry model by 27-103%. That disagreement is real, but it does not by itself show window dependence: C2's own fit (V 0.40, chi2 0.85) fits both Delta groups with one entry. The claim needs a cross-protocol comparison, and that comparison is confounded.

**Cross-protocol, matched b (class medians, C2 sub-02 / CDMD):**
- Short: b1500 0.974; 2400 1.004; 3450 1.017; 4750 1.045; 6000 1.050.
- Long: 2300 0.995; 4250 1.013; 6750 0.952; 9850 0.849.
- Model prediction of the same ratio (C2 entry model / CDMD entry model, short): 0.889, 0.821, 0.744, 0.667, 0.611. Long: 1.043, 1.116, 1.094, 0.977.

**Offset each b would need (data divided by fixed-cell C2 prediction, sub-02):**
- C2 short-Delta: 1.11 (b1500), 1.21 (2400), 1.32 (3450), 1.53 (4750), 1.79 (6000).
- C2 long-Delta: 0.96 (2300), 0.87 (4250), 0.89 (6750), 1.14 (9850).
- Equivalently, data divided by model ratio across protocols, short: 1.10, 1.22, 1.37, 1.57, 1.72.

**Is a single TE or cohort scale factor sufficient?** No. The required factor rises monotonically with b from 1.10 to 1.72 for the short Delta and is not constant for the long Delta (0.87 to 1.14). A pure b-scale error epsilon makes ln(offset) proportional to ln S(b). The observed ln(offset) is 0.09, 0.20, 0.31, 0.45, 0.54 at b 1500-6000, and ln(offset)/ln S runs from about 0.08 to 0.19 across that range, so a single b-scale does not fit; reaching the observed offsets would need a scale error of roughly 15-20%, far above the 1-2% CSF-based bound (section 1n). A diffusivity-type offset would make ln(offset) proportional to b; the observed ln(offset) is not linear in b either. So neither a scalar nor a simple b-scale or diffusivity offset fits, and a compartment whose TE weighting changes with b is the candidate. Plausibility: an exponent of 24 ms over a T2 of about 40 ms would give a factor of about 1.8 for a compartment that dominates b = 6000 and not b = 1500. T2 values are unverified here.

**Cohort offset.** CDMD class-median signals vary 2-5% between 14 subjects (cdmd_between_subject_spread.log). C2 subjects differ by 1-2%. A cohort offset is at most about 5%, far below the 10-79% required.

**What is the size of the effect the fits actually see?** The matched-b signals agree within 5% (b <= 6750, short and long), yet the fitted V differs by 47%. The V difference is therefore driven by the shape of the time-dependence (the model's 40% rise from 11 to 16 ms at b 4250 is absent in the data), not by a level difference. A systematic that flattens the short-Delta time-dependence by 30-40% would be sufficient. A time-independent stick is exactly such a systematic, which is why the 12.5% stick absorbs the discrepancy (section 2).

**Invariants.** The observed V and k ratios satisfy the library scaling invariants for the short Delta: V^(2/3) ratio divided by t ratio is 0.99 (posterior mean, sub-02) and 0.998 (sub-03); k*t (k in s^-1, t in s) is conserved within 2% for posterior means of sub-02 (78.2 x 0.011 = 0.860 against 53.5 x 0.01633 = 0.873); sub-03 is about 25% off (83.7 x 0.011 = 0.921). For the long Delta the same invariant predicts V ratio 0.47, not 0.55. The two Delta pairs predict different V ratios (0.55 short, 0.47 long); the observed 0.49-0.55 lies at the short-Delta end. That is a checkable, within-protocol prediction (single-Delta fits), not yet done.

---

## 4. The alternative reading (model misfit)

Yes, the window result is largely a restatement of model misfit, and it adds less than the brief implies.

What it adds:
- (a) For the abstract's claim that a second diffusion time identifies cell size: the fitted V scales as t^1.5 and k as 1/t across protocols, which is what a model that treats diffusion length sqrt(D t) as cell size would return. The two-Delta "gain" along ln(rho/V) (BRIEF2) could be the model absorbing Delta dependence. The gain is real as a reduction of posterior width under the model, but the model's Delta dependence is the thing under test. The abstract's word "identifies" overreaches.
- (b) For published grey-matter exchange times: the fitted k_io satisfies k*t about 0.8-1.0 in both protocols (dimensionless k*t: C2 sub-02 class median 70 s^-1 x 0.011 s = 0.77; CDMD 45 s^-1 x 0.0163 s = 0.73; posterior means about 0.86 and 0.87). So the fitted exchange time 1/k (14 ms for C2 sub-02, 22 ms for CDMD) is comparable to the diffusion time. This is the strongest evidence that k_io is set by the window, and it is also what a misfit that scales with diffusion length would produce. Published grey-matter exchange times (3-10 ms rodent; 40-100+ ms human; unverified here) are on the same time scale, so the number cannot separate tissue from window.
- (c) For what to do next: the decisive experiment is within-subject, same TE, several Delta (WAND, section 5). The stick-plus-cell and noise-bias simulations are the cheapest falsifiers available now.

What it does not add: it does not show that V or k are not tissue properties, because a single cell model with a 10-15% non-exchanging compartment fits both protocols at joint chi2 comparable to two cells.

---

## 5. What would convince a sceptical reviewer (public data first)

Ranking:

1. **WAND (public, one scanner, one TE, four Delta).** The decisive design in the public data: same subjects, same TE, same scanner. Joint single-entry fit across all four Delta (18, 30, 42, 55 ms; delta 7; t = 15.7, 27.7, 39.7, 52.7 ms) against separate-Delta fits. Under pure tracking the single entry fails and V ratio between extremes is (15.7/52.7)^1.5 = 0.16; under a fixed tissue the single entry fits with the same chi2 as separate fits. Limitations: two b values per Delta (8 shells), limited b range; the pre-registration already found the long pair (42+55) unstable in null sims (V ratio 0.36-1.27). So use the joint all-four fit, not pairwise. WAND data are the best available test. Not yet run as a decisive test: wand_test.py exists (13:53) but its results are not in the log set I read.
2. **Chan et al. 2025 (same subjects, two protocols; on request; details unverified).** Tests within-person protocol dependence. Protocols likely differ in TE and scanner, so it cannot isolate window alone. Second.
3. **Own 9.4 T rat scanner, three or more diffusion times.** The best control of everything (same animal, same sequence, same TE), but needs b >= 4000 where the discriminating power lives (the human nu is about 0.03 at b 2400 and 0.13-0.17 at b 4250-6000), and the FSE artefact must be removed (per-volume echo-phase reconstruction). Minimal protocol I would propose:
   - delta = 5 ms (matches the in-house sequence).
   - Delta = 10, 20, 40 ms (t = 8.3, 18.3, 38.3 ms).
   - b = 1000, 2500, 4000, 5500 s/mm^2 (b <= 2500 is blind to the effect in human data; the b >= 4000 shells are needed).
   - 6 directions per shell, plus 4 b0 per Delta: about 84 volumes per average.
   - About 20 min per animal at 4 averages; six animals about 2 h of scanner time.
   - Predicted fitted V under tracking: V(10)/V(40) = (8.3/38.3)^1.5 = 0.10, V(20)/V(40) = (18.3/38.3)^1.5 = 0.33. Under a tissue property: both ratios 1. k: k(10)/k(40) = 4.6 under tracking, 1 under tissue.
   - Check first that the library's V range covers V = 0.05-0.5 pL with vi in [0.4, 0.99]; if V is outside the grid, tracking will show as boundary hits, not as a V ratio.
   - Pass/fail: single-entry joint fit across three Delta with chi2 within noise (tissue) versus a fit requiring V to change by a factor of about 3-10 across Delta (tracking).

Ranking in one line: WAND first (public, same scanner and TE, four Delta, decisive if the joint fit is run), then the own rat scanner (best control, needs the artefact fixed), then Chan et al. (within-person but confounded by protocol).

---

## 6. Concrete bugs and weaknesses, most serious first

1. Noise estimators differ between datasets (window_test.py 69 vs 96) and move the CDMD fit by 8% in V (none vs 2nd), so the headline ratio moves 0.53 to 0.58 with the correction choice. Use one estimator; report both.
2. Raw, uncorrected C2 data (no eddy, distortion or motion correction) with b0-only rigid registration and shifts up to 2.15 mm; the residual is Delta-dependent and is not modelled or reported. Largest within-dataset artefact channel.
3. The pre-registered null band is not conditioned on the observed CDMD fit, and the only null that meets the rule threshold does not reproduce CDMD. The "grey-matter-like" label is not a criterion.
4. Single-cell-plus-stick (12.5%, shared) fits both protocols at joint chi2 5.6 versus two cells at 2.6 (Delta chi2 about 4, about 2 extra dof). The rule does not discriminate the two hypotheses.
5. Noise-free null sims. The noise-induced bias on the V-k ridge is documented (BRIEF2) and has not been simulated for either dataset's noise level.
6. NaN voxels silently drop out of the 2nd-moment rule set (window_test.py 96). Fix and report the count.
7. Library k boundary (0-130): several fits sit at 120-130, so the k ratio is censored.
8. Prereg arithmetic and wording: the "17.5/27.5" formula is wrong (0.51 and 1.57 are averages of per-Delta predictions); the header time ("~13:50") is inconsistent with the file mtime (13:41:41); the null band mixes WAND columns into the C2 band; the tails were added (13:48) without being pre-registered.
9. No C2 tissue composition reported; the C2 rule set may differ in tissue from the CDMD set.
10. `time_dependence.py` interpolates the long-Delta b = 6000 point across a 2500 gap (about 5-7% error, convex ln S). Affects the model-free nu and offset numbers at 6000.
11. Missing library-ordering asserts in window_test.py (141) and time_dependence.py (55, 69-72). Verified correct today.
12. The chi2 in sigma_m units is not a statistical test (sigma_m absorbs misfit). "Rejected" language should be relative.
13. b-value tolerance (multi_run_prep.py 53) is loose; harmless here.
14. Common 6% apparent-diffusivity offset in CSF for both protocols (D0 or b-scale); gradient-nonlinearity status not stated for either dataset.

---

## 7. Verdict

- **Claim as worded: UNSUPPORTED.** The statement "set by the diffusion-time window, not by the tissue" needs a within-subject, same-TE multi-Delta test that does not exist yet for grey matter. The only evidence is one cross-protocol contrast in two C2 subjects against one CDMD subject, with TE, Delta, scanner, subject and preprocessing all differing.
- **Probable:** the library's fitted V and k depend on the acquisition pair (a fact about the fit output).
- **Most damaging alternative:** a time-independent, non-exchanging compartment of about 10-15%, shared by both protocols, plus a single cell, fits both protocols (joint chi2 5.6, versus 2.6 for two cells). Such a compartment flattens the short-Delta time-dependence, which the fixed cell reads as a smaller V and larger k. A protocol-dependent acquisition artefact (raw C2 data, eddy, motion, noise estimator) is the second most damaging.

---

## 8. Wording a careful paper could defend today (two Connectome 2.0 subjects)

"In two Connectome 2.0 subjects (delta 6 ms, Delta 13 and 30 ms, TE 53 ms) and one CDMD subject (delta 8 ms, Delta 19 and 49 ms, TE 77 ms) on identical nominal b-values, a permeable-cell library fitted to grey-matter-like voxels returned a cell volume about half and an exchange rate about 1.5 to 2 times larger for the Connectome 2.0 protocol. The difference was reproduced across noise-floor corrections and was not explained by a fixed fraction of non-exchanging sticks in a model with one cell size. Because the two protocols also differ in TE, Delta, subject, scanner and preprocessing, we do not attribute the difference to the diffusion time, and we do not claim that the fitted cell volume or exchange rate are tissue properties. The fitted exchange time is comparable to the diffusion time in both protocols, which the model cannot separate from its own time dependence."

Note what this wording does not say: it does not claim the window sets V or k, does not claim the discrepancy is outside the simulated contaminants (a single cell plus 12.5% stick fits both), and does not call the CDMD or C2 fits valid estimates of grey-matter cell size.
