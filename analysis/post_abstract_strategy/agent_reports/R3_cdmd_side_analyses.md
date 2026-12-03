# R3: side analyses on the CDMD human data that did not reach the ISMRM abstract

Read-only review, 2026-11-12. Root: `C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI`. Paths below are relative to `analysis\cdmd_cohort\` unless shown in full. Line numbers refer to the files as they stand.

**Scope caveat (read first).** Every side analysis uses the original A8 fits and the library `data/libraries/madi_cdmd_d8_D19-49.npz` (18,820 entries, built 2026-10-16), with sigma_m = 0.010934, fixed S0, part-real data, v_i 0.40-0.99. The memory note says the abstract adopted the "2x rho/V" refit (files `*_rhoV2x*` in `abstract/cache/` and `abstract/figures_v3/`). None of the side analyses, and not `abstract/audit/AUDIT_REPORT.md`, uses those outputs. The MADI numbers quoted below are therefore pre-refit numbers. Any ρ or V comparison (Springer GM, sphere model, ADC) may move after the refit.

Two figures in this report come from my own read-only check and are labelled "my check": the ADC posterior summaries and the slice-level MADI medians (section 6).

---

## 1. MADI k_io versus NEXI/SMEX exchange on the same voxels (`nexi_comparison/`)

**(i) Question.** Is MADI A8 k_io (cortical GM 71 s⁻¹, 10x Springer's MADI II GM value) an exchange rate? Does it track NEXI neurite-to-extracellular exchange (t_ex, r_ie = (1−f)/t_ex) on the same data? (`README.md` lines 3-6)

**(ii) Method.** Same 9 shells and normalisation as A8 (δ 8 ms; Δ19 b 1500-6000; Δ49 b 2300-9850; S0 = b0 mean). Region-mean Kärger/SMEX fits, 12 starts (`regional_fits.py`). Voxelwise SMEX (dictionary, grid posterior with σ_m, LM refinement). Model-free check S(Δ49)/S(Δ19) at matched b (PCHIP). Cross-model mapping in both directions (`crossmodel.py`). Noise null with 4000 noisy copies (`noise_null.py`). Bounds t_ex 1-150 ms, Di/De 0.1-3.5, f 0.1-0.9 (Uhl 2024).

**(iii) Key numbers.**
- Region medians, 14 ses-01 sessions (`README.md` 63-73; `outputs/comparison.md` 9-19):

| region | MADI k_io | NEXI t_ex (ms) | NEXI r_ie (s⁻¹) | k_io / r_ie | S(Δ49)/S(Δ19), b 4250 |
|---|---|---|---|---|---|
| cortical GM | 70.6 | 67 | 10.2 | 6.9 | 0.903 |
| caudate | 63.0 | 72 | 8.9 | 7.1 | 0.877 |
| putamen | 45.8 | 99 | 6.0 | 7.6 | 0.905 |
| hippocampus | 43.1 | 82 | 7.9 | 5.5 | 0.876 |
| cerebellar cortex | 34.4 | 40 | 10.0 | 3.4 | 0.917 |
| thalamus | 29.4 | ≥150 (10/14 at bound) | ≤3.4 | — | 0.944 |
| cerebral WM | 22.2 | ≥150 (13/14) | ≤2.6 | — | 0.994 |
| cerebellar WM | 20.4 | ≥150 (10/14) | ≤1.7 | — | 0.973 |
| brainstem | 19.9 | ≥150 (12/14) | ≤1.9 | — | 0.986 |

- Rank agreement (`outputs/comparison.md` 25-31; `README.md` 18-19): Spearman over 9 regions, k_io vs r_ie 0.87 (cohort medians); per-session median 0.85 [0.62, 0.95]. k_io vs 1/t_ex 0.80. k_io vs model-free deficit 1−S49/S19 0.83. k_io vs voxel-posterior r_ie 0.85.
- GM > WM in 14/14 sessions for k_io (ratio 3.21), NEXI r_ie (3.98), and the model-free deficit (`comparison.md` 63-70).
- Direction of disagreement. k_io is 3-8x r_ie in the GM-type regions and carries an offset. Linear fits: k_io ≈ 13 + 4.4·r_ie (r = 0.83, 9 regions); k_io ≈ 9 + 5.7·r_ie (r = 0.97, 8 regions, cerebellar cortex excluded) (`README.md` 110-112). NEXI finds no exchange in WM, thalamus, brainstem and cerebellar WM, yet k_io there is 20-30 s⁻¹.
- Offset source. At the GM-like library node (ρ 1.12, V 0.82), MADI predicts S49/S19 = 2.01 at k_io = 0, 1.0 at k_io ≈ 50, and 0.90 at k_io ≈ 62. At the WM-like node the values are 1.64 at k_io = 0 and 1.0 at k_io ≈ 22 (`outputs/crossmodel.md` 9-41). Noise-free NEXI signals with no exchange (f 0.3-0.5) return MADI k_io = 27-45 s⁻¹ (`crossmodel.md` 143-145).
- Cerebellar cortex is the exception. NEXI ranks it fastest by t_ex (40 ms) and second by r_ie; MADI ranks it fifth (`README.md` 29-31; `comparison.md` 49-58).
- Voxelwise (`README.md` 156-161), k_io vs NEXI posterior r_ie, with the noise null in brackets: GM 0.55 [null 0.21]; WM 0.82 [0.59]; caudate 0.51 [0.44]; putamen 0.58 [0.41]; thalamus 0.74 [0.70]; hippocampus 0.78 [0.62]. Within-region voxelwise agreement is mostly shared-noise structure. Only cortical GM shows a clear excess.
- Inter-subject covariation of regional medians (`README.md` 175-178; `comparison.md` 89-98): GM r = 0.72 (k_io vs posterior r_ie), 0.87 caudate, 0.89 thalamus; cerebellar cortex 0.25 and cerebellar WM 0.05 (`comparison.md` 97-98).
- Test-retest (7 pairs, `README.md` 182-185): k_io wCV 3.5-8.6%; NEXI posterior r_ie 5.6-15.8%; NEXI region t_ex 7.5-23%, cerebellar WM 41%.
- Limit values: Di at the 3.5 bound in 56% of region-mean fits (`comparison.md` 131). With Di ≤ 6, GM t_ex stays 67-85 ms (`README.md` 77-78).
- Literature comparison (`README.md` 79-81): Uhl 2024 cortical t_ex 104 ms (magnitude) and 42 ms (NEXI_RM). This study gives 67 ms (b ≥ 1500) and 45 ms with low-b shells (sub-001 only).

**(iv) Stated conclusion.** k_io ranks regions like NEXI and is an *apparent* exchange index, not a membrane permeability or whole-cell efflux rate. Its absolute value depends on the restriction model (`README.md` 15-16, 36-40). Report S(Δ49)/S(Δ19) next to it.

**(v) Left unresolved.** Only two Δ values, so t_ex above about 100 ms is poorly determined (`README.md` 189-190). Di sits at the upper bound; a soma compartment was not fitted here (`README.md` 191-193). The k_io/NEXI ratio inherits both model dependencies. The low-b variant collapses cerebellar cortex to t_ex ≈ 1 ms, probably CSF/IVIM (`README.md` 82-83). The noise null is approximate (sub-001 only). Magnitude fits and the 12 magnitude-only subjects were not run.

**Also in `nexi_comparison/outputs/crossmodel.md`.** At k_io = 0 on the GM-like node, the SMEX fit goes to t_ex = 1 ms with f = 0.9 and r_ie = 100 s⁻¹, with rms 0.124 (lines 13-14). SMEX therefore cannot represent MADI's restricted no-exchange signals. The README says so (lines 148-150).

---

## 2. Replication of Mezzano et al. MRM 2026 Fig. 6 (`nexi_mezzano/`)

**(i) Question.** Reproduce cortical group NEXI and SMEX maps on all 16 shells, as in Mezzano et al. (MRM 2026), for the Fig. 6 comparison (`fit_allb.py` lines 1-3).

**(ii) Method.** Shell averages from `prep_allb.py`, all 16 shells (Δ19 b 0.05-6; Δ49 b 0.2-17.8 ms/µm²), δ 8 ms. Cortical Desikan-Killiany labels with S0 > 0, no ADC cut. Magnitude data use a Rician-mean model; part-real data use Gaussian least squares. Group maps are built on sub-002's surface, because no FreeSurfer surfaces were available (`make_fig6_replication.py` lines 3-11).

**(iii) Key numbers.** None are written to a text file. The folder holds `fits/` (sub-001..025, magnitude and part-real NEXI/SMEX npz), four `group_vertex_values_*.npz` files, and `fig6_replication_{real,mag}.png`. I did not read the group values, so no numbers are reported here (unverified).

**(iv) Stated conclusion.** None written. The noise model is documented as a calibration: K_NOISE = 0.544 is set so that the Rician-mean part-real signal matches the magnitude signal at b ≥ 9.85 (range 0.42-0.62 over 14 subjects). The effective noise is about 2.3% of S0 (`fit_allb.py` lines 8-13).

**(v) Left unresolved.** Mezzano used an MP-PCA noise map. That was not reproduced: MP-PCA on these low-b volumes gives about 0.4% of S0, against a b0-repeat SD of about 4.5% (`fit_allb.py` lines 9-11 and 16). The K_NOISE calibration is a free parameter fitted to the magnitude data. The surface mapping is not Mezzano's fsaverage pipeline.

---

## 3. Sphere + exchange ("analytic MADI") and SANDIX (`sphere_exchange_comparison/`)

**(i) Question.** Where does MADI's k_io sit between NEXI and the cell-geometry model? Does a sphere + exchange model with MADI's definitions (inside = whole cells, k_io = 1/τ_in) reproduce MADI? Does adding a soma (SANDIX) move NEXI toward MADI? (`README.md` 1-11)

**(ii) Method.** Same 14 ses-01 region-mean signals as in section 1. Sphere + exchange (`sx`): a Kärger two-compartment ODE on the exact PGSE waveform, with a Murday-Cotts GPD sphere for the intracellular ADC; D_in = 3.0 fixed; 24 starts. SANDIX: impermeable soma (GPD) plus SMEX; 32 starts. Profiles, a Monte Carlo sphere signal replacing the GPD, and a high-b variant (+b 13 500, 17 800; 11 shells) (`fit_regional.py`, `profiles.py`, `mc_sensitivity.py`, `validate_models.py`).

**(iii) Key numbers.**
- Per-region medians (`outputs/summary.md` T1 lines 18-26):

| region | MADI k_io | sx k_io | NEXI (1−f)/t_ex | SANDIX (1−f)/t_ex | sx/MADI |
|---|---|---|---|---|---|
| cortical GM | 70.6 | 38.8 | 10.2 | ≥373 (13/14 at 1 ms) | 0.55 |
| caudate | 63.0 | 28.9 | 8.9 | ≥362 | 0.46 |
| putamen | 45.8 | 26.0 | 6.0 | ≥377 | 0.57 |
| hippocampus | 43.1 | 29.0 | 7.9 | ≥353 | 0.67 |
| cerebellar cortex | 34.4 | 35.8 | 10.0 | ≥164 | 1.04 |
| thalamus | 29.4 | 22.8 | ≤3.4 | ≥323 | 0.78 |
| cerebral WM | 22.2 | 22.0 | ≤2.6 | 58 [14, 130] | 0.99 |
| cerebellar WM | 20.4 | 21.9 | ≤1.7 | 14 [2, 122] | 1.08 |
| brainstem | 19.9 | 19.6 | ≤1.9 | ≥184 | 0.98 |

- Cohort-median Spearman across 9 regions (`summary.md` 91-94): sx vs MADI 0.85; sx vs NEXI 0.97; MADI vs NEXI 0.87; SANDIX vs MADI 0.82. Least-squares line sx = 16.72 + 0.271·MADI (`summary.md` 96).
- Fitted sphere geometry (`README.md` 130-138): d 9.2-10.9 µm; V 0.40-0.68 pL (MADI 0.44-0.76 pL). v_in 0.14-0.40 (MADI v_i 0.58-0.89). At k_io = 0 the spheres predict S49/S19 of 1.22-1.50 at b 4250. The data show a 0-12% loss, so exchange is needed in every region.
- Forcing v_in = MADI v_i (`summary.md` T2 line 33-42): cortex k_io ≥500 (9/14 at the bound); putamen 124; hippocampus 88; WM 31. rms rises 10-50× (for example cortex 56.9 ×10⁻³ vs 2.1).
- High-b shells (`sx_highb`, `summary.md` 33-42): cortex 26.8, caudate 17.2, putamen 17.1, WM 19.9; the WM-type offset of 17-21 s⁻¹ is unchanged.
- Monte Carlo sphere (`README.md` 214-237): k_io changes by ≤ 1 s⁻¹ in every region (cortex 38.6 vs 38.8).
- SANDIX (`README.md` 171-205; `summary.md` T3): t_ex runs to the 1 ms bound in 13/14 cortical sessions, so (1−f)/t_ex ≥ 373 s⁻¹. Soma f_s 0.03-0.11, r_s 1-5 µm (r_s at the 1 µm bound in putamen and hippocampus). rms is less than half the NEXI value in cortex (0.77 vs 1.97 ×10⁻³), though the sessions sit at the bound. WM t_ex 8.5 [2.7, 36] ms.
- Validation (`outputs/validation.md`): GPD vs MC sphere, R 5.5 µm, under-attenuates by up to 0.033 at b 17.8 (line 15-17). Sphere roots, narrow-pulse limits and waveform ODE checks all pass (lines 7-33).

**(iv) Stated conclusion.** The sphere model gives NEXI's ordering (ρ 0.97) and MADI's magnitude in WM and cerebellum. The remaining cortical gap (39 vs 71) is tied to MADI's large inside fraction (v_i ≈ 0.9), which the analytic model cannot reach (`README.md` 33-38, 241-252). SANDIX "overshoots" MADI and the soma it fits is a dot, not a soma. Its direction agrees with Uhl 2024 NEXIdot and Olesen 2022 SANDIX, but the magnitude is not determined (`README.md` 39-47).

**(v) Left unresolved.** The Kärger effective-ADC step is applied at τ_in 23-69 ms against t_diff 16/46 ms, at the edge of its validity (`README.md` 75-79, 256-258). The sphere model has no sticks, so its WM k_io is a fitting device, not evidence of exchange (`README.md` 264-265). Only two Δ values and S0 fixed (`README.md` 261-262). The Olesen rat soma values and the Uhl NEXIdot figure are quoted from the README and were not checked here.

---

## 4. Why cortical GM disagrees with Springer MADI II (`springer_discrepancy/`, `springer_protocol_sim/`)

Reference: Springer et al. 2023, NMR Biomed 36:e4782, Table 2. Cortical GM k_io 6.6 (range 3-72), ρ 0.11e6 cells/µL, V 6.0 pL, v_i ≈ 0.66. Cerebral WM 22 s⁻¹, 0.69e6, 0.91 pL (`springer_discrepancy/README.md` 7-9).

**(i) Question.** Is the GM gap caused by a cheap explanation (fixed S0, CSF partial volume, perfusion, free water, the missing low-b shells, or the matching protocol)? Or does it come from the forward model itself? (`springer_discrepancy/README.md` 15-46; `springer_protocol_sim/README.md` 1-5)

**(ii) Method.**
- Test A (`test_a_likelihood.py`): Δχ² of Springer's point within a ±30% box of the library, under four arms, with fixed, free and a≤1 amplitudes. Validated against production MAP and Bayes maps.
- Test B (`run_test_b.py`): production refits with `--fit-s0` and `--include-free-water`, then a corrected profile-likelihood comparison.
- Test C (`build_lowb_library.py`, `run_lowb_fits.py`): low-b library columns (b 50-800, Δ19; b 200/950, Δ49), with CSF partial-volume modes.
- Protocol simulation (`springer_protocol_sim/`): his single-Δ_ap 36 ms, 16 b-values to 5000, magnitude noise at SNR0 6-48, geometric-mean trace, narrow-pulse and PGSE stand-in libraries (eff_d30 primary), MAP and Bayes matchers. Ground truth is 2000 posterior draws from sub-001 GM and WM.

**(iii) Key numbers.**

Test A, cortical GM voxels, fraction with Δχ² < 4 and median Δχ² (`springer_discrepancy/README.md` 72-85):

| arm | fixed: frac / median Δχ² | σ inflation needed | free-a: median Δχ² |
|---|---|---|---|
| A8 (9 shells) | 0.000 / 389 | ~9.9× | 91 (amplitude 2.76) |
| A1 (Δ19, 3) | 0.041 / 150 | ~6.1× | 3.0 (amplitude 3.5) |
| A2 (Δ49, 3) | 0.443 / 6.7 | ~1.3× | 0.9 |
| A3 (mixed, 3) | 0.017 / 127 | ~5.6× | 13 |

- Δ19 alone rejects Springer's GM point, but Δ49 alone does not. Springer's point gives 1.2-4.5× less signal than measured at every b ≥ 350 (`README.md` 41-42). At Δ19 b1500 the library at his point predicts 2.2× too little signal, and at Δ19 b6000 4.5× too little. At Δ49 b2300 the gap is 1.45× (`README.md` 113-121).
- Test A on WM (control): A8 frac 0.156, median 15.6. A2 0.926, median 0.7. Springer's WM point fits our GM voxels better than his GM point does: A1 gives 80% of voxels with Δχ² < 4 (`README.md` 97-99).
- Test B (`springer_discrepancy/outputs/test_b_table.md` lines 7-14, and `README.md` 135-169): with `--fit-s0` the production GM posterior is k 80.9, ρ 0.056e6, V 32.8 pL, with fitted S0 13.2× the measured b=0. The profile-likelihood fix gives GM k 60, ρ 1.02e6, V 0.82 pL, with a = 1.12 (`README.md` 165-167). Free water changes nothing: maps are equal to baseline to 3 s.f., posterior free-water mass ≤ 5e-8 (`README.md` 31).
- Test C, low b (`README.md` 196-237; `outputs/lowb_table.md`):
  - All 14 shells, fixed: GM median Δχ² 605, 0.000 of voxels accepted, σ inflation 12.3×.
  - CSF fraction profiled: best-fit GM fraction 1-5%. Profiling it moves GM away from Springer (k 73, ρ 1.37e6, V 0.68) (`README.md` 37).
  - Δ49 shells with b ≤ 5000 (L2s): 36% accepted (fixed), 50% with free water, median 10.7 (fixed) and 3.9 (free water) (`README.md` 210-211).
  - Production GM posterior with low b: k 52.7, ρ 1.11, V 0.72 (vs 61.7, 1.10, 0.76 for A8) (`lowb_table.md` line 5).
- Protocol simulation (`springer_protocol_sim/README.md` 7-29, 109-129):
  - Our GM truth through his protocol (eff_d30, SNR0 12, MAP): k 45, ρ 1.55e6, V 0.51. Through narrow_d1: k 35, ρ 0.80, V 0.82. In-box fraction ≤ 0.007 (`outputs/sim_tables.md` table 1, lines 14 and 19).
  - His GM point under his own protocol at SNR0 12: MAP k 40, ρ 0.72e6, V 0.70 (eff_d30), or 30 / 0.46 / 1.31 (narrow_d1). The README gives MAP k 27-45 across variants. So his protocol does not return his own GM point at realistic SNR (`README.md` 14).
  - CDMD A8 control (`README.md` 155-163): his GM point through A8 returns MAP 7 / 0.111 / 6.30 (noiseless) and Bayes 10.4 / 0.128 / 6.3 with thermal noise.
  - Degeneracy, noiseless, fraction of our GM with Δχ² < 4 to his GM box (`outputs/sim_tables.md` table 7, lines 225-232): narrow_d1 0.83; lit_d30 0.61; eff_d30 0.39; cdmd_A8 0.001 (median Δχ² 384).
  - CSF signal fraction f (`README.md` 185-196; `outputs/csf_pv_summary.csv`): f = 0.3 at SNR0 ≥ 48 gives MAP k 7-11, ρ 0.10-0.14, V 4.6-5.4, with 65-77% of voxels in the large-cell regime. At SNR0 12 the same f returns 25 / 0.33 / 1.5.

**(iv) Stated conclusion.**
- Springer's GM values are rejected by every arm that contains Δ19, and not by the Δ49-only arm (Test A). The A8 forward model rejects them in the strongest sense (median Δχ² 389). The fixed S0, free water, CSF-fraction profile, low-b shells and interpolation choice (PCHIP vs spline, ≤ 3% change) do not move GM toward his point. Springer's point is compatible only with a tissue S0 of 1.9-3.7× the measured b=0, which is unphysical (`README.md` 25-27).
- Protocol plus his matcher does not explain the gap (`springer_protocol_sim/README.md` 202-203). The only mechanism found that reaches his values is 20-30% CSF signal, matched without free water, at SNR ≥ 48. At the estimated SNR of about 12 it disappears (`README.md` 23-27, 207).
- Two open readings are left: his forward model differs from ours (the library maps the same signal to different (k, ρ, V)), or his data have a feature absent from both simulations (`README.md` 43-45; `protocol_sim/README.md` 203-206).

**(v) Left unresolved.**
- Whether his library maps a given signal to different (k, ρ, V). Testing this needs his digitised decay curves (`protocol_sim/README.md` 208).
- Compartment-specific T2 at TE 77 vs 92 ms, his three-direction trace, and his Δ_ap = 36 ms protocol with 16 b values, which the library cannot simulate (`README.md` 273-278).
- The SNR estimate (SNR0 ~12) is uncertain by about 2× (`protocol_sim/README.md` 214).
- The b = 50 excess: the measured signal is above every tissue entry (+0.011, median |residual|/σ 3.2 at b 50, `README.md` 262-267; `lowb_table` lines 256-260). It is untested whether this is effective-b error, b=0/b=50 mismatch, or a steep library low-b decay.
- Cortical GM ρ in the cohort (1.0-1.5e6) is much narrower than MADI II's range (0.11-0.69e6) and histology. This compression is not explained (`literature_comparison.md` 23).
- MADI II's own precision test on its cortical GM returned k_io 11 (3-15) for an input of 6.6 (`literature_comparison.md` 22). The published GM k_io is itself poorly constrained.

---

## 5. Literature cross-check for the GM values (`literature_comparison.md`, `literature_expected_values.md`)

- Cerebral WM k_io 22 s⁻¹ and v_i 0.62 (MADI II ρ·V 0.63) agree. The caudate V agrees (0.70 vs 0.72). Caudate ρ agrees only if Springer's printed 0.11 (×10⁶) is a typo for 1.1 (inferred, not confirmed) (`literature_comparison.md` 14-18).
- Springer's caudate row is internally inconsistent (ρ·V = 0.08 vs 0.63-0.75 elsewhere) (`literature_expected_values.md` §1.2, lines 44-50).
- Cortical GM disagrees by about 10× in k_io and ρ, and 8× in V (`literature_comparison.md` 21-22).
- Literature NEXI t_ex values are not verified: Jelescu 2022 is read as 21 ± 4 ms (arXiv text) but Jensen 2024 quotes 41 ± 18 ms. The published tables were not opened (`literature_expected_values.md` §7, around line 251).

---

## 6. ADC versus MADI parameters (`adc_vs_madi/`)

**(i) Question.** Exploration after the ISMRM submission: does a plain mono-exponential ADC posterior (S/S0 = exp(−b·ADC), flat prior 0-3 µm²/ms, Gaussian likelihood with σ_m = 0.010934) carry the same information as MADI's posterior for the same sub-002 ses-01 slice? (`compute.py` lines 1-16)

**(ii) Method.** Single-Δ protocols only (A1, A6, A2, A7), because a mono-exponential in b has no Δ dependence. One axial slice with the most cortical GM voxels, display mask = inclusion minus CSF. Per voxel: MAP, posterior mean, IQR and FWHM ambiguity, computed as in `finegrid/fit_gm_widths.py`. Region-averaged cortex and putamen ADC posteriors, and one cortical voxel for Fig. 2.

**(iii) Key numbers.** There is no README and no text summary. Only `cache/` (npz) and `figures/` exist. The figures are `adc_slice_sub-002.png`, `adc_pdfs_sub-002.png`, `madi_slice_{kio,rho,V}_sub-002.png`.

My check (read-only, `scratchpad\r3_adc_summary.py`; not in the repo) of `cache/adc_pdfs.npz`, region-mean posteriors:

| arm | cortex ADC median [90%], µm²/ms | putamen ADC median [90%] | rms/σ_m cortex / putamen |
|---|---|---|---|
| A1 (Δ19, 3) | 0.645 [0.613, 0.680] | 0.574 [0.548, 0.602] | 2.9 / 3.6 |
| A2 (Δ49, 3) | 0.679 [0.646, 0.715] | 0.602 [0.575, 0.631] | 2.5 / 3.3 |
| A6 (Δ19, 5) | 0.695 [0.672, 0.720] | 0.622 [0.602, 0.642] | 3.2 / 3.8 |
| A7 (Δ49, 4) | 0.677 [0.644, 0.714] | 0.598 [0.571, 0.627] | 2.7 / 3.8 |

- The single-exponential residual is 2.5-3.8× σ_m in the region-mean signals (my check, `rms_over_sigma`). No MADI region-mean residual is stored for this slice, so fit quality cannot be compared directly. The cohort voxel MAP residual is about 1.6× noise (`report.md` caveat 5, line 643), a different quantity.
- Slice-level MADI MAP medians, A8 (my check, 3598 display voxels; `cache/slice_A8_all.npz`): k_io 35.0 [IQR 22, 65]; ρ 1.12e6; V 0.70 pL. corr(log k_io, log V) = 0.74; corr(log k_io, log ρ) = −0.10. Single-Δ slices: A1 k_io 75, A2 40, A3 40.
- The per-voxel ADC posterior is not cached, so a voxel-level ADC–MADI correlation cannot be computed from the repo.

**(iv) Stated conclusion.** None written. The purpose is a plain comparison of the ADC and MADI posteriors on one slice.

**(v) Left unresolved.** No written conclusion, no per-voxel ADC maps, and no comparison statistic in the repo. The slice MAP values are quantised to the library grid (medians 35.0, 75.0, 40.0), so MAP medians should not be read as continuous. The sub-002 slice is not the cohort. The ADC inclusion threshold of 1.5 µm²/ms (ADC of the Δ19 b1500 shell) is the same as the cohort mask (`README.md` caveat 11).

---

## 7. Multi-Δ side tables (`outputs/`, `pi_update/`)

These support the abstract and are summarised for completeness. Several are already quoted in the abstract.

- **Agreement with A8** (`outputs/agreement_with_A8.md`). Arm/A8 regional-median ratios (real data, 14 subjects). Single-Δ A1 cortical k_io 0.88 ± 0.11 with across-subject r = **−0.92**. A1 cortical ρ across-subject r = −0.49. A1 WM ρ 3.15× A8. Mixed arms: A3 cortical k_io 1.01, A4 0.91. Voxelwise r with A8 (median): A1 0.53, A2 0.70, A3 0.81, A4 0.76 (line 6-19 for k_io and ρ).
- **Discriminability** (`outputs/discriminability.md` 4-30). The cortical−WM k_io contrast for A1 is 0.07× A8's; A2 0.76×, A3 0.99×, A4 0.84×. The cortical−WM ρ contrast is 8-49× A8's for A1/A2 and 0.9-2.7× for A3/A4.
- **Multi-Δ summary** (`outputs/multidelta_summary.md`). Test-retest wCV (7 pairs, part-real), median over regions: A1 1.9%, A2 1.7%, A3 2.7%, A4 2.4%, A8 3.0%. Single-Δ is better in 29/36 cells (sign p = 0.0003). Median relative posterior SD: A1 60%, A2 84%, A3 24%, A4 21%, A8 11%; mixed narrower in 27/27 cells (p ≈ 1.5e-8).
- **Prior shrinkage** (`outputs/prior_shrinkage_summary.md`). Median ρ posterior/prior SD ratio: A1 1.06, A2 1.10, A3 0.13, A4 0.14, A8 0.05. k_io ratio: A1 0.87, A2 0.40, A3 0.48, A4 0.30, A8 0.11 (median over 9 regions; `outputs/prior_shrinkage_summary.md` lines 11 and 22 for ρ).
- **Prior-explainer ratios** (`pi_update/prior_explainer_ratios.md`, sub-001 3000 voxels per region). Cortical GM ρ ratio_sd_linear: A1 0.57, A2 1.09, A3 0.21, A4 0.19, A8 0.07.
- **Mixed-arm trade-off** (AUDIT_REPORT §4). The paired width ratio Mixed B / Δ49 (4) for k_io is 1.40 [1.33, 1.52], so mixed protocols are wider for k_io. The abstract avoids claiming a k_io narrowing.

**Left unresolved (common to these tables).** Test-retest has n = 7 pairs; ICC 95% CI for A8 GM k_io is [−0.01, 0.99] (`interpretation.md` 50). The information metrics depend on the library prior (uniform in physical ρ, V, k_io on the band 0.40 ≤ ρV ≤ 0.99). A different prior changes the single-Δ numbers most. Magnitude data bias GM k_io low by 21-35% (`interpretation.md` 47).

---

## 8. Abstract audit (`abstract/audit/AUDIT_REPORT.md`, 2026-10-24)

**(i) Question.** Does every number in both abstract drafts reproduce from the analysis outputs, and are the definitions and interpretations right?

**(ii) Method.** `audit_abstract.py` produces 191 checks (`audit_values.csv`). Also a paired width check (`audit_paired_width.csv`), word counting, and a corrected draft (`abstract_corrected.md`).

**(iii) Key findings.**
- No arithmetic errors. All 105 Table 1 cells and 15 Fig. 3 labels reproduce (lines 25-28).
- σ_m provenance (lines 30-37): σ_m = 0.010934 is the sub-001 tissue MAP residual, not 1/SNR_b0. Shell noise is 0.0084 (32 directions) and 0.0059 (64 directions), so σ_m is 1.3-1.8× the thermal noise and absorbs misfit. "σ_m = 1/SNR_b0" would imply SNR 91, which the data contradict.
- Prior support (lines 39-47): the prior is uniform on the band 0.40 ≤ ρV ≤ 0.99. The band is unstated in the draft. Single-Δ E[ρ]E[V] = 2.83 vs E[ρV] = 0.78 for Δ49 (3) in cortex (section F).
- Fig. 2 used sub-001, the least representative subject (0.178 vs 0.034); it is now regenerated for sub-002 (lines 51-57).
- Single-Δ "most repeatable" wording was removed as unsupported (section A).
- WM ratio is 0.994-0.999, so "0.99–1.00" (section G).
- Word counts: body 691 (limit 750), synopsis 90 (limit 100).

**(iv) Stated conclusion.** The numbers are right. Several definitions and labels needed correction, and these are applied in `abstract_corrected.md`.

**(v) Left unresolved.**
- **The audit covers the original library and fits, not the 2x rho/V refit** that memory says the abstract adopted. Its "Versions and inputs" section (lines 9-13) cites the 2026-10-16 library. The `*_rhoV2x*` files are not mentioned anywhere in the audit or the reference sheet. Re-audit is needed before submission (deadline 28 Oct 2026, per `ABSTRACT_REFERENCE.md` line 10).
- Reference 12 volume, pages and DOI are unconfirmed (AUDIT_REPORT §3H, approximately lines 200-210). Line numbers in this section are approximate.
- Spatially varying b from gradient nonlinearity was not assessed (`AUDIT_REPORT.md` section 1).

---

## Anomalies and loose ends

| # | Item | Path (line) |
|---|---|---|
| 1 | Springer GM gap unexplained after all tests. Test A reject, Test B artifact, Test C low-b not sufficient | `analysis/cdmd_cohort/springer_discrepancy/README.md` 41-46; `literature_comparison.md` 21-23 |
| 2 | His own GM point is not recovered by his protocol at SNR 12 (MAP 27-45 across variants). The CDMD protocol does recover it | `springer_protocol_sim/README.md` 14, 17-18; `outputs/sim_tables.md` lines 14, 34 |
| 3 | Springer's WM point fits our GM voxels better than his GM point does (A1 80%) | `springer_discrepancy/README.md` 99 |
| 4 | Springer Table 2 caudate ρ (printed 0.11e6, row ρ·V = 0.08) is internally inconsistent; probable typo, unconfirmed | `literature_expected_values.md` §1.2 (44-50); `literature_comparison.md` 18 |
| 5 | MADI II's own precision test returns k_io 11 (3-15) for an input of 6.6; published GM k_io poorly constrained | `literature_comparison.md` 22 |
| 6 | b = 50 measured signal above every tissue entry (+0.011; median |residual|/σ 3.2); unexplained; dropping b=50 halves misfit | `springer_discrepancy/README.md` 262-267; `outputs/lowb_table.md` (signal rows) |
| 7 | Low-b misfit: GM median χ² 39.5 for 14 shells vs 5.9 for 9 | `springer_discrepancy/README.md` 39, 250 |
| 8 | `--fit-s0` Bayes weighting bug in `madi/fitters.py` (S0-dependent noise): posterior drifts to large cells. Outputs must be regenerated; fix on PR #9, not merged | `springer_discrepancy/README.md` 156-169; `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` 266-270 |
| 9 | SMEX cannot represent no-exchange MADI signals; at k_io = 0 the fit goes to t_ex 1 ms, f 0.9 | `nexi_comparison/outputs/crossmodel.md` 13-14; `README.md` 148-150 |
| 10 | Di at the 3.5 bound in 56% of region-mean NEXI fits; NEXI t_ex model-dependent | `nexi_comparison/outputs/comparison.md` 131; `README.md` 77, 191-193 |
| 11 | Cerebellar cortex: NEXI ranks it second fastest, MADI fifth; low-b variant collapses it to t_ex ≈ 1 ms | `nexi_comparison/README.md` 29-31, 82-83; `outputs/comparison.md` 55, 122 |
| 12 | Single-Δ A1 cortical k_io is anti-correlated across subjects with A8 (r = −0.92) | `analysis/cdmd_cohort/outputs/agreement_with_A8.md` line 6 |
| 13 | SANDIX drives t_ex to the 1 ms bound (cortex ≥373 s⁻¹); soma fit is a "dot" with r_s at the 1 µm bound | `sphere_exchange_comparison/README.md` 39-47, 189-200; `outputs/summary.md` lines 48-85 |
| 14 | Sphere model τ_in 23-69 ms is at or beyond its validity (τ_in ≫ t_diff) | `sphere_exchange_comparison/README.md` 75-79, 256-258 |
| 15 | GPD sphere under-attenuates at high q (up to 0.033 at b 17.8, R 5.5 µm); small effect on k_io | `sphere_exchange_comparison/outputs/validation.md` 15-17 |
| 16 | Olesen rat soma (f_s 10-18%, R_s ≈ 12 µm) and Uhl NEXIdot (cortex 14 ms) quoted, not checked here | `sphere_exchange_comparison/README.md` 199-203 |
| 17 | Literature NEXI t_ex disagree (Jelescu 21 vs Jensen 41 ms; Uhl 104 vs 42 ms magnitude vs NEXI_RM); this study 67 ms | `literature_expected_values.md` §7; `nexi_comparison/README.md` 79-81 |
| 18 | Mezzano replication: K_NOISE = 0.544 calibrated to match magnitude; MP-PCA not reproduced; no numeric summary file | `nexi_mezzano/fit_allb.py` 8-16; `make_fig6_replication.py` 1-11 |
| 19 | ADC: no README, no per-voxel ADC maps cached; mono-exponential misfit 2.5-3.8× σ_m; no ADC-vs-MADI statistic | `adc_vs_madi/compute.py` 1-16; `cache/adc_pdfs.npz` |
| 20 | Slice-level MADI MAP values are quantised to the library grid (medians 35.0, 75.0, 40.0) (my check) | `adc_vs_madi/cache/slice_*.npz` |
| 21 | Side analyses and `AUDIT_REPORT.md` use the pre-refit (original) library and fits; the abstract uses `*_rhoV2x*` outputs. Not audited | `abstract/audit/AUDIT_REPORT.md` lines 9-13; `abstract/cache/*_rhoV2x*`; `abstract/figures_v3/*rhoV2x*` |
| 22 | σ_m = 0.010934 is an empirical residual, not 1/SNR_b0; the draft's "1/SNRb0" wording was wrong | `abstract/audit/AUDIT_REPORT.md` lines 30-37, 251 |
| 23 | Prior band 0.40 ≤ ρV ≤ 0.99 unstated in abstract drafts; single-Δ E[ρ]E[V] ≫ E[ρV] | `AUDIT_REPORT.md` lines 39-47, section F |
| 24 | Mixed-B k_io width 1.40× Δ49 (4): k_io is not narrowed by the second Δ | `AUDIT_REPORT.md` section 4 |
| 25 | Lateral-FOV edge elevation of v_i and k_io; cause not established; possible gradient-nonlinearity b error untested | `analysis/cdmd_cohort/report.md` lines 664-668 (caveat 13) |
| 26 | Cohort GM ρ (1.0-1.5e6) is compressed relative to MADI II (0.11-0.69e6) and histology; not explained | `literature_comparison.md` 23-24; `report.md` interpretation §6 |
| 27 | Test-retest n = 7 pairs; ICC CIs very wide (A8 GM k_io [−0.01, 0.99]) | `analysis/cdmd_cohort/interpretation.md` 50 |
| 28 | Magnitude data bias GM and deep-GM k_io low by 21-35% | `interpretation.md` 47; `literature_comparison.md` 37 |

---

## Caveats on this review

- Numbers were read from written summaries and cached tables. I re-ran no fits. The two read-only checks are the ADC summary (section 6) and the slice medians. Both are labelled.
- The repo is untracked for `analysis/cdmd_cohort/`, so outputs are identified by path and timestamp only.
- Quotes: none. The side-analysis documents are model-written, not the researcher's words.
