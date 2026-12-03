# Sources for METHODS_draft.md

Every tag [Mn] in `METHODS_draft.md` appears once below. Paths are relative to the repository root (`C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI`). "Line" means the line number in that file. Short forms used in the paths: `ABS` = `analysis/post_abstract_strategy/sources/abstract_downloads_modified_10-28.txt`; `MEMO` = `docs/post_abstract_strategy_2026-11-12.md`; `SPEC` = `analysis/two_delta_hypotheses/SPEC_FROZEN.md`; `FIND` = `analysis/two_delta_hypotheses/FINDINGS.md`; `PR` = `analysis/post_abstract_strategy/probes/`; `WORK` = `analysis/post_abstract_strategy/work/`.

Confidence: **exact** = the statement or number appears as written; **paraphrase** = the meaning is in the file but the wording differs; **derived** = computed from the cited values (arithmetic shown); **absence** = a search of the cited files found nothing.

| Tag | Statement as written in the draft | File path | Locator | Confidence |
|---|---|---|---|---|
| M1 | CDMD, 3 T Connectom, 300 mT/m | `ABS` | line 21 | exact |
| M2 | 26 adults, 22–72 y, 17 women and 9 men | `analysis/cdmd_cohort/demographics.md` | table "Summary-level information", rows Participants, Age, whole cohort, Sex, whole cohort | exact |
| M3 | Age and sex not public per subject | `analysis/cdmd_cohort/demographics.md` | section "Per-subject age and sex: NOT available" | paraphrase |
| M4 | 14 participants with real-valued data, sub-001–014, session 01 | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` lines 49–53; `ABS` line 21 | "Two data types" bullet; "14 subjects with phase-corrected real-valued data" | exact |
| M5 | Seven same-day rescans of sub-001–007 | `ABS` line 21; `analysis/cdmd_cohort/README.md` line 3 | "seven rescanned the same day"; "sub-001..007 ses-02" | exact |
| M6 | Connectome 2.0 `ds007739`, sub-02 and sub-03, raw | `MEMO` lines 931–933 | Section 12.2 "Design": "2 subjects, raw magnitude data" | exact |
| M7 | Connectome 2.0 `ds006181`, sub-01, raw and preprocessed | `MEMO` lines 1147–1148 | Section 12.9 "Data" | exact |
| M8 | CDMD δ 8 ms, Δ 19 and 49 ms, TE 77 ms | `ABS` line 21 | "δ = 8 ms, Δ = 19 and 49 ms, TE = 77 ms for both Δs" | exact |
| M9 | Δ19 shells 50 (32), 350 (32), 800 (32), 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64) | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` | table "Δ \| Shells", row 19 ms (line 42); also `SPEC` line 31 | exact |
| M10 | Δ49 shells 200 (32), 950 (32), 2300 (32), 4250 (64), 6750 (64), 9850 (64), 13 500 (64), 17 800 (64) | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` | table row 49 ms (line 43); also `SPEC` line 31 | exact |
| M11 | 50 interleaved b0 | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` | table row "— \| 50 interleaved b = 0 volumes" (line 44); `SPEC` line 30 | exact |
| M12 | Fitted: Δ19 1500–6000 (five shells), Δ49 2300–9850 (four) | `ABS` line 21; `SPEC` line 32 | "Δ19: b = 1500-6000 s/mm2, five shells; Δ49: b = 2300-9850 s/mm2, four shells" | exact |
| M13 | Voxel 2.0 × 2.04 × 2.04 mm; 66 slices | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` | section 1, table "Scanner and sequence", row "Voxel" | exact |
| M14 | TR 3.8 s | `SPEC` line 30; `data/subjects/cdmd/README` | "TR 3.8 s"; sidecar notes "RepetitionTime 3.8" | exact |
| M15 | Authors applied gradient-nonlinearity correction, TOPUP/EDDY, motion correction; rotated b-vectors | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` line 47; `data/subjects/cdmd/README` "Notes", bullet 1 | "gradient-nonlinearity correction, TOPUP/EDDY distortion and motion correction, and rotated b-vectors" | exact |
| M16 | Part-real is the real channel after background-phase removal | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` lines 49–53 | "Part-real: the real channel after background-phase removal" | exact |
| M17 | CC0 on figshare; Tian et al. 2022 | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` line 24 | "Source" paragraph (Tian Q et al., Sci Data 9:7 (2022); figshare CC0) | exact |
| M18 | Connectom.X, 72-channel coil | `data/subjects/connectome2_ds007739/README` | line 1 | exact |
| M19 | 6 ms pulse width | `data/subjects/connectome2_ds007739/README` line 11; `data/subjects/connectome2_ds006181/README.md` line 5 | "Pulse width: 6 ms" | exact |
| M20 | Δ labelled "diffusion times" 13 and 30 ms | `data/subjects/connectome2_ds007739/README` line 13; `data/subjects/connectome2_ds006181/README.md` line 6 | "Diffusion times (D): 13 ms and 30 ms" | paraphrase (the README label is "(D)") |
| M21 | ds007739 shell lists and directions (Δ13: 50–6000; Δ30: 200–17 800; 32 directions below b 2400, 64 at or above) | `data/subjects/connectome2_ds007739/README` lines 15, 17, 19 | b-value bullets; "32 for b < 2400 ... 64 for b ≥ 2400" | exact |
| M22 | TE 53 ms | `data/subjects/connectome2_ds007739/README` line 21; `data/subjects/connectome2_ds006181/README.md` line 10 | "Echo time: 53 ms" | exact |
| M23 | 2 mm isotropic; GRAPPA 2; SMS 2 | `data/subjects/connectome2_ds007739/README` lines 23–27; `data/subjects/connectome2_ds006181/README.md` lines 11–13 | "Voxel size: 2 mm isotropic", "GRAPPA = 2", "SMS = 2" | exact |
| M24 | Raw; rigid b0 registration between runs only | `MEMO` lines 1104–1105 | Section 12.7: "raw: no eddy-current, distortion or motion correction beyond rigid b = 0 registration" | exact |
| M25 | ds007739 CC0 | `MEMO` line 878 | "ds007739 (CC0, 1.25 GB)" | exact |
| M26 | MGB privacy, HIPAA and IRB statement (ds007739) | `data/subjects/connectome2_ds007739/README` line 35 | "strict compliance with Mass General Brigham institutional policies" | exact |
| M27 | ds006181 sub-01 same protocol as ds007739, raw and preprocessed | `MEMO` lines 1147–1148; `data/subjects/connectome2_ds006181/README.md` lines 5–12 | "one subject (sub-01) scanned with the ds007739 protocol" | exact |
| M28 | Directions for b = 2300 not assigned by the ds006181 README | `data/subjects/connectome2_ds006181/README.md` line 9 | "32 for b < 2300; 64 for b > 2300" | derived (b = 2300 satisfies neither inequality) |
| M29 | Raw: four AP runs and a reverse-PE b0 run; preprocessed: one 4D file, 896 volumes | `MEMO` lines 1147–1150 | Section 12.9 "Data" | exact |
| M30 | MP-PCA status unknown; Gibbs, topup, eddy, gradient-nonlinearity steps in the group pipeline | `analysis/post_abstract_strategy/agent_reports/P1_ds006181_survey.md` lines 75–83 | section "e. Corrections applied" (MP-PCA "unknown") | paraphrase |
| M31 | CC0; doi:10.18112/openneuro.ds006181.v1.0.0 | `P1_ds006181_survey.md` lines 31–36 | section "a. Licence", bullets 1–2 | exact |
| M32 | ds006181 IRB statement | `data/subjects/connectome2_ds006181/README.md` line 21 | "subject privacy and IRB guidelines were strictly followed" | exact |
| M33 | Authors' brain masks and FreeSurfer aparc+aseg labels | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` line 47; `analysis/cdmd_cohort/scripts/common.py` lines 135–138 | "They also supply a brain mask and FreeSurfer aparc+aseg in DWI space"; `seg_files` | exact |
| M34 | FreeSurfer label list for the five GM regions, WM, thalamus, brainstem | `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` line 107 | "Regions (FreeSurfer labels)" | exact |
| M35 | Raw runs: no eddy, distortion or motion correction; nominal b-values; gradient nonlinearity not corrected | `MEMO` lines 1104–1107 | Section 12.7 bullets 2 and "Known weaknesses" | exact |
| M36 | Neither dataset states whether sub-01 is the same person as sub-02/03 | `P1_ds006181_survey.md` lines 37–44 | section "b. Is sub-01 a different person" ("Not determinable from the metadata") | paraphrase |
| M37 | Analysis treats 13 and 30 ms as Δ; t = Δ − δ/3 | `MEMO` line 1011 | Section 12.3 "Verified in code: ... t = Δ − δ/3" | exact |
| M38 | No CDMD ethics statement or approval number in repository | `analysis/cdmd_cohort/README.md`; `analysis/cdmd_cohort/RESULTS_DIRECTORY.md`; `analysis/cdmd_cohort/demographics.md`; `data/subjects/cdmd/README` | search for "ethic", "IRB", "consent", "approval": no CDMD match | absence |
| M39 | Contracted Poisson–Voronoi permeable cells | `SPEC` line 19; `ABS` line 21 | "Contracted shifted-Voronoi cells"; "contracted-Voronoi cell library" | paraphrase |
| M40 | D0 = 3 µm²/ms inside and outside | `SPEC` line 19; `ABS` line 21 | "D₀ = 3 µm²/ms inside and outside"; "(D0 = 3 μm2/ms)" | exact |
| M41 | Finite-pulse phase | `SPEC` line 19 | "finite-pulse phase (`finite_lobe`)" | exact |
| M42 | Walk duration 128 ms | `madi/config.py` line 72 | `T_MAX_MS = 128.0`; also `SPEC` line 19 | exact |
| M43 | Time step 1 µs | `madi/config.py` line 184 | `ts: float = 1e-3  # step time [ms] (= 1 μs)` | exact |
| M44 | 128,000 steps per walk | `madi/config.py` property `n_steps` | derived: 128 ms ÷ 0.001 ms = 128,000 | derived |
| M45 | 40 ensembles × 50,000 walkers per entry; three Cartesian components harvested | `madi/config.py` lines 76–77 (comment above line 76 describes three components); `SPEC` line 20 | `PRODUCTION_WALKERS_PER_ENSEMBLE = 50_000`; `PRODUCTION_ENSEMBLES_PER_ENTRY = 40`; "40 ensembles × 50,000 walkers per entry" | exact |
| M46 | κ = 0.90 | `madi/config.py` line 219 | `kappa: float = 0.90` | exact |
| M47 | Source fraction 0.40 | `madi/config.py` line 218 | `source_fraction: float = 0.40` | exact |
| M48 | Escape from the domain is fatal; no periodic mode | `SPEC` line 19; `madi/config.py` field `boundary_mode` | "boundary mode `si_fatal_escape`"; "no periodic production mode" | paraphrase |
| M49 | k_io label analytic; ⟨A/V⟩ from a 5 × 10⁶-cell reference; residence times not measured | `SPEC` line 17; `madi/config.py` line 234 | "label is analytic, not a measured residence rate"; `geometry_reference_required_cells = 5_000_000` | exact |
| M50 | Grid: 64 log ρ nodes 10⁴–10⁷; 64 log V nodes 0.01–200 pL; k_io 0–30 (step 1), 35–130 (step 5), 51 nodes | `SPEC` line 14 | "Coordinates" row | exact |
| M51 | Parent library 18,819 cellular entries, v_i 0.40–0.99 | `SPEC` line 13; `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` line 80 | "18,819 cellular entries (v_i 0.40–0.99)" | exact |
| M52 | v_i = 10⁻⁶ ρ V, ρ in cells/µL, V in pL | `SPEC` line 15 | "v_i = 10⁻⁶·ρ[cells/µL]·V[pL]" | exact |
| M53 | CDMD pairs (δ, Δ) = (8, 19) and (8, 49); universal pairs 382 and 412; simulated separately | `SPEC` line 29 | "Protocol pairs" row | exact |
| M54 | Connectome 2.0 pairs (6, 13) and (6, 30) | `WORK/lib_d6_D13-30_allb.json` lines 3–13 | `pairs`: delta_ms 6, Delta_ms 13 (source_pair_index 277) and 30 (294) | exact |
| M55 | Monopolar PGSE, rectangular lobes; b = (γGδ)²(Δ − δ/3) | `SPEC` line 28 | "Library waveform" row | exact |
| M56 | b grid 0–12,000 s/mm² in steps of 500 | `madi/config.py` lines 92–93; `WORK/lib_d8_D19-49_allb.json` `target_b_values` | `B_MAX_S_MM2 = 12000.0`; `B_STEP_S_MM2 = 500.0` | exact |
| M57 | Intermediate b by PCHIP interpolation in log S | `SPEC` line 34; `scripts/prepare_protocol_library.py` docstring (bullet on b interpolation, about lines 10–17) | "PCHIP in log S along b" | exact (docstring line range approximate) |
| M58 | Leave-one-out p99 0.16 σ_m at b = 2000 (1000 gap) | `SPEC` line 34 | "LOO at a 1000 gap: p99 error 0.16 σ_m at b 2000 (Δ19)" | exact |
| M59 | ρ and V refined from 64 to 127 log nodes; k_io unchanged | `analysis/cdmd_cohort/finegrid/README.md` lines 3–4 | "refines the ρ and V axes ... from 64 to 127 log-spaced nodes each (k_io unchanged)" | exact |
| M60 | Clough–Tocher cubic in (log V, log(1 − v_i)) per k_io; thin-plate RBF outside the hull | `SPEC` line 35; `analysis/cdmd_cohort/finegrid/README.md` lines 9–10 | "Clough–Tocher C1 cubic"; "thin-plate RBF" | exact |
| M61 | 74,664 entries = 18,819 + 55,845 | `analysis/cdmd_cohort/finegrid/README.md` lines 3–5; `SPEC` line 12 | "74,664 cellular entries (18,819 original + 55,845 interpolated)" | exact |
| M62 | Abstract's fits used the refined library | `SPEC` line 12 | "Fitted library ... `madi_cdmd_d8_D19-49_rhoV2x.npz`" | paraphrase (SPEC is the frozen record of the abstract's fits) |
| M63 | LOO median 0.068 σ_m at twice production spacing; not measured at production spacing | `SPEC` line 35 | "median 0.068 σ_m ... Not measured at the production spacing" | exact |
| M64 | Scaling law S(b, V, ρ, k; αD0) = S_lib(αb, Vα^−3/2, ρα^3/2, k) | `PR/pas.py` lines 5–6 | module docstring | exact |
| M65 | Monte Carlo SE median 0.028 σ_m | `SPEC` line 22 | "median 3.1×10⁻⁴ (0.028 σ_m)" | exact |
| M66 | Abstract calls the implementation "independent" | `ABS` line 21 | "an independent implementation of the contracted-Voronoi cell library" | exact |
| M67 | SimConfig default n_ensembles = 4; production 40 | `madi/config.py` line 194; line 77 | `n_ensembles: int = 4`; `PRODUCTION_ENSEMBLES_PER_ENTRY = 40` | exact |
| M68 | Gaussian, independent across shells, on the linear normalised signal | `SPEC` line 46 | "Gaussian, i.i.d. across shells ... residual on linear normalised signal" | exact |
| M69 | σ_m = 0.010934, fixed for every shell, protocol, region and subject | `SPEC` line 46; `PR/pas.py` line 16 | "fixed σ_m = 0.010934 for every shell, protocol, region and subject"; `SIGMA_M = 0.010934` | exact |
| M70 | σ_m origin: sub-001 part-real median tissue MAP residual, √(RSS/6) | `SPEC` line 47; `analysis/cdmd_cohort/README.md` line 76 | "√(RSS/6)"; "sub-001 part-real median tissue MAP residual" | exact |
| M71 | S0 fixed to the mean of the 50 b0 volumes | `SPEC` line 46 | "S0 fixed to the mean of all 50 b0 volumes" | exact |
| M72 | Abstract rounds σ_m to 0.011 | `ABS` line 21 | "fixed σm = 0.011" | exact |
| M73 | Uniform prior in physical (k_io, ρ, V) on 0.40 ≤ v_i ≤ 0.99 | `SPEC` line 41; `ABS` line 21 | "uniform in physical (k_io, ρ, V) on the support"; "0.40 ≤ ρV ≤ 0.99" | exact |
| M74 | Weights ρ·V·Δlnρ·ΔlnV·Δk | `SPEC` line 41 | "midpoint quadrature weight ρ·V·Δlnρ·ΔlnV·Δk" | exact |
| M75 | Exact enumeration over candidates; posterior mean and SD per voxel | `SPEC` line 48 | "Exact enumeration over all candidate entries ... posterior mean and SD per voxel" | exact |
| M76 | Uncertainty summary is SD/mean | `ABS` line 21 | "We report uncertainty as SD/mean" | exact |
| M77 | Prior SD/mean 58%, 157%, 164% | `ABS` line 21 | "(prior: kio 58%, rho 157%, V 164%)" | exact |
| M78 | Profile χ² threshold 3.84 (σ_m units) | `FIND` line 73 | "Profile-likelihood 95% identified sets (χ² 3.84, σ_m)" | exact (threshold value); "within 3.84 of the minimum" is paraphrase |
| M79 | Simultaneous sets χ² 7.81 | `FIND` line 83 | "simultaneous (χ² 7.81) sets" | exact |
| M80 | Profile sets defined from the likelihood alone (prior weights not used) | `FIND` line 73 | term "Profile-likelihood" | paraphrase; [TO VERIFY] the computing code was not checked |
| M81 | Gain along ln(ρ/V); v_i does not improve at three shells | `FIND` lines 27 and 110 | "The whole 3-shell gain lies along ln(ρ/V)"; "v_i does not improve" | paraphrase |
| M82 | wCV = √(mean[(x1 − x2)²/(2 m²)]) | `analysis/cdmd_cohort/scripts/common.py` lines 195–204 | `wcv_pairs`: `s2 = (x1 - x2)**2 / 2`; `sqrt(nanmean(s2/m**2))` | exact |
| M83 | Seven test–retest pairs | `ABS` line 21 | "test-retest within-subject coefficients of variation (wCV, seven pairs)" | exact |
| M84 | S(Δ49)/S(Δ19) at b 2300 and 4250; Δ19 interpolated by PCHIP in log S | `ABS` line 21 | "computed S(Δ49)/S(Δ19) at b = 2300 and 4250 s/mm2, interpolating (PCHIP) Δ19 signals in log space" | exact |
| M85 | Seven protocols: Δ19-only, Δ49-only, Mixed A, Mixed B, all five Δ19, all four Δ49, all nine | `ABS` line 21; `ABS` line 51 | "four b-matched three-shell protocols ... All shells of each Δ ... all nine" | exact |
| M86 | Three-shell protocols share the same b-ranges and differ only in Δ | `ABS` line 51 | "Three-shell protocols are b-matched (same three b-ranges), differing only in Δ" | exact |
| M87 | Volumes: Δ19-only and Mixed A 192; Δ49-only and Mixed B 160 | `SPEC` line 59 | "A1 192, A2 160 ... A3 192, A4 160" | exact |
| M88 | Voxel inclusion: brain mask, b0 > 0, ADC(b 0–1500, Δ19) ≤ 1.5 µm²/ms | `SPEC` line 60; `analysis/cdmd_cohort/RESULTS_DIRECTORY.md` line 105 | "Inclusion mask" row; "Voxel inclusion (all analyses)" | exact |
| M89 | Five GM regions; WM excluded because isotropic cells cannot represent fibres | `ABS` line 21 | "White matter was excluded (isotropic cells cannot represent fibres)" | exact |
| M90 | Subject-region median, then median over 14 subjects | `SPEC` line 61 | "per subject × region median of voxel values, then median over 14 subjects" | exact |
| M91 | Three nuisance tiers T0, T1, T2 | `analysis/post_abstract_strategy/probes/cdmd_one_subject.py` lines 71–72; `MEMO` lines 896–897 | `TIERS` dictionary; "tiers T0 ... / T1 ... / T2" | exact |
| M92 | α grid 0.5–1.1 step 0.1; amplitude 0.8–1.25 | `PR/cdmd_one_subject.py` lines 70–71 | `ALPH = np.round(np.arange(0.5, 1.1001, 0.1), 2)`; `amp=(0.8, 1.25)` | exact |
| M93 | 600 grey-matter voxels, 120 per region | `MEMO` line 883; `PR/cdmd_extract_one.py` line 24 | "600 grey-matter voxels"; `K.sample_voxels(sub, ses, 120)` | exact |
| M94 | Thermal per shell = 1.4826 × MAD of half-differences ÷ 2, over GM voxels | `PR/cdmd_one_subject.py` lines 44–45 | `sig_shell = 1.4826 * np.median(...) / 2` | exact |
| M95 | Replicable residual from odd/even half-residual cross-products | `PR/cdmd_one_subject.py` lines 52–57 | `disc2 = mean(rA * rB)` | exact |
| M96 | σ_eff = √(σ_thermal² + |disc²|) | `PR/cdmd_one_subject.py` line 74 | `np.sqrt(sig9 ** 2 + np.abs(disc2))` | exact |
| M97 | Thermal SD of shell averages 0.0038–0.0062 | `MEMO` lines 890–891 | "Thermal SD of a shell average is 0.0038–0.0062" | exact |
| M98 | Replicable residual 0.74–2.97 × thermal | `MEMO` lines 892–893 | "0.74–2.97× thermal" | exact |
| M99 | CSF check: labels 4 and 43, eroded one voxel, at most 200 voxels | `PR/cdmd_extract_one.py` lines 31–34 | `np.isin(g.seg, [4, 43])`; `binary_erosion(..., iterations=1)`; cap 200 | exact |
| M100 | Expected CSF apparent diffusivity 3.0–3.2 µm²/ms at body temperature; not verified | `MEMO` lines 887–889 | "in the 3.0–3.2 range expected for free water at body temperature ... not verified" | paraphrase |
| M101 | σ_m is 2.2 × the RMS thermal noise of 0.0050 | `FIND` lines 124–125 | "RMS over the nine shells 0.0050. σ_m is 2.2× that" | exact |
| M102 | 0.010934 / 0.0050 = 2.19 | `FIND` lines 124–125 (inputs) | derived: 0.010934 ÷ 0.0050 = 2.19 | derived |
| M103 | Per-shell maps: direction mean, mean of squares, odd–even half-difference, each ÷ mean b0 | `PR/cdmd_maps_prep.py` lines 5–6, 60–62 | docstring; `mean = S/N/den`, `msq = Q/N/den**2`, `hd = ... / den` | exact |
| M104 | Raw Connectome 2.0: rigid MI registration (32 bins, 20% sampling, levels 200, 50, 10); each run ÷ its own mean b0 | `PR/multi_run_prep.py` lines 71–72, 80–91 | `MutualInformationMetric(nbins=32, sampling_proportion=0.2)`; `level_iters=[200, 50, 10]`; `tf(S[s]) / b0r` | exact |
| M105 | Reference run is the Δ13 high-b run | `PR/c2_sub01_prep.py` lines 6–8, 26 | "reference run ... Delta-13 high-b run" | exact |
| M106 | Preprocessed sub-01: four run blocks, no registration, each ÷ its own mean b0 | `PR/c2_sub01_prep.py` lines 9–11, 85–88 | docstring "pre:"; `hd[s] / b0`, `S[s] / N[s] / b0` | exact |
| M107 | Reverse-PE b0 volumes not used | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` line 24; `PR/c2_sub01_prep.py` line 8 | "The reverse-phase-encoded b0 volumes are not used." | exact |
| M108 | Nearest nominal shell; assertion tolerance 6% + 60 s/mm² | `PR/multi_run_prep.py` lines 52–53 | `assert abs(nom[s] - bval[v]) < 0.06 * nom[s] + 60` | exact |
| M109 | Shell matching within Δ ± 0.6 and b ± 60 s/mm² | `PR/window_test_matched.py` lines 27–30 | `find`: `abs(d - D) <= 0.6 and abs(b - B) <= 60` | exact |
| M110 | Mask: b0 > 0.3 × 98th percentile; holes filled; eroded by two voxels | `PR/window_test_matched.py` lines 45–47 | `mask = b0 > 0.3 * np.percentile(b0, 98)`; `binary_erosion(..., iterations=2)` | exact |
| M111 | σ = √(uniform_filter(hd², 5)) · √n / 2 for the b = 50 short-Δ shell | `PR/window_test_matched.py` lines 50–52 | `sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2` | exact |
| M112 | Size-5 filter on a 3-D array is a 5 × 5 × 5 box | `PR/window_test_matched.py` line 52 | `hd` is a 3-D map (`z["halfdiff"][i50]`) | derived (scipy `uniform_filter` with size 5 on a 3-D array) |
| M113 | Half-difference variance 4σ²/n, so σ = |hd|√n/2 | `PR/window_test_matched.py` line 52 (factor √n/2) | derived: each half-mean averages n/2 volumes, Var = σ²/(n/2) = 2σ²/n; Var(difference) = 4σ²/n; σ = |hd|·√n/2 | derived |
| M114 | Second-moment correction S = √max(msq − 2σ², 0) | `PR/window_test.py` line 28 | `np.sqrt(np.clip(msq - 2 * sig[None, :] ** 2, 0, None))` | exact |
| M115 | Rician-mean inversion: table over ν 0–60, 60,001 points | `PR/window_test.py` lines 18–19, 22–23 | `NU = np.linspace(0, 60, 60001)`; `rice_invert` | exact |
| M116 | No floor correction ("none") | `PR/window_test.py` line 28 | `"none": mean` | exact |
| M117 | Class rule applied to second-moment-corrected signals | `PR/window_test_matched.py` line 59 | `r = wt.class_rule(primary[0], primary[3])`, `primary = cor["2nd-moment"]` | exact |
| M118 | Class: d = −ln S(b1500)/1.5 in [0.55, 0.95]; S(b4750) in (0.04, 0.115) | `PR/window_test.py` lines 31–33 | `class_rule`: `d >= 0.55`, `d <= 0.95`, `s4750 < 0.115`, `s4750 > 0.04` | exact |
| M119 | The rule is signal-based, not anatomical | `MEMO` line 1112 | "The voxel rule is signal-based, not anatomical" | exact |
| M120 | Tails: S(b4750) in [0.04, 0.085) and [0.085, 0.115) | `PR/window_test_matched.py` line 23 | `TAILS = ((0.04, 0.085, ...), (0.085, 0.115, ...))` | exact |
| M121 | Class-median fit with amplitude fixed or clipped to [0.8, 1.25] | `PR/window_test.py` lines 36–42 | `("a=1", None), ("a free", (0.8, 1.25))`; `pas.profile_chi2` | exact |
| M122 | Voxel MAP and posterior-mean medians on ≤ 1500 voxels, seed 1 | `PR/window_test.py` lines 44–53 | `np.random.default_rng(1).choice(..., 1500, ...)`; chunks of 150 | exact |
| M123 | Primary statistic: class-median V and k_io ratios, C2/CDMD | `WORK/WINDOW_TEST_PREREGISTRATION.md` lines 5–8 | "Primary statistic: ratio of class-median fitted V and k_io (C2 / CDMD)" | exact |
| M124 | CSF-like: ADC(350–800) > 2.5 µm²/ms and S(350) > 0.2 | `PR/window_test_matched.py` lines 73–75 | `d_adc = ... / 0.45`; `csf = (d_adc > 2.5) & (lo["S350"] > 0.2)` | exact |
| M125 | Out-of-sample χ² of the CDMD best entry at C2 timings, σ_m units | `PR/window_test.py` lines 139–145 | `pred_cell = lib2.signals(sh2)[e]`; `chi2 ... / pas.SIGMA_M` | exact |
| M126 | Rule 1 written after null simulations, before any ds007739 or WAND fit | `WORK/WINDOW_TEST_PREREGISTRATION.md` line 3 | "after the null simulations ... and before any fit of ds007739 or WAND" | exact |
| M127 | Tissue property: V ratio 1, k_io ratio 1 | `WORK/WINDOW_TEST_PREREGISTRATION.md` line 11 | "Tissue property (H_cell): V ratio = 1, k_io ratio = 1" | exact |
| M128 | Pure window tracking: V ratio (17.5/27.5)^1.5 = 0.51; k_io ratio 1.57 | `WORK/WINDOW_TEST_PREREGISTRATION.md` line 12; `PR/window_null_sims.py` docstring lines 1–5 | "V ratio = (17.5/27.5)^1.5 = 0.51, k_io ratio = 1.57" | exact |
| M129 | (17.5/27.5)^1.5 = 0.51 | `WORK/WINDOW_TEST_PREREGISTRATION.md` line 12 (inputs) | derived: (17.5/27.5) = 0.6364; 0.6364^1.5 = 0.5077 ≈ 0.51 |
| M130 | Null band V 0.73–1.17; k_io 0.75–1.18 | `WORK/WINDOW_TEST_PREREGISTRATION.md` lines 13–14; `MEMO` lines 937–939 | "V ratio 0.73-1.17, k_io ratio 0.75-1.18" | exact |
| M131 | Verdict thresholds: V < 0.65 and k_io > 1.3 tracking; V ≥ 0.85 and k_io ≤ 1.2 tissue; else ambiguous | `WORK/WINDOW_TEST_PREREGISTRATION.md` lines 17–19 | "Decision rule" bullets | exact |
| M132 | Uninterpretable clauses (two C2 subjects disagree; floor-correction flip; CDMD magnitude vs real within 20%) | `WORK/WINDOW_TEST_PREREGISTRATION.md` lines 20–22 | "Uninterpretable if" | exact |
| M133 | Connectome 2.0 t = 11.0 and 28.0 ms; CDMD t = 16.3 and 46.3 ms | `MEMO` lines 931–933 and 973–974 | "t = 11.0 and 28.0 ms, against 16.3 and 46.3 ms" | exact |
| M134 | The rule's 17.5 and 27.5 ms are not derived in the rule; the memo says its tracking arithmetic used a geometric-mean shortcut | `MEMO` lines 1012–1014 | "the pre-registration's tracking arithmetic used a geometric-mean shortcut" | paraphrase; the absence of a derivation is an absence check of `WORK/WINDOW_TEST_PREREGISTRATION.md` |
| M135 | Rule 2 written 18:57 on 12 Nov; metadata only; no image downloaded | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 3–6 | "Written 2026-11-12 18:57 ... only the metadata ... No image ... has been downloaded" | exact |
| M136 | Denominator 0.754 pL (a = 1) and 0.882 pL (a free); primary ratio = V(sub-01 PRE)/V(CDMD) | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 31–32, 57 | "V = 0.754 pL (a = 1) and 0.882 pL (a free)"; "Ratio = class-median fitted V of sub-01 (PRE) / CDMD value" | exact |
| M137 | Survive if ≤ 0.65 in all; artefact if ≥ 0.85 in all; else ambiguous | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 59–63 | "Survives preprocessing: ratio <= 0.65 in all primary variants"; "Raw-data artefact: ratio >= 0.85 in all" | exact |
| M138 | Six variants: P-own, P-rawsig, P-none × amplitude fixed or free | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 43–48 | numbered variants 1–3; "amplitude fixed and free for each" | exact |
| M139 | Raw sub-01 through the same pipeline as control; within-subject V(PRE)/V(RAW) | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 27–30, 68–71 | "RAW: the four AP runs of sub-01, treated exactly as sub-02/sub-03 were" | exact |
| M140 | Out-of-sample reading: ≥ 25 persists; ≤ 10 largely raw-data | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 81–84 | "Pre-stated reading: >= 25 means the cross-protocol failure persists; <= 10 means ..." | exact |
| M141 | Race reading: stick–exchange out-of-sample χ² at most one third of the cell library's, CDMD → C2 | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 85–88 | "SMEX out-of-sample chi2 is at most one third of the cell library's in the CDMD -> C2 direction" | exact |
| M142 | Uninterpretable: CSF diffusivity outside 2.8–3.5; < 10,000 class voxels; floor ratio 0.5–0.8 with opposite verdicts | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 90–99 | "Uninterpretable if" bullets | exact |
| M143 | F = CSF mean at b ≥ 6750, PRE/RAW | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 39–41 | "F = floor ratio: mean signal in eroded-ventricle CSF over the long-Delta shells with b >= 6750, PRE divided by RAW" | exact |
| M144 | R_sigma = median over the brain mask of σ(PRE)/σ(RAW) | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` line 37 | "R_sigma = median over the brain mask of sigma(PRE) / sigma(RAW)" | exact |
| M145 | Analysis used ratio of mask medians, 0.926 | `PR/c2_sub01_noise_diag.py` line 133; `MEMO` lines 1168–1170 | `R_sigma = median(pre) / median(raw)` on own masks; "σ_pre/σ_raw = 0.926 from mask medians, 0.958 as the median voxelwise ratio" | exact |
| M146 | Three models (Model A, Model B, Model C) on matched class-median signals | `PR/matched_models.py` lines 3–6 | "M1 cell library ... M2 cell library + non-exchanging stick ... M3 SMEX" (the draft names them Models A, B, C) | exact (renamed in the draft) |
| M147 | M1: one entry; amplitude fixed or free in [0.8, 1.25] | `PR/matched_models.py` lines 3, 41 | "amplitude fixed or free in [0.8, 1.25]"; `AMP = (0.8, 1.25)` | exact |
| M148 | M2: S = (1 − f)S_entry + f S_stick; D_a = 2.0 µm²/ms; f grid 0–0.40 step 0.025 | `PR/matched_models.py` lines 4–5, 42–43 | "S = (1 - f) S_entry + f S_stick(b)"; `DA = 2.0`; `FGRID = [round(0.025 * k, 3) for k in range(17)]` | exact |
| M149 | Stick term has no Δ or δ dependence | `PR/matched_models.py` line 116 | `Sst = np.sqrt(np.pi / (4.0 * x)) * erf(np.sqrt(x))`, with `x = DA * bms` | derived (the formula contains only b and D_a) |
| M150 | SMEX is the repository's `smex_signal`, not modified | `PR/matched_models.py` lines 6–7, 38; `analysis/cdmd_cohort/nexi_comparison/nexi_model.py` lines 1–17 | "(analysis/cdmd_cohort/nexi_comparison/nexi_model.py, not modified)"; `import nexi_model as nm` | exact |
| M151 | Bounds: t_ex 1–150 ms; f 0.1–0.9; D_i, D_e 0.1–3.5 µm²/ms; amplitude 0.8–1.25 | `PR/matched_models.py` lines 171–172 and docstring line 7; `analysis/cdmd_cohort/nexi_comparison/nexi_model.py` lines 26–28 | `lo = [log 1.0, 0.1, 0.1, 0.1, ...]`, `hi = [log 150.0, 0.9, 3.5, 3.5, ...]`; `LO`, `HI` | exact |
| M152 | 30 starts: t_ex0 ∈ {2, 8, 25, 70, 140} ms; f0 ∈ {0.25, 0.5, 0.75}; D_i0 ∈ {1.5, 3.0}; D_e0 = 0.8 | `PR/matched_models.py` lines 186–187; line 7 ("30 starts") | `itertools.product([2.0, 8.0, 25.0, 70.0, 140.0], [0.25, 0.5, 0.75], [1.5, 3.0])`; `x0 = [ln t0, f0, Di0, 0.8, ...]`; count 5 × 3 × 2 = 30 (derived) | exact (30 is also derived as 5 × 3 × 2) |
| M153 | Bounded least squares with x_scale = "jac" | `PR/matched_models.py` line 188 | `least_squares(resid, x0, bounds=(lo, hi), x_scale="jac")` | exact |
| M154 | D_e > D_i flagged, not enforced | `PR/matched_models.py` line 199; `PR/nexi_window_test.py` lines 7–8 | `dgt=p[3] > p[2]`; "D_e <= D_i reported (not enforced)" | exact |
| M155 | Separate fits per dataset; joint fits on 18 shells with shared parameters and per-dataset amplitudes | `PR/matched_models.py` lines 340–343, 354 | `fit_any(model, [dC, d2[sub]], mode)`; "joint amplitudes: CDMD ..., C2 ..." | exact |
| M156 | Out-of-sample: one dataset's parameters applied to the other's nine shells; amplitude fixed or free | `PR/matched_models.py` lines 211–219, 344–345 | `oos_any`: `Sv = row_of(tgt, src["idx"], src["f"])`; `chi_entries(tgt["m"], Sv, amp)` | exact |
| M157 | Parameter counts 6, 8, 8 (separate) and 3, 4, 4 (joint) | `PR/matched_models.py` lines 58–59 | `NPAR_SEP = {"M1": 6, "M2": 8, "M3": 8}`; `NPAR_JOINT = {"M1": 3, "M2": 4, "M3": 4}` | exact |
| M158 | χ² in σ_m units; σ_m = 0.010934 | `PR/matched_models.py` line 40; `PR/pas.py` line 16 | `SIG = pas.SIGMA_M`; `SIGMA_M = 0.010934` | exact |
| M159 | Rule 1 written after the null simulations and before fitting | `MEMO` lines 935–937 | "A decision rule was written before fitting (...) after null simulations" | exact |
| M160 | Rule 2 written before the ds006181 images were downloaded | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 3–6; `MEMO` lines 1157–1159 | "Written ... before any image ... downloaded" | exact |
| M161 | Volume half met: V ratios 0.42–0.58 (below 0.65) | `MEMO` lines 951–952 | "V(C2)/V(CDMD) = 0.42–0.58 in every variant"; application to threshold 0.65 is derived | exact (ratios); derived (threshold test) |
| M162 | Exchange half met with amplitude free, not met with amplitude fixed and noise-corrected | `MEMO` lines 956–961 | "met with a free amplitude and not met with the amplitude fixed and noise-corrected" | exact |
| M163 | Rule 2: all six primary V ratios 0.42–0.49 against 0.65 | `MEMO` lines 1199–1200 | "All six primary ratios are 0.42–0.49, against a threshold of 0.65" | exact |
| M164 | Sub-class (tail) split added after Rule 1 was written | `MEMO` lines 1012–1014 | "the sub-class analysis was added after the rule was written" | exact |
| M165 | Matched whole-brain comparison, three-model race and sub-class split added after first look | `MEMO` lines 1116–1117 | "were all added after the first look at the data" | exact |
| M166 | V and out-of-sample χ² promoted to primary after k_io did not behave consistently | `MEMO` lines 1113–1115 | "both promoted to primary only after seeing that k_io did not behave consistently" | exact |
| M167 | First CSF ventricle mask replaced by one-voxel-eroded CSF-like voxels, after fits known | `MEMO` lines 1180–1184 | "The lead replaced it, after the fits were known, by CSF-like voxels eroded one voxel" | exact |
| M168 | R_sigma: 0.926 used; 0.958 gives the same fits; rule wording ambiguous | `MEMO` lines 1168–1170 and 1184–1186 | "The rule defines the σ ratio ambiguously; 0.926 was used; 0.958 gives the same fits" | exact |
| M169 | One-subject nuisance analysis is exploratory, one CDMD subject | `MEMO` lines 879–881 | "New, exploratory, one CDMD subject (sub-002) unless stated" | exact |
| M170 | Main comparison used raw Connectome 2.0 data; sub-01 preprocessed control added 12–13 Nov | `MEMO` lines 1140–1146 and 1104–1107 | Section 12.9 header and "Why" sentence; section 12.7 | exact |
| M171 | Exploratory extras: anatomical GM selection, identity of sub-01; anatomical selection not achieved | `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` lines 109–112; `MEMO` lines 1244–1247 | "Exploratory extras (not part of the rule)"; "Anatomical grey-matter selection ... not achieved" | exact |
| M172 | One CDMD subject on the whole-brain side | `MEMO` lines 1102–1103 | "One CDMD subject on the whole-brain side" | exact |
| M173 | TE differs (53 versus 77 ms) | `MEMO` line 1108 | "TE differs (53 versus 77 ms)" | exact |
| M174 | Nominal b-values; gradient nonlinearity uncorrected | `MEMO` lines 1105–1107 | "nominal b-values; gradient nonlinearity uncorrected" | exact |
| M175 | χ² values are relative, in σ_m units | `MEMO` lines 1109–1110 | "χ² values are in units of σ_m = 0.011, a tolerance, not a noise level" | exact |
| M176 | Library fits on a discrete grid | `MEMO` line 1111 | "Library fits are on a discrete grid" | exact |
| M177 | Voxel rule is signal-based | `MEMO` line 1112 | "The voxel rule is signal-based, not anatomical" | exact |
| M178 | WAND not usable for fits | `MEMO` lines 1003–1007; `WORK/WINDOW_TEST_PREREGISTRATION.md` lines 27–29 | "WAND fits are not usable yet" | exact |

## Disagreements between repository files

1. **Time at which the window-test rule was written.** `WORK/WINDOW_TEST_PREREGISTRATION.md` line 3: "Written 2026-11-12 ~13:50 local". `MEMO` lines 1015–1017: "the header time in the rule file (\"~13:50\") is wrong (the file was written at 13:41, before the first C2 maps at 13:47)". The file header and the memo disagree.
2. **Tracking-prediction time points.** `WORK/WINDOW_TEST_PREREGISTRATION.md` line 12: "V ratio = (17.5/27.5)^1.5 = 0.51". `MEMO` line 931: "t = 11.0 and 28.0 ms, against 16.3 and 46.3 ms". The rule's 17.5 and 27.5 ms do not appear in the memo's timings, and no derivation was found in the repository (flagged [TO VERIFY]).
3. **Volume range of the abstract's prior.** `ABS` line 21: "V 0.04-92 pL". `SPEC` line 15: "The implicit V range is 0.04–99 pL; the 0.01 and 200 pL grid ends are never reached", and it says the 92 pL bound was the blind report's choice.
4. **Thermal noise.** `MEMO` lines 890–891: "Thermal SD of a shell average is 0.0038–0.0062 on the nine analysis shells" (one subject, 600 voxels). `FIND` line 124: "full-average noise of 0.0039–0.0048 for 64-direction shells and 0.0065–0.0071 for 32-direction shells (RMS over the nine shells 0.0050)" (cohort odd/even split). The ranges differ in both subjects and voxel sets, and the memo's upper bound (0.0062) is below the findings' 32-direction range (0.0071). Both sources also give "2.2×" for σ_m (`MEMO` line 160; `FIND` line 125). From the memo's range alone, the ratio would be 1.8–2.9.
5. **SMEX bounds: "Di ≥ De" versus code.** `analysis/cdmd_cohort/nexi_comparison/README.md` line 49: "Uhl 2024: t_ex 1–150 ms, Di/De 0.1–3.5 µm²/ms, f 0.1–0.9, Di ≥ De." `PR/nexi_window_test.py` lines 7–8: "D_e <= D_i reported (not enforced)". `PR/matched_models.py` line 199 only flags D_e > D_i. The README's constraint is not in the code.
6. **SMEX starts.** `PR/nexi_window_test.py` line 9: ">= 24 starts per fit"; its own starts loop (line 158) builds 5 × 3 × 2 = 30 starts. `PR/matched_models.py` line 7 and lines 186–187: 30 starts. `analysis/cdmd_cohort/nexi_comparison/README.md` line 51: "12 starts (`regional_fits.py`)". Three different counts.
7. **R_sigma definition.** `WORK/PREPROCESSED_TEST_PREREGISTRATION.md` line 37: "R_sigma = median over the brain mask of sigma(PRE) / sigma(RAW)". `PR/c2_sub01_noise_diag.py` line 133 computes the ratio of medians over each own mask. The memo reports both values (`MEMO` lines 1168–1170, 1184–1186).
8. **Ensembles per library entry.** `madi/config.py` line 194: "n_ensembles: int = 4". `madi/config.py` line 77 and `SPEC` line 20: 40 ensembles per entry. The parent library's build setting is not recorded in the repository (flagged [TO VERIFY]).
9. **Directions at b = 2300.** `data/subjects/connectome2_ds006181/README.md` line 9: "32 for b < 2300; 64 for b > 2300" leaves b = 2300 unassigned. `data/subjects/connectome2_ds007739/README` line 19: "32 for b < 2400" gives 32 at 2300. `SPEC` line 31 and `P1_ds006181_survey.md` give 2300 as 32 directions. Minor, not contradictory.
10. **k_io grid steps.** `MEMO` line 1111: "k_io in steps of 5". `SPEC` line 14: "k_io 0–30 step 1, 35–130 step 5". The memo omits the step of 1 below 30.
11. **Noise estimator for CDMD.** `PR/window_test.py` line 69 uses a per-tissue MAD estimate for the unmatched run; `PR/window_test_matched.py` line 52 uses the 5-voxel filter for the matched run. `MEMO` line 1012 records that the two estimators were different and that the matched rerun fixed this.

## Items marked [TO VERIFY] in the draft

- FreeSurfer version and settings used by the CDMD authors (no repository source).
- CDMD ethics statement and approval; Connectome 2.0 approval numbers.
- Whether the Connectome 2.0 "diffusion times" of 13 and 30 ms equal Δ (`P1_ds006181_survey.md` lines 59–60 say this was not confirmed).
- Whether sub-01 of `ds006181` is the same person as sub-02 or sub-03 (`P1_ds006181_survey.md`, section b).
- Whether MP-PCA or Gibbs unringing was applied to the shipped `ds006181` file (`P1_ds006181_survey.md` lines 75–83).
- Which code generated the parent `madi_dense_universal_remediated.npz`, whether it is the "independent implementation" of the abstract, and whether it used 4 or 40 ensembles per entry (`madi/config.py` lines 77, 194).
- Derivation of 17.5 and 27.5 ms in the window-test rule (`WORK/WINDOW_TEST_PREREGISTRATION.md` line 12).
- The code that computes the profile-likelihood sets (`FIND` line 73) was not checked line by line.
- The expected CSF value of 3.0–3.2 µm²/ms (`MEMO` lines 887–889) is stated as not verified in the memo.
- The SMEX start count and the Di ≥ De constraint (see disagreements 5 and 6).
