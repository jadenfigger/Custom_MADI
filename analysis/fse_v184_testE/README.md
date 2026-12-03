# FSE-DWI v184 testE (2026-11-03): single-slice rodent MADI fits

Source scan: `DWI-FSE-Sequence/experiments/FSE-DWI_11-03-2026_v184_testE/FSE-DWI_11-03-2026_v184_testE.nii.gz`.
128x128x1 slice, 0.3125 x 0.3125 x 1.5 mm, magnitude. Timing: δ = 5 ms, Δ = 15 / 40 ms, TE 54 ms.
b = 1000, 2500, 4000 and 6000 s/mm², 6 directions per (Δ, b), plus 4 b0 volumes.
Outputs are in `data/outputs/FSE-DWI_11-03-2026_v184_testE/`.

## Pipeline (repo root, `PYTHONUTF8=1`)

1. `prepare_inputs.py` → `prep/`
   - Rician second-moment correction, with σ = 3.33e-3 from a ghost-free background region.
   - Shell averages: mean b0 plus 4 shells per Δ, with `_nocorr` copies without the correction.
   - Brain mask: 0.4×Otsu with manual x bounds 36–81, 1154 voxels.
   - DTI FA/MD and FA/MD tissue classes (GM-like, WM-like, intermediate, CSF-like).
2. Library build.
   - `scripts/prepare_protocol_library.py --output data/libraries/madi_fse_d5_D15-40.npz --pairs 5,15 5,40 --b-values 0 1000 2500 4000 6000` takes exact grid columns of the universal library.
   - `build_interp_library.py` then applies the abstract's 2× ρ/V refinement and writes `madi_fse_d5_D15-40_rhoV2x.npz`. Validation results are in `validation_rhoV2x.txt`.
3. `run_fits.py` → `fits/<arm>_{map,bayes}/` for the arms D15, D40 and all.
   - Each arm runs a MAP fit, then `sigma_rule.py` sets that arm's σ_m, then a Bayes fit at that σ_m.
   - Flags: fixed S0, linear residual, v_i 0.40–0.99, no free water, CPU.
4. `uncertainty_ambiguity.py` writes muGUIDE uncertainty (IQR / prior range) and ambiguity (FWHM / prior range) maps into each `<arm>_bayes/`.
   - It uses the same definitions as `analysis/cdmd_cohort/finegrid/fit_gm_widths.py`.
   - Its posterior reproduces fit_data's Bayes maps to 6e-8.
5. `make_qc_figures.py` → `fits/figures_qc/`. `make_delta_ratio_figure.py [--data corrected|nocorr]` → `figures/fig_delta_ratio*.png`.

## Adaptive σ_m rule (`sigma_rule.py`)

The rule is adapted from `analysis/cdmd_delta_comparison/sigma_check.py`.
- σ_res = sqrt(median_tissue(SSE_MAP) / χ²_dof median), with dof = n_cols − 3.
- σ_m = σ_res if σ_res > 1.5·σ_noise, otherwise σ_noise. σ_noise = 0.00535 is the implied shell-mean noise over S0.
- This uses the χ² median rather than CDMD's median of sqrt(SSE/dof), because that estimator is biased low by 0.67× at dof = 1.

| arm | n_cols | dof | σ_res/σ_noise | σ_m |
|---|---|---|---|---|
| D15 | 4 | 1 | 2.99 | 0.016004 |
| D40 | 4 | 1 | 2.01 | 0.010752 |
| all | 8 | 5 | 3.64 | 0.019496 |

## Known problem: eddy-current distortion along phase encode

`figures/qc/qc_ratio_per_direction_b1000.png` shows the problem. Δ15 volumes whose gradient has a large phase-encode (logical y) component are displaced and distorted along y by about 1.5–4 px relative to b0, and the effect grows with b. Δ40 volumes are within about 0.5 px. The distortion does not come from the navigator phase correction: the `_uncorrected` recon shows the same pattern.

As a result:
- The Δ40/Δ15 ratio map shows a non-anatomical dorsal/ventral band.
- The "WM-like" FA class is largely that band.
- The D15 and all-Δ MADI maps inherit the band. The D40 maps look anatomical.

The maps here are for the data as acquired. No eddy or registration correction has been applied.

**Registration does not fix it (2026-11-04).** `eddy_correct.py` registers each volume with a per-volume PE-affine model (c0 + cx·x + cy·y, Jacobian-weighted, high-pass correlation cost). It recovered a synthetic shift to within 0.001 px but left the band unchanged: for direction (0.36, 0.93, 0.02) at b = 1000, the dorsal ratio went from 0.56 to 0.59.

`figures/qc/qc_pe_profiles_high_gy.png` shows why:
- The brain edges are in the same place at both Δ.
- Δ15 signal is redistributed inside the brain along PE, so the ventral peak drops and the dorsal half rises.
- The ghost floor outside the object is higher (ghost/background RMS 2.6–2.8, against about 1.5 for low-g_y volumes).

This is k-space modulation along PE (PSF broadening and ghosting), not displacement. Its sign follows g_y. A likely cause is a per-shot phase error that is linear along PE. The recon's shot correction has only constant and readout-linear terms (`ImageShotPhaseCorrection` in the scan JSON).

The output `eddy_corrected/` is kept for the record but not used; see its `NOT_USED.md`.

## Refit on the per-volume echo-phase recon (`_pvecho`, 2026-11-04)

The cause turned out to be a per-volume, diffusion-gradient-dependent per-echo (CPMG) phase, even in ky. The recon's b0-pooled echo phase missed it. The fix is an opt-in recon option in the DWI-FSE-Sequence project: `bare_bones_recon_fse.py --echo-phase-mode per-volume`. See `experiments/.../qc/README.md` there.

The pipeline was rerun with `--raw ..._pvecho.nii.gz --out-root data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho --mask-from <as-acquired mask>`, with the same library, flags and nominal b. The event-model `_pvecho_beff.bval` is not used. `compare_recons.py` writes the before/after QC to `figures/compare/`.

| check | as-acquired | pvecho |
|---|---|---|
| RMS log(dorsal/ventral) of per-direction Δ40/Δ15, b 1000–2500 | 0.525 | 0.097 |
| same, b 4000 / 6000 | 0.33 / 0.36 | 0.16 / 0.21 |
| ghost/bg RMS, Δ15 with \|g_y\| > 0.8 (mean) | 1.77 | 1.26 |
| σ_res/σ_noise: D15 / D40 / all | 2.99 / 2.01 / 3.64 | 1.84 / 2.13 / 1.84 |
| dorsal − ventral k_io (all-Δ arm) | +46 s⁻¹ | −6.9 s⁻¹ |

Verdict: the fix works at b ≤ 2500. The all-Δ fit now fits as well as a single Δ, its maps are anatomical (they resemble D40), and the D15 band is gone.

Open issues:
- At b ≥ 4000 a smaller dorsal/ventral split remains (the b = 6000 ratio map has a low dorsal patch). It could be low SNR, the recon's low-SNR echo-phase hold (`SNRMin 5`), or the uncorrected echo-amplitude loss of about 20%.
- The all-Δ posterior has a median n_eff of only 13.7 (σ_m = 0.0098).
- The FA classes changed: WM-like went from 508 to 120 voxels, so the old WM-like class was mostly artefact.
