# Why cortical GM disagrees with Springer et al. 2023 (MADI II): three diagnostic tests

**Data:** CDMD sub-001 ses-01, part-real only. One subject and one session; nothing here is a cohort statistic.

**Library and fit settings:** the library is `data/libraries/madi_cdmd_d8_D19-49.npz` (18,819 cellular entries, v_i 0.40–0.99). The fits use Bayes with σ_m = 0.010934, fixed S0 = the b=0 volume, b ≥ 1500 shells, no free water. Test C adds the b < 1500 shells and a low-b library extension.

**Reference values:** Springer MADI II Table 2 (NMR Biomed 36:e4782).
- Cortical GM: k_io 6.6 s⁻¹, ρ 0.11e6 cells/µL, V 6.0 pL (v_i ≈ 0.66).
- Cerebral WM: k_io 22 s⁻¹, ρ 0.69e6 cells/µL, V 0.91 pL.

**sub-001 A8 baseline:**
- Cortical GM: k_io 61.7, ρ 1.10e6, V 0.76, v_i 0.89 (the cohort means are 69 / 1.15 / 0.76).
- Cerebral WM: k_io 24.0, ρ 1.15e6, V 0.55.

## Bottom line

1. **Our data reject Springer's GM point under our forward model.** Three of the four arms do so, two of them single-Δ or 3-shell arms:
   - **A8, all 9 shells:** Δχ² < 4 in 0.0% of cortical GM voxels, median Δχ² 390. Accepting it would need σ_m inflated about 10×.
   - **A1, Δ19, 3 shells:** Δχ² < 4 in 4%, median 150.
   - **A3, mixed Δ, 3 shells:** Δχ² < 4 in 2%, median 127.
   - **A2 (Δ49 alone) does not reject it:** Δχ² < 4 in 44% of voxels, median 6.7, and the posterior mass in the box is 2.6× its prior mass.

   So the gap is not a general single-Δ degeneracy, because Δ19 alone already rejects the point. A Δ49-only degeneracy does exist.

2. **Fitting S0 does not move GM toward Springer's values once the likelihood is set up correctly.**
   - With a proper profiled amplitude, GM stays at k_io 60, ρ 1.02e6, V 0.82, with the fitted S0 at 1.12× the measured b=0.
   - Springer's GM point becomes compatible only if the tissue S0 is **1.9–3.7× the measured b=0**. That is unphysical: CSF and perfusion add b=0 signal that is gone by b ≥ 1500, so they can only push the amplitude below 1. With the amplitude capped at 1, nothing changes.

   The production `--fit-s0` refit does move GM (ρ 0.056e6, V 33 pL, k_io 81), but this is an artifact of how `madi/fitters.py` weights candidates (see Test B). It moves WM by the same amount (ρ 0.032e6, V 39 pL, k_io 93), and its posterior-mean S0 is 13–18× the measured b=0.

3. **`--include-free-water` changes nothing.** In every region the maps are identical to baseline to 3 significant figures, and the posterior free-water mass in tissue is ≤ 5e-8. The free-water atom is a single pure-CSF candidate, not a partial-volume component, and at b ≥ 1500 its signal is about 0.01.

4. **Adding the low b-values (Test C) does not help Springer's GM point.** The CDMD data also have Δ19 b = 50/350/800 and Δ49 b = 200/950.
   - **With both Δs:** the low b make the rejection *stronger*. With all 14 shells, 0.0% of cortical GM voxels have Δχ² < 4 and the median Δχ² is 605, about 12× σ inflation. It stays at 600 without b = 50, and about 505 with a profiled S0 and/or a profiled CSF partial-volume fraction.
   - **Δ19 with low b:** rejects it (1.5% of voxels with Δχ² < 4, median 369).
   - **Δ49 with low b:** does not reject it. With b ≤ 5000 (the arm closest to Springer's single-Δ, b 0–5000 protocol), 36% of voxels have Δχ² < 4 (50% with a CSF fraction), median 10.7 (3.9). The posterior mass in the box is 8× its prior mass.
   - **CSF partial volume:** the best-fitting fraction in GM is only 1–5%. Profiling it moves GM *away* from Springer's values (A8+low-b posterior k_io 73, ρ 1.37e6, V 0.68), not toward them.
   - **Production fits with low b:** cortical GM moves from k_io 62 / ρ 1.10e6 / V 0.76 to 53 / 1.11 / 0.72. WM stays at 28 / 1.16 / 0.60.
   - **Low-b misfit:** the tissue model fits the low b poorly (GM median χ² 39.5 for 14 shells, against 5.9 for 9). The misfit sits mainly at b = 50, where the measured signal is *higher* than the fit. A fast-decaying CSF or IVIM compartment would do the opposite.

5. **Interpretation.** S0, CSF, perfusion and the low-b shells cannot explain the gap within our model.
   - Under our library, Springer's GM parameters predict 1.2–4.5× **less** signal than we measure in cortical GM at every b ≥ 350, below even the 10th-percentile GM voxel (tables below).
   - The disagreement is therefore between the two **forward models**: what signal (ρ 0.11e6, V 6 pL, k_io 6.6) produces in our simulation versus Springer's. Alternatively his protocol is satisfied by parameters that richer data exclude. His protocol is one Δ = 36 ms, b 0–5000, TE 92 ms.
   - The second reading fits what we see: our closest analogue (Δ49 only, b ≤ 5000) is the one arm that leaves his GM point acceptable in a third to a half of GM voxels.
   - These tests cannot decide which forward model is right. They do rule out the "cheap" explanations: fixed S0, CSF partial volume, perfusion, free water and the missing low b.
   - Springer's WM point is also somewhat disfavoured by A8 in our WM (16% of voxels with Δχ² < 4, median 15.6, about 2× σ inflation; 16% and 22.5 with low b). It is compatible with A2 (93%). The WM agreement is in k_io only.

## Test A: likelihood of Springer's points under our library

Script `test_a_likelihood.py`. It calls `scripts/fit_data.load_dwi_and_average` (identical S/S0 columns) and `madi.fitters.prepare_bayes_candidates` (identical candidates and quadrature weights) directly, and recomputes SSE_i = ‖m − s_i‖² and the posterior w_i ∝ q_i exp(−SSE_i/2σ_m²).

**Voxels:** the cohort inclusion mask (brain & b0 > 0 & ADC ≤ 1.5e-3) × FreeSurfer regions from `analysis/cdmd_cohort/scripts/common.py`. Cortical GM has 48,516 voxels and cerebral WM 43,419.

**Validation** (`outputs/test_a_validation.csv`), on all 95,884 region voxels of every arm:
- The best SSE equals `<arm>_map/residual_map` to a relative difference ≤ 6e-8.
- The best entry's ρ equals `rho_map` in 100% of voxels.
- The posterior means of k_io, ρ and V equal `<arm>_bayes_sigopt` to ≤ 6e-8 relative (float32 storage precision).

**Neighbourhoods** (`outputs/test_a_boxes.csv`): a ±30% box on realised ρ, V and k_io around each point. No widening was needed.
- **GM box:** 88 entries, k_io 5–8, ρ 0.080–0.139e6, V 4.6–7.4 pL, prior mass 0.18%.
- **WM box:** 286 entries, prior mass 0.57%.

Δχ² = (min SSE in box − best SSE)/σ_m². This is lenient, because it takes the best of the 88 or 286 entries. Columns headed "nearest" use the single nearest entry instead.

**Likelihood modes:**
- **fixed:** the production setting.
- **free:** amplitude a = m·s/s·s profiled out, on the measured-S0 scale, so σ_m keeps its meaning.
- **free a ≤ 1:** the only direction a CSF or perfusion compartment that is invisible at b ≥ 1500 can push the amplitude.

### Springer's GM point, in cortical GM voxels

| arm | mode | frac Δχ²<4 (box) | median Δχ² | σ inflation needed (√(med/4)) | frac Δχ²<4 (nearest) | posterior/prior mass | median amplitude needed |
|---|---|---|---|---|---|---|---|
| A8_all | fixed | **0.000** | 389 | 9.9 | 0.000 | 0.007 | — |
| A8_all | free | 0.000 | 91 | 4.8 | 0.000 | 0.0008 | 2.76 |
| A8_all | free a≤1 | 0.000 | 391 | 9.9 | 0.000 | 0.0006 | 1.00 |
| A1_D19 | fixed | **0.041** | 150 | 6.1 | 0.017 | 0.23 | — |
| A1_D19 | free | 0.557 | 3.0 | 0.9 | 0.413 | 1.41 | 3.51 |
| A1_D19 | free a≤1 | 0.040 | 150 | 6.1 | 0.017 | 0.06 | 1.00 |
| A2_D49 | fixed | **0.443** | 6.7 | 1.3 | 0.106 | 2.56 | — |
| A2_D49 | free | 0.754 | 0.9 | 0.5 | 0.490 | 1.95 | 1.86 |
| A2_D49 | free a≤1 | 0.452 | 6.5 | 1.3 | 0.192 | 1.36 | 1.00 |
| A3_mixA | fixed | **0.017** | 127 | 5.6 | 0.009 | 0.20 | — |
| A3_mixA | free | 0.091 | 13 | 1.8 | 0.023 | 0.13 | 3.69 |
| A3_mixA | free a≤1 | 0.014 | 127 | 5.6 | 0.010 | 0.02 | 1.00 |

### Springer's WM point, in cerebral WM voxels (control)

| arm | mode | frac Δχ²<4 (box) | median Δχ² | σ inflation | frac Δχ²<4 (nearest) | posterior/prior mass | amplitude |
|---|---|---|---|---|---|---|---|
| A8_all | fixed | 0.156 | 15.6 | 2.0 | 0.000 | 6.9 | — |
| A8_all | free | 0.321 | 8.3 | 1.4 | 0.002 | 9.8 | 1.13 |
| A1_D19 | fixed | 0.445 | 5.3 | 1.1 | 0.050 | 2.9 | — |
| A2_D49 | fixed | 0.926 | 0.7 | 0.4 | 0.119 | 11 | — |
| A3_mixA | fixed | 0.202 | 9.5 | 1.5 | 0.001 | 3.3 | — |

**Cross-checks:**
- Springer's GM point in **WM** voxels is rejected by every arm (A8 median Δχ² 990).
- Springer's **WM** point fits our **GM** voxels better than his GM point does. A8 fixed gives 7.9% of voxels with Δχ² < 4 (median 23); A1 gives 80%.

**Median best-fit χ²:**
- A8: 5.9 in GM and 6.0 in WM, against 9 features and 3 parameters, as expected, since σ_m was set from the A8 MAP residual per dof.
- 3-shell arms: 0.1–0.3. These have 3 features for 3 parameters, so they are near-exact fits.

### Where the mismatch is: library signal versus measured S/S0

From `signal_comparison.py`; values are S/S0 for the A8 columns.

| | Δ19 b1500 | Δ19 b2400 | Δ19 b3450 | Δ19 b4750 | Δ19 b6000 | Δ49 b2300 | Δ49 b4250 | Δ49 b6750 | Δ49 b9850 |
|---|---|---|---|---|---|---|---|---|---|
| measured cortical GM median | 0.316 | 0.194 | 0.121 | 0.076 | 0.056 | 0.198 | 0.080 | 0.043 | 0.032 |
| measured cortical GM 10th pct | 0.199 | 0.115 | 0.067 | 0.039 | 0.028 | 0.118 | 0.042 | 0.022 | 0.016 |
| library at Springer GM (k 7, ρ 0.111e6, V 6.31) | 0.146 | 0.063 | 0.032 | 0.018 | 0.012 | 0.136 | 0.046 | 0.018 | 0.009 |
| library at our GM fit (k 60, ρ 1.117e6, V 0.82) | 0.327 | 0.201 | 0.128 | 0.083 | 0.059 | 0.212 | 0.089 | 0.044 | 0.027 |
| measured cerebral WM median | 0.350 | 0.241 | 0.175 | 0.133 | 0.111 | 0.248 | 0.143 | 0.106 | 0.086 |
| library at Springer WM (k 22, ρ 0.720e6, V 0.95) | 0.315 | 0.205 | 0.137 | 0.089 | 0.063 | 0.243 | 0.142 | 0.091 | 0.059 |

**GM at Springer's point:**
- The predicted signal is 2.2× too low at Δ19 b1500 and 4.5× too low at Δ19 b6000, but only 1.45× too low at Δ49 b2300.
- So the mismatch is not a pure scale factor: the Δ19-to-Δ49 relation is wrong too. That is why even a free amplitude fails in A8 (median Δχ² 91).
- At Δ49 alone the discrepancy is smallest. This matches A2 being the one arm that cannot reject the point.

**WM at Springer's point:** within about 10% at low b, but too low at the highest b of each Δ.

## Test B: refits with `--fit-s0`, `--include-free-water`, and both

Runner `run_test_b.py`. It asserts that the baseline `command.txt` equals the generated command minus the extra flags. It refuses to touch existing folders and writes `command.txt`, `driver_stdout_stderr.log` and `timing.json` per fit.

New folders in `data/subjects/cdmd/derivatives/madi-fits/sub-001/ses-01/`: `A8_all_bayes_sigopt_{fits0,fw,fits0fw}` and `A2_D49_bayes_sigopt_{fits0,fw,fits0fw}`. All six have returncode 0 and took 192–306 s each. σ_m was kept at 0.010934; `--target-n-eff` was not used.

Tabulation: `tabulate_test_b.py` → `outputs/test_b_region_medians.csv` and `outputs/test_b_table.md`.

### Regional medians: k_io (s⁻¹) / ρ (10⁶ cells/µL) / V (pL)

| region | A8 base | A8 fits0 | A8 fw | A8 fits0fw | A2 base | A2 fits0 | A2 fw | A2 fits0fw | Springer MADI II |
|---|---|---|---|---|---|---|---|---|---|
| cortical GM | 61.7 / 1.10 / 0.76 | 80.9 / 0.056 / 32.8 | = base | = fits0 | 59.7 / 2.49 / 1.05 | 73.8 / 0.63 / 15.3 | = base | = fits0 | 6.6 / 0.11 / 6.0 |
| cerebral WM | 24.0 / 1.15 / 0.55 | 92.5 / 0.032 / 39.4 | = base | = fits0 | 29.9 / 2.97 / 0.45 | 75.8 / 0.36 / 21.1 | = base | = fits0 | 22 / 0.69 / 0.91 |
| thalamus | 29.7 / 1.00 / 0.64 | 89.5 / 0.032 / 37.7 | = base | = fits0 | 36.5 / 2.64 / 0.61 | 74.5 / 0.42 / 19.4 | = base | = fits0 | 22 / 0.62 / 1.2 |
| caudate | 41.0 / 1.02 / 0.71 | 84.8 / 0.041 / 35.2 | = base | = fits0 | 49.0 / 2.48 / 0.86 | 73.4 / 0.53 / 16.6 | = base | = fits0 | 40 / 0.11 (printed; probably 1.1) / 0.72 |
| putamen | 39.0 / 1.08 / 0.69 | 86.7 / 0.035 / 36.3 | = base | = fits0 | 44.4 / 2.63 / 0.79 | 73.3 / 0.53 / 17.0 | = base | = fits0 | 17 / 0.29 / 2.6 |
| hippocampus | 41.3 / 0.91 / 0.77 | 84.3 / 0.041 / 34.7 | = base | = fits0 | 49.7 / 2.38 / 0.93 | 73.8 / 0.53 / 16.7 | = base | = fits0 | — |

"= base" and "= fits0" mean identical to 3 significant figures in every region.

### Diagnostics in cortical GM / cerebral WM

| | A8 base | A8 fits0 | A2 base | A2 fits0 |
|---|---|---|---|---|
| MAP residual (baseline only; SSE on S/S0) | 7.05e-4 / 7.21e-4 | — | 1.76e-5 / 2.14e-5 | — |
| Bayes posterior-mean residual, S/S0 scale | 9.6e-4 / 9.6e-4 | 0.057 / 0.154 | 2.6e-4 / 2.9e-4 | 0.0038 / 0.022 |
| posterior-mean fitted S0 / measured b=0 | — | **13.2 / 17.8** | — | **19.3 / 33.4** |
| n_eff | 7.6 / 6.7 | 2,570 / 1,400 | 178 / 92 | 7,490 / 5,000 |
| free-water posterior mass (fw, fits0fw) | 0 (fw) | ≤ 5e-8 (fits0fw) | 0 (fw) | ≤ 5e-9 (fits0fw) |

### Why the `--fit-s0` result is an artifact, not evidence

`madi/fitters.bayes_fit(fit_s0=True)` weights candidate i by exp(−‖M/S0_i − s_i‖²/2σ_m²), where S0_i = M·s_i/s_i·s_i is that candidate's own least-squares S0.

That equals the profiled SSE divided by a_i², with a_i = S0_i/S0_measured. In other words, each candidate is granted a noise level proportional to the amplitude it needs. Candidates with low predicted signal (large cells, low ρ, fast exchange) need a large a_i, so their χ² shrinks by a_i² and the posterior drifts to them. That is what the refit shows: posterior-mean S0 13–33× the measured b=0, n_eff in the thousands, residual 60–160× baseline, and GM and WM shifted alike.

`test_a_fits0_weighting.py` reproduces the production fits0 posterior means and S0 ratio to ≤ 6e-8 relative, on 3,000 random voxels per region. It then swaps in the correct profile likelihood, which uses a fixed noise level on the measured-S0 scale (`outputs/test_a_fits0_weighting.csv`):

| arm, region | fit_data fits0 weighting: k_io / ρ / V, amplitude | profile likelihood: k_io / ρ / V, amplitude |
|---|---|---|
| A8 GM | 81 / 0.055 / 33.0, a = 13.2 | 60 / 1.02 / 0.82, a = 1.12 |
| A8 WM | 93 / 0.032 / 39.4, a = 17.9 | 25 / 1.20 / 0.53, a = 1.01 |
| A2 GM | 74 / 0.63 / 15.3, a = 19.5 | 59 / 2.31 / 1.31, a = 1.55 |
| A2 WM | 76 / 0.36 / 21.0, a = 33.5 | 33 / 3.21 / 0.44, a = 1.03 |

## Test C: adding the low b-values (b < 1500)

**Data.** The raw part-real data (`data/subjects/cdmd/sub-001/ses-01/dwi`) have:
- Δ19: b = 50, 350 and 800 (32 directions each), plus the 1500–6000 shells.
- Δ49: b = 200 and 950 (32 directions each), plus 2300–9850 (13,500 and 17,800 exceed the library and are left out).

The production prep dropped everything below 1000. `scripts/prepare_cdmd_inputs.py --b-min 0 --b-max 9900` re-averaged all shells into the new derivative folder `data/subjects/cdmd/derivatives/madi-prep-lowb/`. Its b=0 volume and every b ≥ 1500 shell are bit-identical to `madi-prep`; `make_lowb_arms.py` checks this.

**Library** (`build_lowb_library.py` → `libraries/madi_cdmd_d8_D19-49_lowb.npz`):
- The production library has no columns between b = 0 and 1500. The new low-b columns are interpolated per entry from the 15 GB universal library (simulated b grid 0, 500, …, 12000) at Δ19 and Δ49, δ = 8 ms. The columns in common with the production library are copied bit-for-bit.
- **Kernel:** a not-a-knot cubic spline on log S over the nodes b ≤ 2000. `prepare_protocol_library.py`'s PCHIP-log kernel is validated only for b ≥ 1000. At low b, a leave-one-out (LOO) test across a 1000-wide gap gives it p99 error 0.017 (1.5 σ_m), and it falls back to linear-S interpolation for 1,485 entries.
- **Spline accuracy:** under the same LOO test (b = 500 and 1000 left out of the source grid, all fit candidates) the spline gives p99 0.0055 and max 0.0074 (≤ 0.6 σ_m), with no fallback rows. The real gap is 500, half the LOO gap, so these are upper bounds.
- **PCHIP sensitivity library:** a second library built with PCHIP (`..._lowb_pchip.npz`) is used only to check whether the interpolation choice matters (below).

**Fits:**
- Production Bayes and MAP fits, same settings with the low-b library: `L8_all` (all 14 shells), `L2_D49` (Δ49 + b 200/950), and Bayes for `L8_noB50` (13 shells, b = 50 dropped because it is the most perfusion-sensitive). Run by `run_lowb_fits.py`; all returncodes are 0.
- Test A with `--set lowb` also covers `L1_D19` (Δ19 + b 50/350/800) and `L2s_D49` (Δ49 shells with b ≤ 5000). L2s is the closest analogue of Springer's single-Δ, b 0–5000 protocol.
- **Validation:** Test A's fixed-S0 path reproduces `L8_all_map`, `L2_D49_map` and the three Bayes fits to ≤ 6e-8 relative on all 95,884 region voxels.

**CSF partial-volume modes**, added to Test A for low b; e is the library's free-water atom (S/S0 0.86 at b = 50, 0.35 at 350, 0.09 at 800):
- **fw_fixed:** m = (1−c)·s + c·e, with 0 ≤ c ≤ 1 and fixed S0.
- **fw_free:** m = a·s + c·e, with a > 0 and c ≥ 0 (free S0).

Both are profiled per candidate in closed form. They match brute-force bounded least squares and NNLS to 4e-15.

### Springer's GM point in cortical GM voxels, with low b

| arm (shells) | mode | frac Δχ²<4 | median Δχ² | σ inflation | posterior/prior mass | median best-fit χ² | best-fit free-water fraction |
|---|---|---|---|---|---|---|---|
| L8_all (14) | fixed | **0.000** | 605 | 12.3 | 0.03 | 39.5 | — |
| L8_all (14) | free a≤1 | 0.001 | 612 | 12.4 | 0.04 | 28.2 | — |
| L8_all (14) | fw_fixed | 0.000 | 608 | 12.3 | 0.004 | 33.6 | 0.018 |
| L8_all (14) | fw_free | 0.000 | 506 | 11.2 | 0.014 | 16.2 | 0.035 |
| L8_noB50 (13) | fixed | 0.001 | 600 | 12.2 | 0.04 | 22.0 | — |
| L8_noB50 (13) | fw_free | 0.000 | 456 | 10.7 | 0.004 | 11.0 | 0.011 |
| L1_D19 (6) | fixed | **0.015** | 369 | 9.6 | 0.16 | 15.5 | — |
| L1_D19 (6) | fw_free | 0.012 | 259 | 8.0 | 0.04 | 1.3 | 0.047 |
| L2_D49 (5) | fixed | **0.321** | 14.1 | 1.9 | 8.2 | 3.1 | — |
| L2_D49 (5) | fw_free | 0.440 | 6.6 | 1.3 | 1.7 | 0.4 | 0.026 |
| L2s_D49 (4, b ≤ 5000) | fixed | **0.362** | 10.7 | 1.6 | 8.2 | 2.3 | — |
| L2s_D49 (4, b ≤ 5000) | fw_free | 0.502 | 3.9 | 1.0 | 1.9 | 0.0 | 0.047 |

For comparison without low b (Test A): A8 0.000 / 389; A1 0.041 / 150; A2 0.443 / 6.7.

Inside the Springer box, the CSF fraction at the best box entry is 0.000 in every arm. A free-water compartment does not bring his GM point closer to the data.

**Springer's WM point in cerebral WM voxels (fixed / fw_free):**

| arm | frac Δχ²<4 | median Δχ² |
|---|---|---|
| L8_all | 0.158 / 0.176 | 22.5 / 14.9 |
| L8_noB50 | 0.159 / 0.188 | 21.9 / 13.2 |
| L1_D19 | 0.212 / 0.302 | 11.3 / 7.5 |
| L2_D49 | 0.689 / 0.877 | 2.6 / 1.3 |
| L2s_D49 | 0.756 / 0.881 | 1.0 / 0.3 |

**Posterior medians in cortical GM** (k_io / ρ 1e6 / V):
- L8_all fixed: 52.7 / 1.11 / 0.72.
- L8_all fw_free: 73.2 / 1.37 / 0.68, with posterior-mean free-water fraction 0.057.
- L2s_D49 fixed: 47.9 / 2.48 / 1.13. This is prior-dominated, as A2 was.

**Interpolation sensitivity** (`--tag pchip`, `outputs/test_a_summary_lowb_pchip.csv`). Rebuilding the low-b columns with PCHIP-log, whose leave-one-out error is about 3× worse, leaves every result above unchanged:
- Δχ² < 4 fractions differ by ≤ 0.008.
- Median Δχ² differs by ≤ 3; for L8_all GM it is 605.3 against 605.8.
- Posterior medians differ by ≤ 3%.

So the interpolated low-b columns are not driving anything.

### Production fits with low b: regional medians (`tabulate_lowb.py` → `outputs/lowb_table.md`)

| region | A8 (9 shells) | L8 (14 shells) | L8 without b=50 | A2 (Δ49, 3) | L2 (Δ49 + low b, 5) | Springer |
|---|---|---|---|---|---|---|
| cortical GM | 61.7 / 1.10 / 0.76 | 52.7 / 1.11 / 0.72 | 51.8 / 1.10 / 0.72 | 59.7 / 2.49 / 1.05 | 47.5 / 2.46 / 1.05 | 6.6 / 0.11 / 6.0 |
| cerebral WM | 24.0 / 1.15 / 0.55 | 27.5 / 1.16 / 0.60 | 27.3 / 1.16 / 0.60 | 29.9 / 2.97 / 0.45 | 33.9 / 3.50 / 0.35 | 22 / 0.69 / 0.91 |
| thalamus | 29.7 / 1.00 / 0.64 | 30.0 / 1.00 / 0.68 | 30.0 / 1.00 / 0.68 | 36.5 / 2.64 / 0.61 | 33.8 / 2.68 / 0.63 | 22 / 0.62 / 1.2 |
| caudate | 41.0 / 1.02 / 0.71 | 40.8 / 1.01 / 0.69 | 40.2 / 1.01 / 0.69 | 49.0 / 2.48 / 0.86 | 38.3 / 2.48 / 0.83 | 40 / 0.11 (prob. 1.1) / 0.72 |
| putamen | 39.0 / 1.08 / 0.69 | 39.9 / 1.10 / 0.69 | 39.7 / 1.09 / 0.69 | 44.4 / 2.63 / 0.79 | 45.6 / 2.80 / 0.64 | 17 / 0.29 / 2.6 |
| hippocampus | 41.3 / 0.91 / 0.77 | 42.1 / 0.90 / 0.77 | 42.1 / 0.90 / 0.77 | 49.7 / 2.38 / 0.93 | 44.8 / 2.39 / 1.00 | — |

**MAP residual in cortical GM** (SSE on S/S0): 7.1e-4 for A8 (9 shells) rising to 4.7e-3 for L8 (14 shells), median χ² 39.5. **n_eff** falls from 7.6 to 3.8.

### Where the low-b misfit is (`signal_comparison.py --set lowb` → `outputs/signal_comparison_L8_all.csv`)

| | Δ19 b50 | b350 | b800 | b1500 | b2400 | b6000 | Δ49 b200 | b950 | b2300 | b9850 |
|---|---|---|---|---|---|---|---|---|---|---|
| measured cortical GM median | 0.963 | 0.724 | 0.507 | 0.316 | 0.194 | 0.056 | 0.832 | 0.458 | 0.198 | 0.032 |
| MAP residual GM median (measured − fit) | +0.011 | +0.002 | +0.009 | +0.003 | −0.001 | −0.003 | −0.003 | +0.002 | +0.001 | +0.006 |
| median abs. residual / σ_m, GM | 3.2 | 1.5 | 1.1 | 1.0 | 0.8 | 0.7 | 1.6 | 1.0 | 0.8 | 0.9 |
| library at Springer GM point | 0.928 | 0.600 | 0.329 | 0.146 | 0.063 | 0.012 | 0.791 | 0.375 | 0.136 | 0.009 |
| library free water | 0.861 | 0.350 | 0.091 | 0.011 | 0.001 | 0.000 | 0.549 | 0.058 | 0.001 | 0.000 |

**At b = 50 the data sit above every tissue entry.** The residual is positive in GM and WM, and a profiled amplitude settles at 1.01–1.03 rather than below 1. A fast-decaying CSF or IVIM component would push the other way. Possible causes, none tested:
- the nominal b of the b = 50 shell versus its effective b (imaging gradients and crusher cross-terms matter most at low b);
- a slight mismatch between the b=0 mean and the b = 50 shell average;
- the library's low-b signal being too steep (D0 = 3.0 µm²/ms in the extracellular space).

Dropping b = 50 (L8_noB50) halves the misfit (median χ² 22) and changes nothing else.

## Uncertainty and what these tests cannot tell us

- **One subject, one session, part-real data.** The cohort GM estimates are tight (k_io 69 ± 5, ρ 1.15 ± 0.05), so sub-001 is not unusual, but the Δχ² fractions have not been checked in other sessions.
- **σ_m = 0.010934 already includes model error.** It is about 1.67× the noise-implied σ. With A8, Springer's GM point would need roughly 10× more tolerance, so the A8 and A1 rejections are not marginal. The A2 non-rejection is: about 1.3× inflation would accept half the voxels.
- **Everything is conditional on our forward model:** the library's cell geometry, intra- and extracellular diffusivities, equal T2 for all compartments, δ = 8 ms, and Δ 19/49 ms. Springer's simulation may map (0.11e6, 6 pL, 6.6) to a quite different signal. The library has no Δ = 36 ms or b < 1500 columns, so we cannot simulate his protocol with it.
- **Not tested:**
  - Compartment-specific T2 at our TE versus his TE 92 ms. This reweights intra- and extracellular signal and is not a pure scale factor.
  - Our prescanner-averaged directions versus his 3-direction trace.
  - His non-iterative library matching with its own prior grid.
  - Springer's exact protocol (Δ = 36 ms, 16 b-values). The low-b library columns are **interpolated** from the simulated 500-spaced grid (LOO-bounded error ≤ 0.6 σ_m), not simulated at the exact b.
- **Low-b caveats.** σ_m was kept at the b ≥ 1500 value; the low-b shells average 32 directions, with thermal noise about 0.008 against 0.006 for 64 directions. There is no IVIM compartment; b = 50 is the only shell where one would matter, and dropping it changes nothing. The b = 50 excess signal is unexplained.
- **The free-amplitude modes are profile likelihoods** with a flat prior on the amplitude a. They are not a fitted CSF fraction with its own prior. At b ≥ 1500 the two are equivalent up to the a ≤ 1 constraint, which is reported separately.

## Files

| file | content |
|---|---|
| `test_a_likelihood.py` | Test A: validation, Δχ², posterior mass. Outputs `test_a_summary.csv` (per arm × region × mode), `test_a_validation.csv`, `test_a_boxes.csv`, `test_a_voxels_<arm>.csv.gz` (per voxel). |
| `test_a_fits0_weighting.py` | Reproduces the fit_data `--fit-s0` Bayes posterior and compares it with the profile likelihood (`test_a_fits0_weighting.csv`). |
| `signal_comparison.py` | Measured versus library S/S0 at the reference points, plus per-column MAP residuals (`signal_comparison_A8_all.csv`; `--set lowb`: `signal_comparison_L8_all.csv`). The earlier `signal_comparison_A8.csv` is the first version, without residual rows. |
| `run_test_b.py`, `run_test_b.log` | Test B runner and its log. |
| `tabulate_test_b.py` | Test B tables (`test_b_region_medians.csv`, `test_b_table.md`). |
| `build_lowb_library.py` | Test C library: `libraries/madi_cdmd_d8_D19-49_lowb.npz` (+ `.json` with LOO validation) and the PCHIP variant `..._lowb_pchip.npz`. Logs: `lowb_library_*.log`. `lowb_library.log` records the failed `prepare_protocol_library.py` attempt (its b ≥ 1000 acceptance check). |
| `make_lowb_arms.py` | Test C arm inputs in `data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi/arms/` (prep log `lowb_prep.log`). |
| `run_lowb_fits.py`, `run_lowb_fits.log` | Test C production fits `L8_all_{bayes_sigopt,map}`, `L2_D49_{bayes_sigopt,map}`, `L8_noB50_bayes_sigopt`. |
| `tabulate_lowb.py` | `lowb_region_medians.csv`, `lowb_table.md`. |
| `test_a_likelihood.py --set lowb` | `test_a_summary_lowb.csv`, `test_a_validation_lowb.csv`, `test_a_boxes_lowb.csv`, `test_a_voxels_lowb_<arm>.csv.gz` (log `test_a_lowb.log`); with `--tag pchip`: `*_lowb_pchip*` (log `test_a_lowb_pchip.log`). |
| `test_a.log` | Test A run log. |

Rerun everything from the repo root with `export PYTHONUTF8=1`, then `python analysis/cdmd_cohort/springer_discrepancy/<script>.py`. Test A takes about 13 min on CPU.
