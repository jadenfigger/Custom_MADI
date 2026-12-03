# What does MADI k_io measure? A comparison with NEXI/SMEX exchange on the CDMD part-real data

**Question.** MADI A8 k_io is reproducible and regionally structured. Cohort medians: cortical GM 71, caudate 63,
putamen 46, hippocampus 43, thalamus 29, WM 22 s⁻¹. That is 10× Springer's MADI II GM value and 10–50× relaxometric
whole-cell exchange. Is k_io an apparent exchange rate that encodes the Δ-dependence of the signal at matched b,
like NEXI's neurite↔extra-neurite exchange?

**Data.** 14 part-real ses-01 sessions (sub-001..014) and 7 ses-02 rescans. Inputs are the same shell averages,
normalisation (S/S0, S0 fixed to the b0 mean) and inclusion mask (brain & b0>0 & ADC(b1500) ≤ 1.5 µm²/ms) as MADI
A8: δ 8 ms, Δ19 {1500, 2400, 3450, 4750, 6000}, Δ49 {2300, 4250, 6750, 9850} s/mm². Regions come from
`../scripts/common.py`.

## Short answer

MADI k_io tracks NEXI exchange **in rank and direction, not in value**. It behaves as an apparent exchange index:
monotone in the Δ-dependence of the signal at matched b.

- **Regional ranking.** Across the 9 regions, k_io ranks with the NEXI efflux rate r_ie = (1−f)/t_ex
  (Spearman ρ = 0.87 on cohort medians; per-session median 0.85, range 0.62–0.95). It also ranks with the model-free
  long-Δ signal deficit 1 − S(Δ49)/S(Δ19) (ρ = 0.83). GM > WM holds in 14/14 sessions for k_io, NEXI r_ie and the
  model-free deficit.
- **Magnitude.** k_io is about 5–7× NEXI r_ie and about 4–5× 1/t_ex in GM-type regions. It also carries an offset:
  k_io ≈ 9 + 5.7·r_ie s⁻¹ (r = 0.97 over 8 regions; cerebellar cortex excluded). NEXI sees no exchange within its
  150 ms window in WM, thalamus, brainstem and cerebellar WM, yet MADI still returns about 20–30 s⁻¹ there.
- **Why the offset.** MADI's cell model predicts S(Δ49)/S(Δ19) ≫ 1 at k_io = 0, because restriction in small cells
  raises the long-Δ signal. MADI needs k_io ≈ 50 s⁻¹ (GM-like fitted cells) or ≈ 20 s⁻¹ (WM-like) just to produce
  a ratio of 1. Fed noise-free NEXI signals with **no exchange**, MADI returns k_io = 27–45 s⁻¹. Part of every k_io
  value therefore cancels the restriction its own geometry implies. That part is not exchange seen in the data.
- **The exception: cerebellar cortex.** NEXI rates it the fastest-exchanging region (t_ex 40 ms); MADI places it 5th
  (34 s⁻¹). MADI fits smaller, denser cells there, and that geometry needs less k_io for the same Δ-dependence. So
  k_io depends on Δ-dependence *and* on MADI's fitted (ρ, V).
- **Voxelwise.** Within-region voxelwise correlations (GM ρ 0.55, WM 0.82 for k_io vs NEXI posterior r_ie) are
  mostly what shared noise alone produces (null: GM 0.21, WM 0.59). They are not evidence of agreement. Only
  cortical GM shows a clear excess over the null.

**How to present k_io (ISMRM abstract and beyond):** as an *apparent* intra→extracellular exchange rate that indexes
the Δ-dependence of the high-b signal. It is concordant with NEXI neurite exchange in regional ranking and GM > WM
contrast. It is not a membrane permeability or whole-cell water efflux rate, and its absolute value depends on the
restriction model (offset of about 20–45 s⁻¹ at zero NEXI exchange). Report the model-free ratio S(Δ49)/S(Δ19)
alongside it.

## Methods (decisions taken here)

| choice | decision and reason |
|---|---|
| model | NEXI two-compartment Kärger model (Jelescu 2022; Uhl 2024). Sticks Di, isotropic De, fraction f, r_ie = (1−f)/t_ex, r_ei = f/t_ex, so 1/t_ex = r_ie + r_ei. Powder average by 20-point Gauss–Legendre. |
| finite pulse | Exact PGSE waveform (SMEX, Olesen 2022; "NEXI wide pulses" in Uhl's graymatter_swissknife), q² = b/(Δ−δ/3). Pulse ramps use a 4th-order Magnus integrator; the constant-q segment is exact. Written independently (`nexi_model.py`); equations checked against the published graymatter_swissknife code. |
| validation | vs scipy DOP853 reference: max error 3×10⁻⁶ (n_ramp 6). Narrow-pulse limit vs closed-form NEXI: 2×10⁻⁹. No-exchange limit vs stick+ball: 2×10⁻⁹. |
| bounds | Uhl 2024: t_ex 1–150 ms, Di/De 0.1–3.5 µm²/ms, f 0.1–0.9, Di ≥ De. |
| noise | Part-real data have Gaussian noise with no Rician floor. Plain least squares on S/S0 is therefore correct, and the variant is the analogue of Uhl's NEXI_RM. |
| estimators | (i) **region-mean fit**: SMEX fit to the region-averaged signal, 12 starts (`regional_fits.py`); the main regional estimate. (ii) **voxelwise** (`fit_nexi.py`): 272k-entry dictionary, then a grid posterior (MADI's σ_m = 0.010934, log-uniform t_ex prior), then LM refinement (NLS). |
| variants | narrow-pulse NEXI, free S0, Di fixed at 2.0 / 3.0, and low-b shells added (b ≥ 200; sub-001 only, from `madi-prep-lowb`). |
| model-free check | S(Δ49)/S(Δ19) at matched b (`delta_ratio.py`). The other Δ's log S is interpolated by PCHIP. b = 2300 and 4250 interpolate Δ19 over short gaps (PCHIP vs linear ≤ 0.026) and are primary. b = 6000 interpolates Δ49 over 4250–6750 and is more interpolation-sensitive. |
| cross-model | `crossmodel.py`: (A) SMEX fitted to every MADI library entry, plus each entry's own ratio. (B) MADI Bayes fit to noise-free SMEX signals, using a re-implementation validated against the production A8 maps (max 6×10⁻⁶ s⁻¹). |
| noise null | `noise_null.py`: 4000 noisy copies of each sub-001 region-mean signal (b0-implied per-shell noise), fitted by both models. These are the voxelwise correlations expected with no true variation. |

## Results

### 1. Regional t_ex, f and rates vs MADI k_io (14 ses-01 sessions, median [IQR])

Region-mean SMEX fits. "≥150" means t_ex sits at the 150 ms bound in most sessions; the rates there are upper limits.

| region | MADI k_io (s⁻¹) | NEXI t_ex (ms) | f | 1/t_ex (s⁻¹) | r_ie = (1−f)/t_ex (s⁻¹) | at bound | k_io / r_ie | S(Δ49)/S(Δ19), b 4250 |
|---|---|---|---|---|---|---|---|---|
| Cortical GM | 70.6 [66.5, 72.0] | 67 [63, 76] | 0.32 | 14.9 | 10.2 [9.3, 11.0] | 1/14 | 6.9 | 0.903 [0.890, 0.912] |
| Caudate | 63.0 [55.0, 65.9] | 72 [69, 82] | 0.33 | 13.8 | 8.9 [8.3, 10.1] | 0/14 | 7.1 | 0.877 [0.860, 0.887] |
| Putamen | 45.8 [40.5, 49.0] | 99 [79, 138] | 0.38 | 10.1 | 6.0 [4.4, 8.2] | 3/14 | 7.6 | 0.905 [0.881, 0.913] |
| Hippocampus | 43.1 [42.0, 46.2] | 82 [64, 100] | 0.36 | 12.1 | 7.9 [6.5, 9.7] | 1/14 | 5.5 | 0.876 [0.853, 0.888] |
| Cerebellar cortex | 34.4 [33.9, 35.4] | 40 [39, 44] | 0.60 | 24.7 | 10.0 [9.9, 10.7] | 0/14 | 3.4 | 0.917 [0.904, 0.929] |
| Thalamus | 29.4 [28.9, 30.6] | ≥150 | 0.50 | ≤6.7 | ≤3.4 | 10/14 | — | 0.944 [0.926, 0.956] |
| Cerebral WM | 22.2 [21.2, 23.0] | ≥150 | 0.62 | ≤6.7 | ≤2.6 | 13/14 | — | 0.994 [0.982, 1.000] |
| Cerebellar WM | 20.4 [19.6, 20.7] | ≥150 | 0.76 | ≤6.7 | ≤1.7 | 10/14 | — | 0.973 [0.966, 0.979] |
| Brainstem | 19.9 [19.5, 20.7] | ≥150 | 0.72 | ≤6.7 | ≤1.9 | 12/14 | — | 0.986 [0.979, 0.994] |

- **t_ex is robust to the model choices.** Cortical GM gives 67–73 ms across exact vs narrow pulse, fixed vs free S0
  and Di fixed at 2.0 / 3.0 (table 7 of `outputs/comparison.md`).
- **Di sits at the 3.5 bound** in 56% of the region-mean fits. Uhl 2024 reports the same ("unrealistically high"
  Di, 3.35 in cortex). t_ex does not hinge on it: with Di ≤ 6 or Di fixed at 2–3, GM t_ex stays 67–85 ms.
- **Literature.** Uhl 2024 (Connectom, δ 9 ms, Δ 20–49 ms, b ≤ 7.5 ms/µm²) reports cortex t_ex 104 ms with
  NEXI on magnitude data and 42 ms with Rician-mean correction (NEXI_RM). Our noise-floor-free part-real fits give
  67 ms with b ≥ 1500, and 45 ms for sub-001 when low-b shells are added. That is the same range as NEXI_RM.
- **The low-b variant is fragile.** It collapses cerebellar cortex to t_ex ≈ 1 ms, probably CSF/IVIM at
  b ≤ 950. It is used only as a sensitivity check.
- **Voxelwise medians agree on ordering** but are noisier. Medians of voxel NLS t_ex: GM 52, caudate 75, putamen 94,
  hippocampus 92, cerebellar cortex 43 ms. In 75% of WM voxels t_ex is at the bound.
- **Voxelwise posterior rates are inflated.** Posterior-mean rates (GM r_ie 51, 1/t_ex 127 s⁻¹) run 3–8× above
  the region-mean fit. With voxel noise the posterior keeps mass at fast exchange.

### 2. GM > WM and regional ranking

| measure | GM > WM (sessions) | GM/WM | Spearman ρ with k_io, 9 regions (cohort medians) | per-session ρ, median [range] |
|---|---|---|---|---|
| MADI k_io | 14/14 | 3.2 | — | — |
| NEXI r_ie (region-mean fit) | 14/14 | 4.0 | **0.87** | 0.85 [0.62, 0.95] |
| NEXI 1/t_ex (region-mean fit) | 13/14 | ≥2.2 | 0.80 | 0.66 [0.03, 0.81] |
| NEXI posterior r_ie (voxel median) | 14/14 | 9.4 | 0.85 | 0.82 [0.70, 0.90] |
| 1 − S(Δ49)/S(Δ19), b 4250 | 14/14 | ≈16 | 0.83 | 0.80 [0.62, 0.87] |

Ranks (1 = fastest):

| | GM | caudate | putamen | hippocampus | cerebellar cortex | thalamus | WM | cerebellar WM | brainstem |
|---|---|---|---|---|---|---|---|---|---|
| MADI k_io | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| NEXI r_ie | 1 | 3 | 5 | 4 | 2 | 6 | 7 | 9 | 8 |
| 1 − ratio | 3 | 2 | 4 | 1 | 5 | 6 | 9 | 7 | 8 |

- **The ordering matches apart from one region.** The cortex and basal ganglia exchange faster than the thalamus,
  which exchanges faster than WM and brainstem. Cerebellar cortex is the exception (section 4).
- **The WM end is not an exchange ranking.** Regions with t_ex at the bound are ordered by f alone, because
  r_ie = (1−f)/150 there.
- **Linear relation.** k_io ≈ 13 + 4.4·r_ie (r = 0.83, 9 regions), or 9 + 5.7·r_ie (r = 0.97) without cerebellar
  cortex. Against the model-free deficit, k_io ≈ 16 + 333·(1 − ratio) (r = 0.82).

### 3. Model-free check: S(Δ49)/S(Δ19) at matched b (region-mean signal, median [IQR] of 14 sessions)

| region | b 2300 | b 4250 | b 6000 |
|---|---|---|---|
| Cortical GM | 0.965 [0.961, 0.972] | 0.903 [0.890, 0.912] | 0.899 [0.891, 0.909] |
| Caudate | 0.956 [0.953, 0.958] | 0.877 [0.860, 0.887] | 0.865 [0.849, 0.883] |
| Hippocampus | 0.958 [0.949, 0.964] | 0.876 [0.853, 0.888] | 0.875 [0.854, 0.884] |
| Putamen | 0.969 [0.961, 0.977] | 0.905 [0.881, 0.913] | 0.902 [0.873, 0.910] |
| Cerebellar cortex | 0.968 [0.966, 0.973] | 0.917 [0.904, 0.929] | 0.908 [0.901, 0.927] |
| Thalamus | 0.968 [0.960, 0.977] | 0.944 [0.926, 0.956] | 0.956 [0.936, 0.968] |
| Cerebellar WM | 0.995 [0.990, 1.000] | 0.973 [0.966, 0.979] | 0.978 [0.963, 0.985] |
| Brainstem | 0.994 [0.990, 1.002] | 0.986 [0.979, 0.994] | 0.993 [0.989, 1.000] |
| Cerebral WM | 0.999 [0.994, 1.002] | 0.994 [0.982, 1.000] | 1.022 [1.021, 1.033] |

- **The coordinator's numbers hold.** The ratio is 0.86–0.97 in GM, caudate, hippocampus and putamen, and
  about 1.0 in WM and brainstem. Voxel medians give the same picture (GM 0.893, WM 0.993 at b 4250).
- **What the ratio means.** Gaussian sticks without exchange give a ratio of exactly 1, exchange gives < 1, and
  restriction gives > 1. The GM deficit is therefore the exchange signature both models fit.
- **WM at b = 6000 reads 1.02.** That is a slight restriction signature, within the interpolation uncertainty at
  that b.

### 4. Cross-model mapping: why k_io ≠ NEXI rate (`outputs/crossmodel.md`, `figures/fig2_crossmodel.png`)

- **MADI → ratio.** At the GM-like library geometry (ρ 1.12×10⁶/µL, V 0.82 pL) MADI predicts
  S(Δ49)/S(Δ19) = 2.0 at k_io = 0, 1.0 at k_io ≈ 50 and 0.90 at k_io ≈ 62 (b 4250). At the WM-like geometry
  (ρ 1.25, V 0.51) it predicts 1.64 at k_io = 0 and 1.0 at k_io ≈ 22.
- **The crossings match the fitted values.** The observed ratios (GM 0.90, WM 0.99) cross these curves at
  k_io ≈ 62 and ≈ 23 s⁻¹, close to the fitted MADI values (71 and 22). MADI k_io is the exchange needed to turn its
  restriction-driven Δ increase into the observed Δ decrease.
- **NEXI → MADI.** Noise-free SMEX signals (Di 3.5, De 0.85, f 0.35) give k_io = 36 at t_ex = ∞, 42 at 150 ms,
  57 at 50 ms, 89 at 20 ms, and saturate near 100–105 s⁻¹ below about 15 ms. The mapping is monotone but offset and
  f-dependent: k_io at no exchange is 27 (f 0.5) to 45 (f 0.3).
- **The NEXI parameters of GM reproduce GM's k_io.** The region-mean GM fit (t_ex 67 ms, f 0.32) maps to k_io of
  about 55–65 s⁻¹, the observed range.
- **MADI library → NEXI** (`crossmodel_madi_to_nexi.csv`). Below k_io ≈ 50 (GM-like), SMEX cannot represent MADI's
  restricted signals (rms up to 0.12; t_ex driven to a bound). Above that, SMEX reads fast exchange (t_ex 2–5 ms).
  The two models agree on the observable, not on a one-to-one parameter map.

### 5. Voxelwise correlation within regions (14 ses-01 sessions, Spearman ρ, median [range]) vs noise null

| region | k_io vs NEXI post r_ie | noise null | k_io vs NEXI 1−f | null | k_io vs −ratio (b 4250) | partial ρ(k_io, 1/t_ex \| f) | null |
|---|---|---|---|---|---|---|---|
| Cortical GM | 0.55 [0.34, 0.70] | 0.21 | 0.40 | 0.21 | 0.34 [0.14, 0.49] | 0.65 | 0.46 |
| Cerebral WM | 0.82 [0.75, 0.87] | 0.59 | 0.87 | 0.45 | 0.46 [0.25, 0.55] | 0.77 | 0.78 |
| Caudate | 0.51 [0.43, 0.54] | 0.44 | 0.64 | 0.08 | 0.34 [0.17, 0.48] | 0.62 | 0.60 |
| Putamen | 0.58 [0.48, 0.81] | 0.41 | 0.72 | 0.29 | 0.40 [0.16, 0.47] | 0.75 | 0.68 |
| Thalamus | 0.74 [0.67, 0.82] | 0.70 | 0.80 | 0.29 | 0.49 [0.38, 0.64] | 0.71 | 0.84 |
| Hippocampus | 0.78 [0.68, 0.86] | 0.62 | 0.51 | 0.07 | 0.37 [0.29, 0.48] | 0.83 | 0.73 |

- **The noise null explains most of the correlation.** Both estimators are fitted to the same 9 numbers, so noise
  alone correlates k_io with the NEXI rates at ρ 0.2–0.7. The null is conservative: it uses the b0-implied noise,
  and the actual residuals are about 1.6× larger.
- **What stands above the null.** Cortical GM shows a modest excess for the exchange rate. In every region, k_io
  correlates with NEXI's 1−f well above the null: voxels with a lower NEXI neurite fraction get a higher k_io,
  i.e. composition or partial volume.
- **The WM correlation is not exchange.** t_ex is at its bound there, so NEXI r_ie only tracks f.
- **Voxelwise maps do not establish agreement.** The regional and inter-subject levels below are the meaningful
  tests.

### 6. Inter-subject covariation and test-retest

- **Inter-subject covariation.** Across the 14 subjects, the regional k_io median correlates with the regional
  NEXI posterior r_ie at r = 0.72 (GM), 0.87 (caudate), 0.79 (putamen), 0.72 (hippocampus) and 0.89 (thalamus).
  It correlates with the model-free deficit at r = 0.62–0.81 in every region except cerebellar cortex
  (0.38; r_ie 0.25).
- **Region averages remove noise.** These correlations come from region means, which average over thousands of
  voxels, so shared noise is negligible. k_io and NEXI co-vary because both follow the same between-subject
  differences in the Δ-dependence (and in f).
- **Test-retest (7 pairs).** wCV of regional k_io is 3.5–8.6%. NEXI is less reproducible: posterior r_ie 5.6–15.8%,
  region-mean t_ex 7.5–23% (GM 12.5%; cerebellar WM 41%, where t_ex is mostly at the bound).
- **k_io's precision is flattered.** Part of its reproducibility comes from the restriction offset (a large
  denominator) and from the Bayes prior, so its wCV is not directly comparable with NEXI's.

## Limitations

- **Only two diffusion times.** t_ex identifiability rests on Δ19 vs Δ49 alone. Values above about 100 ms are poorly
  determined, and 150 ms is a bound, not a measurement.
- **Di sits at the upper bound** in most fits, as in Uhl 2024. Neither NEXI nor MADI fits a soma compartment (the
  NEXIdot / SANDIX variants were not run). Uhl 2024 shows a dot compartment cuts cortical t_ex to about 14 ms. NEXI
  rates are therefore model-dependent too, and the k_io/NEXI ratio inherits that uncertainty.
- **S0 normalisation.** The primary fits use b ≥ 1500 with S0 fixed to b0, exactly as MADI does. Adding low-b shells
  shortens GM t_ex to about 45 ms (sub-001) but destabilises cerebellar cortex, so CSF/IVIM contamination at low b
  matters for absolute NEXI values.
- **The noise null is approximate.** It used sub-001 region means and b0-implied noise.
- **Not run:** SMEX with a third compartment, magnitude data, and the 12 magnitude-only subjects.

## Files

| file | content |
|---|---|
| `nexi_model.py` | SMEX/NEXI forward model (numba), narrow-pulse closed form, solve_ivp reference |
| `fit_nexi.py` | voxelwise fit (dictionary → grid posterior → LM); `--variant smex/smex_s0/narrow/smex_lowb` |
| `run_fits.py` | batch: 14 ses-01 + 7 ses-02 part-real, variant smex |
| `regional_fits.py` | region-mean fits, all variants → `outputs/regional_fits.csv` |
| `delta_ratio.py` | model-free S(Δ49)/S(Δ19) → `outputs/delta_ratio.csv` |
| `crossmodel.py` | MADI↔NEXI mapping, MADI Bayes re-implementation check → `outputs/crossmodel*.csv/md` |
| `noise_null.py` | shared-noise null for the voxelwise correlations → `outputs/noise_null.csv` |
| `compare.py` | all comparison tables → `outputs/comparison.md`, `regional_voxelwise.csv`, `voxel_correlations.csv` |
| `make_figures.py` | figures (drafted by a subagent, reviewed) |
| `outputs/fits/<sub>_<ses>_real_smex/` | voxel maps (RAS, NaN outside mask): tex, Di, De, f, rex, rie, post_* (posterior), rss, summary.json |
| `figures/fig1_regional.png` | k_io vs NEXI r_ie, k_io vs model-free deficit, NEXI vs deficit (regions × sessions) |
| `figures/fig2_crossmodel.png` | MADI's predicted ratio vs k_io (GM-/WM-like cells) with observed bands; MADI k_io of noise-free NEXI signals |
| `figures/fig3_maps_sub001.png` | sub-001 maps: MADI k_io, NEXI posterior r_ie, NLS t_ex, f |
| `logs/` | run logs |

Reproduce, from the repo root with `export PYTHONUTF8=1`: `run_fits.py`, `regional_fits.py`, `delta_ratio.py`,
`crossmodel.py`, `noise_null.py`, `compare.py`, `make_figures.py`. All scripts refuse to overwrite their outputs
(`compare.py` and `make_figures.py` accept `--force`). Runtime is about 7 min per session for the voxelwise fit
(16 threads) and minutes for everything else.

References: Jelescu et al. 2022 NeuroImage (NEXI); Olesen et al. 2022 NeuroImage (SMEX); Uhl et al. 2024 Imaging
Neuroscience 2:1–19, doi:10.1162/imag_a_00104 (human Connectom NEXI; code: github.com/Mic-map/graymatter_swissknife).
