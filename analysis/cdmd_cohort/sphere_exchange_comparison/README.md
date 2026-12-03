# Sphere + exchange ("analytic MADI") and SANDIX on the CDMD part-real data: where does MADI's k_io sit?

**Question.** MADI A8 gives cortical k_io ≈ 71 s⁻¹. NEXI on the same data gives an efflux rate (1−f)/t_ex ≈ 10 s⁻¹.
The two agree in regional rank (Spearman 0.87), but k_io is 5–7× higher and carries an offset of about 20 s⁻¹ in
regions where NEXI sees no exchange (`../nexi_comparison/README.md`). Two models sit between the two:

- **Sphere + exchange** shares MADI's parameter definitions (whole cells as the inside, k_io = 1/τ_in, V, v_i) but
  uses an analytic forward model instead of Monte Carlo.
- **SANDIX** adds a restricted soma to NEXI.

This folder fits both to the same region-mean signals.

**Data.** 14 part-real ses-01 sessions (sub-001..014). Inputs are identical to MADI A8 and
`../nexi_comparison/regional_fits.py`: S/S0 with S0 fixed to the b0 mean, the 9 shells b ≥ 1500 (δ 8 ms;
Δ19: 1500–6000, Δ49: 2300–9850 s/mm²), averaged over each region's inclusion-mask voxels (`../scripts/common.py`).
`*_highb` variants add the Δ49 shells b = 13 500 and 17 800 s/mm² (64 directions each). These were re-prepped with
`scripts/prepare_cdmd_inputs.py --b-max 20000` into `derivatives/madi-prep-highb`; the b0 and common shells are
bit-identical to `madi-prep`.

## Short answer

1. **The sphere + exchange k_io lands near MADI's, not near NEXI's.**
   - In white matter, cerebellar WM, brainstem and cerebellar cortex it matches MADI to within ±8%: 22.0 vs 22.2,
     21.9 vs 20.4, 19.6 vs 19.9 and 35.8 vs 34.4 s⁻¹.
   - In cortex, caudate, putamen and hippocampus it is 0.46–0.67 × MADI: cortex 38.8 vs 70.6 s⁻¹.
   - Everywhere it is 3–13× the NEXI efflux rate.
   - It reproduces MADI's offset analytically: sx = 16.7 + 0.27·k_io(MADI) across regions. With no exchange
     (k_io = 0), the fitted spheres predict S(Δ49)/S(Δ19) = 1.2–1.5, so an exchange rate of ≈ 20 s⁻¹ is needed just to
     bring the ratio to the observed ≈ 1.
   - The same rates come back (±1 s⁻¹) when the sphere signal is computed by Monte Carlo instead of the GPD.
   - **The offset is not an artefact of MADI's Monte Carlo.** It is what any model must do when it defines the inside
     as restricted cells with no neurites (sticks) and must fit high-b data with a ratio ≤ 1.
2. **The rest of the gap in cortex and basal ganglia (sx 39 vs MADI 71 s⁻¹) is MADI-specific.** It goes with MADI's
   much larger inside: v_i 0.89, against v_in 0.20 when the sphere model chooses freely.
   - Forcing the sphere model to MADI's v_i drives k_io up (cortex to the 500 s⁻¹ bound, putamen 124, hippocampus
     88 s⁻¹), but the fit becomes 10–50× worse.
   - The analytic isolated-sphere + Gaussian picture cannot hold 89% of the water inside. MADI's packed Monte Carlo
     cells can, and that combination of definition and geometry adds a further ≈ 1.8× in grey matter.
3. **SANDIX does not narrow the gap to MADI; it overshoots it.**
   - The fit drives t_ex to its 1 ms lower bound in 8–13 of 14 sessions in seven of nine regions. The efflux rate
     (1−f)/t_ex is ≥ 160–380 s⁻¹ (lower limits; cortex 373 s⁻¹, neurite residence ≈ 2.7 ms).
   - That is 5× above MADI and 37× above NEXI.
   - The cost profile falls monotonically toward fast exchange, even in white matter, where NEXI finds none. The soma
     it adds is small and dot-like (f_s 3–11%, r_s 1–5 µm).
   - On this protocol, adding the soma turns NEXI's well-defined slow exchange into an unidentifiable fast-exchange
     solution. The direction (faster with a soma) agrees with Uhl 2024's NEXIdot (cortex ≈ 14 ms) and Olesen 2022's
     rat SANDIX (τ_n 4–5 ms). The magnitude is not determined, so SANDIX cannot be used to calibrate k_io.

**Net.** The MADI–NEXI gap is mostly a matter of definition. A restricted-cell inside with no neurites needs about
20 s⁻¹ of "exchange" to cancel its own restriction signature. A large inside fraction (v_i ≈ 0.9) needs more, and
only MADI's Monte Carlo geometry fits the data with it. NEXI's 10 s⁻¹ in cortex is not a model-independent
benchmark either: adding a soma makes the same data prefer exchange faster than MADI's.

![paired](figures/kio_models_paired.png)

*Figure 1. Cohort medians (14 sessions) per region on one log axis: MADI A8 k_io (blue), sphere + exchange k_io
(green), NEXI (1−f)/t_ex (orange; open + ← = t_ex at the 150 ms bound in > 50% of sessions, upper limit), and SANDIX
(1−f)/t_ex (purple; open + → = t_ex at the 1 ms bound in > 50% of sessions, lower limit).*

## Models (`models.py`)

| model | signal | parameters (bounds) | rate reported |
|---|---|---|---|
| **sphere + exchange** (`sx`) | Kärger two-compartment ODE over the exact PGSE waveform. The intracellular compartment has the effective diffusivity ADC_in = −ln S_sphere(b, Δ, δ; d, D_in)/b from the Murday–Cotts Gaussian-phase sphere; the extracellular compartment is Gaussian D_ex. Detailed balance k_oi = k_io v_in/(1−v_in). This is Jiang et al. 2022's "joint" IMPULSED + exchange model, with Jiang's interval-wise solution replaced by the exact waveform. | d 1–30 µm, v_in 0.05–0.99, D_ex 0.1–3.0, k_io 0–500 s⁻¹; D_in fixed 3.0 µm²/ms (MADI's D0) | k_io = 1/τ_in (MADI ↔ V = πd³/6, v_i ↔ v_in) |
| **SANDIX** (`sandix`) | f_s·S_sphere(r_s, D_s) + (1−f_s)·SMEX(t_ex, Di, De, f): impermeable soma (GPD) plus sticks ↔ extra-neurite Kärger exchange (Olesen et al. 2022). SMEX uses the validated `../nexi_comparison/nexi_model.py`. | t_ex 1–150 ms, Di/De 0.1–3.5, f 0.1–0.9 (Uhl 2024 NEXI bounds), f_s 0–0.9, r_s 1–12 µm; D_s fixed 3.0 | (1−f)/t_ex, the same two-pool neurite→extra rate as NEXI's r_ie |
| NEXI/SMEX (`smex`) | re-fitted here with the same code. It matches `../nexi_comparison/outputs/regional_fits.csv` exactly (max \|Δ\| = 0). | as above | (1−f)/t_ex |

The fits are multi-start bounded least squares on S/S0 with S0 fixed. That is correct for part-real data (Gaussian
noise, no Rician floor). Sphere + exchange uses 24 starts, SANDIX 32 and SMEX 12. Script: `fit_regional.py`.

**Choices and deviations.**
- D_in = D_s = 3.0 µm²/ms, to match MADI's D0. Olesen 2022 fixed D_s = 2; Jiang fit D_in, and that variant is run
  here as `sx_Din`.
- SANDIX here has no immobile-water offset f_im, which Olesen included, because S0 is fixed as for MADI.
- Kärger with a GPD effective ADC is, in Jiang's words, "a heuristic model." It is valid only for slow exchange,
  τ_in ≫ t_diff (Jiang validated τ_in ≫ 30 ms for ~11 µm cells).
  - Here the fitted τ_in = 26 ms in cortex and 28–51 ms elsewhere (range 23–69 ms), against t_diff = 16 and 46 ms.
    That is at the edge of, or outside, the validated regime.
  - In the fast limit the model tends to a population-weighted ADC, v·ADC_in + (1−v)·D_ex, not to free tortuous
    diffusion.
  - A spin that leaves a sphere keeps only the average restricted phase.

### Validation (`validate_models.py` → `outputs/validation.md`)

| check | result |
|---|---|
| sphere roots j1′(x)=0 | 2.081576, 5.940370, 9.205840 ✓ |
| GPD, narrow pulse, Δ→∞: ln S → −q²R²/5 | rel. err 2×10⁻³ |
| GPD, large sphere → free −bD | deviation 6.6% (R 100 µm) → 1.6% (R 400 µm), ∝ 1/R: the Mitra surface-to-volume term |
| GPD, long pulse: Neuman −(16/175)γ²G²R⁴δ/D | rel. err 4×10⁻³ (R²/Dδ = 0.013) |
| sphere + exchange, k_io = 0 → v·S_sphere + (1−v)e^{−bD_ex} | 4×10⁻¹⁶ |
| k_io → ∞ → exp(−b(v·ADC_in + (1−v)D_ex)) | 4×10⁻³, 4×10⁻⁵, 4×10⁻⁷ at 10³, 10⁵, 10⁷ s⁻¹ (O(1/k)) |
| waveform ODE at δ→0 vs closed-form narrow-pulse Kärger | ≤ 1.5×10⁻¹¹ |
| waveform ODE vs solve_ivp (DOP853), incl. stiff v_in 0.99, k_io 500 | ≤ 1.3×10⁻⁶ |
| SANDIX f_s = 0 → SMEX; t_ex → ∞ → soma + stick (erf) + ball | 0; 1×10⁻⁹ |
| **GPD vs Monte Carlo sphere** (D 3.0, 20k walkers) | R 3 µm: ≤ 0.002. R 5.5 µm: GPD under-attenuates by up to 0.015 (b 4750, Δ19), 0.012 (b 9850) and 0.033 (b 17 800). Refitting with the MC signal changes k_io by ≤ 1 s⁻¹ (§4) |

Two numerical problems in the shared SMEX kernel were found and handled here without editing `nexi_model.py`:
- **Overflow.** The 2×2 matrix exponential overflows when the reverse rate k_oi is large (v_in → 1), because it forms
  e^m·cosh(s). `models._expm2s` forms e^{m±s} directly instead.
- **Stiff Magnus steps.** The 4th-order Magnus lobe steps lose accuracy when h·(k₁₂+k₂₁) is large. `_karger_pgse`
  raises the step count to keep it ≤ 0.25.

Neither affects the NEXI fits, where t_ex ≥ 1 ms and f ≤ 0.9 keep the rates small.

## Results (14 sessions, median [IQR]; full tables in `outputs/summary.md`)

### 1. Side by side per region (9 shells)

| region | MADI k_io | sphere + exch. k_io | NEXI (1−f)/t_ex | SANDIX (1−f)/t_ex | sx / MADI | sx / NEXI |
|---|---|---|---|---|---|---|
| Cortical GM | 70.6 [66.5, 72.0] | 38.8 [36.6, 40.3] | 10.2 [9.3, 11.0] | ≥ 373 (13/14 at t_ex 1 ms) | 0.55 | 3.8 |
| Caudate | 63.0 [55.0, 65.9] | 28.9 [27.2, 29.9] | 8.9 [8.3, 10.1] | ≥ 362 (13/14) | 0.46 | 3.3 |
| Putamen | 45.8 [40.5, 49.0] | 26.0 [25.2, 29.0] | 6.0 [4.4, 8.2] | ≥ 377 (11/14) | 0.57 | 4.3 |
| Hippocampus | 43.1 [42.0, 46.2] | 29.0 [28.1, 31.6] | 7.9 [6.5, 9.7] | ≥ 353 (11/14) | 0.67 | 3.7 |
| Cerebellar cortex | 34.4 [33.9, 35.4] | 35.8 [34.5, 37.0] | 10.0 [9.9, 10.7] | ≥ 164 (9/14) | 1.04 | 3.6 |
| Thalamus | 29.4 [28.9, 30.6] | 22.8 [22.3, 23.8] | ≤ 3.4 (10/14 at 150 ms) | ≥ 323 (12/14) | 0.78 | ≥ 6.7 |
| Cerebral WM | 22.2 [21.2, 23.0] | 22.0 [21.7, 22.5] | ≤ 2.6 (13/14) | 58 [14, 130] (1/14) | 0.99 | ≥ 8.6 |
| Cerebellar WM | 20.4 [19.6, 20.7] | 21.9 [21.5, 22.3] | ≤ 1.7 (10/14) | 14 [2, 122] (3/14) | 1.08 | ≥ 13 |
| Brainstem | 19.9 [19.5, 20.7] | 19.6 [18.5, 20.2] | ≤ 1.9 (12/14) | ≥ 184 (8/14) | 0.98 | ≥ 10 |

Agreement across the 9 regions (cohort medians):
- Spearman ρ: sx vs MADI 0.85, sx vs NEXI 0.97, MADI vs NEXI 0.87, SANDIX vs MADI 0.82.
- Per-session ρ, median [min, max]: sx vs MADI 0.80 [0.58, 0.92]; sx vs NEXI 0.90 [0.80, 0.97].
- Cortex > WM in 14/14 sessions for all four rates.

The sphere model therefore has **NEXI's regional ordering** (ρ 0.97, including cerebellar cortex, which MADI ranks
5th) and **MADI's magnitude and offset**.

### 2. Sphere + exchange: what it fits and how robust k_io is

| region | d (µm) | V (pL) | v_in | D_ex | S(Δ49)/S(Δ19) at k_io = 0 (b 4250) | rms ×10³ | MADI V / v_i |
|---|---|---|---|---|---|---|---|
| Cortical GM | 10.6 | 0.63 | 0.20 | 1.04 | 1.42 | 2.1 | 0.76 / 0.89 |
| Caudate | 9.2 | 0.40 | 0.14 | 0.92 | 1.22 | 2.9 | 0.70 / 0.87 |
| Putamen | 9.4 | 0.43 | 0.17 | 0.93 | 1.24 | 3.0 | 0.68 / 0.82 |
| Hippocampus | 10.2 | 0.55 | 0.17 | 1.17 | 1.36 | 3.1 | 0.76 / 0.72 |
| Cerebellar cortex | 10.9 | 0.68 | 0.40 | 1.33 | 1.50 | 2.3 | 0.56 / 0.77 |
| Thalamus | 9.8 | 0.49 | 0.23 | 1.12 | 1.31 | 2.6 | 0.62 / 0.65 |
| Cerebral WM | 10.1 | 0.54 | 0.30 | 1.18 | 1.36 | 1.3 | 0.52 / 0.62 |
| Cerebellar WM | 10.0 | 0.52 | 0.39 | 1.25 | 1.35 | 2.5 | 0.44 / 0.65 |
| Brainstem | 10.0 | 0.52 | 0.33 | 1.33 | 1.35 | 2.9 | 0.46 / 0.58 |

- **Cell size matches MADI, the inside fraction does not.** The fitted cell volume (0.40–0.68 pL) is close to MADI's
  (0.44–0.76 pL). The inside fraction is 2–6× smaller.
- **Restriction forces exchange everywhere.** At k_io = 0 the fitted spheres predict a long-Δ signal *gain* of
  22–50%. The data show a 0–12% loss, so exchange is needed in every region. MADI's own cells predict 1.6–2.0 at
  k_io = 0 (`../nexi_comparison/README.md` §4), the same mechanism.
- **k_io is identifiable.** The cost profile has a sharp minimum (Figure 2). With k_io = 0 (`sx_k0`) the rms is
  4–10× higher.

| variant | cortex | caudate | putamen | hippoc. | cereb. ctx | thalamus | WM | cereb. WM | brainstem |
|---|---|---|---|---|---|---|---|---|---|
| `sx` (primary) | 38.8 | 28.9 | 26.0 | 29.0 | 35.8 | 22.8 | 22.0 | 21.9 | 19.6 |
| `sx_Din` (D_in free; ends at 3.0 except cereb. WM / brainstem 0.5) | 38.8 | 28.9 | 26.0 | 29.0 | 35.7 | 22.8 | 22.0 | 20.7 | 18.6 |
| `sx_narrow` (Jiang's narrow-pulse Kärger) | 38.8 | 28.9 | 26.1 | 29.0 | 35.8 | 22.8 | 22.0 | 21.9 | 19.6 |
| `sx_highb` (+ b 13 500, 17 800) | 26.8 | 17.2 | 17.1 | 18.7 | 31.5 | 16.5 | 19.9 | 20.5 | 16.6 |
| `sx_madivi` (v_in = MADI v_i), rms ×10³ 10–57 | ≥ 500 (9/14) | 344 | 124 | 88 | 62 | 41 | 31 | 28 | 27 |
| `sx_madigeom` (d, v_in = MADI), rms ×10³ 22–126 | ≥ 500 (13/14) | ≥ 500 (11/14) | 314 | 162 | 107 | 76 | 62 | 52 | 46 |
| `sx_mc` (Monte Carlo sphere signal instead of GPD, §4) | 38.6 | 29.5 | 26.2 | 28.9 | 34.9 | 22.8 | 21.7 | 21.7 | 19.3 |

- **Finite pulses and D_in do not matter.** The finite-pulse treatment and D_in change k_io by < 1 s⁻¹, except
  cerebellar WM and brainstem (−1 s⁻¹ with D_in → 0.5).
- **The high-b shells shrink the grey-matter excess.** They lower the cortex/basal-ganglia k_io by 30–40% (cortex
  27, caudate 17) and leave the WM-type offset (≈ 17–21 s⁻¹) unchanged. The residuals rise (rms 3–5×10⁻³): the model
  misfits b ≥ 13 500 more than MADI-range b.
- **MADI's inside fraction is incompatible with this forward model.** Fixing MADI's inside fraction or full geometry
  pushes k_io up, monotonically in v_i (cortex and caudate hit the bound), and wrecks the fit. The analytic model
  cannot produce MADI's high-v_i solution.

### 3. SANDIX: how adding the soma changes NEXI's rates

| region | t_ex (ms) | neurite f_n = (1−f_s)f | extra f_e | soma f_s | r_s (µm) | (1−f)/t_ex (s⁻¹) | τ_n = t_ex/(1−f) (ms) | rms ×10³ SANDIX / NEXI | NEXI: t_ex, f, (1−f)/t_ex |
|---|---|---|---|---|---|---|---|---|---|
| Cortical GM | 1.0 (13/14 at bound) | 0.60 | 0.37 | 0.03 | 2.9 | ≥ 373 | ≤ 2.7 | 0.77 / 1.97 | 67 ms, 0.32, 10.2 |
| Caudate | 1.0 (13/14) | 0.61 | 0.35 | 0.04 | 2.1 | ≥ 362 | ≤ 2.8 | 1.38 / 2.80 | 72 ms, 0.33, 8.9 |
| Putamen | 1.0 (11/14) | 0.58 | 0.37 | 0.05 | 1.0 (bound) | ≥ 377 | ≤ 2.7 | 1.66 / 2.64 | 99 ms, 0.38, 6.0 |
| Hippocampus | 1.0 (11/14) | 0.61 | 0.35 | 0.04 | 1.0 (bound) | ≥ 353 | ≤ 2.8 | 1.43 / 3.19 | 82 ms, 0.36, 7.9 |
| Cerebellar cortex | 1.0 [1.0, 1.6] (9/14) | 0.78 | 0.17 | 0.05 | 3.9 | ≥ 164 | ≤ 6.1 | 1.33 / 2.47 | 40 ms, 0.60, 10.0 |
| Thalamus | 1.0 (12/14) | 0.63 | 0.30 | 0.07 | 3.1 | ≥ 323 | ≤ 3.1 | 0.90 / 2.76 | ≥ 150 ms, 0.50, ≤ 3.4 |
| Cerebral WM | 8.5 [2.7, 36] | 0.56 | 0.39 | 0.09 | 4.9 | 58 [14, 130] | 17 [8, 74] | 0.74 / 2.56 | ≥ 150 ms, 0.62, ≤ 2.6 |
| Cerebellar WM | 35 [1.6, 125] | 0.73 | 0.25 | 0.07 | 4.2 | 14 [2, 122] | 75 [9, 506] | 1.01 / 1.37 | ≥ 150 ms, 0.76, ≤ 1.7 |
| Brainstem | 1.0 [1.0, 1.8] (8/14) | 0.69 | 0.20 | 0.11 | 3.6 | ≥ 184 | ≤ 5.4 | 0.98 / 2.86 | ≥ 150 ms, 0.72, ≤ 1.9 |

(f is the neurite fraction of the exchanging water. Bounds: t_ex 1–150 ms, r_s 1–12 µm. The 11-shell fits,
`sandix_highb`, are essentially the same: cortex ≥ 369 s⁻¹, 11/14 at the bound; WM 70 [6, 93]; table T3 in
`outputs/summary.md`.)

- **Rates rise by one to two orders of magnitude.** Adding the soma turns NEXI's slow, bounded exchange (cortex
  t_ex 67 ms) into exchange at or beyond the 1 ms bound. In cortex (1−f)/t_ex goes from 10 to ≥ 373 s⁻¹: from 7×
  *below* MADI to 5× *above* it. SANDIX does not narrow the gap to MADI; it crosses and overshoots it.
- **The fast-exchange optimum is a degeneracy, not a measurement** (Figure 2):
  - The SANDIX cost profile decreases monotonically toward t_ex → 1 ms in cortex and caudate. It is nearly flat in
    white matter (rms 0.9–1.0×10⁻³ from 1 to 150 ms), so WM t_ex is unconstrained (IQR 3–36 ms).
  - In the fast-exchange limit, sticks and extracellular water merge into one anisotropic Gaussian compartment. Its
    powder average, plus a small dot-like sphere and the residual Δ-dependent kurtosis, fits the b-shape better than
    NEXI (rms halved).
  - So the extra soma compartment buys goodness of fit by moving exchange to where the protocol cannot measure it.
- **The soma it fits is not a soma.** f_s 3–11% with r_s 1–5 µm (r_s at the 1 µm bound in putamen and hippocampus)
  is a "dot", unlike SANDI/SANDIX soma values: Olesen 2022 rat cortex f_s 10–18%, R_s ≈ 12 µm.
- **Literature.** The direction (a soma or dot compartment makes NEXI's exchange faster) agrees with Uhl 2024's
  NEXIdot (cortex t_ex ≈ 14 ms) and with Olesen 2022's SANDIX in rat cortex (τ_n 3.8–5.1 ms, which is close to our
  bound). With two Δ, b ≤ 17 800 and no low b, our data cannot place the rate.
- **SANDIX keeps the ranking.** It ranks regions with MADI (ρ 0.82) and gives cortex > WM in 14/14 sessions. Grey
  matter and brainstem at the bound are ordered by f only, because (1−f)/t_ex with t_ex = 1 ms.

![profiles](figures/profiles.png)

*Figure 2. Fit rms (median, IQR band, 14 sessions) when the exchange parameter is fixed on a grid and the rest are
refitted (`profiles.py`). Sphere + exchange vs k_io (open marker at x = 1: k_io = 0). NEXI and SANDIX are profiled
over t_ex 1–150 ms and placed at the implied (1−f)/t_ex. Top: 9 shells; bottom: + b 13 500 / 17 800. Dots: profile
minima.*

### 4. Monte Carlo sphere signal instead of GPD (`mc_sensitivity.py`)

GPD under-attenuates spheres at high q. In the table (40k walkers, D 3.0, R 1.5–12 µm) the MC−GPD gap is
−0.014 at R 5 µm and −0.023 at R 5.5 µm, at the fitted cell size. To check that this does not drive k_io, the
intracellular signal was replaced by the Monte Carlo sphere signal: a smoothing spline in R per shell, R ≤ 9 µm,
beyond which the Δ49 / b 9850 signal is lost in MC noise. All 14 sessions were refitted (`sx_mc`; d ≤ 18 µm, never
at the bound).

| region | `sx` (GPD) k_io | `sx_mc` k_io | paired Δ (median) | d GPD / MC (µm) | rms ×10³ GPD / MC |
|---|---|---|---|---|---|
| Cortical GM | 38.8 [36.6, 40.3] | 38.6 [36.9, 40.2] | −0.1 | 10.6 / 10.5 | 2.12 / 2.01 |
| Caudate | 28.9 [27.2, 29.9] | 29.5 [27.5, 30.0] | +0.4 | 9.2 / 9.2 | 2.85 / 2.82 |
| Putamen | 26.0 [25.2, 29.0] | 26.2 [25.6, 29.0] | +0.3 | 9.4 / 9.3 | 2.95 / 2.87 |
| Hippocampus | 29.0 [28.1, 31.6] | 28.9 [27.9, 31.0] | −0.3 | 10.2 / 10.0 | 3.14 / 3.18 |
| Cerebellar cortex | 35.8 [34.5, 37.0] | 34.9 [33.7, 36.1] | −0.9 | 10.9 / 10.6 | 2.29 / 2.66 |
| Thalamus | 22.8 [22.3, 23.8] | 22.8 [22.2, 23.7] | −0.1 | 9.8 / 9.7 | 2.59 / 2.52 |
| Cerebral WM | 22.0 [21.7, 22.5] | 21.7 [21.4, 22.4] | −0.2 | 10.1 / 9.9 | 1.26 / 1.58 |
| Cerebellar WM | 21.9 [21.5, 22.3] | 21.7 [21.3, 22.0] | −0.3 | 10.0 / 9.8 | 2.45 / 2.81 |
| Brainstem | 19.6 [18.5, 20.2] | 19.3 [18.3, 20.0] | −0.3 | 10.0 / 9.8 | 2.89 / 3.17 |

- **k_io changes by ≤ 1 s⁻¹ in every region.** The fit absorbs the GPD error with a 0.1–0.3 µm smaller d.
- **The Kärger effective-ADC step remains approximate.** The exact restricted-diffusion physics inside a single
  sphere is not what separates the sphere model's 39 s⁻¹ from MADI's 71 s⁻¹. What remains is the Kärger step with
  its effective ADC, the isolated-sphere vs packed-cell geometry, and the size of the inside fraction (§2).

## Interpretation for the MADI k_io story

- **MADI's offset is a model-class property.** "Restricted cells, no neurites" gives about 20 s⁻¹ with no exchange
  in the data. The analytic sphere model reproduces it to within 1–2 s⁻¹ in WM, cerebellar WM and brainstem. It is
  not a Monte Carlo artefact and would affect any cell-size + exchange model (IMPULSED + exchange, Jiang 2022) on
  these timings. Quoting the k_io offset as "MADI's Monte Carlo restriction" is too narrow: it is the restriction
  that the *definition* of the inside implies.
- **The grey-matter excess has two parts.** The excess above the offset (cortex 71 − 21 ≈ 50 s⁻¹) is about 2× in the
  sphere model (39 − 20 ≈ 19 s⁻¹, itself ≈ 2× NEXI's 10 s⁻¹). The extra factor goes with MADI's large inside
  fraction, v_i ≈ 0.9, which only MADI's packed Monte Carlo geometry can fit.
- **NEXI's rate is model-dependent too.** NEXI's 10 s⁻¹ is the slowest of four defensible readings of the same
  Δ-dependence. Adding a soma makes the data prefer exchange faster than MADI's. Present k_io as an apparent rate,
  together with the model-free S(Δ49)/S(Δ19) (as `../nexi_comparison` recommends). These results add that the 5–7×
  k_io/NEXI factor is mostly the choice of what counts as inside.

## Limitations

- **Approximate exchange model.** Kärger with a Gaussian-phase effective ADC (sphere + exchange) is applied at
  τ_in 23–69 ms against t_diff 16/46 ms, at the edge of its validity (Jiang 2022: τ_in ≫ t_diff). Its fast-exchange
  limit is a population-weighted ADC, not tortuous free diffusion.
- **Model error dominates the residuals.** Region-mean signals average 10³–10⁵ voxels, so the residuals (rms 1–3×10⁻³)
  are model error, not noise. Differences in rms rank model adequacy, not statistical significance.
- **Only two diffusion times** (19, 49 ms), no b < 1500, S0 fixed. SANDIX's t_ex and soma are not identifiable on
  this protocol. NEXI t_ex > 100 ms is poorly determined.
- **SANDIX set-up.** D_s fixed at 3.0, not Olesen's 2.0, and no immobile fraction.
- **No sticks in the sphere model.** It has no neurites (like MADI), so in WM its k_io is a shape-fitting device
  rather than evidence of exchange. The same holds for MADI.
- **Region-mean fits only.** No voxelwise maps.

## Files

| file | content |
|---|---|
| `models.py` | GPD sphere (Murday–Cotts), sphere + Kärger exchange (exact PGSE waveform, overflow-free 2×2 expm, adaptive Magnus steps), narrow-pulse Kärger, SANDIX, solve_ivp reference, Monte Carlo sphere |
| `validate_models.py` → `outputs/validation.md` | limit checks above |
| `fit_regional.py` → `outputs/regional_fits.csv` | all variants, 14 sessions × 9 regions (`sx`, `sx_Din`, `sx_narrow`, `sx_k0`, `sx_madigeom`, `sx_madivi`, `sx_highb`, `smex`, `smex_highb`, `sandix`, `sandix_highb`) |
| `profiles.py` → `outputs/profiles.csv` | cost profiles in k_io / t_ex (4 regions, 9 and 11 shells) |
| `mc_sensitivity.py` → `outputs/mc_sphere_table.npz`, `outputs/regional_fits_mc.csv` | Monte Carlo sphere-signal table (43 radii × 9 shells, plus the GPD values) and `sx_mc` refits |
| `summarize.py` → `outputs/summary.md`, `outputs/summary_medians.csv` | tables T1–T6 (drafted by a subagent, reviewed) |
| `make_figures.py` → `figures/kio_models_paired.png`, `figures/profiles.png` | figures (drafted by a subagent, reviewed) |
| `logs/` | run logs (including the high-b re-prep) |
| `../../../data/subjects/cdmd/derivatives/madi-prep-highb/` | 11-shell shell averages, 14 part-real ses-01 sessions |

Reproduce, from the repo root with `export PYTHONUTF8=1`, in this order:
1. `validate_models.py`
2. `fit_regional.py`
3. `profiles.py`
4. `mc_sensitivity.py`
5. `summarize.py`
6. `make_figures.py`

The scripts refuse to overwrite their outputs (`--force` where offered). Runtime is a few minutes each, plus the Monte Carlo table
(about 6000 s on 7 workers here, with other jobs sharing the CPU).

References:
- Murday & Cotts 1968, J Chem Phys 48:4938.
- Neuman 1974, J Chem Phys 60:4508.
- Kärger 1988, Adv Colloid Interface Sci 23:129.
- Jiang X, Devan SP, Xie J, Gore JC, Xu J. Improving MR cell size imaging by inclusion of transcytolemmal water
  exchange. NMR Biomed 2022;35:e4799, doi:10.1002/nbm.4799.
- Olesen JL, Østergaard L, Shemesh N, Jespersen SN. Diffusion time dependence, power-law scaling, and exchange in
  gray matter. NeuroImage 2022;251:118976, doi:10.1016/j.neuroimage.2022.118976.
- Uhl et al. 2024, Imaging Neuroscience 2:1–19 (NEXI / NEXIdot, human Connectom).
- Springer et al. 2022, NMR Biomed (MADI I/II).
