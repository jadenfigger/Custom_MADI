# MADI lab meeting — 20 November 2026

Suggested message: **Combining diffusion times identifies the closed-cell model's geometry more tightly. It does not by itself establish that the fitted geometry or exchange is a tissue property.**

## 1. Introduce Connectome 2.0

| Acquisition | Connectome 2.0, ds006181 sub-01 | CDMD, sub-002 ses-01 |
|---|---|---|
| Scanner | 3 T Siemens MAGNETOM Connectom.X | MGH-USC 3 T MAGNETOM CONNECTOM |
| Hardware gradient / slew capability | 500 mT/m / 600 T/m/s | 300 mT/m / 200 T/m/s |
| Nominal acquired resolution | 2 mm isotropic | 2 mm isotropic |
| Pulse width δ | 6 ms | 8 ms |
| Pulse separation Δ | 13 / 30 ms | 19 / 49 ms |
| Conventional effective time Δ−δ/3 | 11 / 28 ms | 16.33 / 46.33 ms |
| TE / TR | 53 ms / 3.6 s | 77 ms / 3.8 s |
| Angular sampling | 32 directions below b=2400; 64 at/above 2400 | Same |
| Shared DWI series | 800 DWI + 96 b0, including 10 reverse-PE b0 | 800 DWI + 50 b0; five additional reverse-PE b0 acquired separately |
| Acceleration | GRAPPA 2, SMS 2 | GRAPPA 2, SMS 2 |

Both full protocols acquire sixteen nonzero-b shells:

| Block | Complete nominal b-values (s/mm²) | Nine-shell fitting subset |
|---|---|---|
| Short | 50, 350, 800, 1500, 2400, 3450, 4750, 6000 | 1500, 2400, 3450, 4750, 6000 |
| Long | 200, 950, 2300, 4250, 6750, 9850, 13500, 17800 | 2300, 4250, 6750, 9850 |

Say: “These acquisitions reach the same nominal b-values on different clocks. C2 uses both shorter pulses and shorter separations, with a shorter echo time. The experiment below fits five short-block and four long-block shells, not the complete acquired protocol.”

For rectangular pulses, b=(γGδ)²(Δ−δ/3). Effective time is a useful descriptor, not a replacement for δ and Δ in either forward model. Hardware limits are capabilities, not claims about the slew used in these scans. The C2 README's `600 mT/m/s` is a typo; the hardware paper gives 600 T/m/s. The local CDMD real image has header spacing 2.0×2.037×2.037 mm despite nominal acquired 2 mm isotropic; no spatial correction was invented for this meeting.

Preprocessing: CDMD author processing includes gradient-nonlinearity, susceptibility, eddy-current and motion correction; these cortical results use background-phase-corrected real signal. C2 uses the supplied author-preprocessed magnitude image, with rotated b-vectors and snapped b-values (2401 is locally relabelled 2400). The referenced C2 pipeline contains TOPUP/EDDY and gradient-unwarping and optional denoising/unringing, but its exact execution history is absent. Local analysis adds run-wise b0 normalization and a second-moment magnitude-floor correction from a b50 split-half noise estimate. Do not claim that every optional pipeline step was confirmed.

Sources: [CDMD acquisition paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8766594/), [C2 dataset](https://github.com/OpenNeuroDatasets/ds006181), [C2 hardware paper](https://www.nature.com/articles/s41551-025-01457-x); actual local sidecars/headers and detailed paths in [provenance_audit.md](provenance_audit.md).

## 2. Show the parameter maps

Use [madi_map_comparison.pdf](madi_map_comparison.pdf) or [PNG](madi_map_comparison.png). The revised figure follows the edema layout: two subject rows, three parameter columns, grayscale on black, a common physical field of view, and common parameter scales. Explanations are kept here rather than on the image.

Say: “Here are comparable native axial views for CDMD sub-002 and author-preprocessed C2 sub-01. Every parameter uses the same grayscale limits across subjects. C2 has visibly smaller effective cell volumes, greater densities and higher nominal exchange in much of this slice. These are illustrative fitted maps from different people and acquisitions, not a controlled difference in cellular biology.”

The maps are newly fitted slices from existing normalized shell maps, using both timing blocks, the rhoV2x interpolated library, fixed amplitude 1, D0=3 µm²/ms, σm=0.010934 and physical-coordinate prior q. They display posterior means of nominal library labels, not minimum-error entries. Anatomical levels were selected visually; no intersubject registration was performed. Slice masks include white matter and CSF and are not the cortical selections used next. Values above the V and density colour limits saturate, indicated by colourbar extensions. Exact mask, affine, source hashes, clipping counts and numerical checks are in [map_provenance.md](map_provenance.md) and [map_validation.csv](map_validation.csv).

Use uppercase V (pL) for cell volume. Intracellular packing fraction vi is different: vi=10⁻⁶ρV with ρ in cells/µL; numerically vi=ρV if ρ is quoted in millions/µL. Products of posterior means need not equal the posterior mean of packing.

## 3. Cortical marginals and parameter profiles

Both subjects are overlaid in [fig1_cortex.pdf](../prior_free_figures/fig1_cortex.pdf). For a cleaner volume-only view use [06_cell_volume_profile.pdf](../cortical_decay_figures_v2/06_cell_volume_profile.pdf). These use CDMD anatomical cortex (60,786 voxels, real signal) versus C2 signal-selected cortex-like voxels (15,901, corrected magnitude). Each fit is to nine shell-wise voxel medians, not an average of parameter maps and not a likelihood over 60,786 independent observations.

The single-time rows use three shells each: short 2400/4750/6000 and long 2300/4250/6750. The mixed row uses short 2400/6000 plus long 4250. Do not describe the first two rows as fitting all five/four available high-b shells.

Talking points:

- Single-time exchange is nearly unconstrained: both datasets' short and long profile spans cover 0–130 s⁻¹. Marginal locations move even while almost the whole rate domain remains plausible. CDMD rate medians are 45→70; C2 55→80 s⁻¹ (short→long, equal-coordinate prior). This is not evidence that tissue exchange changes between blocks.
- Short-time geometry is more localized than long-time geometry, especially in C2, but remains broad. CDMD V posterior intervals are 0.134–2.097 pL (short) versus 0.071–5.389 (long); C2 0.232–1.209 versus 0.071–3.359. Density behaves similarly. Single minima move along broad ridges, so avoid interpreting them in isolation.
- Geometry and exchange compensate: changing cell size changes restriction; changing nominal exchange changes how strongly that restriction remains in the signal. Size and count also trade off at similar packing. One-dimensional marginals do not identify the full joint ridge; the optional rotated plot makes that distinction visible.
- All nine shells concentrate volume and density. Equal-coordinate posterior 95% log-widths for V are approximately 0.273 decades in **both** datasets; density widths are 0.286 and 0.262. Thus “similar relative precision, displaced location” is accurate for geometry. Exchange is still much broader and support-limited.

| Nine-shell quantity | CDMD sub-002 | C2 sub-01 |
|---|---:|---:|
| Equal-coordinate posterior median V, 95% interval (pL) | 0.754 [0.550, 1.032] | 0.402 [0.294, 0.550] |
| Median ρ, 95% interval (10⁶ cells/µL) | 1.179 [0.896, 1.731] | 2.154 [1.551, 2.835] |
| Median kio, 95% interval (s⁻¹) | 70 [50, 110] | 105 [75, 130] |
| Joint minimum-error V (pL) | 0.8153 | 0.4021 |
| Joint minimum-error kio (s⁻¹) | 85 | 110 |
| Nominal V profile span, Δχ²≤3.84 (pL) | 0.5957–0.9546 | 0.2714–0.5507 |
| kio profile span (s⁻¹) | 50–130 | 75–130 |

The two nominal volume-profile spans do not overlap under these assumptions. This strengthens the claim that these datasets prefer different effective cell volumes; it does not remove participant, scanner, TE, processing or selection confounding.

### Why a profile is “prior-free” and a marginal is not

Write θ for the parameter being displayed and η for the other parameters. With fixed amplitude here,

\[
L(\theta,\eta)\propto\exp[-\chi^2(\theta,\eta)/2],\quad
\chi^2=\sum_j[(y_j-L_j(\theta,\eta))/\sigma_m]^2.
\]

\[
L_{\mathrm{prof}}(\theta)=\max_\eta L(\theta,\eta),\qquad
p(\theta\mid y)\propto\int L(\theta,\eta)\pi(\theta,\eta)\,d\eta.
\]

Say: “The profile asks whether **any** allowed combination at this value fits well. The marginal adds up **how much weighted parameter space** supports that value. Adding requires a measure—a prior—so equal weights are still a prior choice.”

The coloured marginal curves in fig1_cortex use weights L×Δkio: uniform in (kio, logρ, logV) on the allowed library support. They do **not** use the physical-coordinate q prior. The grey reference is q alone; the q-weighted posterior is saved as a check, not the main coloured marginal. The title 'prior-free posteriors' is therefore too broad. Profiles use no q weights but still depend on library support, interpolation, fixed D0 and amplitude, and σm. The plotted relative profile exp[−(χ²prof−χ²min)/2] is scaled to each marginal peak for visual comparison; it is not normalized as a probability distribution. Even unit-area normalization would not turn it into a Bayesian posterior. The 3.84 cutoff is nominal, not demonstrated coverage under model mismatch.

Parameter profiling above is separate from signal-amplitude profiling. In the synthetic experiment's profiled-amplitude arm, each candidate uses a*=clip[(y·L)/(L·L),0.80,1.25]. Archived Bayesian summaries instead integrate amplitude over a uniform prior on that interval; those summaries are not used in the new synthetic figures.

## 4. Alternative-substrate model and results

Say: “We changed the generating tissue model, then asked whether one unchanged tissue can give different MADI estimates solely because its acquisition timing changes.”

For an impermeable stick at angle cosine μ, Sstick(b,μ)=exp(−bDiμ²). Its powder average is

\[
\bar S_{\rm stick}(b)=\int_0^1e^{-bD_i\mu^2}\,d\mu
=\frac{\sqrt\pi}{2\sqrt{bD_i}}\operatorname{erf}(\sqrt{bD_i}),
\]

with limit 1 at b=0. The non-exchanging mixture is

\[
\bar S(b)=f\bar S_{\rm stick}(b)+(1-f)e^{-bD_e}.
\]

At fixed b this non-exchanging signal has no timing dependence under these Gaussian along-stick/extracellular assumptions. There is no finite closed soma. Use b in ms/µm² (divide s/mm² by 1000) with D in µm²/ms.

For finite exchange the actual generating code solves, at each orientation,

\[
\frac{d\mathbf m}{dt}=\left[
\begin{pmatrix}-r_{ie}&r_{ei}\\r_{ie}&-r_{ei}\end{pmatrix}
-q(t)^2\begin{pmatrix}D_i\mu^2&0\\0&D_e\end{pmatrix}
\right]\mathbf m,\quad \mathbf m(0)=(f,1-f)^T,
\]

\[
r_{ie}=(1-f)/t_{ex},\quad r_{ei}=f/t_{ex},\quad
\bar S=\int_0^1[1,1]\mathbf m(\Delta+\delta;\mu)\,d\mu.
\]

The rectangular-PGSE accumulated wavevector rises linearly over 0..δ, stays at q0 over δ..Δ, then falls linearly to zero over Δ..Δ+δ, with q0²=b/(Δ−δ/3). The repository `nexi_model.py` uses a fourth-order Magnus integration during each pulse and an exact matrix exponential between pulses, with 64 orientation nodes and 16 steps per pulse in this experiment. This is the finite-pulse SMEX calculation; it does not simply substitute an effective diffusion time into narrow-pulse NEXI.

NEXI and SMEX share the exchanging stick/extra-neurite compartment structure; SMEX keeps the finite waveform. Classical SANDI additionally models a restricted soma compartment and assumes negligible intercompartment exchange. This experiment is also distinct from the earlier MADI-cell-plus-stick extension, S=(1−fs)SMADI+fsSstick, which retains MADI geometry and adds a non-exchanging stick contribution. Sources: [NEXI original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10363376/), [finite-pulse NEXI/SMEX discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC12302768/), and repository code.

What stayed fixed: f, Di, De, tex, b-values, initial fractions and noise-free normalized signal scale for each tissue. The 72 tissues comprise f={0.3,0.4,0.5}, Di={1.5,2,2.5}, De={0.6,1} µm²/ms and tex={10,30,70,10⁶} ms. What changed: δ and both Δ values, with the corresponding finite-pulse forward calculation. MADI fitted kio, ρ and V over the matched rhoV2x libraries; D0=3 and support 0.40≤vi≤0.99 stayed fixed. Amplitude was either fixed at one or profiled within 0.80–1.25. The primary figures use the minimum-error entry, not a Bayesian mean. Generating outward rate 1000(1−f)/tex is not the same rate definition as MADI nominal kio.

### Volume ratio: one question, all 72 tissues

Use [figure02_volume_ratio.pdf](figure02_volume_ratio.pdf) or [PNG](figure02_volume_ratio.png).

Every ratio is shorter-window (δ6, Δ13/30) divided by longer-window (δ8, Δ19/49). Median V ratio is 0.577 in both amplitude modes. 62/72 fixed and 71/72 profiled cases fall below 0.65. Three fixed-amplitude cases exceed one; all are fast-exchange, low-De cases. They remain plotted. All values remain visible, including cases that miss the declared pattern. Small K/P/A annotations denote rate bound, near packing bound, or amplitude bound; their definitions belong in these notes, not explanatory text on the figure.

Say: “The volume shift is common across a broad declared grid, including tissue with no finite soma to recover. It is not universal, and amplitude treatment matters in the difficult corner.”

### Nominal exchange ratio: a weaker, amplitude-sensitive pattern

Use [figure03_exchange_ratio.pdf](figure03_exchange_ratio.pdf) or [PNG](figure03_exchange_ratio.png).

Median rate ratio is 1.429 in both modes, but only 39/72 fixed and 45/72 profiled cases exceed 1.3. Focus on tex=10⁶ ms: generating outward rates are only 0.0005–0.0007 s⁻¹, while MADI gives 20–90→35–90 s⁻¹ fixed, or 20–40→30–70 profiled. Rates rise at the shorter window in 16/18 fixed and 18/18 profiled non-exchanging cases. All non-exchanging longer-window rates are **at least** 20, not strictly greater than 20.

Say: “MADI can require substantial nominal exchange even when the generating tissue barely exchanges. Its rate cannot be read as a direct measurement of the generating neurite rate.”

### Representative tissue: good separate fits, poor transfer

Use [figure04_example.pdf](figure04_example.pdf) or [PNG](figure04_example.png). The figure contains only the two signal panels and a concise legend; the numerical estimate table below is for speaking notes. This is tissue 15, f=.30, Di=2, De=1, tex=10⁶ ms. Its signals differ from the exact non-exchanging analytic limit by less than 1.7×10⁻⁶.

| Estimator | V, longer→shorter (pL) | kio, longer→shorter (s⁻¹) |
|---|---|---|
| Minimum error, amplitude fixed | 0.696763→0.401846 | 30→50 |
| Minimum error, amplitude profiled | 0.753684→0.401685 | 28→45 |

The profiled longer-window amplitude hits 1.25; shorter-window amplitude is 1.2065. The simple figure uses **fixed amplitude**. Its separate target score is 6.23 over nine shells; freezing the longer-window entry and amplitude and evaluating at the shorter timing raises that score to 50.13 (excess 43.90). The main visible error is in the short-Δ target block. These are tolerance-scaled squared residuals with σm=.010934, not a calibrated statistical rejection test. Across the grid, excess≥9 occurs in 67/72 fixed and 72/72 profiled cases. Lines join stored shell predictions, not newly simulated continuous curves.

Interpretation: geometry **and diffusivity assumptions** differ between the generator and MADI. Their mismatch is sufficient to generate acquisition-dependent effective parameters, apparent exchange and poor transfer with unchanged tissue. This does not prove the cause of the human shift or isolate finite-pulse restriction as its cause. It does not demonstrate that human cortex lacks somas. The primary simulation omits TE differences; the T2 follow-up reweights compartments before encoding and is approximate for exchanging tissues, not a coupled exchange-relaxation solution. It failed to reproduce the human amplitude asymmetry in its tested settings. CSF gets relatively more weight at **longer** TE, correcting the reversed direction in the older council memo.

## 5. Optional v3 figures — choose at most two

**Figure 5, size versus count:** [FIG3B_rotated_posterior.pdf](../degeneracy_figures/FIG3B_rotated_posterior.pdf). Insert after the cortical curves.

- Horizontal movement, ln(ρ/V), trades fewer large cells against more small cells at similar packing; vertical movement is ln(vi).
- The short/long/mixed/nine-shell size-count SDs are 1.119/2.618/0.634/0.395. Packing SDs are 0.152/0.128/0.121/0.037: adding complementary measurements particularly removes the size-count freedom, with further packing tightening from nine shells.
- This archived figure uses **CDMD corrected-magnitude cortex-like selection and the physical q prior**, unlike the preceding anatomical-real CDMD profile comparison. It is a supporting mechanism illustration, not the same numerical population. Contours are smoothed posterior summaries.

**Figure 11, restriction/exchange compensation:** [v3_03_restriction_offset.png](../explainer_v3/v3_03_restriction_offset.png). Insert immediately before the synthetic experiment.

- At fixed b=4250 and one example geometry, zero exchange predicts S(Δ49)/S(Δ19)=2.014.
- Approximately 50 s⁻¹ is needed just to flatten that example to one; about 62 reaches 0.90. The second geometry requires different rates (about 33 and 41), so this is not a universal correction to subtract from human kio.
- This motivates the non-exchanging-stick control: some fitted exchange may compensate for the assumed restricted geometry. The observed band is an archived CDMD reference, not a new confidence interval for the selected cortical ROI.

## Review and reproducibility

Existing results were preserved. Lower-tier workers implemented the plots and routine provenance check in separate files. Main-model review covered every new script, the generating SMEX implementation, all four final minimal-layout PDF renderings, source identity/units, estimator distinctions and ratio directions. `verify_key_numbers.py` independently checks all 144 paired ratios and all 288 separate/288 frozen-transfer scores, directly re-fits tissue15 from raw NPZ interpolation, and reproduces the two cortical volume profiles. `validate_sources.py` reproduces the archived 24 cortical marginal/profile summaries and checks acquisition counts. `map_cache.npz` stores the plotted slice arrays and fitting signals, with source hashes; exact validation results are in `verified_numbers.json` and `map_validation.csv`.

Reproduce from repository root:

```powershell
python analysis/post_abstract_strategy/lab_meeting_2026-11-20/make_maps.py
python analysis/post_abstract_strategy/lab_meeting_2026-11-20/make_substrate_figures.py
python analysis/post_abstract_strategy/lab_meeting_2026-11-20/verify_key_numbers.py
python analysis/post_abstract_strategy/lab_meeting_2026-11-20/validate_sources.py
```

Use `make_maps.py --refit` if its hashed source inputs change. Numerical audits do not constitute independent validation of the Monte Carlo library, acquisition reconstruction or biological specificity.
