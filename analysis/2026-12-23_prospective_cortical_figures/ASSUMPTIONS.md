# Models, parameters and limits · prospective cortical figures · 2026-12-23

Each input is classed **A** measured in this project, **B** published, **C** physical reasoning, or **D** arbitrary, chosen for illustration.
Values were set before the outcome panels were drawn. The random seed (20261223) was fixed once and never searched. Nothing was fitted to human or animal images.
For papers, *read* means the text was read; *abstract* or *snippet* means only that much was seen. Items marked *snippet* need checking before citation.

## 1. Signal and blur (Figure 4)

**Model.** Each ribbon is a cylinder with one curvature. A voxel is a Gaussian sampling function. Its exact radial weights are the Rice density *r*/*s*² exp(−(*r*²+*r*₀²)/2*s*²) *I*₀(*r r*₀/*s*²). For each Δ the blurred signal is Σ *w S*₀ *E* / Σ *w S*₀ over gray matter, white matter, CSF and the opposing bank. Losses and ratios are taken last. Averaging loss maps instead would give 6.2% rather than 5.4% for visual cortex at 2 mm.

| Input | Value | Class | Basis and consequence |
|---|---|---|---|
| Thickness V1 / S1 / M1 | 1.70 / 1.98 / 2.44 mm | A | C1 label-derived means. Published values are broadly similar for V1 and S1 and larger for M1: calcarine 1.67–2.86 mm, precentral 3.5–4.5 mm (Wagstyl 2020, PMC7159250, read); S1 about 1.5 mm (Balasubramanian 2021, PMC7951328, read) |
| Mid-ribbon radius, form, CSF gap | V1 2.6 mm fundus, 0.9; S1 9 mm crown, 1.6; M1 30 mm fundus, 1.4 | D | One idealized fold per region. Real parcels contain fundi, walls and crowns |
| Sampling width | 1.2 × nominal voxel | C, B | Sinc main lobe. Echo-planar readout loses about 20% resolution (Feizollah and Tardif, arXiv 2207.07778, snippet) |
| Baseline signal gray / white / CSF | 1.0 / 0.70 / 1.5 | C | T2 weighting near 66 ms at 3 T |
| White-matter *E* | 0.253, constant with Δ | A | C1 tissue regression, **another scanner and pulse width** |
| CSF *E* | exp(−7.5) | C | Free water at b = 2,500 s/mm² |
| Gray plateau, time constant | 0.182, 11 ms | A-scaled | Near C2 levels. **The 11 ms constant is not an exchange time** |
| Gray response amplitude A / B / C | 0.0255 / 0.0290 / 0.0265 | A-scaled | Set so S1 and M1 fall near C2 at 2 mm |
| B: unchanging share | V1 0.62, S1 and M1 0.12 | D | Scaled to the measured visual response. The unchanging pool is *given* a gray-like signal level; Figure S4b shows real fibre signal would not have it |
| B: depth profile | Gennari band, deep S1 bands, rising M1 | B, D | Pattern from published myeloarchitecture. **No layer-resolved human myelin volume fraction was found**, so amplitudes are invented |
| C: extra cell-body share | V1 0.040, S1 0.003, M1 0.001 | D | Scaled to the measured visual response |
| C: cell bodies | 5 µm radius, impermeable, *D* = 2.5 µm²/ms | C | Murday–Cotts signal with finite pulses. Peak depth follows a reported soma-signal peak near 55% depth (Lee 2026, PMC13172339, read) |
| Signal-to-noise at b = 0 | 55 per 2 mm voxel, scaled with voxel volume (6.9 at 1 mm, 0.9 at 0.5 mm); 30 directions | B, C | Chan 2025 for 55. The gray bars average every parcel voxel and assume noise without a magnitude floor. **At 0.5 mm this is not achievable with standard magnitude images**, and depth profiles would be noisier than parcel means |
| Extreme envelope | V1 1.4–2.0 mm; blur 0.85–1.5; white signal 0.6–1.0; white-matter change 0–0.0013 | D | Deliberately generous to partial volume |

**Resolution already published.** Lee 2026 acquired 2 mm Connectome 2.0 data and super-resolved it to 1 mm at a single Δ of 13 ms. It does not measure depth-dependent timing at true sub-millimetre resolution.

## 2. Response size and timing (Figures 5, S2, S3)

*E*ᵣ(*t*) = *a*ᵣ + *c*ᵣ *f*(*t*), with *u* = *E*(12) − *E*(27) and *v* = *E*(27) − *E*(45). If *f* is common, *u*ᵣ*v*ₛ − *v*ᵣ*u*ₛ = 0 exactly. This holds for linear signal averages, not for logarithms, and C2 saved medians of log signals. The anchors are therefore approximate.

| Input | Value | Class |
|---|---|---|
| *a* V1 / S1 / M1; *c* | 0.165 / 0.1485 / 0.1665; 0.0050 / 0.0155 / 0.0175 | A-scaled, rounded, not fitted |
| Model B | V1 time constant 22 ms, others 11 ms | D |
| Model C | populations of 4 and 45 ms; slow share V1 0.88, others 0.61 | D, constructed to equal B at three times |
| Visit noise in *E*; person × time; person amplitude | 0.00068; 0.00045; 0.0012 | A-scaled. Simulated scatter is within 20% of C2 |
| Longer echo for 70 ms | noise × 1.34 (T2 85 ms, TE rising with Δ) | C |
| Drift | 1% (S2), 1.5% (5e) | D, below C2's report that the first b = 0 image of a series can be 1–5% high |
| Participants | 7 (as C2), 24, and 8 animals | D, not a power analysis |

**Sources of variation kept separate.** Biological: person amplitude and person × time. Measurement: visit noise. Systematic: drift and the shared 27 ms error. Model uncertainty: A against B against C.

**Algebra checked symbolically.**
- The same-visit determinant is biased only by *time-asymmetric* error covariance between regions. A shared 27 ms error adds variance, not bias. The reconciliation gives that shared error as the reason for the cross-visit form; it is not a sufficient reason. Cross-visit pairing still helps against asymmetric leaks.
- A common additive drift gives *W* = (*c*₁ − *c*₂)[(*f*₁ − *f*₂)*d*₂ − (*f*₂ − *f*₃)*d*₁]. It survives cross-visit averaging. Opposite scan orders cancel it.

## 3. Timing feasibility (Figure S3)

Ideal rectangular pulses: b = γ²*G*²δ²(Δ − δ/3), with Δ ≥ δ + gap. Gap: human 7 ms (A, matches C2 timing), mouse 3 ms (C, estimate).
b = 2,500 s/mm² at Δ = 12 ms and δ = 5 ms needs 368 mT/m. At 80 mT/m the shortest Δ is about 24 ms. A clinical 80 mT/m study used Δ of 28–65 ms with δ = 16.5 ms (Uhl, PMC12319888, read).
**Local scanner gradient specifications are not established and none is assumed. A conventional 3 T gradient of about 80 mT/m cannot reproduce the 12 ms interval at this b-value.**

## 4. Mouse layers (Figure S1)

| Input | Value | Class |
|---|---|---|
| Density: molecular, granular, dentate granule, CA1 | 1.2×10⁵, 4×10⁶, 5.0×10⁵, 3.1×10⁵ per mm³ | B. Keller 2018 (doi 10.3389/fnana.2018.00083, read; its table prints no unit, per mm³ inferred). Molecular layer supported by Dey 2022 (PMC9172288) |
| Density: hilus, radiatum, white matter | 5×10⁴, 3×10⁴, 1×10⁵ | D, estimates |
| Myelin rank | 0 to 4 | B, qualitative staining only (Ozarkar 2025, doi 10.3389/fnana.2025.1535745, read) |
| Thickness: molecular, CA1, radiatum, dentate molecular | 165, 75, 285, 145 µm | B, snippets |
| Thickness: granular, dentate granule, hilus, white matter | 150, 75, 200, 120 µm | D, estimates |
| Response slopes, animal scatter 0.07 | relative units | D |

Fixation is a further confound. Diffusivity falls 2–5× in fixed tissue and the effect on permeability is disputed (arXiv 2209.13371, read). Published in vivo and fixed exchange times conflict across species (abstracts).

## 5. Existing constraints (Figure S4)

All diamonds are class A, from saved C1 and C2 tables.
- **Exchange model.** Two pools, finite pulses, checked against no-exchange, fast-exchange and textbook limits. Neurite fraction 0.2–0.65, *D*ₙ 1.5–3, *D*ₑ 0.5–1.2 µm²/ms (C). Early share is 0.56–0.60 at 13 ms and never above 0.78, against 0.78–0.81 measured. Published human cortical median 13 ± 8 ms (Chan 2025, local copy read). This conclusion also depends on b = 0 handling: after pooling, V1 (0.54) falls within the model's range near 15–20 ms, while S1 and M1 (0.74, 0.76) would need about 1–3 ms.
- **Fibre dilution.** Needs 66% white-matter-like signal in V1 and predicts a 12 ms signal of 0.223, against 0.170 measured. High-b signals suggest only 12–15% more fibre-like signal than S1. That estimate crosses scanners and sits near the noise floor.
- **Cell-body restriction.** 3% extra signal matches level and early change at b = 2,500 but predicts V1/S1 ratios of −2.5 and −4.7 at b = 7,500 and 10,000, against 0.00 and 0.13 measured.
- **Baseline handling.** Pooling b = 0 across series is approximated from parcel medians. Neither treatment is known to be correct.

| Direction atan(*v*/*u*) | V1 | S1 | M1 |
|---|---|---|---|
| b = 2,500, as acquired | 15.9° | 14.7° | 12.3° |
| b = 2,500, b = 0 pooled | 40.1° | 19.7° | 17.5° |
| b = 5,000, as acquired | 8.8° | 21.2° | 23.0° |
| b = 5,000, b = 0 pooled | 15.4° | 24.4° | 26.9° |

For scale, doubling the visual time constant moves it from 15.5° to 29.8°.

## 6. What these figures cannot do

- They do not estimate the probability of any outcome.
- They treat three idealized folds as three cortical areas.
- They omit capillary blood, T2 differences between compartments, partial myelin-water signal, motion, distortion and eddy currents.
- In Figure 4, B and C are scaled to the measured early ratio. Only their behaviour with resolution, and between early and late loss, is a prediction.
- They tested simple mechanisms one at a time. Combinations could match the data, but three times cannot constrain them.

## 7. Boundaries

Only this directory was written. No participant images were opened, no historical study or walker simulation was run, and no shared file was edited. `sensitivity.py` imports the companion figure set's loaders read-only; those read saved tables and derived parcel medians.
The companion set appeared during this work. Region colours were then changed to match it, and Figures 5d and S4e–f were added because its finding on b = 0 handling bears directly on Figure 5.
