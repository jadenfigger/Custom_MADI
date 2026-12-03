Cohort values: A8 (all 9 shells) Bayes, part-real data, ses-01, mean ± SD across subjects of the regional medians, n = 14 (sub-001..014). Literature sources, evidence tags and DOIs are in `literature_expected_values.md`. MADI II values come from one 54-year-old subject, one slice, as medians with FWHM ranges (Springer et al. 2023, NMR Biomed 36:e4782, Table 2, verified against the PDF). Units: k_io s⁻¹, ρ 10⁶ cells/µL, V pL.

| Region | CDMD A8 k_io | MADI II k_io | CDMD A8 ρ | MADI II ρ | histology ρ (all cells) | CDMD A8 V | MADI II V | CDMD A8 v_i | v_i reference |
|---|---|---|---|---|---|---|---|---|---|
| Cortical GM | 69 ± 5 | 6.6 (3–72) | 1.15 ± 0.05 | 0.11 | 0.04–0.10 (neurons 0.03–0.08) | 0.76 ± 0.02 | 6.0 (0.5–10) | 0.89 ± 0.02 | ≈ 0.8 (MADI II map; 1 − α_ECS ≈ 0.77–0.8) |
| Cerebral WM | 22 ± 1 | 22 (12–42) | 1.20 ± 0.04 | 0.69 | 0.02–0.2 (mostly glia; secondary sources) | 0.52 ± 0.01 | 0.91 (0.5–4) | 0.62 ± 0.02 | 0.63 (MADI II ρ·V) |
| Thalamus | 30 ± 2 | 22 (3–72) | 1.08 ± 0.05 | 0.62 | not verified (human) | 0.62 ± 0.03 | 1.2 (0.5–9) | 0.64 ± 0.02 | 0.74 (MADI II ρ·V) |
| Caudate | 59 ± 10 | 40 (3–96), right only | 1.21 ± 0.09 | printed 0.11, probably 1.1 | not verified (human) | 0.70 ± 0.02 | 0.72 (0.5–9) | 0.86 ± 0.05 | ≈ 0.8 |
| Putamen | 45 ± 6 | 17 (3–72) | 1.17 ± 0.06 | 0.29 | not verified (human) | 0.69 ± 0.03 | 2.6 (0.5–9) | 0.80 ± 0.04 | 0.75 (MADI II ρ·V) |
| Hippocampus | 44 ± 3 | no value | 0.96 ± 0.05 | no value | not verified (human) | 0.76 ± 0.03 | no value | 0.72 ± 0.03 | ≈ 0.8 |
| Cerebellar cortex | 35 ± 2 | no value | 1.38 ± 0.11 | no value | 0.55 (whole cerebellum incl. WM, mass-based) | 0.56 ± 0.03 | no value | 0.77 ± 0.03 | ≈ 0.8 |
| Cerebellar WM | 20 ± 1 | no value | 1.52 ± 0.08 | no value | — | 0.44 ± 0.01 | no value | 0.65 ± 0.03 | — |

**Agreement.**
- Cerebral WM k_io (22 s⁻¹) matches MADI II exactly.
- WM v_i matches the product of the MADI II medians (0.62 against 0.63).
- Caudate V matches (0.70 against 0.72).
- Caudate ρ matches if the printed 0.11 ×10⁶ is a typo for 1.1 ×10⁶, as the internal inconsistency of that row suggests. That is inferred, not confirmed.
- Deep-GM k_io is within the MADI II FWHM ranges, although 1.4–2.6× the medians.

**Disagreement.**
- *Cortical GM* is where the cohort and MADI II disagree, by about 10× in k_io (69 against 6.6 s⁻¹) and ρ (1.15 against 0.11 ×10⁶/µL), and about 8× in V (0.76 against 6.0 pL). The cohort GM ρ is also 11–29× the histological total-cell density. Note that MADI II's own precision test on its cortical GM entry returned k_io 11 (3–15) for an input of 6.6, so the published GM k_io is itself poorly constrained.
- *Tissue range is compressed in the cohort.* A8 ρ is 1.0–1.5 ×10⁶/µL and V 0.4–0.8 pL in every region. MADI II spans ρ 0.11–0.69 and V 0.7–6.0 pL. Histology gives GM < WM cellularity. The cohort gets the GM–WM ordering of ρ right (GM slightly lower) but not its size.
- *Cohort v_i* in GM (0.89) is above the ECS-based ≈ 0.77–0.8. In WM and thalamus (0.62–0.64) it is below.

**What the exchange literature can and cannot be compared with.**
- NEXI cortical t_ex ≈ 42 ms (Uhl et al. 2024; ≈ 15–24 s⁻¹ as a rate) measures neurite↔extra-neurite exchange.
- FEXI AXR, 0.3–1.8 s⁻¹ in WM, is an apparent exchange between ADC-defined pools.
- Relaxation-based whole-cell estimates, about 1–2 s⁻¹ (rat in vivo, cultured cells), measure slower whole-cell membrane exchange.
- None of these is the MADI k_io, so they bracket the plausible range rather than test it. The cohort's 20–70 s⁻¹ sits at the fast end of this collection, next to the NEXI-type neurite exchange.

**Rodent context** (Schlegel et al. 2026, rat, 11.75 T, labelled separately).
- Rat corpus callosum (ρ 1.73, V 0.53 pL, k_io 40 s⁻¹) and thalamus (1.35, 0.67, 44) are close to the cohort's WM and thalamus in ρ and V.
- Rat neocortex (0.40, 3.9 pL, 13 s⁻¹) and striatum (0.41, 3.1 pL, 23 s⁻¹) are not: they are large-cell, low-density, like MADI II's human GM.
- In rat MADI, ρ exceeded the histology of the same animals by about 1.7×.

**Magnitude data** (n = 26) are lower than part-real by 21–35% in GM and deep-GM k_io and 7–18% in v_i. So magnitude-only values must not be pooled with part-real values or compared directly with the literature.

**Possible causes of the cortical GM discrepancy** (unresolved, none tested here):
1. Sensitivity: the CDMD shells, Δ 19/49 ms and b up to 9850 s/mm², may be insensitive to large cells (≈ 6 pL, ≈ 22 µm diameter). Their restriction is weak at these Δ, which pushes the match toward small, dense, fast-exchanging library entries.
2. Model and library misfit: MAP residuals are about 1.6× the noise.
3. Partial volume with CSF and WM in thin cortex, at about 2 mm voxels.
4. Cohort differences: MADI II is one older subject at 3 T with a different protocol.
5. Prior: the wide, heavy-tailed V prior.
