# Dataset and experimental-system opportunities

**16 December 2026 · ranked by scientific value within each access class · research advice only**

**Classification of strongest defensible use**

- **A.** Physical calibration.
- **B.** Controlled mechanistic discrimination.
- **C.** Structural constraint.
- **D.** Forward-model validation.
- **E.** Out-of-sample prediction.
- **F.** Nuisance characterization.
- **G.** Mathematical result.
- **H.** Platform or collaboration.
- **I.** Background.

**Bottom line.** This investigation found **no new public dataset** that pairs diffusion-MR exchange signals with an independent transport reference on the same specimen. Generic repository searches returned nothing relevant (Zenodo, Figshare, plus one Figshare manifest check). This agrees with the previous search. What changed is the set of **published aggregate measurements** and **collaboration-ready systems**: the red-cell literature and the engineered-AQP1 cell lines.

## 1. Immediately usable public data

| Rank | Data | Use | Verified | Change from previous assessment |
|---|---|---|---|---|
| 1 | **Williamson/Basser fixed and live spinal-cord DEXSY series** (eLife 2019 source `.mat` files; PNAS Nexus 2023 GitHub, 5.1 MB) | F/E: signal-compressibility test. **Live versus fixed AXR is an existing large permeability perturbation with partly preserved geometry.** | File-level audit running concurrently in `analysis/2026-12-16_williamson_dexsy_feasibility/`. Not duplicated here. | **Downgraded for transport inference.** Fixation raises fitted exchange by 239% in cortical slices (Shepherd 2009). A rank or positivity pass holds for any reversible system, so only failures are informative. Still the cheapest real-tissue signal test. |

No other public data qualified.

## 2. Publicly listed, internally unverified

| Data | Note |
|---|---|
| Mendeley rv3jmhb7wz (Williamson 2025) | Unchanged from the previous search; root listing empty |
| Chacko 2026 MAPPER protocol (Bio-protocol) | Protocol paper for the AQP1 sensor platform. Whether raw MRI data accompany it was not checked. Low priority. |

## 3. Available through application

None found.

## 4. Potentially obtainable through correspondence (the PI would decide; agents may not contact)

| Rank | Source | What to ask for | Use | Why ranked |
|---|---|---|---|---|
| 1 | **Mukherjee laboratory (UC Santa Barbara)**: Mukherjee 2016, Chacko 2024 | Doxycycline dose series (0.01–1 µg/ml) and mixed-population (10–100% AQP1) DWI signals at both Δ_eff (18 ms and >100 ms); cell-size data; channel-variant panel | B/H: **known mixture fractions** test rate-distribution versus uniform-rate identifiability; graded permeability at fixed cell line | Only system with graded permeability and known mixtures. No independent Pd, so pair with a new Pf/Pd assay. |
| 2 | **Obata/Kershaw (QST Chiba)** | 14 b × 3 Δ signals and CARS traces | A (rank only) / D | Unchanged; remains the only same-cell-type diffusion-versus-optical comparison |
| 3 | **Kuchel-lineage red-cell q-space data** (Sydney) | q-space curves with and without pCMBS, with haematocrit and cell counts | B/C/D | Shape and spacing are independently checkable by EM (Torres 1998). Decades-old data may be lost. |
| 4 | Latour/Sotak packed-red-cell D(t) (1994) | D(t) curves for the four samples | D | Historic; Table 1 already gives the long-time values. Figs. 3–4 could be digitized for D(t). |

## 5. Published aggregate measurements

> **Second pass (full texts read).**
> - **Thelwall 2002 Table 1** is now rank 1. It is the best existing crossed-packing table: 4 densities × 3 samples plus pCMBS, two analyses, and literature Mn-doping agreement.
> - **Latour 1994** drops to rank 2. It has one sample per condition, its same-membrane control gave a 1.75-fold different κ because φ was assumed, and its √t regime was not reached.
> - Both tables are fully specified enough to forward-simulate: geometry, fractions and diffusivities are given.

| Rank (2nd pass) | Measurements | Use |
|---|---|---|
| 1 | **Thelwall 2002 Table 1**: f_intra, D_extra, D_intra, apparent diameter and T_e (biexponential and exchange model) at 17/33/50/67% density, plus pCMBS; Δ = 7–35 ms | **D/A.** Forward-prediction test of packing invariance and of method dependence |
| 2 | **Latour 1994 Table 1**: D_eff, cell spacing a, φ, c_int and D_int for samples A, B and C, plus human S/V | D. Tests the effective-medium chain and the φ-sensitivity of permeability |
| 3 | **Shepherd 2009**: fixed versus viable slices, by fixative, n = 11–18 | F. Fixation effect sizes |

The original ranking follows for provenance.

### 5 (first pass). Published aggregate measurements (usable from papers once the full texts are obtained)

| Rank | Measurements | Quantity | Use |
|---|---|---|---|
| 1 | **Latour 1994**: D(t) in packed red cells, S/V ≈ (0.72 µm)⁻¹, effective-medium permeability against an isolated-cell reference | S/V, κ, D∞ versus packing | **A/D.** The only published test found of the full short-time S/V → long-time permeability chain against an independent reference. Read first. |
| 2 | **Sen 2003**: erythrocyte NMR data reanalysed with exact short-time asymptotics | κ·S/V (t-term), S/V (√t-term) | G/A: establishes that the permeability term is measurable in red cells |
| 3 | **Benga species series** (Mn-doping Pd for about 30 species, with pCMBS and activation energies) plus Mathai 1996 (Colton-null Pd and Pf) | Independent Pd and Pf, by relaxation-doping and light scattering, across natural size and permeability variation | A-reference for any future red-cell MR experiment; Pf/Pd ratio as an aquaporin signature |
| 4 | **Shepherd 2009**: fixed versus unfixed cortical slices | Exchange rate, ADC_ex, restriction size, T1, T2 by fixative | F: size of the fixation nuisance |
| 5 | **Anderson 2000**: ADC against volume fraction, varied by osmolarity and by packing, in glial and red cells | Geometry-only ADC response | D/F: a geometry-only control curve for the packing story |
| 6 | **Pfeuffer 1998**: perfused glioma cells, Δ = 6–2000 ms; glia and oocytes with a swelling Pf assay | Exchange time 51 → 75 ms after a hypertonic shift | B (weak): volume perturbation changes fitted exchange |
| 7 | **Stanisz/Li 1998 blood**: gadolinium titration with joint T2 and diffusion | Three-pool parameters | F: multi-contrast same-specimen template |

## 6. Experimental systems requiring collaboration

| Rank | System | Independent knobs | Independent references | Strengths | Weaknesses |
|---|---|---|---|---|---|
| 1 | **Red-cell suspensions and packs** | Haematocrit (packing); osmolality (size); pCMBS dose (graded permeability); species; Colton-null (rare donors) | Mn-doping NMR Pd (relaxation, no diffusion encoding); THO tracer; light-scattering Pf; cell counter and microscopy volume; EM shape | Cheap, fast, long reference literature, convex smooth shape (short-time theory applies). The only system with a published S/V and permeability chain (Latour). | Discoid and aligning in the field; fast exchange (10–20 ms); haemoglobin susceptibility (use CO-Hb or ghosts); human blood needs ethics approval (animal blood avoids this) |
| 2 | **AQP1-inducible cell lines** (Mukherjee) | Doxycycline dose; mixture fraction; channel-variant panel | None in published work. Add stopped-flow or calcein Pf, CARS or SRS Pd and quantitative phase volume (Boss 2013; Llinares 2020 already used QPI on CHO) | Graded permeability, known mixtures, same lab already images them | Pellet geometry not characterized for MR; no Pd yet |
| 3 | Polyelectrolyte multilayer capsules (Qiao 2005 DEXSY; Antipov 2004) | Shell layer count sets permeability; template sets size | Fluorescence permeability assays exist for solutes | Synthetic, known spherical geometry, tunable | Water permeability likely too high to resolve; published DEXSY used dextran, not water |
| 4 | Ghost suspensions (Thelwall 2002) | Density, size, composition, pCMBS | None reported | As red cells, with controllable interior composition | No reference in the paper |

## 7. Scientifically inadequate or lower-value candidates

| Candidate | Reason |
|---|---|
| Urushihata 2021 Figshare supplement (10.6084/m9.figshare.16755799) | A single 0.3 MB `.docx` model figure; no signals |
| Generic Zenodo/Figshare hits for FEXI, DEXSY, aquaporin or erythrocyte | Unrelated clinical or materials datasets |
| Digital holographic and quantitative phase microscopy papers (Boss 2013, Jourdain 2011, Llinares 2020) | Valuable optical volume and Pf references, but no MR on the same cells |
| SRS/CARS brain-slice D2O (Shinotsuka; known) | Unchanged: penetration-limited, not transmembrane |

## Changes relative to the previous inventory

1. **New top published-aggregate item:** Latour 1994. The previous inventory's tier-A slot held only Obata (rank agreement, one pellet).
2. **New collaboration system ranked above CHO ±AQP4 / Pichia ±hAQP1:** red cells, because independent Pd references already exist for them, and they exist across natural size and permeability variation.
3. **Mukherjee AQP1 lines** move from an unsearched gap to the second-ranked collaboration system, because of the known-mixture experiment.
4. **The Williamson series is downgraded for transport inference** (fixation; reversibility argument). It is unchanged as a signal-adequacy test.
5. **Thelwall 2002** stays B. The abstract confirms knobs but no reference.
