# New evidence, organized by scientific question

**16 December 2026 · research advice only**

**Evidence labels**

- **[FT]**: full text read in this investigation.
- **[ABS]**: abstract or metadata only. A lead until the full text is read.
- **[CALC]**: a small read-only calculation done here to check a published relationship.

Only findings new to the project, or newly evaluated, are listed. Previously known papers appear only where a new connection changes how they are read.

---

## Second pass: full-text verification (16 December 2026). Supersedes conflicting statements below.

The PI supplied ten full texts. They are now stored as `docs/papers/uploads/<paper_id>.pdf`, which is gitignored; they were moved out of this tracked folder so they are not published. Each claim below was read in the full text.

### S1. Latour et al. 1994 (PNAS 91:1229) [FT]

**Downgraded from "independent-knobs validation" to "small crossed pilot whose geometry control failed".**

- **Design.** Four samples, one per condition:
  - human red cells, swollen at 100 mM and densely packed;
  - bovine A: 150 mM, light packing, extracellular fraction φ = 0.19;
  - bovine B: as A plus 1 mM pCMBS for 1 h at 30 °C;
  - bovine C: swollen and densely packed, φ *assumed* to be 0.
- **Acquisition.** 2 T spectrometer, gradients up to 280 G/cm, stimulated echo with bipolar gradient pairs, 23 °C, shortest t = 3 ms.
- **S/V.** The √t regime was **not reached** even in human cells. V/S = 0.72 ± 0.15 µm came from a Padé interpolation with the intercept fixed to cytoplasmic D, against 0.90 ± 0.1 µm by microscopy of lysed ghosts.
- **Permeability** (effective-medium Eq. 2–3 with measured D_int, D_ext and c_int = 0.71), in 10⁻³ cm/s:

  | Sample | κ |
  |---|---|
  | A | 6.3 ± 1.4 |
  | B (pCMBS) | 3.7 ± 1.3, about 40% lower (about 50% expected) |
  | C | 11.0, "too large" |

- **Reference.** Literature only: isolated red cells "typically" 5 × 10⁻³ cm/s.
- **What is new and decisive.** A and C have *identical membranes*, yet the inferred κ differs 1.75-fold. The authors attribute this to the unmeasured φ. They state that κ is "a sensitive function of" φ. **Geometry leaks into long-time permeability unless the extracellular fraction is measured independently.**
- **Also stated by the authors:**
  - the order-t term contains κ, a possible alternative route that they did not attempt;
  - for biological κ < 10⁻² cm/s, φ, not κ, is the main determinant of D_eff.

### S2. Thelwall et al. 2002 (MRM 48:649) [FT]

**Upgraded. This is the best existing crossed-packing data with a literature transport reference.**

- **Design.**
  - Ghosts at 17, 33, 50 and 67% intracellular fraction, n = 3 each;
  - osmolarity series at 225–375 mOsm, five levels, n = 3;
  - 2 mM pCMBS at 33%, n = 2;
  - 750 MHz, diffusion times 7, 10, 15 and 35 ms.
- **Table 1, residence time T_e (ms)** at 67/50/33/17% intracellular fraction:

  | Analysis | 67% | 50% | 33% | 17% | pCMBS (33%) |
  |---|---|---|---|---|---|
  | Biexponential (decay of slow-fraction size) | 22.1 | 21.2 | 20.5 | 23.7 | 44.9 |
  | Two-compartment exchange model | 11.9 | 10.5 | 10.0 | 16.1 | 25 |

- **Reference.** Mean biexponential T_e of 21.9 ± 1.3 ms against literature Mn-doping 17–19 ms for ghosts at 15–20 °C (not the same samples).
- **[CALC] Which rate stays fixed?** Biexponential one-way rate 1/T_e = 42–49 s⁻¹ across a fourfold change in intracellular fraction (0.14–0.55). A constant *two-way* rate would require 1/(f_e·T_e) to stay fixed. That quantity actually runs 49 → 101 s⁻¹. **The data are consistent with a packing-invariant one-way turnover**, as theory predicts (k_out = P·S/V, independent of packing). Caveats: two or three samples per density, and one analysis choice.
- **Method dependence.** Two analyses of identical data differ about twofold in absolute T_e. The exchange-model values vary about 60% non-monotonically with packing. The pCMBS ratio is about 2.1–2.4 under both.
- **No signal tables are published.** The fitted parameters are in Table 1.

### S3. Kuchel, Coy & Stilbs 1997 (MRM 37:637) [FT]

- One donor; qualitative q-space plots at Δ = 20, 60 and 240 ms.
- pCMBS was followed over 26 min. Citing the literature, "ultimately ~7.6-fold reduction in the water-exchange rate".
- Temperature and permeability shift the diffraction minimum to larger q (Barzykin theory). So **q-space size estimates are themselves permeability-dependent.**
- Hematocrit below about 63% is needed for a true diffraction minimum.
- No fitted permeability. **Classification: C/I only.**
- **The contrast between 7.6-fold (complete inhibition, intact cells) and about 1.7–2.4-fold (Latour bovine; Thelwall ghosts) shows that blocker effect size depends on species, preparation and incubation.** The intervention must be verified on the same preparation.

### S4. Shepherd et al. 2009 (MRM 62:26) [FT]

- Rat cortical slices, 17.6 T, two-compartment model with separate intra- and extracellular T2.
- **Formaldehyde and Karnovsky's solution:** k_IE +239% and +244%. Intracellular residence 61 → 18 ms.
- **4% glutaraldehyde:** not significantly different from control.
- n = 11–18 slices per group; three outlier fits excluded.
- Fixation also enlarges apparent restriction size by 30–40% and, per the cited literature, shrinks extracellular space from 20% to 5%. **Fixation changes permeability and geometry together.**
- **Consequence for fixed-cord DEXSY:** the fixative matters. Its identity for the Williamson cords was **not verified here**. The concurrent feasibility audit found Triton-delipidated cords, a membrane-removal control.

### S5. Sen 2004, Concepts Magn Reson A 23A:1 [FT tutorial; Sen 2003 itself still missing]

- Restates the 2003 short-time formula. Its permeability coefficient is **garbled in the extracted text**, so the exact form is still unverified.
- The claim that κ is "deducible" from erythrocyte data cites Latour 1994 and Thelwall 2002. **Neither fitted an order-t term.** The claim is a projection, not a demonstration.

### S6. Grebenkov 2014 I and II (JMR 248:153; 248:164) [FT]

- **Part I.** Under the narrow-pulse approximation, one-dimensional barriers give an exact PGSE formula. At low permeability the barrier signal grows linearly in √(DΔ) and yields the **inter-barrier distance**. Adaptively scaling g with Δ at fixed b enhances the barrier contribution.
- **Part II.** In the localization regime the governing ratio is the permeation length D/κ against the gradient length (D/γg)^{1/3}.
- **[CALC] For the 15.3 T/m static gradient:**

  | Quantity | Value |
  |---|---|
  | Gradient length ℓ_g | 0.63–0.79 µm (D = 1–2 µm²/ms) |
  | Permeation length, κ = 10⁻⁶–10⁻⁵ m/s | 100–2000 µm |
  | ℓ_g·κ/D | 0.0004–0.006 (0.02–0.03 even at κ = 5 × 10⁻⁵) |

  **Biological permeability is a sub-percent perturbation in that regime.** Static-gradient localization reports geometry, not transport.

### S7. Kienker 1989 (Proc R Soc B 236:269) and Bruno et al. 2005 (PNAS 102:6326) [FT]

- **Verified bounds.**
  - Steady-state single-channel data carry at most 2·N_o·N_c free parameters (Fredkin et al.).
  - The bound improves to 2R(N_o + N_c − R) for interconductance rank R (Bruno).
  - All rank-1 topologies with given state counts are steady-state equivalent.
- Kienker: when rates have a model-specified dependence on a controlled variable, the equivalence class shrinks, "but a model is not always uniquely determined". Voltage steps (non-stationary data) can distinguish some models that are equivalent at steady state. Equivalent forms may require negative rates.
- **Transfer caveat (strengthens the conclusion).** These bounds are for single-molecule dwell-time records. Ensemble MR signals are coarser, so MR identifiability can only be worse.

### S8. Anand & Hirasaki 2007 (Petrophysics 48:289) [FT]

- A single coupling parameter governs whether diffusively coupled micro- and macropores relax as **one or two populations**. It is the relaxation rate of the micropore against the rate of diffusional mixing between pore types.
- **Experimental demonstration in the same chlorite-coated sandstone:** bimodal T2 with water, unimodal with hexane (lower relaxivity, higher diffusivity).
- **Transfer.** Apparent multiplicity of recovery or relaxation modes is a joint property of geometry and probe dynamics. **Changing the probe at fixed geometry tests whether a second mode is geometric.** Candidate probes: intracellular paramagnetic doping, temperature, a different diffusing molecule.

---

## Q1. Can diffusion MR separate membrane permeability from surface area, even in principle?

### 1a. Exact short-time asymptotics put area and permeability at different orders in time

**Sen PN (2003)**, *J Chem Phys*. [doi:10.1063/1.1611477](https://doi.org/10.1063/1.1611477). [ABS; paywalled]

- **Primary evidence.** For a pack of cells with locally smooth membranes, the exact short-time expansion of the time-dependent diffusion coefficient has a √t term set only by the surface-to-volume ratio S/V.
- Permeability κ enters at **order t**, as κ·S/V times a coefficient that depends on the inside and outside diffusivities.
- Mean curvature and surface relaxivity also enter at order t.
- The abstract states that erythrocyte NMR data show the permeability term is significant on measurable time scales, so κ is deducible.

**Laun FB, Demberg K, Nagel AM, Uder M (2017)**, *Front Phys* 5:56. [doi:10.3389/fphy.2017.00056](https://doi.org/10.3389/fphy.2017.00056). [FT; stored locally]

- Oscillating cosine gradients are **blind to the t-term**. They give S/V without bias from permeability or curvature.
- The authors state that "the membrane permeability … cannot be estimated using the t-term" with oscillating gradients.

**What is new to the project.** The local corpus held Mitra 1993 and Latour 1993, which treat impermeable pores and surface relaxivity. Neither the permeability term nor the result that oscillating gradients cannot see it had been recorded.

**Consequence.**

- **κ·S/V is the outward turnover k_out** of a uniformly hydrated cell (κ·A/V_i, the briefing's definition).
- **Turnover appears directly as a short-time coefficient**, and the √t coefficient gives S/V. In a system of known shape, permeability and area are therefore separately identifiable. This is the general answer to "can permeability be separated from area?".
- **The confound is curvature at the same order.**

[CALC] An illustrative order-of-magnitude:

| Assumption | Value |
|---|---|
| Sphere radius | 5 µm, so S/V = 0.6 µm⁻¹ |
| D_i | 2 µm²/ms |
| Diffusion time t | 2 ms |

| Term | Relative size in D(t)/D₀ |
|---|---|
| √t (surface-to-volume) | about 0.30 |
| Curvature | about 0.08 |
| Turnover, for k_out = 20 s⁻¹ | about 0.01 (order-one coefficient unverified until the full text is read) |

The turnover term is roughly eight times smaller than the curvature term. **It is recoverable only where curvature is independently known** (spheres, red cells, capsules) **and D(t) precision is near 1%.** In cortex, with thin, highly curved processes, the t-term is geometry-dominated.

- **Assumptions:** smooth membranes and the short-time regime √(Dt) ≪ cell size. Finite pulse widths smear the orders.
- **Strongest alternative.** The t-term is dominated by unmodelled curvature, edges or relaxivity, so a fitted "κ" absorbs geometry.
- **Most informative use.** A known-shape calibration: does (t-coefficient)/(√t-coefficient) track independently measured Pd across packing and size changes?

### 1b. Packed red cells: a published, independent-knobs test of this idea

**Latour LL, Svoboda K, Mitra PP, Sotak CH (1994)**, *PNAS* 91:1229. [doi:10.1073/pnas.91.4.1229](https://doi.org/10.1073/pnas.91.4.1229), PMC43130. [ABS; full text blocked by a bot interstitial]

- The authors state that in packed erythrocytes, "cell size, membrane permeability, and extracellular volume fraction can be varied independently".
- **Measured:** PGSE D(t).
- **S/V from the short-time slope:** about (0.72 µm)⁻¹.
- **Permeability:** estimated from the long-time D_eff with an effective-medium formula, "in good agreement with measurements on isolated cells".

**Why it matters.** This is a pre-existing physical test of the chain the project wants:

- S/V from short times;
- permeability from long-time tortuosity at known packing;
- comparison with an independent reference.

The previous search did not find it. It stated that no crossed permeability × geometry system with an independent reference existed.

**Unknown until the full text is read:**

- whether all three knobs were actually varied in this paper;
- the Δ range;
- which isolated-cell Pd was the reference (most likely Mn-doping NMR).

**Supporting red-cell literature** (all [ABS]):

- **Kuchel 1997** (*MRM* 37:637): q-space diffraction yields cell diameter and spacing; pCMBS inhibition alters the q-plots predictably, and its kinetics were measured.
- **Torres 1998:** q-space size and shape correlated with electron micrographs.
- **Andrasko 1976:** PGSE lifetime of 17 ms at 24 °C without a dopant; a sulfhydryl reagent reduced exchange.
- **Mathai 1996** (*JBC* 271:1309): Colton-null (AQP1-deficient) human red cells with near-normal morphology. AQP1 carries about 64% of Pd (by PFG NMR) and more than 85% of Pf (by light scattering).
- **Benga 1989–2010:** Mn-doping Pd for red cells of about 30 species, plus pCMBS effects.
- **Anderson 2000:** ADC against cell volume fraction, varied by osmolarity and by packing, in glial cells and red cells.
- **Thelwall 2002:** ghost model with density, size, composition and pCMBS permeability as independent knobs. **No independent Pd reference is reported in the abstract.**

**Assessment.** Red cells are an existing platform with all three independent knobs:

| Knob | How it is set |
|---|---|
| Packing | Haematocrit |
| Size | Osmolality |
| Permeability | pCMBS dose; Colton-null; species |

They also have a transport reference independent of diffusion encoding (Mn-doping relaxation NMR, THO tracer) and a geometry reference (cell counter, microscopy, electron microscopy, q-space).

**Limitations:**

- discoid shape and alignment in the magnet;
- fast exchange (τ about 10–20 ms);
- haemoglobin susceptibility;
- not neural.

- **Classification:** A/B/C/D (direct physical calibration of the short-time/effective-medium chain).
- **Strongest alternative.** Agreement in red cells is a property of a convex, smooth, fast-exchanging cell and will not transfer to branched neural geometry.

### 1c. Size scaling separates permeability-limited from diffusion-limited exchange (standard result, not re-verified here)

**Kärger zeolite tracer-exchange theory** (Kärger & Ruthven textbook). For a sphere, the intracrystalline mean lifetime is

τ = R/(3P) + R²/(15D).

Varying size at fixed membrane chemistry therefore separates surface resistance from internal diffusion.

**Tzoulaki 2009** (*Angew Chem Int Ed*, doi:10.1002/anie.200804785) and **Hibbe 2011** [ABS] show the practical lesson in zeolites and MOFs. Interference and IR **micro-imaging of transient intracrystalline profiles** was needed to measure surface permeability. Uptake and PFG data alone confound it with internal diffusion.

**Transfer.**

- The non-diffusion single-cell reference should be **spatially resolved**: CARS or SRS D2O profiles, as in Ibata and Potma (near-membrane slow layer), already known to the project.
- Varying cell size at fixed membrane is a cheap internal check.
- For Obata's CHO cells (R about 6–7 µm, D_i about 1 µm²/ms), R²/(15D) is about 3 ms against τ of 60–150 ms. Exchange there is permeability-limited. For thin neural processes the diffusion term is negligible.

---

## Q2. What is exactly true about occupancy recovery and turnover, regardless of geometry?

**Heat-content asymptotics with transmission conditions.** Gilkey & Kirsten 2003, *J Lond Math Soc*, [doi:10.1112/s0024610703004526](https://doi.org/10.1112/s0024610703004526) [FT, general theory].

The leading-order statement is derived here [CALC]. Label all water inside a cell at t = 0 (ideal tracer labelling). The fraction still inside obeys:

Q(t)/V = 1 − (κS/V)·t·[1 − (8/(3√π))·κ√(t/D) + …]

for a locally flat membrane with equal diffusivities on both sides.

- The **initial slope equals turnover k_out exactly**, for any geometry.
- The first correction grows as κ√(t/D).
- Numerically (planar interface, D = 1 µm²/ms), the exact-to-linear ratio of label lost is:

| κ (µm/ms) | 20 ms | 50 ms |
|---|---|---|
| 0.01 | 0.94 | 0.90 |
| 0.05 | 0.74 | 0.64 |

**Consequence.**

- **Turnover is an early-time property of an ideal labelling experiment.** A finite window that starts late cannot bound it without a model of depletion near the membrane.
- **This is a mathematical reason to prefer turnover over permeability as the definitional target.** It needs no area, and it is what an ideal tracer measures first.
- **Diffusion filters are not ideal indicators.** They label by mobility. The initial AXR slope equals k_out only to the extent that the filtered state equals the "inside" indicator.

---

## Q3. What does any reversible system, sealed or permeable, impose on exchange data?

### 3a. Symmetry and positivity from detailed balance

**Blümich, Parziale & Augustine 2023**, *Magn Reson* 4:217, [doi:10.5194/mr-4-217-2023](https://doi.org/10.5194/mr-4-217-2023). [FT abstract, stored locally]

- At thermodynamic equilibrium, **multi-site exchange maps must be symmetric** (detailed balance).
- Experimentally reported asymmetries in three-site REXSY are argued to be undetectable at equilibrium. In their Monte Carlo models, up to 1% of molecules circulate between pools, yet the maps stay symmetric.

**Implication for the project** (my synthesis, not the paper's claim):

- Suppose mixing obeys a self-adjoint generator: diffusion with reflecting or permeable walls plus real T1 relaxation.
- Then the matrix of signals S(encoding i, encoding j, t_m) = Σ_n e^{−λ_n t_m}·a_n b_nᵀ.
- With **matched** preparation and detection encodings, it is a positive-semidefinite, completely monotone matrix function of t_m.

The PI briefing's rank-two DEXSY test is a special case of this structure. **Every reversible system passes these tests, sealed geometry included.** A pass therefore cannot favour membrane exchange. Only a failure is informative, and it points to non-stationarity, drift, phase errors, non-matched encodings or non-reversible dynamics. The briefing's own analysis says the same about sealed mixtures, so this supports it.

### 3b. Aggregated-Markov identifiability (ion-channel kinetics)

**Kienker 1989** (*Proc R Soc B*, doi:10.1098/rspb.1989.0024) [ABS]

- Models related by similarity transforms that do not mix observable classes give identical steady-state statistics.
- Steps in an experimentally controlled variable (ligand, voltage) restrict the equivalence class, but not always to one model.

**Bruno, Yang & Pearson 2005** (*PNAS* 102:6326) [ABS]

- A canonical "manifest interconductance rank" form exists.
- **All rank-1 topologies with given numbers of open and closed states make identical steady-state predictions.**

Also relevant:

- **Fredkin & Rice 1986** and **Rydén 1996:** order bounds and phase-type first-passage distributions.
- **Wagner & Timmer 2000:** non-identifiability confounds tests of detailed balance.

**Transfer.**

- Diffusion encoding observes water only through **mobility classes**.
- Internal redistribution in sealed geometry (soma ↔ process) and membrane crossing are both transitions between hidden states that the encoding aggregates.
- From the observed-class statistics, only a canonical form is identifiable. Its **rank** (the number of independent inter-class pathways) is the identifiable structural quantity. Which hidden mechanism realizes it is not.
- What breaks the equivalence is an **intervention with a known parametric effect** on one hidden rate: pCMBS dose on permeability, osmolality on volume, temperature with a known activation energy.

This supplies the theorem the previous search could not find, and it explains why perturbation experiments, not more encodings, are the lever.

- **Assumptions:** Markov hidden states, which coarse-grained diffusion only approximates. Continuous-space diffusion makes the hidden state space infinite.
- **Strongest alternative.** Continuous geometry plus multiple encodings supplies more observation classes than binary channels, so the identifiable rank may be high enough to separate mechanisms in specific geometries.

### 3c. Survivor selection makes hazard and ordering reversals generic

- **Proschan 1963** (*Technometrics* 5:375): a mixture of exponential lifetimes has a **decreasing** pooled failure rate.
- **Vaupel, Manton & Stallard 1979** and **Vaupel & Yashin 1985** (*Am Stat*, doi:10.1080/00031305.1985.10479424): observed hazards of heterogeneous populations **cross over** through selection alone. "Heterogeneity's ruses."

**What is new to the project.** The campaign's finding that escape-rate orderings reverse between 19 and 49 ms without any membrane change (E-WIN, Class 2) is the MRI instance of a classical result. So is the briefing's identity "d/dt of the pooled rate = −variance among survivors".

This **strengthens** the conclusion that first-exit orderings are not stable specimen properties. It also gives a mature literature on what can be identified in frailty models: individual-hazard identifiability needs either repeated events per unit or parametric assumptions.

- **Implication:** report turnover, which is an equilibrium flux ratio and not subject to selection, rather than window-specific survival hazards.

### 3d. The localization regime is a separate window onto permeability

**Grebenkov 2014 I and II** (*J Magn Reson*, doi:10.1016/j.jmr.2014.07.013 and 10.1016/j.jmr.2014.08.016) [ABS]

- At high gradients the signal localizes near barriers.
- Permeability then enters signal decay directly, rather than through exchange between pools.

Relevant to static-gradient (about 15 T/m) data, such as the Williamson series, and to Connectome-class gradients. **Unverified** whether those data are in that regime.

---

## Q4. Which perturbations shift the transport reference itself?

**Shepherd, Thelwall, Stanisz & Blackband 2009**, *MRM* 62:26, [doi:10.1002/mrm.21977](https://doi.org/10.1002/mrm.21977). [ABS]

- 4% formaldehyde immersion fixation of rat cortical slices **increased the fitted transmembrane exchange rate by 239%**.
- It also changed extracellular ADC (+88%), apparent restriction size (+30%), and T1 and T2.
- Fixatives differed among themselves.

Scher 2026 (known) found that fixation shortens τ_i in yeast and optic nerve.

**Consequence.** **Fixed tissue cannot serve as a reference for physiological transmembrane transport.**

- The PI briefing's primary action is a DEXSY echo-prediction test in **fixed** spinal cord. It remains a legitimate test of signal compressibility.
- Its outcome says nothing about live-membrane turnover.
- Fixed versus live may itself be a usable known large perturbation of permeability with partially preserved geometry. The Williamson repository includes live-versus-fixed AXR, an existing contrast worth noting.

---

## Q5. Is there a living cell system with graded, controllable permeability at fixed geometry?

**Mukherjee, Wu, Davis & Shapiro 2016**, *Nat Commun* 7:13891, [doi:10.1038/ncomms13891](https://doi.org/10.1038/ncomms13891). [FT, JATS stored locally]

- **Graded expression.** CHO cells with doxycycline-inducible AQP1 (0.01–1 µg/ml) gave **graded** expression, confirmed by western blot and IRES-GFP. ADC rose 54–187%.
- **Other cell lines:** U87 and Neuro2a; AQP4 gave a smaller effect (+44%).
- **Mixtures.** Populations with **known fractions** of AQP1 cells (from 10%) produced graded contrast.
- **Simulation.** Monte Carlo of an FCC sphere pellet assumed permeabilities of 0.14 and 0.039 µm/ms from the literature.
- **No independent permeability assay was run in this paper. Data are on request.**

**Follow-ups** [ABS]:

- **Chacko 2024** (*JMR* 365:107743): many water channels and trafficking variants, giving a **panel of permeabilities**.
- **Miller 2024:** no change in morphology or viability across cell types (a claim of geometry control).
- **Huang 2024:** Aqp1 switches a T1 contrast with internalized Gd between exchange-limited and fast-exchange regimes. This is a **relaxation-based, diffusion-independent** readout of the same permeability change.

**Why it matters.**

- This is the only system found with **dose-graded permeability** and **known mixture fractions of permeable and impermeable cells** in one cell line.
- The known fractions directly test whether diffusion MR can distinguish a rate *distribution* (a mixture) from a uniform intermediate rate. That is the project's heterogeneity question, with physical ground truth on the mixing fraction.
- Pairing it with stopped-flow or calcein Pf and CARS or SRS Pd would supply the missing reference.

- **Classification:** B/H.
- **Strongest alternative.** AQP1 overexpression changes cell volume or water content subtly. "No morphology change" was assessed by viability and imaging, not by MR-relevant S/V.

---

## Q6. Same-specimen multi-contrast measurements

**Stanisz, Li, Wright & Henkelman 1998** and **Li, Stanisz & Henkelman 1998** (*MRM*, doi:10.1002/mrm.1910390209 and 10.1002/mrm.1910400112) [ABS]

- Human blood was titrated with gadolinium.
- Joint CPMG T2 and PGSE multi-echo data were fitted with a three-pool model (red cells, plasma, macromolecules).
- The hybrid diffusion–relaxation experiment gave better-determined parameters than either alone.

**This is a template** for checking whether apparent recovery multiplicity can be explained by relaxation-weighted compartments. It is not a validation, because both contrasts share the same fitted model.

**Pfeuffer 1998** (BBA 1448:27; *NMR Biomed* 11:19) [ABS]

- Oocytes and glial cells studied by DW NMR plus a photometric swelling assay (Pf), with HgCl2 inhibition and antisense knockdown.
- Perfused, gel-immobilized glioma cells were measured over Δ = 6–2000 ms.
- The intracellular exchange time was about 50 ms, rising from 51 to 75 ms after chronic hypertonic culture. This is **a volume perturbation that changes the fitted exchange time**.

---

## Previously known items whose reading changes

| Item | Change |
|---|---|
| Thelwall 2002 (prior top unread paper) | Abstract confirms independent knobs (density, size, swelling/shrinkage, pCMBS) but **no independent permeability reference**. It stays B. Latour 1994 is the stronger red-cell paper. |
| Williamson fixed-cord DEXSY (PI briefing primary) | Shepherd 2009 shows fixation raises fitted exchange by 239%, and Q3a shows any reversible system passes a rank or positivity test. It remains a cheap signal-adequacy check; its transport relevance falls. |
| Project result "pooled escape rate falls as survivors select" | Classical result (Proschan 1963; Vaupel & Yashin 1985). Cite as prior art; novelty lies only in the MRI-window application. |
| Prior "no non-identifiability theorem" | Partly answered by aggregated-Markov theory (Q3b), as an analogy that still needs a continuous-space statement. |
