# Can MR establish that water transport changed? What a deeper literature search adds

**PI briefing · 16 December 2026 · Research advice only. The existing hold stands. Nothing here authorizes an experiment, data request or change to the decision record.**

## Summary

> **Revised after full-text reading (second pass, 16 December 2026).** The first version of this briefing relied on abstracts for the red-cell papers. The full texts make the red-cell case **smaller but sharper**; the changes are marked below and listed in NEW_EVIDENCE.md, "Second pass".

The earlier search concluded that no experiment had independently varied membrane permeability and cell geometry with a transport reference that does not depend on diffusion encoding. **That remains true in the strict sense** (no single study has a same-specimen reference), **but two red-cell studies come close and supply crossed data the project can use now.**

**Latour and colleagues (1994)** studied four packed red-cell samples, one each:

- the same membranes at two packings;
- one sample with a water-channel blocker added;
- one swollen, densely packed sample.

**Their permeability estimate failed their own geometry control.** Samples with identical membranes gave 6.3 versus 11.0 × 10⁻³ cm/s once packing changed, which the authors attribute to an unmeasured extracellular fraction. The surface-to-volume ratio came from an interpolation, because even 3 ms was too long to reach the true short-time regime.

**Thelwall and colleagues (2002)** varied ghost-cell packing fourfold (17–67%) at fixed membranes, with replicates. Their simpler analysis gave an intracellular residence time that stayed within about ±7% (20.5–23.7 ms) and matched an independent manganese-doping value (17–19 ms). A two-compartment exchange model applied to the *same data* gave 10.0–16.1 ms, about half as large and about 60% more variable. The channel blocker roughly doubled residence time under both analyses.

So the existing evidence says:

- the **ratio** under a graded intervention survives;
- **one-way turnover can be packing-invariant**, as theory requires;
- **absolute values depend twofold on the analysis**;
- **permeability inferred through tortuosity depends on an independently measured volume fraction**.

On theory: the exact short-time expansion of diffusion places surface area and permeability at **different orders in time** (Sen 2003; the tutorial version was read in full, but its permeability coefficient did not survive text extraction). Oscillating-gradient measurements are **blind** to the permeability term (Laun 2017). Neither red-cell study reached the regime where that term could be fitted, so it remains untested in any experiment found.

Four other connections change how the project's internal results should be read:

1. **Every reversible system passes positivity and rank tests.** Detailed balance forces exchange data from any reversible system, sealed or permeable, into a positive, symmetric structure. Passing such a test therefore cannot favour membrane exchange.
2. **Ion-channel kinetics already has the theorem the project was missing.** Observing hidden states only through coarse classes makes many mechanisms exactly equivalent. Only interventions with a known effect on one hidden rate break that equivalence.
3. **Window-dependent reversal of escape-rate ordering is a classical selection effect.** Reliability theory and demography call it "heterogeneity's ruses".
4. **Aldehyde fixation roughly triples fitted exchange rates in cortical slices.**

**My primary recommendation:** make *one-way turnover in a system of known shape* the first physical target.

1. **First, now, a computational step that needs no new data:** forward-predict the published red-cell and ghost tables with the project's simulator. Ask which analyses keep turnover packing-invariant.
2. **Then a crossed red-cell or ghost calibration:** packing × size × graded inhibition, with the extracellular fraction and an independent permeability reference measured on the same preparations.

## 1. What this investigation found that the previous search missed

The previous search covered modern diffusion-exchange methods thoroughly: filter-exchange and two-dimensional exchange spectroscopy, yeast, Chinese hamster ovary cells imaged with optical Raman methods, aquaporin-4 knockouts and the spinal-cord perturbation series. Its blind spots were older cell-suspension work, asymptotic theory, and mathematics and physics outside imaging. I searched there deliberately. About 40 publications are new to the project; 37 are entirely new, 3 were previously named only as unsearched leads. Six matter for strategy.

**The red-cell literature.**

- **Latour and colleagues (PNAS 1994)** [full text] measured the time-dependent diffusion coefficient in four packed red-cell samples, one per condition, with 3 ms as the shortest diffusion time.
  - **Surface-to-volume ratio.** From a Padé interpolation, V/S = 0.72 ± 0.15 µm, against 0.90 ± 0.1 µm by microscopy.
  - **Permeability.** An effective-medium formula gave 6.3 × 10⁻³ cm/s in the reference bovine sample, against typical isolated-cell values near 5 × 10⁻³. With the channel blocker it gave 3.7, about 40% lower, near the expected ~50%.
  - **The geometry control failed.** A densely packed sample with the *same* membranes gave 11.0. The authors note that permeability "is a sensitive function of" the extracellular fraction, which they assumed rather than measured for that sample.
  - **The reference** was literature values, not a measurement on the same cells.
- **Thelwall and colleagues (MRM 2002)** [full text] measured ghost suspensions at 17, 33, 50 and 67% density, three samples each, at diffusion times of 7–35 ms, and two samples with the channel blocker (Table 1).
  - **Biexponential analysis:** residence time 20.5–23.7 ms across densities. The reference for ghosts from manganese-doping relaxation is 17–19 ms (literature, at 15–20 °C).
  - **Two-compartment exchange model, same data:** 10.0–16.1 ms.
  - **Blocker:** 44.9 versus about 21 ms, and 25 versus about 10.5 ms.
  - **Rate check** (done here). The biexponential one-way rate is 42–49 s⁻¹ across a fourfold change in intracellular fraction. A constant two-way rate would instead have required a twofold drift (49 to 101 s⁻¹ by the same arithmetic). **This is the first experimental support found for the briefing's argument that one-way turnover, not the two-way recovery rate, is the packing-invariant quantity.** It rests on two or three samples per density and one analysis choice.
- **Kuchel's group** showed that q-space diffraction of water in red cells yields cell diameter and spacing, checked against electron micrographs, and responds predictably when water channels are blocked with a mercurial.
- **Mathai and colleagues (1996)** characterized red cells from rare donors lacking aquaporin-1. Morphology was nearly normal. Diffusional and osmotic permeabilities were measured by different methods and fell by different proportions.
- **Benga's laboratory** catalogued manganese-doping permeabilities for red cells of about thirty species.

Kuchel's q-space work [full text] is qualitative: one donor, and no fitted permeability. It adds one caution. Higher permeability shifts the diffraction minimum, so q-space "cell size" is itself permeability-contaminated.

**Short-time theory with permeable membranes.**

- **Sen (J Chem Phys 2003)** derived the exact short-time expansion for a pack of smooth cells. The √t term depends only on the surface-to-volume ratio. Permeability enters at order t, as permeability × surface-to-volume ratio.
- **Laun and colleagues (Front Phys 2017)** proved that oscillating gradients cannot see the order-t term. They measure surface-to-volume ratio cleanly but cannot measure permeability from it.

The local corpus contained the impermeable versions of this theory, not these two results.

**Engineered permeability in living cells.**

- **Mukherjee, Shapiro and colleagues (Nat Commun 2016)** induced aquaporin-1 with graded doses of doxycycline. Diffusion-weighted contrast rose 54–187% across doses.
- They also imaged **mixtures containing known fractions** of permeable cells.
- Later papers from the same laboratory extend this to a panel of water channels and trafficking variants. One adds a relaxation-based readout of the same permeability switch, using intracellular gadolinium in fast versus slow exchange.
- **No independent permeability assay was reported**, and the data are available on request.

**Fixation.**

- **Shepherd and colleagues (MRM 2009)** [full text] found that 4% formaldehyde (and Karnovsky's solution) shortened the fitted intracellular residence time in cortical slices from 61 to 18 ms (n = 11–18 slices per group). Extracellular diffusivity, apparent restriction size and relaxation also changed. **4% glutaraldehyde did not change the exchange rate significantly.** The fixative used for a given dataset therefore decides how far it departs from live transport.

**Mathematics and physics outside imaging.**

- Identifiability of aggregated Markov models in ion-channel kinetics.
- Asymmetry tests of detailed balance in relaxation exchange of porous media.
- Heat-content asymptotics for permeable interfaces.
- The reliability and demography results on mixtures and selection.
- Zeolite work showing that surface barriers had to be measured with spatially resolved transient concentration profiles.

## 2. Does an existing experiment provide an independent connection to physical reality?

**Partly, in one simple system.** Red cells and ghosts have an independent transport reference that does not use diffusion encoding:

- manganese-doping relaxation NMR, the historical standard for red-cell diffusional permeability;
- tritiated-water tracer efflux.

They also have independent geometry: haematocrit, cell counting and microscopy volume, and electron microscopy shape.

The full texts show the anchor is **literature-level, not same-specimen**. In both papers the reference values came from other laboratories' isolated-cell measurements.

What they establish:

1. **Direction and approximate size of a channel-blocker effect.** About 40% lower permeability in Latour; about twofold longer residence in Thelwall.
2. **Packing invariance of one-way residence**, under one analysis, across a fourfold change in volume fraction.
3. **Leakage of geometry into permeability.** Latour's long-time estimate leaks when the extracellular fraction is assumed rather than measured.

That is a genuine but modest physical anchor. Its limits are clear:

1. Red cells are smooth, convex and discoid; they align in a magnetic field; and they exchange fast (lifetimes 10–20 ms).
2. The historical references disagree with one another after corrections for dopant, cell clumping and model. One laboratory's values sit about tenfold lower (noted by the previous search).
3. I found **no public data** and no modern red-cell dataset pairing short-time diffusion with a same-blood manganese reference.

For brain tissue, the previous conclusion stands. No non-diffusion, one-way transmembrane residence time is available in intact tissue that the field accepts as a reference.

## 3. Which research directions become stronger or weaker?

**Stronger.**

- **Known-geometry calibration of turnover.** The short-time expansion makes turnover a directly visible coefficient when curvature is known. Red cells, spherical cell lines and synthetic capsules qualify.
- **Interventions with a known, graded effect on one hidden rate**: inhibitor dose, inducible channel expression, known mixture fractions. Aggregated-Markov theory says these, not additional encodings, are what break mechanistic equivalence.
- **Surface-to-volume ratio as a companion observable.** It is robust to permeability at leading order and can be measured with oscillating gradients.
- **A spatially resolved optical reference.** Single-cell Raman imaging of heavy-water exchange is the analogue of zeolite micro-imaging. The zeolite lesson is that uptake data alone confound surface and interior resistance.

**Weaker.**

- **Fixed tissue as evidence about transport.** The two-encoding fixed spinal-cord test proposed in the latest briefing remains a cheap and legitimate test of whether one recovery curve compresses the echoes. Two facts limit what it can say about membranes:
  - fixation strongly perturbs exchange;
  - any reversible system, including a sealed one, satisfies the positivity and symmetry structure underlying the rank test.

  Its informative outcome is failure, which would expose drift, phase or relaxation problems or a non-stationary specimen.
- **Permeability from oscillating gradients.** Ruled out at the order where permeability first appears.
- **Permeability from the high-gradient "localization" regime of static-gradient data.**
  - Grebenkov (2014, full text) shows that the controlling ratio is the gradient length divided by the permeation length D/κ.
  - At 15.3 T/m the gradient length is about 0.6–0.8 µm (my calculation). For biological permeabilities of 10⁻⁶–10⁻⁵ m/s, the permeation length is 100–2000 µm.
  - The ratio is therefore 0.0004–0.006, so permeability perturbs the localized signal by well under 1%.
  - In these data the localization regime reports geometry, not transport.
- **Treating any absolute exchange time as method-independent.** The same ghost data give about 21 or about 11 ms depending on the analysis.
- **Window-specific escape-rate orderings as specimen properties.** These reversals are generic under heterogeneity. They say nothing about individual membranes changing.
- **Internal estimator tournaments on the existing simulation bank.** Already judged low-yield. Nothing found here revives them.

## 4. Is outward turnover still the most defensible long-term target?

**Yes as the definition. No as the near-term measured quantity in tissue.** Three exact results favour turnover over permeability or any fitted two-way rate:

1. **At equilibrium,** outward flux divided by intracellular water is permeability × area / volume, whatever the internal diffusivity.
2. **If water inside a cell is labelled,** the initial rate at which label leaves equals that same turnover, for any shape. A small calculation here quantifies the departure from linear loss for a flat membrane: with permeability 0.01 µm/ms, the label lost by 20 ms is 94% of the linear prediction; at 0.05 µm/ms it is 74%.
3. **Turnover appears directly** as the order-t coefficient of short-time diffusion.

Permeability needs an independent area. Two-way recovery rates depend on the extracellular water fraction, so they change with packing even when membranes do not.

The difficulty is visibility. An order-of-magnitude example:

- a 5 µm sphere at 2 ms diffusion time;
- turnover of 20 s⁻¹ contributes about 1% to the diffusion coefficient;
- curvature contributes about 8% at the same order;
- surface-to-volume ratio contributes about 30%.

In cortex, thin and highly curved processes make the order-t term mostly geometry. So turnover is defensible to *define* and to *bound*. Recovering it as a number requires known geometry or an intervention with a known effect.

## 5. Alternative observables that deserve more attention

| Observable | Why it is defensible | Main caveat |
|---|---|---|
| **Surface-to-volume ratio**, from the √t coefficient | Independent of permeability and curvature at leading order. Oscillating gradients measure it without bias from the t-term. | Requires the short-time regime. Weights surfaces as the signal does, not as histology counts cells. |
| **Turnover in known shapes**, from the t-coefficient | Exact definition; separable from area | Curvature and surface relaxivity confound it unless geometry is known |
| **Response to a known graded intervention** (dose–response slope, sign) | Breaks hidden-state equivalence; robust to model error in absolute values | The intervention can have side effects (volume, relaxation). Monitor them. |
| **Rank of the exchange structure**: the number of independent pathways between mobility classes | The quantity that observed-class data can identify | Does not say whether a pathway is a membrane or a geometric bottleneck |
| **Long-time tortuosity limit** | Effective-medium relations link it to packing and permeability (the red-cell route) | Needs packing known independently |
| **Bounds on turnover** rather than point estimates | Honest under residual rival explanations | Can be wide |

## 6. Mathematical results that should guide the next experiments

1. **Short-time hierarchy** (Mitra; Sen 2003; Laun 2017):
   - √t carries surface-to-volume ratio;
   - t carries turnover plus curvature plus surface relaxivity;
   - oscillating gradients see only the first.

   **Design implication:** turnover from short-time data needs short-duration pulsed gradients, roughly 1% precision on the diffusion coefficient, and known curvature.
2. **Exact initial occupancy slope.** Ideal labelling loses label at a rate equal to turnover at time zero, for any geometry, with corrections growing as permeability × √(time/diffusivity). A finite window that opens late cannot certify early-time turnover without modelling depletion near the membrane.
3. **Reversibility forces structure.** For mixing governed by reversible diffusion with real relaxation, the table of exchange signals across encodings and mixing times is a sum of decaying exponentials with positive, symmetric weights. Diagonal entries are completely monotone in mixing time (with matched encodings). Rank and positivity tests are therefore *necessary* conditions met by sealed and permeable systems alike. Porous-media work uses asymmetry to test detailed balance and cautions that apparent asymmetry usually reflects artefact.
4. **Aggregated-Markov identifiability** (Kienker 1989; Bruno, Yang and Pearson 2005).
   - **The result:** when hidden states are seen only through coarse classes, any two kinetic schemes related by a transformation that does not mix classes are indistinguishable at steady state, and all rank-one topologies give identical predictions. Steps in a variable with a known effect on specific rates restrict, but do not always eliminate, the equivalence.
   - **The MRI translation:** soma-to-process redistribution and membrane crossing are both transitions between hidden states seen through mobility classes. The project's posterior redistribution among geometries is this equivalence at work.
   - **Verified counts in the full texts.** Steady-state data carry at most 2·N_open·N_closed free parameters, sharpened by Bruno and colleagues to 2R(N_open + N_closed − R) for interconductance rank R. Equivalent models may require negative rates, so positivity of physical rates can rescue some identifiability.
   - **The caveat:** it is an analogy from finite-state models. Those bounds apply to *single-molecule* dwell-time records. An MR experiment sees an ensemble average, a strictly smaller observable, so the MR situation can only be worse. The continuous-space version is an open, publishable theoretical question.
5. **Selection in heterogeneous populations** (Proschan 1963; Vaupel and Yashin 1985). A mixture's pooled escape rate falls over time, and the observed hazards of two mixtures can cross with no individual change. The project's finding that escape order reverses between 19 and 49 ms is an instance. The frailty literature's identifiability results apply: individual rates need repeated events per unit or parametric assumptions.
7. **Apparent multiplicity depends on the probe, not only on geometry** (Anand and Hirasaki, Petrophysics 2007, full text).
   - **The criterion:** a single coupling parameter decides whether two connected pore populations relax as one or two. It is the ratio of the relaxation rate of the small pores to the rate of diffusive mixing between pore types.
   - **The demonstration:** the *same* sandstone showed two relaxation populations when saturated with water and one when saturated with hexane. Hexane has lower surface relaxivity and higher diffusivity.
   - **Implication:** changing the probe's relaxation or diffusivity at fixed geometry tests whether an apparent second recovery mode is geometric. In MR the levers are intracellular paramagnetic doping (the "shutter-speed" idea), temperature, or a different molecule (metabolites).
6. **Size scaling** (zeolite tracer exchange). For a sphere, mean residence time = R/(3P) + R²/(15D). Varying size at fixed membrane separates membrane-limited from diffusion-limited exchange. For cultured cells of radius 6–7 µm the diffusion term is about 3 ms against lifetimes of 60–150 ms.

## 7. Strongest opportunity for an immediate computational investigation

**Revised: forward-predict the published red-cell and ghost measurements, then budget precision.** No scanner, no new data, no human data.

The full texts supply concrete tables:

| Source | Variables | Measured values |
|---|---|---|
| Thelwall 2002, Table 1 | Four densities plus blocker; diffusion times 7, 10, 15 and 35 ms | Intracellular fraction, compartment diffusivities, two residence-time estimates |
| Latour 1994, Table 1 | Four samples | Measured cell spacing, extracellular fraction, intracellular water fraction and long-time diffusivity |

The first step is to simulate those preparations with the project's Monte Carlo engine, using literature permeability and measured geometry. Then apply both published analyses and the project's own estimator, and ask three questions:

1. Does the simulation reproduce the published packing series?
2. Does the biexponential residence time stay packing-invariant while the exchange-model time drifts, as observed?
3. Where does the project's outward-rate label fall?

**This is a genuine out-of-sample physical test of the forward model.** It is cheap, and it uses measurements made by others for other reasons. It needs separate authorization because it runs simulations. The precision budget below follows from it.

- **Scientific question.** For realistic pulse widths, gradients and signal-to-noise, in which systems can the order-t coefficient be estimated precisely enough to separate turnover from curvature? Which graded interventions make turnover identifiable where geometry is unknown?
- **Competing hypotheses.**
  - (H1) In smooth convex cells (red-cell discoids, spheres), turnover of 10–100 s⁻¹ is recoverable at achievable precision.
  - (H2) Even there, finite pulse duration and shape uncertainty swamp it, so only interventional contrasts are viable.
- **Work.**
  - Analytical short-time expansions plus existing finite-pulse corrections, checked against already-available simulation outputs where they exist.
  - The occupancy correction derived here.
  - A worked translation of the aggregated-Markov theorem into the mobility-class picture.
- **Expected cost:** 3–6 researcher-weeks after the key full texts are obtained.
- **Falsified (H1 rejected) if** the required precision on the diffusion coefficient is below about 0.3% at gradients up to 1–3 T/m for red-cell geometry. In that case the red-cell experiment should be designed around long-time effective-medium relations and graded inhibition, not the short-time term.
- **Strategic consequence.** It decides whether the physical study below aims at a turnover number or a dose–response contrast.

## 8. Strongest opportunity for a controlled physical validation

**Primary recommendation: a crossed red-cell calibration.**

- **Question.** When packing, cell volume and membrane permeability are changed independently, does an MR-derived turnover, or its interventional slope, follow an independently measured transport reference? Do geometry-only changes leave it unchanged?
- **Competing hypotheses.**
  - (A) Diffusion-derived turnover tracks the reference across all three knobs within reference uncertainty.
  - (B) It tracks permeability changes but also shifts with packing or volume at fixed permeability (geometry leakage).
  - (C) It tracks only rank or sign.
- **Measurements.**
  - **Design:** haematocrit at three levels × osmolality at three levels × inhibitor dose at three levels (graded, not on/off), plus shams. Independent preparations are the replicates.
  - **MR on each preparation:** short-duration pulsed-gradient diffusion across many diffusion times, a filter-exchange measurement and relaxation.
  - **Transport reference on matched aliquots:** manganese-doping relaxation permeability and light-scattering osmotic permeability.
  - **Geometry reference:** cell counter or microscopy volume, haematocrit, and electron microscopy of a subset.
  - **Optional:** a dextran-loaded ghost preparation, to vary internal diffusivity.
- **Existing evidence.** Latour 1994 (S/V and permeability chain), Sen 2003 (red-cell t-term), Kuchel (q-space with inhibition), Benga and Mathai (references), Thelwall (ghost knobs).
- **Expected cost.** Feasibility assessment with a red-cell or biophysics NMR collaborator: 2–4 weeks of correspondence and planning, initiated by the PI. Experiment: months on a small-bore spectrometer with high gradients. Animal blood avoids human-subject approval.
- **Endpoints, revised after full-text reading.**
  - **Primary:** packing and volume invariance of one-way turnover at fixed membranes, which Thelwall's data suggest is attainable.
  - **Secondary:** the dose–response ratio under graded inhibitor, with inhibition completeness verified by the manganese-doping reference on the same preparation. Reported blocker effects range from about 1.7- to 7.6-fold depending on species, dose and incubation, so the intervention must be measured, not assumed.
  - **Not the short-time t-term:** neither study reached that regime, even at 3 ms in human red cells. Measure the extracellular fraction directly, because Latour's permeability error came from assuming it.
- **Falsification.** Hypothesis A fails if, at fixed reference permeability, a change of packing or volume moves the MR turnover estimate by more than the reference uncertainty plus preparation variability, beyond what the measured volume and packing predict.
- **Strategic consequence.**
  - **If A holds:** red cells become the anchor for forward-model calibration, and the next step is a cell line with graded inducible permeability.
  - **If B holds:** the leakage is quantified in the simplest system. That is a decisive argument for interventional rather than absolute claims in tissue.

**Conditional alternative 1: graded aquaporin-1 cell lines, with a reference added.** Use the Mukherjee doxycycline-graded lines and known mixtures, adding an osmotic-permeability assay, quantitative phase volume and, if available, single-cell Raman heavy-water exchange.

- **Unique test:** can MR distinguish a 50:50 mixture of permeable and impermeable cells from a uniform intermediate permeability that matches its mean signal? This is the project's heterogeneity question, with a physically known mixture fraction.
- **Prefer it to red cells if** the precision study says short-time turnover is out of reach and the question becomes one of mixture identifiability.

**Conditional alternative 2: the previously proposed forward prediction of the Obata signals from the optical reference.** Unchanged in value. It is still the only same-cell-type diffusion-versus-optical comparison, but it has one pellet per genotype and no geometry variation.

## 9. Directions unlikely to justify further investment

- **Permeability estimates from oscillating gradients.** Blind at the relevant order.
- **Transport claims from fixed tissue.** Fixation strongly alters exchange.
- **Treating rank, positivity or single-curve compressibility tests as evidence for membrane exchange.** All reversible systems pass.
- **More internal estimator comparisons on the existing simulation bank.**
- **Generic repository searches for exchange datasets.** Two independent searches found nothing; correspondence is the only route.
- **Absolute brain turnover as a near-term deliverable.** Relaxation and diffusion references disagree by orders of magnitude.

## 10. Recommended program

**Next six months.**

1. Done for most items in the second pass. Still outstanding: Sen 2003 (exact coefficient) and Mathai 1996. Then run the forward-prediction test of the published red-cell and ghost tables (Section 7), subject to authorization.
2. Run the precision and identifiability study above, including a short theory note translating aggregated-Markov equivalence and the reversibility constraints into the language of diffusion encoding.
3. In parallel, finish the human reliability paper as planned; nothing here bears on it.
4. If the PI wishes, initiate feasibility conversations with a red-cell NMR laboratory and with the Mukherjee laboratory.
5. The fixed-cord echo test may proceed as a signal-adequacy check, with its result labelled as such.

**Three to five years.** A doctoral program titled roughly *the observability ladder of membrane water transport*:

- **Year 1:** theory and precision budget; red-cell crossed calibration.
- **Years 2–3:** graded-permeability living cells with optical volume and a heavy-water Raman reference; mixture identifiability.
- **Years 3–4:** transfer to tissue slices with an optical volume signal, restricted to interventional contrasts and turnover bounds.
- **Final:** a statement of which transport claims a given in vivo protocol can support, with explicit rival explanations.

**Even if a clean turnover number never transfers to tissue, the program yields:**

- a calibrated forward model;
- a theorem-backed account of what mobility-class data can identify;
- an experimental demonstration of geometry leakage.

## Strongest objection

**Red cells are the wrong system.** They are small, discoid, smooth and fast-exchanging, and success there may say nothing about neural tissue, which is dominated by curvature, has slow and contested permeability, and connects processes. A skeptic would add that short-time turnover estimation needs gradient performance unavailable in people, so the calibration answers a question no human study can use.

**My response:** the first unresolved question is not transfer but whether *any* MR experiment can recover an independently referenced turnover when geometry also changes. The literature contains one published positive indication, in red cells, but has never tested it in a crossed design. If it fails in red cells it will fail in cortex, and the project should then restrict itself to interventional contrasts and bounds. If it succeeds, the failure modes in harder systems become measurable rather than speculative. The precision study comes first precisely so this objection can be tested cheaply before any laboratory work.

## Candid limits of this investigation

- After the second pass, these are read in full: Latour 1994, Thelwall 2002, Kuchel 1997, Shepherd 2009, Grebenkov 2014 I and II, Kienker 1989, Bruno 2005, Anand and Hirasaki 2007, and Sen's 2004 tutorial.
- Still abstract-only:
  - **Sen 2003.** The exact permeability coefficient was garbled in the tutorial's extracted text.
  - **Mathai 1996, Andrasko 1976, Stanisz/Li 1998, Pfeuffer 1998.**
- Sen's statement that red-cell data make permeability "deducible" cites Latour and Thelwall. Neither fitted the order-t term, so the statement is a projection, not a demonstration.
- Petroleum-NMR diffusive coupling and chromatography residence-time theory were reached only superficially.
- The structural-imaging literature was not re-searched beyond the previous inventory.
- "Not found" means not found by about 85 structured queries, not absent.

---

## References and provenance

Evidence labels: [FT] full text read and stored locally; [ABS] abstract or metadata only.

- Latour LL, Svoboda K, Mitra PP, Sotak CH. PNAS 1994;91:1229. doi:10.1073/pnas.91.4.1229 [FT]
- Sen PN. J Chem Phys 2003. doi:10.1063/1.1611477 [ABS]; Sen PN. Concepts Magn Reson A 2004;23A:1. doi:10.1002/cmr.a.20017 [FT tutorial]
- Anand V, Hirasaki GJ. Petrophysics 2007;48:289 [FT]
- Laun FB, Demberg K, Nagel AM, Uder M. Front Phys 2017;5:56. doi:10.3389/fphy.2017.00056 [FT]
- Kuchel PW, Coy A, Stilbs P. MRM 1997;37:637. doi:10.1002/mrm.1910370502 [FT]
- Torres AM et al. Magn Reson Imaging 1998. doi:10.1016/s0730-725x(98)00005-8 [ABS]
- Andrasko J. Biochim Biophys Acta 1976;428:304. doi:10.1016/0304-4165(76)90038-6 [ABS]
- Mathai JC et al. J Biol Chem 1996;271:1309. doi:10.1074/jbc.271.3.1309 [ABS]
- Benga G et al. J Membr Biol 1989. doi:10.1007/bf01871022 [ABS]
- Thelwall PE et al. MRM 2002;48:649. doi:10.1002/mrm.10270 [FT]
- Anderson AW et al. Magn Reson Imaging 2000. doi:10.1016/s0730-725x(00)00147-8 [ABS]
- Stanisz GJ et al. MRM 1998. doi:10.1002/mrm.1910390209; Li JG et al. MRM 1998. doi:10.1002/mrm.1910400112 [ABS]
- Pfeuffer J et al. Biochim Biophys Acta 1998;1448:27. doi:10.1016/s0167-4889(98)00111-6; NMR Biomed 1998;11:19 [ABS]
- Shepherd TM et al. MRM 2009;62:26. doi:10.1002/mrm.21977 [FT]
- Mukherjee A, Wu D, Davis HC, Shapiro MG. Nat Commun 2016;7:13891. doi:10.1038/ncomms13891 [FT]
- Chacko AN et al. J Magn Reson 2024;365:107743. doi:10.1016/j.jmr.2024.107743 [ABS]; Miller ADC et al. J Biol Eng 2024. doi:10.1186/s13036-024-00424-5 [ABS]; Huang Y et al. ChemBioChem 2024. doi:10.1002/cbic.202400087 [ABS]
- Blümich B, Parziale M, Augustine MP. Magn Reson 2023;4:217. doi:10.5194/mr-4-217-2023 [FT]
- Gilkey P, Kirsten K. J Lond Math Soc 2003. doi:10.1112/s0024610703004526 (arXiv math-ph/0206022) [FT]
- Kienker P. Proc R Soc B 1989. doi:10.1098/rspb.1989.0024 [FT]; Bruno WJ, Yang J, Pearson JE. PNAS 2005;102:6326. doi:10.1073/pnas.0409110102 [FT]; Fredkin DR, Rice JA. J Appl Probab 1986. doi:10.2307/3214130; Rydén T. J Appl Probab 1996. doi:10.1017/s0021900200100087
- Proschan F. Technometrics 1963 (reprinted 2000). doi:10.1080/00401706.2000.10485974; Vaupel JW, Yashin AI. Am Stat 1985. doi:10.1080/00031305.1985.10479424 [ABS]
- Tzoulaki D et al. Angew Chem Int Ed 2009. doi:10.1002/anie.200804785 [ABS]
- Grebenkov DS. J Magn Reson 2014. doi:10.1016/j.jmr.2014.07.013 and 10.1016/j.jmr.2014.08.016 [FT]

**Calculations done here** (read-only, no fitting or simulation):

- The early-time occupancy correction for a planar permeable interface with equal diffusivities (Laplace-domain solution, numerically integrated).
- The order-of-magnitude comparison of √t, curvature and permeability terms for a 5 µm sphere.

**Project documents consulted:** the 16 December PI briefing; the campaign synthesis; the previous physical-validation search (all four summaries and selected agent reports). Full registry: [SEARCH_LEDGER.csv](SEARCH_LEDGER.csv). Search record: [SEARCH_PROGRESS.md](SEARCH_PROGRESS.md). Detailed evidence: [NEW_EVIDENCE.md](NEW_EVIDENCE.md). Data and systems: [DATASET_OPPORTUNITIES.md](DATASET_OPPORTUNITIES.md). Missing material: [ACCESS_NEEDED.md](ACCESS_NEEDED.md).
