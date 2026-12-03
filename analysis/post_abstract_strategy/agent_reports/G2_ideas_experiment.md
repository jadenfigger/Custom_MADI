# G2: Experiment ideas (experimentalist lens)

Date: 12 Nov 2026. Scope: ten experiments that would settle what fitted k_io, V and rho mean, or validate or refute the MADI library model. Written from the state of evidence in BRIEF.md and BRIEF2_state_of_evidence.md. No web search. Uncertain factual claims are tagged [unsure]. Arithmetic is mine and is shown so it can be checked.

Constraints assumed: 9.4 T preclinical scanner, gradients of several hundred mT/m, in-house FSE-DWI reliable to b about 2500 (6000 is listed as having an artefact at b >= 4000), vendor SE and EPI fall-backs, a wet lab, rats under an existing protocol. No human strong-gradient scanning.

---

## 0. Rival hypotheses to discriminate

| Label | Claim | What it predicts for a test object |
|---|---|---|
| H_A | k_io is real passive membrane water exchange, k = P S/V_i (sphere: k = 3P/R). V and rho are cell size and count. | Impermeable object gives k ~ 0. Raising P raises k proportionally. Shrinking the cell raises k as 1/R. |
| H_B | k_io is an artefact of unmodelled restriction or compartmentation (the "80% of k offsets restriction" reading). | Impermeable object still returns k of tens of s^-1, because the signal Delta-dependence is not what the library predicts. |
| H_C | k_io reports active (Na+/K+-ATPase) water cycling (Springer et al. claim). | ATP depletion or pump block lowers k. Permeability changes do not raise k. |
| H_D | V and rho are not cell size and count. They are an effective length and density set by the diffusion-time window, as in a scale-free neuropil. | Fitted V tracks the diffusion-time window, not true cell size. Osmotic size changes barely move V. |
| H_E | Sequence artefacts (per-echo CPMG phase, T2 weighting, gradient or b-scale error, temperature) create the Delta-dependence. | Artefact-bearing k changes with echo timing or recon. A clean sequence does not. |

Several of these are not mutually exclusive. The experiments below are designed so that each one separates at least two of them.

---

## 1. Quantitative anchors

**Units.** 1 pL = 1000 um^3. 1 uL = 1 mm^3 = 1e9 um^3. A sphere of radius R has V_pL = 4.19 R^3 / 1000.

**Library relations.** v_i = 1e-6 * rho * V (rho in cells/uL, V in pL). rho = v_i / (1e-6 V).

**Permeability link.** For a sphere, k_io = 3P/R (P in um/s, R in um). Inverting for the cortex fit (V ~0.76 pL, so R ~ 5.7 um; k ~ 50-70 s^-1) gives P ~ 90-130 um/s. This is high. [Check the exact convention of k_io in the library before quoting factors.]

**Pump energetics (H_C check).** A passive exchange rate k = 50 s^-1 with about 36 mol/L of cell water means about 1800 mol of water per L of cells per second crossing the membrane. The Na+/K+-ATPase in erythrocytes runs at roughly mmol/L of cells per hour [unsure]. That is about 1e-6 mol/(L s), so the pump's cation flux is about 1e-9 of the passive water flux even if every pumped ion carried water. Active pumping therefore cannot be the source of k ~ 50 s^-1. A large k must be a permeability. [Order-of-magnitude argument; pump rates unsure.]

**Dry-mass / water-fraction check.** The library treats the whole cell volume as water at D0. Real cells are about 65-70% water [unsure for RBC; brain cells similar order]. The library v_i then overstates water-accessible intracellular volume. This matters for every cell system below.

**Gradient arithmetic** (delta = 5 ms, b = q^2 (Delta - delta/3), q = gamma G delta, gamma = 2.675e8 rad/(s T)):

| Delta (ms) | b (s/mm^2) | G required (mT/m) |
|---|---|---|
| 15 | 1000 | 205 |
| 15 | 2500 | 324 |
| 15 | 4000 | 410 |
| 15 | 6000 | 502 |
| 40 | 6000 | 296 |

- At delta = 10 ms (Delta = 15, b = 6000) G falls to 268 mT/m. Longer delta buys gradient headroom at the cost of TE and of a different restriction-sensitivity profile.
- With a gradient cap of 400 mT/m, b_max at Delta = 15, delta = 5 is about 3900 s/mm^2.

**TE arithmetic.** With a spin-echo encoding, minimum TE is about Delta + delta + roughly 5 ms of pulse and crusher overhead [unsure for FSE]. TE is about 25 ms at Delta = 15 and about 50 ms at Delta = 40. With rat-cortex T2 of about 60 ms at 9.4 T [unsure], signal factors are exp(-25/60) = 0.66 and exp(-50/60) = 0.43. The Delta = 40 point costs about 35% SNR relative to Delta = 15 for the same averages.

**Signal regime at high b.** Brain at b ~4000-6000 has signal of a few percent of S0 (ADC ~0.7 um^2/ms = 7e-4 mm^2/s). With S0 SNR ~100, the high-b SNR is 2-5 per average. Getting to SNR ~28 on a Delta-ratio requires about 50 averages per point. The gap between the model and the data is a factor of 2 in that ratio (2.0 vs 0.90), so the statistical bar is set by the artefact floor, not by the precision needed for the ratio itself.

**Library range check for candidate objects.** Library ranges: V 0.04-99 pL, rho 1e4-1e7 cells/uL, v_i 0.40-0.99, k 0-130 s^-1.

| Object | V (pL) | rho (cells/uL) | v_i | k expected (s^-1) | In library? |
|---|---|---|---|---|---|
| W/O emulsion, R = 5 um, phi = 0.80 | 0.52 | 1.5e6 | 0.80 | ~0 (impermeable) | Yes |
| W/O emulsion, R = 2.5 um, phi = 0.80 | 0.065 | 1.2e7 | 0.80 | ~0 | **No**: rho > 1e7. Use R >= 3.5 um (rho 4.4e6). |
| Human RBC, Hct 0.45 (naive v = Hct) | 0.09 | 5.0e6 | 0.45 | 50-100 [unsure] | Yes, but see dry-mass failure |
| Human RBC, water-corrected v ~ 0.31 | 0.06 | ~5e6 | ~0.31 | as above | **No**: v_i < 0.40 |
| Yeast (S. cerevisiae), R ~ 2.5-3 um | 0.065-0.11 | 5e6-9e6 at v 0.5-0.6 | 0.5-0.6 | unknown; cell wall adds a compartment | Marginal |
| HEK293 / HeLa pellet, V ~ 2 pL | 2 | 3e5 at v 0.6 | 0.6 | 5-10 (native), 30-40 (AQP1 overexpressing) [unsure on P] | Yes |
| Plant parenchyma (potato, apple), ~100 um cells | ~1e3 | - | - | - | **No**: V > 99 pL |
| Xenopus oocyte | ~5e8 | - | - | - | **No** |
| Agarose or alginate beads | - | - | - | - | Not usable: D0 inside differs from 3 um^2/ms |
| Polystyrene beads | - | - | - | - | Solid; usable as ECS matrix only |

---

## 2. Ten experiments

### E1. Impermeable emulsion series (k = 0 control with known geometry)

**Question settled.** H_A vs H_B. If an object with no exchange is fitted with k = 0 and recovers its V and rho, the library's restriction physics is valid and tissue's k must come from exchange or from something else. If the same object returns k of tens of s^-1, k is an artefact of restriction or of the Delta-dependence.

**Design.**
- Object: water-in-fluorocarbon emulsion. The water droplets are the "cells", so v_i = water fraction, which must sit in 0.40-0.99. The fluorocarbon (e.g., FC-40 or perfluorodecalin class [unsure which]) has no 1H signal. Use a fluorinated surfactant (e.g., PFPE-PEG class [unsure]) so the interface is essentially impermeable.
- Droplet radii: R = 3.5 um (V 0.18 pL), R = 5.0 um (V 0.52 pL), R = 7.0 um (V 1.44 pL). Avoid R < 3.5 um at phi = 0.80 (rho exceeds 1e7).
- Water fractions phi = 0.60, 0.80, 0.90. Monodisperse arm (microfluidic, CV < 5% [unsure]) and polydisperse arm (high-shear, CV ~25%).
- Ground truth: droplet size distribution by bright-field microscopy (n >= 300 droplets per sample); phi by gravimetry; D0 by a bulk water reference tube at 37 C.
- Temperature: 37 C, held by water jacket. D0 = 3 um^2/ms only at 37 C [unsure: ~3.0 at 37 C].
- Sequence: vendor SE-DWI or in-house FSE (see E7). delta = 5 ms (and a delta sweep 2-20 ms), Delta = 5, 10, 15, 20, 30, 40, 60, 80 ms, b = 0, 500, 1000, 2000, 3000, 4000, 6000. Note b = 6000 at Delta = 15 needs about 500 mT/m.
- Averages: 4. TR: about 3 s [unsure]. Scan time: 8 Delta x 7 b x 4 avg x 3 s = 672 s (about 11 min) per sample plus shimming. Water in the emulsion has no paramagnetic content, so T2 is likely long; confirm with a CPMG check. If T2 is long, TE is not a constraint and Delta up to 80 ms is reachable.
- n = 3 phi x 2 size arms x 2 replicate fills = 12 samples; about 2 days of scanner time plus setup.

**Predicted results.**
- H_A (correct k = 0 model): fitted k in [0, 3] s^-1 at 90% CI upper bound; V within +/-10% of microscopy; rho within +/-10% of counts; chi^2 at the thermal-noise level (no 9-shell excess). Note that the upper bound on k from the surfactant is 3P/R; P = 5 um/s gives k = 3 s^-1 at R = 5 um. So any k above about 10 s^-1 is not from the surfactant.
- H_B (artefact): fitted k of 20-60 s^-1 on an impermeable object, and a measured S(Delta49)/S(Delta19) at b = 4250 near 0.9 instead of the library's k = 0 value. The library value should be computed for this exact geometry before the experiment [unsure, about 2.0 for tissue geometry; geometry-specific number to be computed].
- Decisive contrast: measured emulsion ratio ~2.0 means the restriction physics is right and tissue's 0.9 needs extra signal decay. Measured ratio ~0.9 means the library's restriction is wrong for this geometry (H_B or a geometry error).

**Failure modes and detection.**
- Creaming: water droplets (density 1.0) rise in a dense fluorocarbon (density ~1.8-1.9 [unsure]). At phi >= 0.64 the droplets jam, which arrests creaming, but dilute samples will cream. Detect with vertical 1D profiles at the start and end of each run. Use phi >= 0.6 only.
- Ostwald ripening and coalescence: check droplet size by microscopy before and after the scan. Run within 24 h of emulsification.
- Water solubility in fluorocarbon: small but nonzero; negligible for k. Check with a blank.
- Polydispersity: the library assumes a single V. The polydisperse arm tests how much this matters.
- Deformed droplets at phi = 0.9 are polyhedra, which is closer to the library's Voronoi geometry than spheres. Note this as a feature, not a bug.

**Cost.** About 1-2 weeks including emulsion optimisation. Consumables roughly EUR 300-800 (fluorocarbon, fluorinated surfactant, microfluidic chip if used). No ethics burden. Scanner: about 2 days.

---

### E2. Packed red-cell hematocrit series with dry-mass and CO-Hb controls

**Question settled.** Whether the library's V and rho recover a known cell (human RBC, V ~ 0.09 pL, rho ~ 5e6/uL) and whether the water-accessible volume assumption fails. This is the best-characterised cell in the literature, so it is the most direct test of the rho/V scale.

**Design.**
- Blood: fresh human or rat blood, washed, resuspended in isotonic saline or autologous plasma, packed to Hct 0.40, 0.50, 0.60.
- Ground truth: RBC count and MCV from a haematology analyser (or Coulter); Hct from microhematocrit; RBC water fraction by wet/dry weighing [unsure: about 0.65-0.70].
- Susceptibility control: CO-haemoglobin (diamagnetic) versus deoxy- or oxy-Hb. Deoxy-Hb gives intracellular susceptibility gradients that add decay not in the library. Compare CO-Hb with a lysed or ghost-cell sample if available.
- Temperature: 37 C (D0 = 3 um^2/ms).
- Sequence: vendor SE-DWI at delta = 2-5 ms, Delta = 5-40 ms, b up to 3000 (b >= 4000 is not needed here).
- Averages: 8. Scan time: about 30 min per sample. n = 3 Hct x 2 Hb states x 3 replicate fills.

**Predicted results.**
- H_A with naive v = Hct: fitted V ~ 0.09 pL, rho ~ 5e6, v_i ~ Hct, k ~ 50-100 s^-1 [unsure, from RBC water lifetime ~10-20 ms].
- Dry-mass failure (water-corrected v ~ 0.31 at Hct 0.45): MADI should return v_i pinned at the lower bound 0.40. The rho should be biased high by about 30% and V low by about 30%, because the fit must reach v_i = 0.40 with the wrong volume. The predicted pattern (v_i at boundary, rho biased, V biased low) is a sharp test of the water-fraction assumption.
- Hb susceptibility: if deoxy-Hb gives a faster decay than CO-Hb at the same Hct, the difference is an artefact of intracellular magnetism, not membrane exchange.

**Failure modes and detection.**
- Hb paramagnetism and T2 shortening: use CO-Hb and SE.
- Haemolysis or echinocyte formation during handling: check morphology and haemolysis index.
- Temperature drift: monitor the bath.
- Hct measurement error: microhematocrit is +/-2% absolute [unsure]; propagate.

**Cost.** About 1 week. Blood from an approved source (human blood needs a donor consent route; rat blood under the existing protocol). Consumables low.

---

### E3. Isogenic aquaporin pair: is k_io a permeability?

**Question settled.** H_A vs H_C and H_B. If k_io is a passive permeability, raising P by overexpressing a water channel should raise k roughly in proportion, with V and rho unchanged. If k_io reflects active cycling or restriction, the channel should not change it much.

**Design.**
- Cells: HEK293 stable line expressing AQP1 (or AQP4 [unsure which gives the bigger P boost in HEK]) versus empty-vector control from the same parent. Same passage, same culture.
- Ground truth P: stopped-flow light scattering (osmotic swelling) on each line at 37 C, giving P in um/s. This is a measurement of P that is independent of MRI.
- Ground truth V and rho: Coulter volume distribution (V ~ 2 pL expected) and haemocytometer counts.
- Sample: pellets of about 1e7-1e8 cells in a 5 mm or 10 mm tube, packed by centrifugation, held at 37 C; sample scanned within 2 h of pelleting (viability check by trypan blue before and after).
- Sequence: vendor SE-DWI; delta = 5 ms; Delta = 10, 20, 30, 40 ms; b = 0, 500, 1000, 2000, 3000 at each Delta; 4 averages. Scan time about 25 min per pellet. n = 3 pellets per line, 2 independent cultures per line.
- Predicted native P: about 10-20 um/s [unsure]. AQP1-overexpressing P: about 100 um/s [unsure, typical of AQP1 in oocytes and transfected cells].

**Predicted results** (sphere approximation, R = 7.8 um):
- H_A: k_mock = 3 x 15 / 7.8 ~ 6 s^-1; k_AQP1 = 3 x 100 / 7.8 ~ 38 s^-1. Ratio ~6-7. log(k_MRI) vs log(P_stopped-flow) slope ~1 across the two lines.
- H_C (active cycling): ratio ~1. Channel does not affect the pump.
- H_B (restriction artefact): ratio ~1. The fit is set by geometry, not permeability.
- Also: V and rho should be unchanged between lines (within 10%). If the channel changes cell size, that must be measured and the expected k re-scaled by 1/R.

**Failure modes and detection.**
- Channel overexpression changes cell volume or shape. Measure Coulter volume for each line and rescale k by 3P/R using the measured R.
- Pellet packing differs between lines. Use the measured pellet volume and counts to set v_i, not nominal.
- Cell death in pellet: viability before and after the scan; exclude runs with viability < 90%.
- Cell wall or membrane heterogeneity: none expected for HEK; a clear limitation for yeast.
- Stopped-flow P is itself a model (single-exponential swelling); check residuals.

**Cost.** 3-4 weeks (line generation or verification, Coulter, stopped-flow). Consumables roughly EUR 1-3k. No animal ethics burden. Scanner: 2 days.

---

### E4. Energy depletion and pump block: is k_io active?

**Question settled.** H_C directly. A pump- or ATP-dependent k_io should fall when the pump is blocked or ATP is depleted. A passive k_io should not.

**Design.**
- Cells: human RBC (no nucleus, pump is well characterised), Hct 0.45, 37 C, in autologous plasma or buffer.
- Arms:
  - Control (ATP normal).
  - Ouabain 1 mM (blocks the pump; ATP stays near normal; ATP measured by luciferase).
  - ATP depletion by glucose withdrawal for 24 h, and/or glycolysis block (iodoacetate or 2-deoxyglucose; caveat below).
- Ground truth: ATP by luciferase on aliquots at each scan; Na+ and K+ by flame photometry if available; RBC volume by Coulter; morphology by microscopy (echinocytes).
- Sequence: vendor SE-DWI as in E2. n = 4 per arm, 2 blood donors. Scan time about 30 min per sample.

**Predicted results.**
- H_C (active cycling): k falls with ATP depletion (by tens of percent); ouabain alone gives a smaller fall.
- H_A (passive): k unchanged within noise, except through changes in P or geometry from ATP-dependent shape change.
- Energetic prior (Section 1): the pump cannot account for k ~ 50 s^-1 at all. So under H_C, the predicted fall is at most a few percent, not the tens-of-percent that would be needed for the claim to be the main contributor. A tens-of-percent fall is therefore a signal of a non-pump mechanism (shape change or P), not evidence for active cycling.

**Failure modes and detection.**
- Iodoacetate and iodoacetamide alkylate membrane thiols. AQP1 water permeability is sensitive to thiol reagents (mercury is the classic case). So an alkylating ATP depletion can lower P directly. Prefer glucose withdrawal, which is slow but thiol-free. Detect by a thiol-reagent control with no ATP change.
- Shape changes (echinocytosis) change S/V and hence k at fixed P. Quantify with microscopy.
- Haemolysis during long incubation: check haemolysis index.

**Cost.** 1-2 weeks, mostly the 24 h glucose-free incubation. Consumables low (ouabain, luciferase ATP kit). No animal ethics burden if human donor blood is used under the appropriate approval. Scanner: about 1 day.

---

### E5. Terminal ischaemia time course in rat brain (known direction)

**Question settled.** Whether k_io follows ATP (H_C) or cell geometry and permeability (H_A). Cytotoxic oedema is a known direction: cells swell, extracellular space shrinks, ADC falls.

**Design.**
- Animals: rats under an existing terminal protocol (anaesthetised, ventilated, temperature-monitored). Ischaemia by cardiac arrest (or hypoxic-ischaemic protocol already approved).
- Time points: baseline, 5, 15, 30, 60 min after arrest. Brain temperature by probe, held at 37 C.
- Sequence: E9 protocol (delta = 5 ms; Delta = 15 and 40 ms; b = 1000-4000; 6 directions). Scan time about 10 min per time point (single slice, 6 directions x 4 b x 2 Delta x 2 avg x 2.5 s = 240 s, plus shimming).
- n = 6 rats per arm (experimental and sham-timing). Use the same slice position by fiducial registration.
- Ground truth: none in vivo for V and rho. Use the ADC and the ischaemia time course as the reference. Post-mortem histology (vacuolation, swelling) for the terminal endpoint.

**Predicted results** [unsure on magnitudes]:
- ADC falls by about 30-50% within 10-20 min [unsure].
- H_C (active): k collapses toward 0 as ATP falls. A fall of more than 70% is the H_C prediction.
- H_A (passive, geometry only): V rises by about 20-40% [unsure], so k ~ 3P/R falls by about (1.3)^(-1/3) = 0.91, a fall of about 9%. P unchanged. A fall of 10-20% with V rising is the H_A prediction. A fall of more than 50% is not expected from geometry alone.
- H_B: k changes arbitrarily with the Delta-dependence, so no clean prediction.

**Failure modes and detection.**
- Temperature drop: about 2-3% in water D per C [unsure]. Monitor brain temperature and correct D. A 2 C drop is a 5% D change, which changes V by about 7% (V ~ D^{3/2}).
- Blood pressure and pH changes change the signal. Log.
- Oedema changes T2. Use the SE sequence at fixed TE across time points, and check T2 separately.
- Motion: physiologic gating if available, else discard large-motion volumes.

**Cost.** About 2 weeks of animal work, 12-18 rats total (including sham). Ethics: terminal and high burden; needs an approved endpoint and an explicit justification that the terminal protocol covers this time course. Consumables modest.

---

### E6. Non-terminal hyperosmolar challenge (known direction in V)

**Question settled.** Whether fitted V follows a known volume change. Hyperosmolar mannitol shrinks cells, so V should fall. If V is size (H_A) it must fall. If V is set by the diffusion window (H_D), it barely moves.

**Design.**
- Animals: rats under the existing non-terminal protocol. Mannitol 1-2 g/kg IV (or hypertonic saline [unsure dose]).
- Blood osmolality measured before and after (rise of about 15-20 mOsm expected [unsure]).
- Sequence: E9 protocol at baseline, 20 min and 60 min post-infusion.
- n = 8 rats, crossover with saline control (n = 8). Scan time about 10 min per session.

**Predicted results** [unsure on magnitudes]:
- H_A (size): cell shrinkage of about 5-10% (osmotic, with non-osmotic fraction) gives V down by 5-10%, R down by 2-3%. Under fixed P, k rises by 2-3% (k ~ 1/R). Small k change; the sign and size of V change is the test.
- H_D: V change less than 3%, within noise.
- H_C (active): no specific sign predicted by the hypothesis; a large k change would be a non-pump effect.

**Failure modes and detection.**
- Blood-brain barrier disruption at high osmolality (mannitol opens the barrier). Measure water signal in a control slice or check with a gadolinium-free marker if available.
- Systemic haemodynamic effects; log.
- Osmolality measured in blood may not equal brain osmolality. Limitation, not a failure.
- Noise: the expected V change is about 5-10%, and the MRI V uncertainty is probably similar. Power with n = 8 is marginal [unsure]. This is a low-decisiveness experiment.

**Cost.** 2-3 weeks. Non-terminal, moderate ethics (the existing protocol must allow osmotic challenge). Consumables modest.

---

### E7. Sequence cross-check: artefact floor on a known-k object

**Question settled.** H_E: whether the Delta-dependence (and hence k) depends on sequence, echo-phase recon, or TE. The emulsion of E1 is a known-k=0 object, so any k above about 3 s^-1 on it is artefact by definition.

**Design.**
- Object: E1 emulsion (phi = 0.80, R = 5 um) and the water reference.
- Sequences:
  - In-house FSE-DWI with default recon.
  - In-house FSE-DWI with per-volume echo-phase correction (_pvecho recon).
  - Vendor SE-DWI.
  - Vendor SE-EPI (eddy-current and EPI distortion caveat).
- Same (b, Delta, delta) grid as E1; repeated at two echo spacings (TE shifted by 5 ms at fixed Delta) to test echo-phase sensitivity.
- Scan time about 12 min per sequence per echo spacing; about 1 hour total.

**Predicted results.**
- Real diffusion effect (H_A): all sequences give the same k (k ~ 0 for the emulsion) within noise.
- Artefact (H_E): default FSE gives spurious k (10-30 s^-1 [unsure]) that changes with echo spacing; _pvecho recon reduces it to about 0-5 s^-1; vendor SE gives k ~ 0; EPI may show distortion-based artefacts.
- A sequence-dependent k on a k=0 object is a direct artefact measurement. Report the artefact floor as the k detection limit for every tissue experiment.

**Failure modes and detection.**
- Gradient or b-value error: E8 must come first (a 3% gradient scale gives 6% b error and hence about 6% ADC error, and about 9% V error).
- EPI geometric distortion: use SE for the k-floor check.
- Phase drift between echoes: check by a repeat with reversed phase encoding.

**Cost.** 1 week including the sequence comparison. No ethics burden. Scanner about 1 day. Very high value per hour.

---

### E8. Gradient, b and D0 calibration at controlled temperature (prerequisite)

**Question settled.** Whether the b-values and D0 that enter every fit are correct. This is not a decisive experiment about the model, but every other experiment depends on it.

**Design.**
- Free water in a 5 mm tube at 37 C (temperature probe in the bath). Reference D0 from a published value or a PFG reference (water D ~ 3.0 um^2/ms at 37 C [unsure]).
- Stejskal-Tanner sweep at delta = 5 ms, Delta = 20 ms, b = 0-6000 (or the highest b the system allows).
- Gradient calibration: fit ln S vs b, compare the slope to the reference D0. Repeat at two Delta to check Delta-timing error.
- Scan time: about 30 min.

**Predicted results and error propagation** (from the library scaling law):
- Scaling law: the signal depends on D0 t / V^(2/3), so V ~ (D0 t)^(3/2). A 1% error in D0 gives a 1.5% error in V. A 1 C temperature error gives about 3% in D (water) and about 4.5% in V [unsure on D temperature coefficient].
- Gradient scale error s gives b error 2s and ADC error 2s, V error 3s. A 3% gradient scale error gives 9% V error.
- k t is scale-free: a 5% error in Delta gives a 5% error in k (k ~ 1/t).

**Failure modes and detection.**
- Temperature gradient in the tube: use a tube holder with a probe in the sample.
- Diffusion in the tube (water is not confined; fine).
- Eddy currents: check with the Delta-sweep residuals.

**Cost.** One day. No consumables beyond water. No ethics burden.

---

### E9. Protocol arithmetic for the two-Delta test in rat (what to scan)

**Question settled.** Which (Delta, b, directions, averages) can actually discriminate H_A from H_B in the rat, given gradient and SNR limits. This is a design experiment that feeds E5 and E6.

**Design.**
- Delta = 15 and 40 ms (as current rat protocol), delta = 5 ms. Consider adding Delta = 25 ms to fill the gap (the kurtosis peak estimate of 14-18 ms sits at the low end).
- b points: 1000, 2000, 3000, 4000 (b = 6000 at Delta = 15 needs 502 mT/m; avoid unless the gradient is validated).
- Decisive ratio: S(Delta40)/S(Delta15) at b ~ 4000. Signal of a few percent of S0 means about 50 averages per point for SNR ~28 on the ratio.
- Scan time: 2 Delta x 4 b x 6 directions x 50 averages x 2.5 s = 6000 s = 100 min for one slice. Too long. Reduce: 3 directions (isotropic enough for a first pass) and 20 averages with 2 slices gives 2 x 2 x 4 x 3 x 20 x 2.5 = 1200 s = 20 min. Trade-off: fewer directions and averages reduce ratio precision; quantify with the library before committing.
- TE: about 25 ms at Delta = 15 and 50 ms at Delta = 40 (see Section 1); longer TE costs about 35% SNR at Delta = 40.

**Predicted results.**
- Under H_A (k ~ 60 s^-1): S(Delta40)/S(Delta15) at b = 4000 falls well below 1 (the exchange and restriction combination). Under H_B (k ~ 5): the ratio is near the library k=0 value (about 2 for tissue geometry, to be computed). A factor-2 difference is large relative to achievable precision, so the design is not the limit; the artefact floor (E7) is.

**Failure modes and detection.**
- Gradient at b = 4000, Delta = 15 needs 410 mT/m. If the gradient is limited, use delta = 10 ms (G ~ 270 mT/m at b = 6000) and check the restriction sensitivity has shifted.
- FSE artefact at b >= 4000 (known): restrict to b <= 3000 or use vendor SE for the high-b points.
- Motion between directions: check with b0 consistency.

**Cost.** About 2 days of design and simulation (library evaluation) plus one scan session. No ethics burden beyond the existing protocol.

---

### E10. Osmotic size titration of one cell line (V identity versus count)

**Question settled.** H_D versus H_A: whether fitted V tracks true cell size. The brief's audit found that the two-Delta gain lies entirely along ln(rho/V) (size versus count). This experiment varies size with count held fixed, which is exactly that axis.

**Design.**
- Cells: HEK293 or HeLa, one culture.
- Media: iso (300 mOsm), hypo (~200 mOsm), hyper (~400 mOsm) by adjusting NaCl or sucrose. Equilibrate 60 min at 37 C.
- Ground truth per arm: Coulter volume (measured in the same medium, or in iso after equilibration with a correction), counts per sample, pellet volume.
- Sequence: E3 protocol (SE-DWI, Delta = 10-40 ms, b 0-3000, 4 avg). n = 3 pellets per osmolality, 2 cultures. Scan time about 25 min per pellet.

**Predicted results.**
- Boyle-van't Hoff: V scales as 1/(osm - non-osmotic) so the 200-to-400 mOsm volume ratio is about 1.6-2.0 [unsure, non-osmotic fraction ~0.3-0.5].
- H_A: V_MRI scales with V_Coulter, log-slope ~1 (within 20%). rho (counts per pellet volume) constant after correcting pellet volume. The log(rho/V) shift is the predicted ln(V ratio).
- H_D: V_MRI changes by less than 10% across a 1.6-2.0x change in true size.

**Failure modes and detection.**
- Cells lyse at 200 mOsm: viability check.
- Pellet compaction changes v_i: use measured pellet volume.
- Equilibration incomplete: time course at 15, 30, 60 min.
- Coulter in a different medium than the MRI: measure both or correct with a calibration cell line.

**Cost.** 2-3 weeks. Consumables modest. No ethics burden.

---

## 3. Ranking (decisiveness per unit effort)

| Rank | Experiment | Decides | Effort | Note |
|---|---|---|---|---|
| 1 | E1 Impermeable emulsion | H_A vs H_B | 1-2 weeks, EUR 300-800 | Cheapest decisive test; tests restriction physics directly |
| 2 | E3 Isogenic AQP pair | H_A vs H_C, H_B | 3-4 weeks, EUR 1-3k | k as permeability; log-log slope test |
| 3 | E7 Sequence artefact floor | H_E | 1 week, low cost | Runs on E1 phantom; sets the detection floor for all tissue work |
| 4 | E8 Calibration | enabler | 1 day | Prerequisite for everything; not decisive alone |
| 5 | E10 Osmotic size titration | H_D vs H_A | 2-3 weeks | Tests the size-versus-count axis the audit found |
| 6 | E4 ATP depletion / ouabain | H_C | 1-2 weeks | Energetic prior already argues against H_C |
| 7 | E2 Hematocrit / dry-mass | rho/V scale; water-fraction | 1 week | Good validation, but dry-mass issue is a fit artefact |
| 8 | E6 Mannitol (non-terminal) | V direction | 2-3 weeks | Small expected effect (5-10%); low power |
| 9 | E5 Terminal ischaemia | H_C vs H_A | 2 weeks, high ethics | Informative but confounded (temperature, oedema, T2) |
| 10 | E9 Protocol arithmetic | design | 2 days | Enabling; no standalone decision |

## 4. First run and high-risk experiment

**Run first: E1 (impermeable emulsion series), with E8 calibration in the same week.** It is cheap, needs no animals, and gives a direct yes/no on whether the library's restriction physics reproduces a known geometry with no exchange. The result changes how every other k_io statement is written. Run E7 on the same phantom in the same session.

**High-risk experiment to keep alive: histology-matched in situ ground truth.** Scan a fixed rat brain slice with the E9 protocol, then take stereological nuclear counts and soma morphometry on the same registered region. This is the only route to an in situ rho and V that is not the model itself. Risks: fixation changes D and permeability (so the MRI must be on fixed tissue, which changes the model's inputs); MRI-to-histology registration error is about 100 um [unsure]; and the stereological counts give cells per mm^3, not cells per model unit. Expected payoff: a literal count (about 1e5 cells/mm^3, from the brief's cytometry figure [lit, order-of-magnitude]) against a fitted rho of about 1.1e6. A factor of about 10 would confirm H_D or a mis-specified cell count. This experiment is not cheap and should be scoped as a pilot first.

## 5. Uncertain claims and gaps

- RBC water exchange lifetime (10-20 ms) and k ~ 50-100 s^-1 [unsure].
- RBC and brain-cell water fraction (~0.65-0.70) [unsure].
- Pump rates in erythrocytes (mmol/L/h) [unsure]; the energetic argument in Section 1 is order-of-magnitude.
- AQP1 and native HEK permeability values (100 and 10-20 um/s) [unsure].
- Fluorocarbon density (~1.8-1.9) and identity of fluorinated surfactant [unsure].
- Water D at 37 C (~3.0 um^2/ms) and its temperature coefficient [unsure].
- Rat-cortex T2 at 9.4 T (~60 ms) [unsure]; FSE minimum TE estimate [unsure].
- Magnitude of the ischaemia-induced ADC and volume changes (E5) [unsure].
- Mannitol osmolality change (E6) [unsure].
- The library's exact k_io convention relative to P (factor 3/R for a sphere) must be checked against the code before any P is quoted. The geometry-specific restriction ratio for the emulsion (E1) must be computed from the library before the experiment is run.
- Whether the library's V is the cell volume including dry mass, or the water-accessible volume (this decides whether the RBC dry-mass prediction in E2 holds).
