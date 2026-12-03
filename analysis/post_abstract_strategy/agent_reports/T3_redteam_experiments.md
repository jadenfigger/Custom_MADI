# T3 red-team: two proposed experiments (12 Nov 2026)

Scope: attack "Experiment 1 (countable-truth phantom, packed RBC)" and "Experiment 2 (alive then dead, in-magnet euthanasia)". Read BRIEF.md, BRIEF2_state_of_evidence.md and G2_ideas_experiment.md first. G2 already proposes an impermeable emulsion (E1), an AQP pair (E3), a sequence artefact floor (E7) and calibration (E8). Where this report touches those, it says so and does not repeat them.

Tags: [verified: source] = found in a search snippet this session (full text not read); [recall] = from memory, unchecked; [arith] = my arithmetic, reproducible from the stated inputs.

Search budget used: 5 of 6.

---

## 0. Bottom line

- **Experiment 1: run modified, not as written.** The phantom is not countable truth. Three library assumptions fail for RBCs, and one of them (single D0 for inside and outside) cannot be repaired by the scaling law. The fixable version is a minimal pair: an impermeable emulsion matched to the RBC surface-to-volume ratio, plus CO-Hb RBCs with and without pCMBS. It should come after G2 E1.
- **Experiment 2: do not run as written.** Temperature drift after death moves fitted V and k by the same 10-30% that the predictions rely on. Deoxygenation of blood adds a Delta-dependent susceptibility decay that the library cannot represent and that mimics exchange. The "rho must not change" null is mis-specified. A usable version is an ex vivo perfused slice at controlled temperature, not an in-magnet carcass.
- **Order:** Experiment 1 (minimal, modified) first, after the G2 E1 emulsion and E8 calibration. Experiment 2 only as the ex vivo version, after Experiment 1 has shown the k-axis is valid.

---

## 1. Experiment 1: countable-truth RBC phantom

### 1.1 Constants

| Quantity | Value used | Status |
|---|---|---|
| RBC volume (MCV) | ~90 fL (normal ~80-100) | [recall] |
| Count at Hct 0.45 | ~5e6 /uL (sex-dependent, ~4.2-6.1e6) | [recall]; consistent with rho = v/(1e-6 V) = 0.45/(1e-6 x 0.09) = 5.0e6 [arith] |
| Sphere-equivalent radius at V = 90 fL | R = 2.78 um | [arith] |
| Surface-to-volume ratio, packed RBCs | 0.72 um^-1 (sphere of same volume: 1.08 um^-1) | [verified: Latour et al. 1994 PNAS, abstract snippet, from D(t) short-time limit] |
| Equivalent sphere from S/V | R_S = 3/0.72 = 4.2 um, V_S = 0.30 pL | [arith] |
| Water self-diffusion at 37 C | 3.04 um^2/ms; slope ~2.2 %/K | [verified: Holz, Heil, Sacco 2000 fit, derived local slope; not read from paper] |
| RBC water exchange lifetime, 37 C | ~10-15 ms (k ~ 70-100 s^-1) | [verified: range 9.6-14.8 ms cited in HR-MAS work; Pirkle-type value 21 ms at 23 C, extrapolated with Ea 20-25 kJ/mol gives 13-15 ms at 37 C, arith] |
| Exchange activation energy | ~20-25 kJ/mol (Pirkle 4.79 kcal ~20 kJ; Mn-doping method 24.5 kJ/mol, 35 donors) | [verified: search snippets]. The 50 kJ/mol figure in the brief is not supported by these sources. |
| Arrhenius break | Reported near 26 C (Morariu), apparent Ea above break ~24 kJ/mol, below much lower | [verified: snippet]. Extrapolation to room temperature is unsafe. |
| Deoxy-Hb susceptibility vs tissue | 0.27 ppm (Spees et al., 37 C, MR and SQUID); older value 0.18 ppm (Weisskoff and Kuhne) | [verified: ISMRM 2005 and 2016 abstracts, search snippets] |
| Intracellular / water fraction | ~0.65-0.70 | [recall] |
| Free-RBC Stokes settling, mm/h | ~7-8 mm/h (dilute, dRho ~70 kg/m^3, R ~3.9 um) | [arith; hindered settling slower at Hct 0.4-0.6, so treat as upper bound] |

### 1.2 Arithmetic on the library window

- Library scaling time t* = V^(2/3)/D0. For V = 90 fL, V^(2/3) = 20.1 um^2 [arith].
  - With the library's single D0 = 3 um^2/ms: informative D0 t/V^(2/3) = 0.5-2 needs t = 3.3-13 ms.
  - With the real intracellular D ~0.65 um^2/ms: the same dimensionless window needs t = 15-62 ms [arith].
  - The library has no way to hold both. This is the first failure.
- Exchange window: k t = 0.5-3 at k = 50-100 s^-1 needs t = 5-60 ms [arith].
- Combined: the only time window where both groups are informative is roughly t = 15-40 ms.
- Restriction time for an RBC interior: R^2/D_in = 7.7/0.65 = 12 ms. Sits in the same window.

### 1.3 Gradient feasibility (9.4 T, G cap ~400 mT/m, b-value units s/mm^2)

Using b = (gamma G delta)^2 (Delta - delta/3) [arith]:

| delta (ms) | Delta (ms) | G for b = 2500 (mT/m) | G for b = 6000 (mT/m) | b_max at 400 mT/m (s/mm^2) |
|---|---|---|---|---|
| 2 | 15 | 781 | 1209 | 656 |
| 2 | 40 | 471 | 730 | 1800 |
| 3 | 15 | 527 | 816 | 1440 |
| 3 | 40 | 315 | 489 | 4020 |
| 5 | 15 | 324 | 502 | 3820 |
| 5 | 40 | 191 | 296 | 10970 |

Conclusion: delta = 2-3 ms with b = 2500-6000 is only feasible at Delta >= 35-40 ms. At Delta = 15 ms, delta must be >= 5 ms. The proposed "delta >= 2-3 ms, b up to 6000" cannot be run at Delta = 15 ms. Longer Delta means longer TE and a T2 penalty (see 1.6).

### 1.4 Signal level at high b

- Free water at 37 C, D = 3 um^2/ms: b = 2500 gives exp(-7.5), i.e. about 5e-4 of S0 [arith].
- Restricted intracellular water, D ~0.65: b = 2500 gives exp(-1.6) = 0.2 [arith].
- Extracellular (plasma) water in a packed sample is not free: gaps are ~0.5-1 um, so the effective D is reduced. Whether the ECS signal survives at b = 2500 depends on this and must be measured, not assumed. At Hct 0.45, extracellular water is 55% of the water; if its signal is at the 1e-3 level at b = 2500, the high-b points contain only intracellular information and the fit is not a two-compartment fit.
- Conclusion: b <= 2500 is the realistic ceiling. b = 6000 is noise for this sample.

### 1.5 Which library assumption fails worst

Ranked by damage to the fit, worst first:

1. **Single diffusivity D0 for inside and outside.** Intracellular D ~0.65 versus extracellular ~2.5-3, a ratio of ~0.22-0.25 [recall + verified water D]. The library cannot represent this. The scaling law (D0' = alpha D0 maps b' = alpha b, V relabelled by alpha^(3/2)) assumes one diffusivity; it does not map an asymmetry. It handles room-temperature water (alpha = 2.3/3.0 = 0.77 gives V factor 0.67) but not this. Failure here is "model wrong" by construction, and the phantom cannot separate it from geometry.
2. **Shape: S/V 0.72 versus sphere 1.08.** A Voronoi/sphere model fitted to an RBC gives V and rho biased in the same direction as the S/V mismatch. Using S/V = 3/R_fit, the fit returns R ~4.2 um, V ~0.30 pL (3.4x the true 0.09). With v_i pinned at the Hct value, rho is then biased low by the same factor (~1.5e6 instead of 5e6). This moves ln(rho/V), the exact axis the brief says carries the two-Delta information. So the RBC will test the axis of interest, but a failure reads as "shape" as well as "model wrong".
3. **Water-accessible volume.** Naive v_i = Hct = 0.45 assumes all cell volume diffuses at D0. Intracellular water ~0.70 of cell volume gives water-accessible v ~0.32 at Hct 0.45, below the library floor of 0.40. The library is then outside its own domain unless Hct >= 0.57. At Hct 0.57-0.90 the water-accessible v is 0.40-0.63, inside the library, but then the fit is not describing the same object as the haematology count.
4. **Deoxy-Hb susceptibility.** Deoxy-RBC gives an intracellular field gradient G_R ~ Delta-chi B0 / R = 0.27e-6 x 9.4 / 2.8e-6 = 0.9 T/m at 9.4 T [arith, sphere approximation]; the 0.18 ppm value gives 0.6 T/m. This is comparable to the applied gradients. The diffusion-dephasing exponent exp(-gamma^2 G_R^2 D t^3/12), using D = 0.65 um^2/ms, is 0.03 at t = 2 ms, 0.4 at 5 ms, 3 at 10 ms [arith; crude, free-diffusion form, but the order of magnitude is what matters]. This decay grows with Delta, like exchange, and is not in the library. CO-Hb (diamagnetic) or oxy-RBC must be used. Deoxy is a confounder that mimics k.
5. **Isotropy.** A biconcave disc (~8 um diameter, ~2 um thick) is anisotropic. The restriction length across the thickness is ~1.1 um. Random orientation in a packed sample averages the powder, but the library's isotropic restriction is not the same function. This is secondary to items 1-2.
6. **Rouleaux and aggregation.** In plasma with fibrinogen, stacks form at Hct ~0.4. Use isotonic saline or PBS with albumin, not plasma, or state that the object is not isotropic.

### 1.6 T2 and Mn doping

- The library has no T2. Compartment T2 differences (inside vs outside, deoxy vs CO-Hb, Mn-doped ECS) change the signal fraction at the measurement TE and bias the amplitude. The brief's free-amplitude result (a ~1.13) shows this matters at the 10-15% level.
- Mn doping to read exchange by T2 relaxometry: Mn in the ECS also shortens ECS T2 and may enter cells slowly. Mn can alter the very exchange you are measuring. Check that the Mn-derived lifetime is independent of Mn concentration.
- Measure T2 per compartment (CPMG) at the same TE as the diffusion scan, and include a TE-series control.

### 1.7 pCMBS as the exchange lever

- pCMBS is an impermeant thiol reagent. The Mn-doping study reported that 1 mM pCMBS raised the apparent activation energy from 24.5 to 41.3 kJ/mol [verified: search snippet]. A change in Ea means pCMBS does more than block a channel at fixed mechanism. It may alter the membrane or the Hb-membrane interface.
- Therefore the "k reduced by pCMBS at fixed V and count" contrast is not a clean permeability manipulation. Report the k change as "pCMBS-treated", not as "P reduced by X".
- Do the pCMBS control on a k = 0 object too (an emulsion or ghost-free control). If pCMBS changes the fitted k of an impermeable object, the lever is not exchange.

### 1.8 Temperature and room-temperature scaling

- The brief says exchange is longer at room temperature. With Ea = 20-25 kJ/mol, k(37)/k(25) = 1.37-1.47 [arith]. With the brief's 50 kJ/mol, it would be 2.18 [arith]. The searched values do not support 50.
- The library's scaling law leaves k t invariant when t is the same, so room-temperature k must be measured at room temperature, not transformed. The scaling law does not transform k.
- At room temperature, D0 is ~2.3 um^2/ms (alpha ~0.77) [verified: Holz 2000 fit gives 2.2 %/K, so 25 C vs 37 C is ~27%; check].

### 1.9 Settling and stability

- Free RBCs in saline settle at ~7-8 mm/h (Stokes upper bound) [arith]. Over a 1-2 h scan a dilute tube will stratify. Packed samples (Hct >= 0.8) are stable but the Hct is then near the top of the library range and the ECS geometry is not Voronoi-like.
- Use a viscosity-matched, low-density medium or a short tube and measure a 1D profile before and after.
- ATP and volume drift: RBCs in buffer at room temperature lose ATP over hours and change volume. Use fresh blood, time-stamp, and measure MCV at scan start and end.

### 1.10 Interpretability: "model wrong" versus "phantom wrong"

Failures would be hard to read unless a ladder of controls separates them:

- Step 0: impermeable emulsion matched to RBC S/V (R_S ~4.2 um, phi 0.45-0.60). If k is not ~0 here, the restriction physics or the D asymmetry is wrong, and no RBC result is interpretable. (This is G2 E1 with the size chosen by S/V, not V.)
- Step 1: RBC ghosts (Hb removed, so D_in = D_out approximately). If ghosts give a library-consistent fit, the D asymmetry is the failure. If ghosts still fail, the shape or water-accessibility is the failure.
- Step 2: CO-Hb RBCs, with and without pCMBS, at matched Hct. Only this pair tests the k-lever.
- If all three pass and the RBC fit still fails, the failure is "model wrong for RBC", which is informative. If step 0 fails, it is "phantom or physics wrong", and nothing else can be read.

### 1.11 Better countable-truth object

- The impermeable emulsion (G2 E1) with S/V-matched size is the best countable truth for the restriction physics. It has no D asymmetry if the droplet is fluorocarbon-immiscible, no shape issue if spherical, and no Hb.
- The best permeable countable-truth object is ghosts or isogenic cell pellets with independently measured P (stopped-flow) and volume (Coulter), as in G2 E3. RBCs do not beat that because their D asymmetry is worse.

### 1.12 Minimal informative version

- One k = 0 emulsion (S/V-matched, phi ~0.5), 3 Delta (15, 25, 40 ms), delta = 5 ms, b <= 2500, 4 averages. About 1 day of scanner time.
- One CO-Hb RBC sample at Hct 0.6 (water-accessible v ~0.42, inside library), same protocol, plus the same sample with pCMBS.
- Ghosts if available. Decision rule: proceed to tissue only if the emulsion returns k < 5 s^-1 and V and rho within 15% of the S/V-matched truth.

**Verdict, Experiment 1: run modified.**

---

## 2. Experiment 2: "alive then dead" in-magnet euthanasia

### 2.1 Temperature

- Water D falls ~2.2 %/K [verified: Holz 2000 derived slope]. Exchange falls ~2.5 %/K at Ea = 20-25 kJ/mol [arith].
- Fitted V scales as D^(3/2) through the library scaling law. A 5 K drop gives D -11%, so V_fit -16% [arith]. Exchange -12% over 5 K.
- Those two shifts are the same size as the H_A geometry prediction (V up 20-40%, k down 9-20%). They run in the opposite direction for V, so the signature is confounded.
- Post-mortem cooling of a rat brain in situ is not something the proposal controls. Temperature must be measured in the brain (fibre probe) and D corrected in the fit. The correction must use the tissue's own D(T), not water (tissue D temperature coefficient not checked here).

### 2.2 Blood and perfusion

- Perfusion stops. The intravascular water (IVIM-type) signal disappears at b > ~200-300, so at b >= 1000 the effect is small, but the change in signal amplitude enters the fit as a change in the "a" amplitude, which the brief shows matters.
- Blood deoxygenates within minutes after death. This raises the susceptibility gradient (item 1.5, item 4). It is a Delta-dependent decay that grows after death and is not in the library. It is the strongest confounder, because it mimics exchange (k up) in the direction the active camp might claim.

### 2.3 Loss of ATP and the claimed ADC drop

- The 30-50% ADC fall within minutes is not verified here. My search found post-mortem MD declines over hours (rabbit in situ, ~12-14 h, mostly degeneration) and rat-slice declines over 0-24 h [verified: snippets], but no quantitative first-hour time course. Treat the magnitude as unverified.
- ADC falls can come from restriction changes, temperature, and water-redistribution; none is specific to exchange.

### 2.4 T2

- Post-mortem T2 changes (oedema, paramagnetic changes, blood). The fit normalises by b0 but compartment T2 changes shift the signal fraction between the two compartments. With a library that has no T2, that appears as a change in V or k.

### 2.5 Is the active/passive contrast clean?

No. Both camps predict k down and V up after death or ouabain:

- Passive (k = 3P/R): swelling raises R and lowers k. For V up 30%, the geometric prediction is k down 1-(1.3)^(-1/3) = 9%.
- Active (pump stops): k collapses toward zero.

The discriminating quantity is the size of the k fall relative to the V rise, against the temperature term. A passive fall of 9% and an active fall of >70% are separated by the temperature confound (~12% per 5 K). Only with temperature clamped to within ~0.5 K does the contrast become usable. The passive camp (Williamson, Basser et al., bioRxiv 2024.12.12.628254, preprint) explains ouabain effects as swelling, so ouabain does not separate them cleanly either.

### 2.6 Published prior art

- Post-mortem MD time course over hours: rabbit in situ DTI and rat slices [verified: snippets, not full text]. No published first-hour, temperature-corrected MADI-style exchange time course was found.
- Ischaemia ADC time courses exist in the stroke literature, but I did not search for them. [recall: Moseley and colleagues, cat ischaemia, 1990; unverified here.]
- The post-mortem MRI literature corrects ADC for temperature and notes core temperature at scan time varies widely [verified: snippet]. That is the standard that the proposal must meet.

### 2.7 SNR and time budget

Assumptions (stated, not measured): single slice, S0 SNR ~100 per average, 2.5 s TR, 2 Delta (15, 40 ms), b = 1000, 2000, 2500 (b 4000+ excluded by the FSE artefact), 6 directions.

- Full protocol per block: 2 x 3 x 6 x 2 avg x 2.5 s = 180 s, plus b0 and shimming, about 4 min. This is only the diffusion part.
- At S/S0 ~0.1, noise is ~1% absolute, so ~10% relative per measurement per average. With 2 averages, ~7% per point; 3% needs ~11 averages.
- With 11 averages and 6 directions, one block = 990 s = 16.5 min. Sixty minutes gives 3-4 blocks. That is not a time course.
- To get 10 blocks in 60 min (6 min each), drop to 3 directions and 4 averages: 2 x 3 x 3 x 4 x 2.5 = 180 s per block. Precision ~5% per point. This is marginal for a 10% V or k change.
- Conclusion: the budget supports 3-4 blocks at good precision, or 10 blocks at marginal precision. Either way, the time course resolution is coarser than the temperature drift.

### 2.8 Controls essential for any interpretation

1. **Alive-state null**: repeated in-vivo blocks under anaesthesia for ~60 min before euthanasia, same timing, to get the drift distribution of V, k and rho with no death. The brief's null needs this, and it must be at least as long as the post-mortem arm.
2. **Sham animal kept alive** under the same anaesthesia and temperature management, scanned over the same hour without euthanasia.
3. **Temperature**: brain temperature by fibre probe throughout; D correction in the fit.
4. **Susceptibility**: a CO-Hb or saline-perfused arm, or measurement of blood oxygenation after death, is needed to separate deoxy-Hb decay from exchange.

### 2.9 What would be uninterpretable

- Any change in k with temperature uncontrolled or uncorrected.
- Any V change without a temperature record.
- Any change in fitted rho, if v_i is not constrained. rho = v_i/V, so a rise in V with a rise in v_i moves rho in a predicted way (rho falls 16% for V +30%, v_i +10%). A rho change is not evidence of degeneracy unless v_i is fixed or measured. The proposal's identifiability null ("rho cannot change in minutes") is therefore mis-specified and cannot be used as a test.
- Any result with no alive-state null and no sham.

### 2.10 Better version

- Ex vivo perfused slice (or cortex block) in an MR-compatible chamber, perfused with oxygenated buffer, temperature held at 37 C by feedback, ATP controlled by glucose withdrawal or pump block (ouabain), T measured in the tissue. This removes blood, perfusion, and in-magnet carcass cooling. It is a clean active-vs-passive test with temperature clamped.
- Requires an approved protocol; the in-vivo terminal version is not needed for the question.

**Verdict, Experiment 2: do not run as written. Run the ex vivo controlled-temperature version after Experiment 1.**

---

## 3. Order and dependencies

1. G2 E8 (calibration, one day) and G2 E1 (S/V-matched impermeable emulsion, plus E7 sequence floor on the same object).
2. Experiment 1 modified: emulsion (done in step 1), CO-Hb RBC at Hct 0.6 with and without pCMBS, ghosts if available. Decision rule above.
3. Experiment 2 ex vivo version only if step 2 shows the k-axis responds to a permeability manipulation with a k = 0 control that passes.

## 4. Uncertain or unverified items (kept explicit)

- RBC lifetime 37 C: 10-15 ms, from several sources, not from Latour 1994 full text (its exchange value was not in the abstract snippet).
- Latour 1994 PNAS, 91(4):1229-1233 [verified: PMC record]. S/V = 0.72 um^-1 [verified: abstract snippet].
- Deoxy-Hb Delta-chi 0.27 ppm [verified: ISMRM abstracts]; the 0.18-0.27 range is the real uncertainty.
- Stokes settling: upper bound; hindered settling not computed.
- Post-mortem first-hour ADC decline 30-50%: unverified.
- Tissue D temperature coefficient: not checked; water's 2.2%/K used.
- MCV and count ranges: [recall].
- Water-accessible fraction 0.70: [recall].
- Sphere approximation for G_R and dephasing: order of magnitude only.
- Searches used: 5 of 6 (Latour 1994; RBC exchange lifetime and Ea; deoxy-Hb susceptibility; post-mortem ADC; water D at 37 C).

## 5. Verdicts in one line each

- Experiment 1: run modified. Use an S/V-matched impermeable emulsion first, then CO-Hb RBCs with and without pCMBS, then ghosts. Drop the claim that the phantom is countable truth for D and v_i. Limit to b <= 2500, delta >= 5 ms at Delta = 15 ms, and Delta >= 35-40 ms if delta = 2-3 ms is wanted.
- Experiment 2: do not run in vivo. Run the ex vivo perfused, temperature-clamped version after Experiment 1. Any in-vivo version needs the alive-state null and a sham, and must correct D for measured temperature.
