# Literature assessment: what physically connects diffusion-MRI exchange to water transport?

**16 December 2026 · Organised by physical question · Research advice only**

## Evidence key

- **[R]** A quote-verified record exists in `docs/literature/distilled/`, checked against the certified full text in `docs/papers/extracted/`.
- **[L]** A lead only: agent summary, abstract or secondary source. Do not use [L] items to support a decision.
- **[C]** A record that was already in the corpus before this search.

**Rate conventions.** τ_i and k_io = 1/τ_i are one-way. Kärger 1/τ = k_io + k_oi is two-way. FEXI AXR is two-way. Obata's τ_MRI = F_ex·t_in is two-way. CARS and Mn-doping times are one-way washout times. Compare like with like (see `docs/literature/INDEX.md` §1).

## Q1. Has any MRI exchange estimate been checked against an independent measurement of water transport in the same system?

**Once, ordinally, in cells.**

- **Obata 2018 [R]** compared multi-Δ PGSE (7 T, Δ 40/70/100 ms, b ≤ 8000) with CARS H2O→D2O washout in CHO cells with and without AQP4.
  - Both methods rank AQP4 cells faster.
  - The convention-matched one-way times differ. MRI t_in is 89.5 vs 61.1 ms. CARS gives 152 vs 87.7 ms. MRI is **1.4–1.7× shorter**.
  - The paper's headline τ_MRI (55.1 vs 39.2 ms) is a two-way composite and is 2.2–2.8× shorter.
  - The MRI statistics are five repeat scans of **one pellet per genotype**.
  - MRI used a packed pellet; CARS used sparse cells.
  - Restriction enters only through an assumed D_in ∝ 1/T_d.
  - The authors list invisible short-T2 water, heating, too short a T_d range and the packing difference as candidate reasons. None was tested.

**What this establishes.** A two-level permeability contrast at matched cell size (6–7 µm radius) moves both readouts in the same direction.

**What it does not establish.** Quantitative accuracy, or separation of exchange from geometry. Geometry was held fixed, not varied.

**Nothing comparable in brain.**

- The only non-diffusion brain-cell τ_i is relaxation-based: Yang 2018 [R]. Perfused cultured neurons gave 0.75 ± 0.05 s and astrocytes 0.57 ± 0.03 s at 36.5 °C, with no contrast agent and no diffusion encoding. It still depends on a two-site slow-exchange model, residual extracellular signal is about 3× the intracellular signal, and no diffusion MRI was run on the same system.
- In vivo rat contrast-agent relaxography gives about 0.55 s (Quirk 2003 [L]).
- Human ASL-qBOLD gives "tens of seconds" (He 2012 [L]).
- Diffusion-based cortical exchange times are tens of milliseconds (NEXI and DEXSY records [C]). The "independent" references disagree with each other by orders of magnitude, before diffusion MRI enters.

**Red cells are the historical precedent.** NMR (Mn-doping) and THO tracer P_d agree only after corrections for rouleaux, model and dopant. Another laboratory's NMR values sit about 10× lower (Avilova & Volkov 2023 review, Pirkle 1979 [L]).

**SRS D2O imaging is not a transmembrane reference.** Shinotsuka 2023 [R] imaged D2O entering 300 µm acute cortical slices. Time constants were tens of seconds, governed by penetration into the slice. The authors found no intracellular versus extracellular difference, no neuron versus astrocyte difference and no AQP4-knockout difference at that resolution. Water dynamics stayed steady through development and OGD. This sets an upper bound on what optical D2O methods resolve in tissue. It does not measure transmembrane exchange.

## Q2. Does a change in geometry produce an apparent change in exchange in real physical systems, not only in simulation?

**Yes. This is experimentally established, qualitatively, in three independent systems.**

1. **Packing in yeast.** Schillmaier 2023 [R]: one stock at one temperature, three centrifugation settings, AXR 1.80 → 3.08 s⁻¹. That is about 50× the within-session CV of 3.4%. Batch-to-batch AXR ranged from 1.48 to 2.12 s⁻¹.
   - The paper contradicts itself on the **direction**: the Results text, figure caption and fit model point one way; Table 2 and the Conclusions the other.
   - The magnitude is unambiguous. No independent permeability was measured, so "pure geometry" is an inference.
2. **Tonicity and volume in neural tissue.** Williamson 2023 [C], 2025 bioRxiv [C], 2025 Magn Reson Lett [R], Ravin 2026 [C].
   - Ouabain lowers AXR by about 70%. Osmolytes restore it while the pump stays blocked.
   - Activation energy shifts between pathways.
   - ADC tracks the optical volume proxy better than AXR does.
   - The same group reversed its own 2023 active-transport reading. They now attribute the changes to tonicity-weighted multisite passive exchange, and state that no ground truth exists.
3. **Aquaporin-4 knockout.** Urushihata 2021 [R] reports about 2.5× longer τ in knockout ischemic cortex. Fitted F_in and D_ex and contralateral ADC also differ. Independent TMA work reports a larger extracellular volume fraction in knockout mice (about 0.18 → 0.23; Yao 2008 [L], Gomolka 2023 [L]). A genotype contrast is therefore a joint permeability-and-geometry contrast.

**Theory agrees, in simulation only.**

- Impermeable geometry yields apparent FEXI or DEXSY exchange: Kiselev & Li 2026 [C], Khateri 2022 [L], Cai/Williamson/Basser 2026 [L], Şimşek 2026 spines [C].
- The Kärger fit overestimates exchange time at high permeability: Fieremans 2010 [R].
- AXR cannot be attributed to permeability without the cell structure: Ludwig 2021 [L].

These overlap with the project's own simulation results (see the campaign synthesis). The internal work is novel as a quantified, dictionary-specific demonstration, **not** as a qualitative claim.

## Q3. Do different exchange methods agree on the same specimen?

**Not quantitatively.**

| Comparison | What was found |
|---|---|
| Constant-gradient PGSTE vs FEXSY, same yeast samples at 25 °C (Scher 2026 [R]) | τ_i about 574 vs 368 ms fresh, and 337 vs 146 ms fixed. Both methods are reproducible. In optic nerve, forcing a full recovery plateau inflates τ about tenfold. |
| FEXI vs constant gradient, saponin-treated K562 cells (Tian 2017 [R]) | r = 0.75 across three groups. Simulation shows FEXI·f_ex about 40% high above 5 s⁻¹. Constant gradient underestimates by up to 31% in small cells. |
| FEXI vs DKI(t), fixed ex vivo mouse, n = 7 (Li 2023 [R]) | Two kurtosis models fit the corpus callosum equally well (F-test) yet give τ_ex 232 vs 18 ms. Only radial AXR vs the 2-parameter 1/τ_ex correlates. Cortex mixes structure and exchange inseparably. |
| Eriksson 2017 [R] | Ignoring the intra/extracellular T2 difference (16–18 vs 35–52 ms) is predicted to bias τ_i by about 20%. |

Methods that agree in rank but differ by 1.5–3× in value on the same specimen are the norm.

## Q4. Which independent measurements can serve as a physical reference, and for which quantity?

| Reference | Quantity | Extra assumptions needed to compare with MRI | Status |
|---|---|---|---|
| CARS H2O/D2O, single cell (Ibata 2011 [L], Obata [R]) | One-way washout time τ; P_d via per-cell S/V | Well-mixed cytoplasm (Potma 2001 [L] reports a slow near-membrane layer); D2O replacement time of about 16 ms; temperature; sparse vs packed cells | Best cell-level reference. Not applicable to intact tissue. |
| Relaxation τ_i (Yang [R]; contrast agent: Quirk [L], Zhang 2011 [L]) | One-way τ_i | Two-site exchange; agent confinement; fast intracompartment mixing; known fractions; still MRI | Independent of diffusion encoding, not of MRI physics |
| Mn-doping NMR / THO tracer (red cells) [L] | P_d | V/A; unstirred layers (THO); dopant level (Mn) | Historical agreement only after corrections |
| Stopped-flow / calcein / swelling [L] | **P_f** (osmotic) | P_f/P_d ratio (about 1 for bilayer, ≫ 1 for channels: about 21 in squid axon) | A different quantity; not a direct reference |
| TMA+, SUSHI, cryo-EM [L] | Extracellular fraction α, tortuosity, geometry | Fixation correction for EM (aldehyde EM loses extracellular space; Kinney's 0.20 is imposed) | The right reference for the **geometry** arm of the question |
| SRS D2O (Shinotsuka [R]) | Tissue D2O penetration (tens of seconds) | n/a | Too slow and coarse for transmembrane exchange |

**Conversions add bias.**

- P_d = V/(A·τ) requires known V/A and well-mixed cells.
- Lifetime-derived permeability underestimates true permeability by a reported 39% in oocytes (Sehy 2002 [L]).
- Many papers take V/A from sphere models or literature volumes (Zhang 2011, Yang).

## Q5. Is a single transmembrane exchange rate the right physical target?

**The evidence increasingly says it is not well defined on its own.**

- **Several pathways.** Measured "exchange" mixes transmembrane, intracellular geometric (soma–process) and tonicity-weighted pathways. The rate depends on encoding window and analysis variant (Kiselev & Li [C]; Williamson 2025 [C][R]).
- **Active versus passive.** The active-transport interpretation (Zhang 2011 [L], Bai 2018/2019 [L]) is contested by osmolyte-controlled experiments in neural tissue [C]. The authors on both sides leave the cell-suspension and contrast-agent discrepancy explicitly unresolved.
- **Better-founded observables exist.**
  - **Ratios or signs** of change under a controlled, independently verified perturbation (Obata, Eriksson).
  - **Structural-class signatures:** the long-time D(t) exponent is independent of permeability, while permeability sets the amplitude (Papaioannou 2017 [L], physical phantoms).
  - **Short-time S/V.**
  - **Impermeable intracellular metabolites** as a restriction-only internal control. In Mougel 2024 [R], metabolite kurtosis rises with diffusion time while water kurtosis falls. Even with that control, exchange could not be separated from structural disorder (NEXI/SMEX τ 1.7 ± 4.9 ms).

## Q6. What has already been answered?

| Question | Status |
|---|---|
| Can impermeable geometry produce apparent exchange in FEXI, DEXSY or PGSE? | **Answered, yes**, in simulation by several groups and in the project's own work |
| Does AXR change with packing, temperature, tonicity and aquaporin manipulation? | **Answered, yes**, in yeast, cells and spinal cord |
| Do MRI exchange estimates track a genetic permeability contrast in the right direction? | **Answered, yes**, in two cell systems (Obata, Eriksson), with no geometry variation |
| Can diffusion MRI quantitatively recover permeability when geometry also varies, with an independent reference? | **Not answered.** No crossed permeability × geometry experiment with an independent reference was found. |
| Is there a non-MRI one-way residence time in intact brain? | **Not available.** The candidates are MRI-relaxation-based and mutually inconsistent. |
| Is there a non-identifiability theorem for permeability versus geometry? | **None found** (Agent 6). The literature is simulation-driven. |

## Q7. What is missing, and what would falsify the current interpretation?

1. **A crossed experiment** of permeability (genetic, chemical or temperature) × geometry (packing or osmotic volume) × sham, with an independent per-condition reference for each axis: CARS or relaxation for transport, microscopy or counting for geometry. No such experiment was found. The closest pieces are separate papers from different laboratories: Obata (transport at fixed geometry) and Schillmaier (packing at nominally fixed transport).
2. **A falsifying result for the project's interpretation.** Suppose a published or obtainable crossed dataset showed that a diffusion-only analysis recovers the independently measured transport ratio across geometry changes, with the error below the reference uncertainty. Then the project's "geometry mimics exchange" warning would be overstated for that encoding regime. The Obata data are the only existing material that could start this test, and they cover only one geometry.
3. **Not verified, and decision-relevant.**
   - Thelwall 2002 (independent knobs?).
   - Ibata 2011 (CARS reference details).
   - Yao 2008 (knockout extracellular volume).
   - The Papaioannou phantom permeability calibration.
   - All four are on the upload list.
