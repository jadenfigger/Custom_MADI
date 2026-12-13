# Stage 1 — Blind Divergent Ideation (Opus)

Sources read: only the four files in `_board/0_ledger/`. Theses 1 and 2 are mechanistic and cross-disciplinary. Thesis 3 is the single slot used for a validation/identifiability angle, as the taboo guardrail allows.

---

## Thesis 1 (Conceptual / Mechanistic Bridge)

**Working title:** *Exchange Without Membranes: Diffusion-MRI "Water Exchange" in Gray Matter Is an Escape Rate From Connected Restriction*

**Core claim:** In gray matter, the PGSE-derived exchange rate and cell volume are two readouts of one window-dependent escape length ℓ(Δ). They obey k_app·V_app^{2/3} ≈ const·D₀, and membrane permeability adds only a minor correction.

**Field assumption challenged:** Consensus 2: k_io, 1/t_ex and AXR mainly report transmembrane permeation, and for MADI they report Na⁺/K⁺-ATPase flux.

**Evidentiary chain:**
- **Positive rates arise with no permeation at all.** Impermeable connected cells reject k_io = 0 with zero membrane crossings (F-20, A-19). Non-exchanging stick tissue returns 20–90 s⁻¹ (F-17, T-34). Impermeable 3D phantoms return 8–18 s⁻¹ (F-18, T-35). Noise-free NEXI signals with no exchange return 27–45 s⁻¹ (F-11).
- **Most of the human rate is needed just to cancel restriction.** F-10 shows that about 80% of the fitted rate goes to offsetting the k = 0 restriction ratio. The 69 s⁻¹ in F-07 is therefore mostly geometry.
- **Fitted volume tracks a local length, not the cell.** Adding processes raises true cell volume while fitted V falls (A-20, F-20). Constraining V to the true value costs a loss increase of about 240–300 (T-44). Connectivity changes the signal by up to 9.7σ_m, yet V_app is blind to it (A-21).
- **The link:** if a walker "exchanges" by leaving a restriction region of size ℓ through a geometric throat, then V_app ∝ ℓ³ and k_app ∝ D/ℓ². Shrinking the window shrinks ℓ. This predicts the cross-protocol pattern. The observed V ratio is about 0.5 (F-13), so the predicted k ratio is 0.5^{−2/3} ≈ 1.59. The observed k ratio is 1.46–2.25 (F-13, T-29).
- **The rate label is geometric.** The flux prefactor √(6/π) is geometry-specific (F-21, A-23), which fits a geometric reading of the label.
- **Precedents:** spine–shaft exchange across impermeable membranes (Chakwizira 2025/26), and pore-coupling cross-peaks in petrophysical NMR (lit §4.3).

**Why it matters outside this niche:** Water exchange MRI is being promoted as an in-vivo readout of metabolism and of the sodium pump. If the dominant term is topological, published "metabolic" contrasts across regions and diseases may mostly track neurite or spine connectivity. That would be a different and still valuable biomarker, but it is not an energetic one. The same scaling law would apply to any restricted-diffusion exchange measurement in porous or biological media.

**Single weakest link:** V and k are fitted jointly along a sloppy ridge (F-02, A-10). The k·V^{2/3} relation could therefore be an estimator correlation rather than physics. With amplitude fixed and noise corrected, the k ratio drops to 0.93–1.20 (A-11), which breaks the prediction. The decisive missing control is a set of impermeable connected substrates in which ℓ is varied while the k·V^{2/3} invariant is checked under fixed-amplitude fits. These substrates must pass the step-size gate that T-42 and A-32 currently fail.

---

## Thesis 2 (Second Distinct Conceptual Bridge)

**Working title:** *Diffusion Cytometry Is T₂-Filtered Cytometry: Echo Time, Not Diffusion Time, Drives the Cross-Scanner Cell-Size Shift*

**Core claim:** Most of the roughly 2× cortical "cell volume" difference between CDMD (TE 77 ms) and Connectome 2.0 (TE 53 ms) comes from echo-time reweighting of compartments with different T₂. The sign of the amplitude asymmetry and the high-b signal ordering can each be predicted from TE alone, and both contradict a diffusion-time explanation.

**Field assumption challenged:** Consensus 4 (T₂ differences and D_i ≠ D_e are secondary) and consensus 3 (estimates become protocol-invariant once δ and noise are modelled).

**Evidentiary chain:**
- **The amplitude asymmetry has the wrong sign for timing.** Free amplitude is 1.11 at TE 77 and 0.93 at TE 53 (A-05). Synthetic substrates without T₂ give about 1.15–1.2 on both protocols, so the asymmetry is absent from the model physics. An amplitude above 1 means too little low-b decay. That is what happens when a long TE suppresses a short-T₂, fast-diffusing pool. The b=50 excess above every library entry (A-03) is the same signature.
- **The high-b ordering contradicts timing.** Longer Δ lowers the signal in GM: S49/S19 = 0.903 (F-08). CDMD has the longer Δ, yet its high-b signal is higher: the C2/CDMD ratio is 0.55 at b = 9850, while the two agree at low b (A-17). Only a TE-dependent compartment weighting explains both facts at once.
- **The diffusivity knob is degenerate with amplitude.** Forcing D_i < D_e makes the fit monotonically worse (A-06). The diffusivity scale and amplitude are near-substitutes (A-05). The misfit behaves like a compartment-weight problem, not a diffusivity problem.
- **Timing-only tests fail their own predictions.** The V ratio of 0.42–0.58 matches neither the tissue nor the tracking prediction (A-11). WAND, which keeps TE fixed across Δ, reverses the direction (A-15).
- **Cross-field lens:** T₂–D correlation NMR in porous media (lit §4.3) separates pore populations by relaxation before interpreting diffusion.

**Why it matters outside this niche:** Every multi-site and multi-scanner microstructure study (SANDI, NEXI, axon diameter) compares acquisitions with different echo times. If apparent cell size is a T₂-filtered quantity, cross-site harmonisation and normative atlases must treat TE as a first-class covariate. "Invariant" cytometry would then need relaxation–diffusion encoding.

**Single weakest link:** The two datasets come from different subjects and scanners and use different reconstructions (A-18, Q1, F-12). The roughly 8% per 10 ms TE estimate is unmeasured, and the intra- versus extracellular T₂ contrast in cortex may be too small to reweight compartments enough. The killer experiment is a same-subject acquisition with fixed Δ and two TEs. Without it, the thesis rests on sign arguments.

---

## Thesis 3 (Consensus Inversion)

**Working title:** *The Repeatability Trap: In Sloppy Biophysical Models, Test–Retest Precision Is Anti-Informative About Identifiability*

**Core claim:** Under a bounded, sloppy signal manifold with a prior, test–retest variance falls as identifiability is lost, because estimates collapse onto prior or boundary attractors. A low wCV or high ICC can therefore be positive evidence of a non-identified biomarker. The retest-to-posterior variance ratio is a model-agnostic flag for this.

**Field assumption inverted:** Consensus 5: high repeatability plus tight CRLBs imply identifiability and accurate recovery.

**Evidentiary chain:**
- **Repeatability is best where information is worst.** Single-Δ arms have the lowest wCV in all 36 of 36 cells, yet the widest posteriors, with posterior-to-prior SD of 1.06–1.10 (F-04, A-08). The split-retest to posterior variance ratio is 0.005–0.20. In other words, estimates repeat far more tightly than their own uncertainty allows.
- **High ICC can coexist with no validity.** φ_soma has an ICC of 0.924–0.957 against a histology rank correlation of −0.083 (F-24, A-39). A shared-noise null alone produces r = 0.604 (T-32).
- **Stability can be anti-truth.** Single-Δ k_io correlates at r = −0.92 with the information-rich arm across subjects (A-10). Only the stiff combination v_i = ρV is identified (F-02).
- **Nominal Fisher precision is fragile and can mislead.** A 0.03–0.6% change to the Fisher diagonal halves the identifiable fraction (A-27). The Fisher-optimal design gives worse RMSE and 70.4% coverage of a nominal 90% interval (F-22, A-38, T-38).
- **Mechanism (lit §4.1–4.2):** sloppy-model hyperribbons plus manifold boundaries create attractors. Misspecification (A-01) concentrates posteriors on the wrong values.

**Why it matters outside this niche:** Repeatability is the gatekeeping criterion in QIBA-style biomarker qualification, in clinical-trial endpoint selection, and in much of systems-biology and pharmacometric parameter reporting. A general demonstration that the criterion can reward non-identifiability, together with a cheap diagnostic, would change how imaging biomarkers are qualified.

**Single weakest link:** Retest variance mixes physiological and positioning variance with estimator variance. The inversion could also depend on the prior, since a uniform prior in physical units with a hard v_i band (assumption 8) may create the attractor. Generality requires showing the same inversion in an independent model family, such as NEXI or SANDI, with a different prior parameterisation. It also needs a calibrated synthetic test–retest study in which truth is known and only noise is redrawn.
