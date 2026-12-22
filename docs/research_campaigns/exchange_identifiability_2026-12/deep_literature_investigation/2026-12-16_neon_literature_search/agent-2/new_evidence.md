# Curated Assessment of Genuinely New Evidence

Organized by the central scientific questions (Objectives A–H). Every entry represents either a genuinely new discovery not covered by the prior briefing or a consequential overlooked implication of a previously cited record.

---

## Objective A — Independent Connections Between Diffusion MR and Microscopic Water Transport

### A1. The Historical Human Erythrocyte Triple-Validation Benchmark (THO Flow-Tube + $\text{Mn}^{2+}$ $T_2$ NMR + PFG NMR)
- **Citation & Links:** Brahm (1982), *J. Gen. Physiol.* 79(5):791–819 (`DOI: 10.1085/jgp.79.5.791`, `https://pmc.ncbi.nlm.nih.gov/articles/PMC2215506/`); Conlon & Outhred (1972, 1978), *BBA* 288:354 & 511:408 (`DOI: 10.1016/0005-2736(72)90256-8`); Andrasko (1976), *BBA* 428:304 (`DOI: 10.1016/0304-4165(76)90038-6`).
- **Primary Evidence:** Brahm measured diffusional water permeability $P_d = 2.35 \times 10^{-3}\text{ cm/s}$ in human erythrocytes and resealed ghosts using a continuous-flow tritiated water (THO) tube, with reversible inhibition by the aquaporin-1 blocker pCMBS. Conlon & Outhred measured intracellular water lifetime ($\tau_i \approx 10\text{ ms}$, $k_{\text{out}} \approx 100\text{ s}^{-1}$) via extracellular $\text{Mn}^{2+}$-doped $T_2$ NMR (a pure relaxation contrast with zero diffusion gradients), and Andrasko measured $P_d$ via pulsed-field-gradient (PFG) NMR on the same cell type.
- **Access Status:** Brahm (1982) open access (`PMC2215506`); Conlon & Outhred (1972/1978) and Andrasko (1976) paywalled (queued in `ACCESS_NEEDED.md`).
- **What Is Genuinely New:** The prior search treated paired independent water-turnover calibration as largely nonexistent outside Obata et al. (2018) and yeast studies. Erythrocytes remain the only cellular system where isotope tracer efflux, orthogonal paramagnetic-relaxation NMR, diffusion NMR, independent surface-to-volume ratio ($A/V$), and selective channel inhibition (pCMBS) have all been cross-calibrated.
- **Assumptions Required:** Converting $\tau_i$ to $P_d$ requires uniform intracellular mixing (valid for thin biconcave RBCs at $\tau_i \approx 10\text{ ms}$) and known $V_i/A$; $\text{Mn}^{2+}$ must remain strictly extracellular without altering membrane permeability.
- **Project Conclusions Affected:** Directly supplies the missing "tractable barrier system" sought in `exchange_identifiability_synthesis.md` and solves the PI Briefing's PhD risk of building an unvalidated tracer assay from scratch.
- **Strongest Alternative Explanation:** RBCs lack neuronal branching, organelles, and slow-mixing cytoplasm; validating diffusion MRI on RBCs establishes a *necessary* physical calibration, not *sufficiency* for cerebral cortex.
- **Most Informative Use:** **A. Direct physical calibration & B. Controlled mechanistic discrimination** — run a 2×2 factorial experiment (hematocrit/packing × pCMBS AQP1 block) pairing $\text{Mn}^{2+}$ $T_2$ NMR and diffusion MRI on identical RBC/ghost aliquots.

### A2. Repeatable Optical $\text{H}_2\text{O}/\text{D}_2\text{O}$ Exchange in 3D Multicellular Cysts (CARS Microscopy)
- **Citation & Link:** Yu et al. (2013), *Scientific Reports* 3:2745 (`DOI: 10.1038/srep02745`).
- **Primary Evidence:** Rapid $\text{H}_2\text{O}/\text{D}_2\text{O}$ bath exchange imaged by Coherent Anti-Stokes Raman Scattering (CARS) microscopy at 4 ms/line across spherical MDCK epithelial cysts in Matrigel. Three repeated exchange cycles yielded reproducible luminal ($P_d = 4.2\text{–}4.3 \times 10^{-3}\text{ cm/s}$) and basolateral ($P_d = 4.4\text{–}4.9 \times 10^{-3}\text{ cm/s}$) diffusional permeabilities without osmotic gradients.
- **Access Status:** Open access.
- **What Is Genuinely New:** Extends the Obata (2018) single-cell CARS reference to 3D multicellular spherical geometries with demonstrated repeat precision.
- **Assumptions Required:** Multi-shelled 3-compartment diffusion model; external bath switching must be faster than cellular turnover (unstirred-layer control).
- **Project Conclusions Affected:** Demonstrates that non-osmotic optical isotope turnover is feasible as a reference assay when paired with MRI on matched aliquots.
- **Strongest Alternative Explanation:** External bath replacement time (~20 ms in Obata 2018) limits accuracy for very fast-exchanging systems ($\tau_i < 30\text{ ms}$).
- **Most Informative Use:** **H. Experimental platform / reference assay** for cells with moderate-to-slow turnover ($\tau_i \gtrsim 50\text{ ms}$).

---

## Objective B & E — Mathematical Relationships and Defensible Partial-Identification Observables

### B1. Model-Free Lower Bound on Mean Multi-Compartment Kärger Exchange Rate from Kurtosis Time-Dependence
- **Citation & Links:** Jensen (2024), *Magn. Reson. Med.* 91:1122–1135; Jensen, Voltin & Falangola (2024), *Imaging Neuroscience* 2:imag_a_00335 (`DOI: 10.1162/imag_a_00335`, `PMC12176371`); Jensen (2025), *Magn. Reson. Med.* 94(5):2249–2257 (`PMC12225693`).
- **Primary Evidence:** For an arbitrary $N$-compartment Kärger model (symmetric negative semi-definite exchange matrix), Jensen proved a general lower bound on the mean exchange rate $R_{\text{KM}} = \sum_{n=2}^N \frac{\kappa_n}{K_0 \tau_n}$ directly from the logarithmic time derivative of diffusional kurtosis $K(t)$, with an explicit finite-pulse-duration correction in Jensen (2025). Applied to in vivo mouse brain, it yields $R_{\text{KM}} \ge 46.1 \pm 11.0\text{ s}^{-1}$ in dorsal hippocampus and $\ge 20.5 \pm 8.5\text{ s}^{-1}$ in cortex. The logarithmic slope of $D(t)$ ("diffusion elasticity") serves as a built-in diagnostic of whether the Kärger regime holds.
- **Access Status:** Open access (`PMC12176371`, `PMC12225693`).
- **What Is Genuinely New:** Completely absent from the prior search. Directly resolves the project's multi-rate heterogeneity dilemma (`E-WIN`) by replacing fragile point estimation of a single rate with a **mathematically guaranteed lower bound** that holds for arbitrary numbers of exchanging compartments.
- **Assumptions Required:** Barrier-limited Kärger regime (constant compartment diffusivities; verified via small diffusion elasticity of $D(t)$), equal compartment $T_2$ relaxation, and negligible non-Kärger geometric restriction over the fitted time window.
- **Project Conclusions Affected:** Strengthens the PI Briefing's shift toward **interval/bound reporting** over point estimation of $k_{io}$, and offers an immediate, low-cost observable to compute on existing multi-$T_d$ datasets.
- **Strongest Alternative Explanation:** In gray matter, **non-permeative dendritic-spine geometric exchange** (Şimşek et al. 2026) and intracompartmental restriction can also cause $K(t)$ to decay with $t$, so $R_{\text{KM}}$ bounds *total* diffusive mixing across mobility environments, not specifically *transmembrane* permeation.
- **Most Informative Use:** **G. Mathematical identifiability / partial-identification observable.**

### B2. Encounter-Based Boundary Local Time Formalism (Exact Decoupling of Geometry from Permeability)
- **Citation & Links:** Grebenkov (2020), *Phys. Rev. Lett.* 125:078102 (`DOI: 10.1103/PhysRevLett.125.078102`, `https://hal.science/hal-02988862/document`); Grebenkov (2025), `arXiv:2411.10220` & Grebenkov & Ward (2025), `arXiv:2509.17394`.
- **Primary Evidence:** Reformulates diffusion with Robin boundary condition ($-D \partial_n G = \kappa G$) via reflected Brownian motion and its **boundary local time $\ell_t$** (rescaled number of boundary encounters). First exit occurs when $\ell_t$ crosses an independent random threshold $\hat{\ell} \sim \text{Exp}(\kappa/D)$. In `arXiv:2411.10220`, Grebenkov introduces an exact "escape-from-a-layer" walk-on-spheres Monte Carlo algorithm that eliminates finite-step-size boundary-crossing bias.
- **Access Status:** Open access (HAL + arXiv).
- **What Is Genuinely New:** Provides the exact mathematical structure separating *geometry + bulk diffusion* (entirely encoded in the reflected trajectory and $\ell_t$) from *surface permeability $\kappa$* (the Laplace transform variable dual to $\ell_t$), and generalizes naturally to non-Markovian / encounter-dependent permeation.
- **Assumptions Required:** Smooth or piecewise-smooth reflecting boundaries; constant bulk diffusivity inside domains.
- **Project Conclusions Affected:** Directly diagnoses and fixes Custom_MADI's known Monte Carlo crossing-convention discrepancy (29.99 counted events/s vs. 21.71 s⁻¹ nominal library formula in `2026-12-16_PI_BRIEFING.md`) and eliminates step-size artifacts in future forward models.
- **Strongest Alternative Explanation:** Decoupling in the *forward* model does not automatically guarantee *inverse* identifiability when only finite-SNR PGSE echoes are observed.
- **Most Informative Use:** **D. Forward-model validation & G. Mathematical foundation** for PhD theory.

### B3. Short-Time $O(\sqrt{t})$ vs. $O(t)$ Separation of $S/V$ from Permeability, and Free-Waveform Restriction–Exchange Space $(V_\omega, \Gamma)$
- **Citation & Links:** Sen (2003), *J. Chem. Phys.* 119:9871 (`DOI: 10.1063/1.1611477`); Moutal, Maximov & Grebenkov (2019), `arXiv:1811.01568`; Ning et al. (2018), *J. Chem. Phys.* (`PMC5821513`); Chakwizira et al. (2023), *NMR Biomed.* (`PMC10078514`) & *J. Magn. Reson.* (`PMC10104199`).
- **Primary Evidence:** At short diffusion times, $D(T)/D_0 = 1 - \eta \frac{4}{3\sqrt{\pi}} \frac{S}{V}\sqrt{D_0 T} + O(T)$: $S/V$ enters at $O(\sqrt{T})$ independent of permeability $\kappa$, while $\kappa$ and wall curvature enter together at $O(T)$. Moutal et al. (2019) showed that spherical tensor encoding eliminates orientation/shape dependence of $\eta$, and finite gradient waveforms require a correction factor $\tau^{(3)}$ to avoid underestimating $S/V$. In the cumulant regime, Ning et al. (2018) and Chakwizira et al. (2023) mapped arbitrary gradient waveforms onto a 2D **restriction–exchange space** $(V_\omega, \Gamma)$ that varies exchange weighting $\Gamma$ at fixed restriction weighting $V_\omega$ (and vice versa), demonstrating human feasibility at 80 mT/m.
- **Access Status:** Moutal, Ning, and Chakwizira open access (arXiv/PMC); Sen (2003) paywalled (queued in `ACCESS_NEEDED.md`).
- **What Is Genuinely New:** Gives concrete, physics-grounded acquisition axes ($O(\sqrt{T})$ spherical-encoded $S/V$ + orthogonal $(V_\omega, \Gamma)$ free waveforms) that directly target the geometry-vs-exchange degeneracy in `exchange_identifiability_synthesis.md`.
- **Assumptions Required:** Short-time limit requires $\sqrt{D_0 T} \ll R$; $(V_\omega, \Gamma)$ linear exchange expansion requires $k\Gamma \ll 1$ (underestimates large $k$).
- **Project Conclusions Affected:** Explains why single-diffusion-encoding (SDE) multi-$\Delta$ protocols (like CDMD) suffer severe geometry–exchange confounding and defines the exact waveform comparator needed to beat equal-cost repeats.
- **Strongest Alternative Explanation:** Ultra-short $T$ needed to isolate $O(\sqrt{T})$ in sub-micron neurites exceeds clinical gradient hardware; $O(T)$ still entangles permeability with curvature.
- **Most Informative Use:** **G. Mathematical identifiability & Acquisition design.**

### B4. Fundamental SNR Resolution Limit of Multi-Exponential Inversion
- **Citation & Link:** Istratov & Vyvenko (1999), *Rev. Sci. Instrum.* 70(2):1233–1257 (`DOI: 10.1063/1.1149581`), synthesizing Bertero, Boccacci & Pike.
- **Primary Evidence:** Because the Laplace kernel $e^{-\lambda t}$ is exponentially band-limited in Fourier space, two exponential decay components can be resolved only if their rate ratio exceeds an intrinsic SNR-dependent resolution limit $\delta(\text{SNR})$ (dependent on prior domain width $b_0/a_0$). No numerical algorithm can surpass this limit.
- **Access Status:** Paywalled (queued in `ACCESS_NEEDED.md`).
- **What Is Genuinely New:** Anchors Custom_MADI's empirical Phase 1 discrimination ceiling ($\le 65.9\%$) and `E-WIN` multi-rate ambiguity in a universal theorem of inverse Laplace transforms.
- **Assumptions Required:** Linear superposition of positive exponentials with additive noise.
- **Project Conclusions Affected:** Reinforces stopping estimator-only optimization on fixed acquisitions; motivates partial-identification bounds (B1) and orthogonal physical contrasts.
- **Strongest Alternative Explanation:** Tight, independently measured physical priors (narrowing $b_0/a_0$) can modestly improve $\delta(\text{SNR})$—quantifying exactly how much independent structural precision is worth.
- **Most Informative Use:** **G. Mathematical identifiability bound.**

---

## Objective G — Findings That Falsify, Constrain, or Challenge Existing Project Assumptions & Proposals

### G1. Localization-Driven Apparent Exchange in a Single Impermeable Slab (Directly Constrains the PI Briefing's #1 Proposal)
- **Citation & Links:** Cai, Williamson & Basser (March 2026), `arXiv:2603.27907` / `PMC13119342` (`DOI: 10.48550/arXiv.2603.27907`).
- **Primary Evidence:** Using exact matrix-operator Bloch–Torrey solutions, the authors proved that **a single 1D impermeable reflecting compartment with zero membranes, zero geometric heterogeneity, and zero relaxation** produces a clean, nearly monoexponential DEXSY and FEXSY decay ($\text{RMSE} \approx 1.0 \times 10^{-6}$, visible contrast $\beta_1 \ge 0.02$) with apparent first-order exchange rate $k \approx \pi^2 D/L^2$ (the first non-zero Neumann Laplacian eigenvalue) in the **localization regime** ($\ell_g = (D/\gamma g)^{1/3} \lesssim L$).
- **Access Status:** Open access (`arXiv:2603.27907`, `PMC13119342`).
- **What Is Genuinely New:** Published after the project's prior search—by the **exact authors of Williamson et al. (2019)**! At Williamson 2019's static gradient $g = 15.3\text{ T/m}$ ($D_0 = 2.15 \times 10^{-9}\text{ m}^2/\text{s}$), the dephasing length is $\ell_g \approx 0.81\ \mu\text{m}$, squarely inside the $0.2\text{–}1.4\ \mu\text{m}$ spinal-cord structures probed in that dataset.
- **Assumptions Required:** Reflecting 1D slab; constant gradient spin echo (CGSE); generalized in appendices to full 2D DEXSY ILT and FEXSY.
- **Project Conclusions Affected:** **Materially revises the interpretation of the PI Briefing's #1 recommended action** (rank-2 test on Williamson 2019 `elife-51101-fig3-data1-v2.mat`). Because localization excites primarily the slowest non-zero Laplacian eigenmode ($\pi^2 D/L^2$), a single impermeable compartment can *pass* a rank-2 / single-recovery-curve test with $\text{RMSE} \approx 10^{-6}$! Passing rank-2 on Williamson 2019 therefore cannot isolate transmembrane exchange; only a *reproducible failure* of rank-2 (after controlling for bath, drift, and relaxation) remains mechanistically informative.
- **Strongest Alternative Explanation:** Real spinal cord contains both permeable membranes and localized restricted domains, which interact because localization biases surviving signal near barriers (explicitly noted by Cai et al. 2026).
- **Most Informative Use:** **B. Controlled mechanistic discrimination & G. Counterexample** — elevates the priority of verifying whether rank-2 *fails* in Williamson 2019, and rules out treating 15.3 T/m static-gradient DEXSY as a clean membrane-permeability reference.

### G2. Dendritic Spines Produce Indistinguishable 1–50 ms Apparent Exchange in Gray Matter SDE
- **Citation & Links:** Şimşek, Chakwizira, Nilsson & Palombo (2025/2026), *NMR Biomed.* 39(10):e70382 (`arXiv:2506.18229`, `PMID: 42727943`); Chakwizira, Şimşek, Szczepankiewicz, Palombo & Nilsson (2025/2026), `arXiv:2504.21537`; Code: `https://github.com/kdrsimsek/dendriticSpines_exchange`.
- **Primary Evidence:** Using Monte Carlo simulations and narrow-escape theory, impermeable spiny dendrites generate spine-to-shaft diffusive exchange times of **1–50 ms**—overlapping cortical NEXI estimates (~20–45 ms, Uhl et al. 2024 `PMC12247613`). Even an extended 3-compartment Kärger model incorporating both spine-shaft exchange and transmembrane permeation **cannot uniquely disentangle membrane permeability from spine volume fraction** in single diffusion encoding (SDE). Moreover, spines increase dendritic $S/V$ by **24–60%**, biasing permeability conversion from $k_{\text{out}}$.
- **Access Status:** Open access (arXiv + public GitHub code).
- **What Is Genuinely New:** Resolves the project's inconclusive Study C (neck-vs-wall) and failed connected-cell convergence check with a rigorous, published analytical + Monte Carlo proof specifically for cortical gray matter.
- **Assumptions Required:** Idealized spiny cylinder morphologies; uniform bulk intracellular diffusivity.
- **Project Conclusions Affected:** Directly challenges any interpretation of human cortical SDE exchange rankings (including CDMD and NEXI) as purely transmembrane permeability; elevates the companion DDE/FWF paper (`arXiv:2504.21537`) as a testbed for separating geometric from permeative exchange.
- **Strongest Alternative Explanation:** Spine density varies across cortical layers and species; independent 3D EM (H01, Shapson-Coe 2024) can bound realistic cortical spine fractions.
- **Most Informative Use:** **B. Controlled mechanistic discrimination & C. Structural constraint.**

### G3. Experimental Overturn of Active Water Cycling via Osmolyte Rescue
- **Citation & Links:** Williamson et al. (2023), *PNAS Nexus* 2(3):pgad056 (`DOI: 10.1093/pnasnexus/pgad056`) vs. Williamson et al. (2025), *Magn. Reson. Lett.* (`DOI: 10.1016/j.mrl.2025.200225`, `PMC12154793`, `bioRxiv 2024.12.12.628254v3`).
- **Primary Evidence:** In 2023, ouabain inhibition of $\text{Na}^+/\text{K}^+$-ATPase cut spinal-cord DEXSY AXR by **71 ± 8%** (140 → 36 s⁻¹), echoing Bai et al. (2019, `PMC6289733`, 45% drop in shutter-speed $T_1$). In 2024–2025, Williamson et al. showed that adding membrane-impermeable extracellular osmolytes **rescued AXR even while $\text{Na}^+/\text{K}^+$-ATPase remained inhibited**, demonstrating that cell swelling and ECS shrinkage—not active water pumping—drove the massive AXR drop.
- **Access Status:** Open access (PNAS Nexus / PMC / bioRxiv).
- **What Is Genuinely New:** The prior briefing cited `10.1016/j.mrl.2025.200225` only in passing as a multi-environment model, missing this decisive falsification of pharmacological perturbation as a permeability ground truth.
- **Project Conclusions Affected:** Confirms that any biological perturbation (ouabain, OGD, fixation, osmotic stress) must independently monitor cell volume and ECS fraction ($f_e$), because pure packing shifts can change apparent exchange by >70% at constant passive permeability.
- **Most Informative Use:** **F. Nuisance / experimental-design constraint.**

### G4. Multi-Modality Discrepancies in Identical Specimens (FEXI vs. DKI($t$), FEXI vs. CG-SDE, Rician Floor, Crusher Gradients)
- **Citation & Links:** Zhang et al. (2023), *MRM* (`PMC9892228`); Tian et al. (2017), *MRM* (`DOI: 10.1002/mrm.26515`); Scher, Reuveni & Cohen (2026), *NMR Biomed.* (`PMC12883707`); Uhl et al. (2024), *Imaging Neurosci.* (`PMC12247613`); Powell et al. (2023), *MAGMA* (`PMC10071630`); Jallais et al. (2026), *Imaging Neurosci.* (`arXiv:2508.19478`).
- **Primary Evidence:** (1) In identical ex vivo mouse brains, FEXI AXR and DKI($t$) $1/\tau_{\text{ex}}$ correlate radially in corpus callosum but **diverge in cortex** (Zhang 2023). (2) In perfused cells, FEXI overestimates exchange relative to CG-SDE (Tian 2017). (3) In optic nerve, fixation shifts FEXSY $\tau_i$ from $530 \pm 125\text{ ms}$ to $387 \pm 104\text{ ms}$ (Scher 2026). (4) Unmodeled Rician noise floor mimics a stationary "dot" compartment in human cortex (Uhl 2024), and unmodeled crusher gradients bias FEXI AXR (Powell 2023). (5) Simulation-based Bayesian inference (uGUIDE) exposes severe posterior multimodality in NEXI/SANDIX (Jallais 2026).
- **Project Conclusions Affected:** Demonstrates that Custom_MADI's cortical disagreement is not an isolated bug of V0—it reflects a field-wide identifiability and standardization barrier in gray matter.

---

## Objective C, D & F — Overlooked Experimental Systems, Cross-Disciplinary Analogues, and Public Datasets

### C1. AQP1-IRES-GFP Engineered Mammalian Cell Panel (Clean Permeability Perturbation)
- **Citation & Link:** Miller et al. (2023), *Nature Communications* (`DOI: 10.1038/s41467-023-41913-5`, `PMC10659288`).
- **Primary Evidence:** Lentiviral AQP1-IRES-GFP vs. GFP-only controls across 5 distinct mammalian cell lines (HT22, J774A.1, Jurkat, MDA-MB-231, MIN6), FACS-sorted for uniform expression, yielding **79.4% to 162.5%** diffusivity increases with verified absence of cytotoxicity or unfolded-protein response.
- **Most Informative Use:** **A/B. Controlled biological permeability perturbation** at matched cell type and viability, ideal for pairing with extracellular paramagnetic $T_1$/$T_2$ $\tau_i$ or CARS $\text{H}_2\text{O}/\text{D}_2\text{O}$.

### C2. Track-Etched Permeable Polycarbonate Film Stack Phantom (Zero-Biology Calibration)
- **Citation & Link:** Fieremans & Lee (2018), *NeuroImage* (`PMC6175674`), citing a dedicated 1D stack of polycarbonate films perforated with tunable submicron holes.
- **Most Informative Use:** **D. Forward-model validation** — provides independently known pore geometry and effective permeability with zero biological drift, active transport, or osmotic swelling, and allows a direct sealed-vs-perforated control at identical slab spacing.

### D1. Nanoscale 3D Human Cortex EM (H01) & Paired Rat dMRI + 3D SBEM (Etsin Fairdata)
- **Citation & Links:** Shapson-Coe et al. (2024), *Science* 384:eadk4858 (`PMC11718559`); Abdollahzadeh et al. (2024), `arXiv:2310.04608` (`https://etsin.fairdata.fi/dataset/29e410dc-5d58-45ac-a716-ce1a38b46037`).
- **Most Informative Use:** **C. Independent structural constraint** — H01 supplies empirical human cortical soma sizes, $S/V$, and spine densities across layers 1–6 to bound realistic impermeable cortical rivals, while Etsin Fairdata provides open paired ex vivo dMRI + 3D SBEM rat brains.

### F1. Nanoporous Zeolite Surface-Barrier Paradigm & Stopped-Flow Assay Pitfalls
- **Citation & Links:** Heinke et al. (2007), *Phys. Rev. Lett.* 99:228301; Chmelik, Heinke, Valiullin & Kärger (2011), *J. Chem. Phys.* 135:184201; Gabba et al. (2021), *Soft Matter* (`PMC8691418`).
- **Primary Evidence:** In zeolite physics, separating **surface-barrier permeability** from **intracrystalline diffusion** succeeded only by pairing PFG NMR with spatially resolved transient microimaging (interference/IR microscopy). Conversely, membrane biophysics (Horner/Pohl; Gabba et al. 2021) proves that naive stopped-flow osmotic $P_f$ assays suffer from vesicle rupture, nonlinear fluorophore self-quenching, and unstirred-layer masking.
- **Most Informative Use:** **F/H. Experimental design blueprint** — avoid osmotic $P_f$ as a surrogate for diffusional $P_d$, and pair diffusion MR with an orthogonal concentration- or relaxation-based turnover measurement on the same specimen.
