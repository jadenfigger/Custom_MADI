# Physical Validation and Observability of Microscopic Water Transport in Diffusion MRI

**Standalone PI Scientific Briefing · 16 December 2026**

Independent synthesis following a cross-disciplinary literature investigation (48 deduplicated records; 37 genuinely new publications, mathematical results, and public datasets across biophysics, magnetic resonance, porous media, and inverse problems). The existing research hold remains in effect; no simulations, data fits, or decision-record changes were executed.

---

## Executive Summary

A broader, cross-disciplinary investigation materially changes our strategic picture in three ways.

First, **the strongest near-term objection to our previous primary recommendation has now been published by the very authors of that dataset.** In March 2026, Cai, Williamson, and Basser proved that a single impermeable reflecting slab—with no membranes, no second compartment, and no relaxation—produces a clean, nearly monoexponential diffusion exchange spectroscopy (DEXSY) decay ($\text{RMSE} \approx 10^{-6}$) with an apparent exchange rate $k \approx \pi^2 D/L^2$ whenever operating in the localization regime. At the 15.3 T/m static gradient used in the 2019 fixed mouse spinal cord dataset, the dephasing length ($\ell_g \approx 0.81\ \mu\text{m}$) lies directly inside the 0.2–1.4 $\mu\text{m}$ tissue structures probed. Consequently, *passing* a single-recovery-curve (rank-2) test on those grids cannot distinguish membrane permeation from single-compartment spatial-mode relaxation. Only a *reproducible failure* of rank-2 remains mechanistically informative.

Second, **cortical gray matter faces a proven, identical-timescale non-permeative mimic.** Two 2025–2026 studies by Şimşek, Chakwizira, Nilsson, and Palombo demonstrate that diffusive exchange between impermeable dendritic shafts and spines occurs on a 1–50 ms timescale—dead-center on human cortical exchange estimates (~20–45 ms)—cannot be uniquely separated from membrane permeability in single diffusion encoding (SDE), and inflates dendritic surface-to-volume ratio ($S/V$) by 24–60%. Combined with Williamson and colleagues' own 2025 experimental overturn of "active water cycling" (showing that extracellular osmolytes rescue apparent exchange during persistent $\text{Na}^+/\text{K}^+$-ATPase inhibition), the literature confirms that our project's cortical identifiability failures are not an artifact of one fitting pipeline; they reflect a fundamental physical degeneracy of SDE in gray matter.

Third, **we do not need to invent either a validation benchmark or a partial-identification observable from scratch.** Three overlooked pillars already exist: (1) **Jensen's (2024–2025) model-free kurtosis lower bound**, which bounds the mean multi-compartment Kärger exchange rate directly from $d(\ln K)/dt$ with pulse-duration corrections and a built-in validity check; (2) **the historical erythrocyte triple-validation system** (continuous-flow tritiated water $P_d$, orthogonal extracellular $\text{Mn}^{2+}$ $T_2$ NMR, PFG NMR, and pCMBS aquaporin-1 block) alongside **AQP1-engineered cell lines** and **track-etched polycarbonate barrier phantoms**; and (3) **open nanoscale 3D human cortex EM (H01)** and **public paired rat dMRI + 3D EM**, which supply realistic non-exchanging structural rivals.

**Bottom-line recommendation:** Keep the Master's paper scoped tightly to the audited human reliability failure. For our immediate computational block (2–6 weeks), **re-frame the Williamson 2019 test as a fast, asymmetric falsification screen** (2 days to verify file integrity, then test strictly for *failure* of rank-2 beyond localization/technical controls) and **immediately add a parallel, zero-acquisition computational benchmark** applying Jensen's kurtosis lower bound and Chakwizira/Şimşek's open dendritic-spine and free-waveform framework to quantify what survives realistic cortical structure. For physical validation (PhD / collaboration horizon), **anchor on a 2×2 erythrocyte/ghost (or AQP1-cell) factorial experiment pairing orthogonal paramagnetic relaxation NMR ($\text{Mn}^{2+}$ $T_2$) with diffusion MR on identical aliquots**, rather than building a fragile osmotic stopped-flow assay or relying on uncalibrated neural drug perturbations.

---

## 1. What This Investigation Discovered That the Previous Search Missed

The prior search concentrated heavily on the Basser/Williamson static-gradient DEXSY corpus and recent gray-matter dMRI benchmarks. Expanding across membrane biophysics, porous-media NMR, mathematical inverse problems, and 2025–2026 preprints uncovered seven high-impact findings:

1. **Localization-driven apparent exchange in a single impermeable compartment (Cai, Williamson & Basser 2026):** Even without membranes, compartments, or relaxation, strong-gradient DEXSY and FEXSY measure the first non-zero Neumann Laplacian eigenvalue ($k \approx \pi^2 D/L^2$) whenever $\ell_g \lesssim L$, fitting a single-exponential exchange model to $\text{RMSE} \approx 10^{-6}$.
2. **Dendritic-spine non-identifiability in gray matter (Şimşek et al. 2026; Chakwizira et al. 2025/2026):** Impermeable spine-shaft diffusive exchange (1–50 ms) is indistinguishable from transmembrane exchange in 3-compartment SDE and inflates effective dendritic $S/V$ by 24–60%, with public simulation code now available.
3. **Experimental overturn of active water cycling (Williamson et al. 2023 → 2025):** The same group that reported a 71 ± 8% DEXSY drop under ouabain subsequently showed that impermeable extracellular osmolytes rescue apparent exchange while $\text{Na}^+/\text{K}^+$-ATPase remains blocked—proving experimentally that uncontrolled cell swelling and extracellular-space (ECS) shrinkage can mimic massive permeability drops.
4. **Model-free multi-compartment exchange lower bound (Jensen 2024, 2025):** The logarithmic time derivative of diffusional kurtosis $K(t)$ yields a rigorous lower bound on the mean exchange rate $R_{\text{KM}}$ for *any* number of Kärger compartments (yielding $\ge 46.1 \pm 11.0\text{ s}^{-1}$ in mouse dorsal hippocampus and $\ge 20.5 \pm 8.5\text{ s}^{-1}$ in cortex), complete with finite-pulse corrections and a diffusion-elasticity regime diagnostic.
5. **Exact mathematical decoupling of geometry and permeability (Grebenkov 2020, 2025; Sen 2003; Moutal et al. 2019; Chakwizira et al. 2023):** Boundary local time $\ell_t$ mathematically separates reflected-diffusion geometry from Robin permeability $\kappa$; short-time spherical encoding isolates $S/V$ at $O(\sqrt{t})$ independent of $\kappa$ while entangling $\kappa$ with curvature at $O(t)$; and free gradient waveforms span a 2D restriction–exchange plane $(V_\omega, \Gamma)$ that decouples restriction from exchange at clinical gradient strengths (80 mT/m).
6. **The historical erythrocyte triple-validation corpus and modern assay pitfalls (Conlon & Outhred 1972; Andrasko 1976; Brahm 1982; Gabba et al. 2021; Miller et al. 2023):** Human erythrocytes already have cross-calibrated tritiated-water $P_d$, extracellular $\text{Mn}^{2+}$ $T_2$ NMR, and PFG NMR benchmarks with selective AQP1 inhibition (pCMBS). Meanwhile, membrane biophysics shows that stopped-flow osmotic $P_f$ assays suffer from vesicle rupture, nonlinear fluorophore quenching, and unstirred-layer masking—and cannot serve as a drop-in proxy for diffusional $P_d$.
7. **Cross-disciplinary validation paradigms and open structural data (Heinke/Kärger/Valiullin 2007–2016; Shapson-Coe et al. 2024 H01; Abdollahzadeh et al. 2024):** Zeolite physics solved the exact analogue of our problem (surface barrier vs. internal diffusion) by pairing PFG NMR with spatially resolved transient concentration microimaging, while public 3D EM datasets (H01 human cortex; Etsin Fairdata rat dMRI + 3D SBEM) now supply empirical cortical geometries.

---

## 2. Does an Existing Experiment or Dataset Provide an Independent Connection to Physical Reality?

**Yes—but only in simple cellular or non-biological systems, never yet in cerebral cortex.**

- **In human erythrocytes (strongest historical anchor):** Continuous-flow tritiated water efflux (Brahm 1982, $P_d = 2.35 \times 10^{-3}\text{ cm/s}$), extracellular $\text{Mn}^{2+}$ $T_2$ relaxation NMR (Conlon & Outhred 1972, $\tau_i \approx 10\text{ ms}$), and PFG NMR (Andrasko 1976) independently constrain transmembrane water turnover on the same cell type, with pCMBS selectively blocking AQP1 channels at stable geometry.
- **In AQP4-transfected HeLa cells (partial modern anchor):** Obata et al. (2018) paired multi-$b$/multi-$T_d$ DWI with single-cell $\text{H}_2\text{O}/\text{D}_2\text{O}$ CARS microscopy. Both methods ordered AQP4− slower than AQP4+, yet MRI lifetimes (88.9 and 62.7 ms) were systematically 1.4–1.7× shorter than CARS lifetimes (152 and 87.7 ms), reflecting temperature, packing, and model mismatches between pellet MRI and single-cell optical imaging.
- **In skeletal muscle (structural anchor, not direct permeability):** Winters et al. (2018) validated Random Permeable Barrier Model (RPBM) $S/V$ estimates against histological perimeter-to-area ratio ($r = 0.71$ ex vivo, $r = 0.56$ in vivo), confirming that time-dependent diffusion tracks membrane density in simple 2D myofibers—without independently measuring sarcolemmal permeability $\kappa$.
- **In neural tissue / cerebral cortex (no independent permeability anchor exists):** Every cortical benchmark (CDMD, Jelescu 2022 NEXI, Uhl 2024/2025, Zhang 2023 FEXI vs. DKI($t$), Williamson 2019–2025) compares MR models against *other MR models*, histology proxies, or uncontrolled pharmacological/fixation perturbations. Strikingly, when two MR exchange methods *are* run on the same specimens—FEXI vs. DKI($t$) in ex vivo mouse cortex (Zhang 2023), FEXI vs. CG-SDE in perfused cells (Tian 2017), or CG-PGSTE vs. FEXSY in yeast and optic nerve (Scher 2026)—they systematically disagree in complex gray matter or across sequences.

---

## 3. Which Previously Proposed Directions Become Stronger or Weaker?

| Prior Direction | Revised Standing | Reason |
|---|---|---|
| **Master's reliability paper on audited human CDMD ordering** | **Stronger** | Supported by field-wide evidence of cortical SDE non-identifiability (Şimşek 2026; Zhang 2023; Jallais 2026; Uhl 2024 Rician floor). High-impact, self-contained, zero new acquisition needed. |
| **Williamson 2019 fixed spinal cord rank-2 echo test** | **Narrower (asymmetric screen only)** | Cai et al. (2026) proved single-slab localization at 15.3 T/m mimics monoexponential exchange ($\text{RMSE} \approx 10^{-6}$). A *pass* is now mechanistically uninformative; only a *reproducible failure* of rank-2 after technical controls justifies follow-up. |
| **Deferred internal Voronoi size-turn & lattice window reruns** | **Weaker (keep deferred)** | Neither addresses localization, dendritic spines, or physical calibration. If Monte Carlo forward modeling is revisited later, it should adopt Grebenkov's (2025) exact boundary-local-time walk-on-spheres algorithm and H01 cortical geometries rather than expanding the Voronoi bank. |
| **Controlled physical calibration (yeast / barrier system)** | **Stronger, but sharper target** | Shift from generic osmotic/yeast assays toward **orthogonal $\text{Mn}^{2+}$ $T_2$ NMR + diffusion MR on erythrocytes/ghosts ($\pm$ pCMBS, $\pm$ hematocrit)** or **AQP1-IRES-GFP cell panels** (Miller 2023) plus a **track-etched polycarbonate film stack** for zero-biology forward-model testing. |
| **Estimator redesign on existing SDE shells** | **Weaker (do not pursue)** | Bertero/Istratov–Vyvenko Laplace resolution limits, Phase 1 bounds ($\le 65.9\%$), Jallais (2026) uGUIDE multimodality, and Şimşek (2026) spine-permeability non-identifiability jointly prove SDE estimator tuning cannot rescue missing physical information. |

---

## 4. Is Outward Turnover Still the Most Defensible Long-Term Target?

**Yes, as the long-term *mechanistic* goal—provided we strictly separate *transmembrane* turnover from *total inter-environment mixing* and stop treating a single scalar point estimate as recoverable in cortex.**

The prior briefing correctly identified gross one-way outward turnover ($k_{\text{out}} = \int P_d\,dA / V_i$) as superior to permeability $P_d$ (which requires independent transporting area $A$, now shown by Şimşek et al. 2026 to be biased 24–60% by unmodeled dendritic spines) and superior to two-way recovery $\lambda = k_{\text{out}}/f_e$ (which varies inversely with extracellular fraction $f_e$ at fixed permeability, as dramatically illustrated by Williamson 2025's ouabain/osmolyte reversal).

However, this investigation reveals a crucial nuance: **in cerebral cortex, diffusion MRI does not directly observe transmembrane crossings; it observes the decay of mobility correlations across *all* diffusive pathways**, including spine-neck exchange, branching redistribution, and boundary localization. Therefore, $k_{\text{out}}$ is defensible as a long-term physical target *only* when paired with (a) an explicit exclusion of non-permeative geometric exchange (via free waveforms, DDE, or independent 3D EM bounds) and (b) **partial-identification intervals** rather than forced point estimates.

---

## 5. Alternative Observable Quantities That Deserve Greater Attention

Three observables offer substantially stronger physical defensibility than scalar $k_{io}$ maps:

1. **Multi-Compartment Kärger Exchange Lower Bound ($R_{\text{KM}}^{\min}$ from $d(\ln K)/dt$):** Derived by Jensen (2024, 2025), this quantity is invariant to the number of compartments and requires no multi-exponential inversion. Paired with **diffusion elasticity** ($d(\ln D)/d(\ln t)$) as a regime check, it turns multi-rate heterogeneity from a fatal flaw into a bounded inequality. Its limitation is clear and honest: it bounds *total* diffusive mixing (permeative + geometric), not membrane permeation alone.
2. **Waveform-Resolved Restriction–Exchange Coordinates $(V_\omega, \Gamma)$:** Rather than inverting an underdetermined biophysical model, reporting signal sensitivity along the orthogonal restriction-weighting ($V_\omega$) and exchange-weighting ($\Gamma$) axes (Ning 2018; Chakwizira 2023) separates time-dependent restriction from exchange directly in observable space—even at 80 mT/m.
3. **Short-Time Spherical-Encoded Surface-to-Volume Ratio ($S/V$) and Long-Time Barrier Resistance ($\zeta$):** From Mitra–Sen–Moutal ($O(\sqrt{t})$) and Novikov–Fieremans RPBM ($D_\infty = D_0/(1+\zeta)$), $S/V$ is the one microstructural parameter mathematically decoupled from permeability at short times (provided $\sqrt{D_0 t} \ll R$ and finite-waveform factor $\tau^{(3)}$ is applied). Where short-time $S/V$ and long-time $\zeta = S/(2dV\kappa)$ are both accessible (as in muscle or large-cell phantoms), their ratio directly constrains $\kappa$ without assuming two-compartment Kärger kinetics.

---

## 6. Fundamental Mathematical Results That Should Guide Next Experiments

Six theorems and quantitative limits should act as mandatory guardrails on every future study:

1. **Bertero–Pike / Istratov–Vyvenko Laplace Resolution Limit (1999):** Two exponential recovery rates cannot be separated unless their ratio exceeds an SNR- and domain-width-determined cutoff $\delta(\text{SNR})$. *Implication:* Stop funding algorithms to "resolve" continuous multi-rate distributions from noisy DEXSY/FEXI curves; report bounds or low-rank sufficiency instead.
2. **Jensen's Multi-Compartment Kurtosis Inequality (2024, 2025):** Under barrier-limited Kärger dynamics with finite pulse correction, $-d(\ln K)/dt$ lower-bounds the weighted mean exchange rate $R_{\text{KM}}$ for arbitrary $N$. *Implication:* Always compute $R_{\text{KM}}^{\min}$ and diffusion elasticity before fitting parametric exchange models.
3. **Fieremans Barrier-Limited Validity Criterion (2010):** The Kärger model holds only when $\tau_{\text{ex}} \gg L^2/D_0$. *Implication:* Any experiment where $L^2/D_0$ approaches $\tau_{\text{ex}}$ (e.g., large somas, long processes, fast AQP1 cells) must not interpret fitted Kärger rates as membrane permeability.
4. **Cai–Williamson–Basser Localization Eigenmode Theorem (2026):** In strong gradients ($\ell_g \lesssim L$), a single impermeable domain generates apparent DEXSY/FEXSY exchange at $k \approx \pi^2 D/L^2$. *Implication:* Every static-gradient or ultra-high-$G$ exchange claim must compute $\ell_g$ and test against a single-compartment Bloch–Torrey localization rival.
5. **Grebenkov Boundary Local Time Decomposition (2020, 2025):** Reflected Brownian motion ($\ell_t$) and Robin permeation ($\hat{\ell} \sim \text{Exp}(\kappa/D)$) are strictly separable. *Implication:* Replace ad hoc fixed-step membrane-crossing rules in Monte Carlo simulators with exact boundary-local-time / escape-from-a-layer algorithms to eliminate calibration drift.
6. **Mitra–Sen $O(\sqrt{t})$ vs. $O(t)$ Asymptotics (1992, 2003, 2019):** $S/V$ enters $D(t)$ at $O(\sqrt{t})$ free of $\kappa$, whereas $\kappa$ and mean wall curvature enter together at $O(t)$. *Implication:* Short-time $D(t)$ alone cannot separate permeability from curvature without independent geometry.

---

## 7. Strongest Opportunity for an Immediate Computational Investigation

**Do not invest six weeks solely in a rank-2 test whose "pass" outcome is now confounded by localization.** Instead, execute a tightly scoped **two-part local computational block (3–5 weeks, local CPU only, zero scanner cost)**:

1. **Fast Gate (Days 1–5): Asymmetric Falsification Check on Williamson 2019 (`elife-51101-fig3-data1-v2.mat`).** Verify the binary file structure, scaling, and repeats in 2 days. If intact, run the prespecified held-out rank-2 prediction strictly as a *falsification screen*: if a reproducible residual exceeds repeat noise and technical controls (bath, drift, relaxation), single-curve reduction is decisively refuted. If rank-2 *passes*, stop immediately—do not claim membrane-exchange confirmation, because Cai et al. (2026) showed single-slab localization passes the same test.
2. **Core Study (Weeks 2–5): Realistic Cortical Identifiability & Partial-Identification Benchmark Using Open Tools.** Combine **H01 human cortex 3D EM distributions** (soma volumes, $S/V$, realistic spine densities) with **Şimşek/Chakwizira's open `dendriticSpines_exchange` code**, **Jensen's $R_{\text{KM}}^{\min}$ kurtosis bound**, and **Chakwizira's $(V_\omega, \Gamma)$ free-waveform coordinates**. Quantify (a) how much of the apparent human cortical exchange signal is reproducible by impermeable H01-realistic spiny geometry, (b) how tightly $R_{\text{KM}}^{\min}$ bounds true mixing under realistic cortical heterogeneity, and (c) whether free gradient waveforms or independent $S/V$ precision (and at what exact noise threshold) break the spine-versus-permeability degeneracy.

---

## 8. Strongest Opportunity for a Controlled Physical Validation Experiment

**A 2×2 Orthogonal-Contrast Factorial Experiment on Human Erythrocytes / Resealed Ghosts (or AQP1-IRES-GFP Cell Pellets), Paired with a Zero-Biology Track-Etched Polycarbonate Barrier Phantom.**

- **Why erythrocytes/ghosts + $\text{Mn}^{2+}$ $T_2$ NMR win over osmotic/neural perturbations:**
  - **Orthogonal same-aliquot ground truth:** Extracellular $\text{Mn}^{2+}$ $T_2$ NMR measures intracellular water lifetime $\tau_i$ via paramagnetic relaxation—completely independent of diffusion gradients, localization regimes, or restricted-diffusion models—and is already cross-calibrated against continuous-flow tritiated water ($P_d = 2.35 \times 10^{-3}\text{ cm/s}$, Brahm 1982).
  - **Clean 2×2 separation of transport and packing:** (1) **pCMBS** selectively inhibits AQP1 water channels at measured constant geometry/hematocrit (pure permeability drop); (2) **hematocrit variation** changes $f_e$ at fixed permeability (directly testing $k_{\text{out}} = f_e \lambda$ without cell swelling). Independent Coulter/optical volumetry measures $A/V$ and $f_e$ on every aliquot; temperature stabilization ($10\text{–}20^\circ\text{C}$) slows $\tau_i$ into a comfortable 15–30 ms window.
  - **Zero-biology control:** A **track-etched polycarbonate film stack** (Fieremans & Lee 2018) with SEM-verified submicron pores vs. imperforate films at identical spacing isolates Robin-boundary and localization physics with zero biological drift.
  - **Biological extension (PhD middle years):** Apply the exact same orthogonal paramagnetic + diffusion protocol to **Miller et al.'s (2023) FACS-sorted AQP1-IRES-GFP vs. GFP mammalian cell lines** (5 lineages, 79–163% diffusivity shift, verified viability) to test generalizability across cell sizes and organelles before touching neural tissue.

---

## 9. Directions Unlikely to Justify Further Investment

1. **Further estimator redesign or shell-count tournaments on fixed SDE protocols:** Bounded by Laplace resolution limits, Phase 1 ceilings, and spine-permeability non-identifiability.
2. **Uncalibrated pharmacological/metabolic neural perturbations (ouabain, OGD, fixation) as permeability ground truth:** Directly invalidated by Williamson et al.'s (2025) osmolyte-rescue experiment.
3. **Standalone stopped-flow osmotic ($P_f$) validation assays:** Confounded by $P_f/P_d > 1$ in single-file channels, unstirred layers, vesicle rupture, and nonlinear fluorophore quenching (Gabba 2021).
4. **Expanding the Voronoi simulation library with fixed-step crossing conventions:** Suffers from uncalibrated crossing conventions (29.99 vs. 21.71 s⁻¹) and lacks cortical branching/spines.

---

## 10. Recommended Research Program (6 Months & 3–5 Years)

### Primary Recommendation (Immediate — Next 6 Months)

**Dual-Track Execution: Complete the Scoped Master's Reliability Paper + Run the Asymmetric Williamson Falsification Screen & Open-Code Cortical Identifiability Benchmark.**

- **Scientific Question:** (1) Do audited human cortical dMRI acquisitions yield interchangeable between-person exchange rankings? (2) Does real fixed neural tissue violate single-curve DEXSY recovery beyond localization/technical controls, and what partial-identification bounds ($R_{\text{KM}}^{\min}$, $(V_\omega, \Gamma)$) survive H01-realistic impermeable spiny geometry?
- **Competing Hypotheses:**
  - *H1 (Permeability-dominated):* Multi-time/multi-waveform cortical signals cannot be reproduced by impermeable H01-realistic spiny dendrites or localization modes, and $R_{\text{KM}}^{\min}$ / $(V_\omega, \Gamma)$ cleanly separate membrane permeation.
  - *H2 (Geometry/localization-confounded):* Impermeable spiny dendrites (1–50 ms) and strong-gradient localization account for cortical SDE and 15.3 T/m DEXSY recovery, leaving transmembrane $k_{\text{out}}$ unidentifiable without orthogonal physical constraints.
- **Required Measurements / Inputs:** Existing audited human CDMD summaries (Master's paper); `elife-51101-fig3-data1-v2.mat` (2-day gate); public H01 EM summary distributions, `dendriticSpines_exchange`, `graymatter_swissknife`, and Jensen's published formulas. No new MRI scans or human data access.
- **Existing Evidence:** Audited 76/91 human pair reversals; Cai et al. (2026) localization theorem; Şimşek/Chakwizira (2025–2026) spine non-identifiability; Jensen (2024–2025) kurtosis lower bound.
- **Expected Cost:** 1 researcher, 3–6 months total (2 days for `.mat` verification; 3–5 weeks local CPU for the computational benchmark; remaining time for Master's manuscript figures, verification, and submission). Zero scanner or GPU cluster budget.
- **Falsification Criteria:** (a) On Williamson 2019, if held-out rank-2 RMSE falls within repeat noise + localization bounds, reject the claim that this dataset resolves multi-mechanism exchange. (b) On the H01/spine benchmark, if impermeable spiny geometries reproduce cortical $R_{\text{KM}}^{\min}$ and SDE signals within realistic SNR, falsify SDE-only cortical permeability attribution.
- **Strategic Consequences:** Delivers a defensible Master's publication regardless of outcome, prevents wasting months over-interpreting a localization-confounded dataset, and specifies the exact waveform/structural precision needed for the PhD.

### Conditional Alternative 1 (If a Spectroscopy/Cell-Biology Collaborator Is Immediately Available)

**Execute the 2×2 Erythrocyte/Ghost ($\pm$ pCMBS × $\pm$ Hematocrit) Orthogonal Validation Experiment.**

- **Scientific Question:** Can diffusion MR (PGSE, FEXI, and $(V_\omega, \Gamma)$ free waveforms) track an independently verified $\text{Mn}^{2+}$ $T_2$ turnover change (pCMBS AQP1 block) while rejecting a matched packing shift ($f_e$ variation at fixed $P_d$)?
- **Competing Hypotheses:** *H1:* $f_e \lambda_{\text{dMRI}}$ tracks $k_{\text{out, Mn}^{2+}}$ across both pCMBS and hematocrit within assay uncertainty. *H2:* Diffusion MR exchange estimates shift spuriously with hematocrit or deviate systematically from $\text{Mn}^{2+}$ $T_2$ (as FEXI vs. CG-SDE did in Tian 2017).
- **Required Measurements:** Paired $\text{Mn}^{2+}$ $T_2$ CPMG + diffusion MR (PGSE/FEXI/FWF) on split aliquots of human RBCs or resealed ghosts at 2–3 hematocrits × ($\pm$ pCMBS), temperature-controlled ($10\text{–}20^\circ\text{C}$), with Coulter $A/V$ and hematocrit metrology.
- **Existing Evidence:** Brahm (1982) THO benchmark; Conlon & Outhred (1972) $\text{Mn}^{2+}$ NMR; Andrasko (1976) PFG NMR.
- **Expected Cost:** 3–6 months (collaborator wet-lab prep + preclinical/NMR spectrometer time + 1 researcher).
- **Falsification Criteria:** Failure of $f_e \lambda_{\text{dMRI}}$ to remain invariant across hematocrit (beyond Coulter/$\text{Mn}^{2+}$ uncertainty) or failure to recover the pCMBS-induced $\tau_i$ shift falsifies quantitative turnover conversion even in the simplest biological barrier.
- **Strategic Consequences:** Establishes a gold-standard physical calibration anchor; if diffusion MR fails even in RBCs, pivot immediately to forward-model physics (localization, relaxation, boundary local time) before attempting complex tissue.

### Conditional Alternative 2 (If Scher et al. 2026 Supplement Contains Raw Multi-Sequence Echoes)

**Cross-Sequence Predictive Validation on Yeast and Fresh/Fixed Optic Nerve (CG-PGSTE vs. FEXSY).**

- **Scientific Question:** Can a single physical recovery model calibrated on CG-PGSTE predict held-out FEXSY signals (and vice versa) on the same yeast and fresh/fixed optic nerve specimens?
- **Competing Hypotheses:** *H1:* One shared recovery operator predicts both sequences after relaxation/crusher corrections. *H2:* Sequence-specific sensitivity (filter efficiency, finite pulses, localization) prevents cross-prediction even in the same sample.
- **Required Measurements:** Raw echo tables from Scher et al. (2026, `PMC12883707`) Supporting Information (pending manual retrieval).
- **Existing Evidence:** Scher et al. (2026) fixation shift (530 → 387 ms in FEXSY); Tian (2017) FEXI vs. CG-SDE bias; Zhang (2023) FEXI vs. DKI($t$) divergence.
- **Expected Cost:** 2–4 weeks, local CPU only.
- **Falsification Criteria:** Cross-sequence prediction error exceeding within-sequence repeat error falsifies sequence-independent exchange recovery.
- **Strategic Consequences:** Directly exposes whether multi-sequence disagreement is a modeling error or a fundamental hardware/regime mismatch.

### PhD Horizon (3–5 Years)

- **Year 1 (Theory & Open Benchmarks):** Unify Grebenkov's boundary-local-time Monte Carlo with Jensen's kurtosis bounds and $(V_\omega, \Gamma)$ waveform design on H01 human cortical geometries. Publish a formal map from waveform + structural prior precision to tight partial-identification bounds on $k_{\text{out}}$—with explicit impermeable rival constructions wherever identification fails.
- **Years 2–3 (Controlled Physical Validation):** Execute the 2×2 erythrocyte/ghost ($\text{Mn}^{2+}$ $T_2$ + diffusion MR) calibration and the track-etched polycarbonate barrier phantom, then graduate to Miller et al.'s (2023) FACS-sorted AQP1-IRES-GFP vs. GFP mammalian cell lines (testing whether orthogonal calibration survives intracellular organelles and realistic cell sizes).
- **Years 4–5 (Waveform-Targeted Neural Translation):** Use the surviving rival pair (e.g., spiny impermeable dendrite vs. permeable smooth neurite) to select a minimal free-waveform / DDE protocol that beats equal-cost repeats, validate prospectively in ex vivo animal tissue with paired 3D EM or orthogonal contrast, and only then test prospective signal predictions in a separately approved human study.

---

## Strongest Substantive Objection to This Recommendation

**Objection:** *Pivoting physical calibration to erythrocytes, polycarbonate stacks, and AQP1 cell pellets risks solving an easy, unrepresentative problem.* Erythrocytes are tiny, organelle-free bags with $\tau_i \approx 10\text{ ms}$; polycarbonate stacks are 1D slabs. Proving that diffusion MR tracks $\text{Mn}^{2+}$ $T_2$ turnover in RBCs will not resolve whether cortical gray matter exchange is dominated by dendritic spines, astrocytes, or myelin—and could consume 1–2 PhD years on a system that neuroimagers dismiss as irrelevant to human brain.

**Response:** That risk is real and is precisely why RBCs and polycarbonate stacks are framed as **necessary falsification gates, not sufficient proofs of cortical validity**. Right now, we do not even know whether our diffusion MR estimators recover an independently verified passive permeability change when geometry is held constant and packing is varied in a *known* barrier. If a method fails that controlled gate (as FEXI vs. CG-SDE already diverged in perfused cells in Tian 2017), no amount of cortical modeling can rescue it. Conversely, pairing the simple physical gate with the **H01 + dendritic-spine computational benchmark** simultaneously attacks the cortical-complexity problem from above—ensuring the PhD produces a high-impact theoretical and experimental result even if cortical transmembrane $k_{\text{out}}$ proves unrecoverable by clinical SDE.

---

## References & Technical Provenance

1. **Cai TX, Williamson NH, Basser PJ (2026).** Localization-driven exchange contrast in diffusion exchange spectroscopy. *arXiv:2603.27907* / `PMC13119342`. `DOI: 10.48550/arXiv.2603.27907`.
2. **Şimşek K, Chakwizira A, Nilsson M, Palombo M (2026).** The role of dendritic spines in water exchange measurements with diffusion MRI: Time-dependent single diffusion encoding MRI. *NMR Biomed.* 39(10):e70382 (`arXiv:2506.18229`; `PMID: 42727943`). Code: `github.com/kdrsimsek/dendriticSpines_exchange`.
3. **Chakwizira A, Şimşek K, Szczepankiewicz F, Palombo M, Nilsson M (2025/2026).** The role of dendritic spines in water exchange measurements with diffusion MRI: Double diffusion encoding and free-waveform MRI. *arXiv:2504.21537*.
4. **Jensen JH, Voltin J, Falangola MF (2024).** Mean Kärger model water exchange rate in brain. *Imaging Neurosci.* 2:imag_a_00335 (`DOI: 10.1162/imag_a_00335`; `PMC12176371`). See also Jensen (2024), *MRM* 91:1122–1135; Jensen (2025), *MRM* 94(5):2249–2257 (`PMC12225693`).
5. **Williamson NH et al. (2023).** Water exchange rates measure active transport and homeostasis in neural tissue. *PNAS Nexus* 2(3):pgad056 (`DOI: 10.1093/pnasnexus/pgad056`).
6. **Williamson NH et al. (2025).** Passive water exchange between multiple sites can explain why apparent exchange rate constants depend on ionic and osmotic conditions in gray matter. *Magn. Reson. Lett.* (`DOI: 10.1016/j.mrl.2025.200225`; `PMC12154793`).
7. **Grebenkov DS (2020).** Paradigm shift in diffusion-mediated surface phenomena. *Phys. Rev. Lett.* 125:078102 (`DOI: 10.1103/PhysRevLett.125.078102`; HAL `hal-02988862`). See also Grebenkov (2025), *arXiv:2411.10220*; Grebenkov & Ward (2025), *arXiv:2509.17394*.
8. **Chakwizira A et al. (2023).** Diffusion MRI with pulsed and free gradient waveforms: Effects of restricted diffusion and exchange. *NMR Biomed.* (`PMC10078514`); and *J. Magn. Reson.* (`PMC10104199`). See also Ning L et al. (2018), *J. Chem. Phys.* (`PMC5821513`).
9. **Sen PN (2003).** Time-dependent diffusion coefficient as a probe of the permeability of the pore wall. *J. Chem. Phys.* 119(18):9871–9876 (`DOI: 10.1063/1.1611477`). See also Moutal N, Maximov II, Grebenkov DS (2019), *arXiv:1811.01568*.
10. **Novikov DS, Fieremans E, Jensen JH, Helpern JA (2011).** Random walk with barriers. *Nature Physics* 7(6):508–514 (`DOI: 10.1038/nphys1936`). See also Winters KV et al. (2018), *MRM* (`PMC6107391`); Fieremans E et al. (2010), *NMR Biomed.* 23:711 (`DOI: 10.1002/nbm.1577`).
11. **Brahm J (1982).** Diffusional water permeability of human erythrocytes and their ghosts. *J. Gen. Physiol.* 79(5):791–819 (`PMC2215506`). See also Conlon T & Outhred R (1972), *BBA* 288:354; Andrasko J (1976), *BBA* 428:304.
12. **Miller AD et al. (2023).** Engineering water exchange is a safe and effective method for magnetic resonance imaging in diverse cell types. *Nat. Commun.* (`PMC10659288`).
13. **Gabba M et al. (2021).** Scattering versus fluorescence self-quenching: more than a question of faith for the quantification of water flux in large unilamellar vesicles? *Soft Matter* (`PMC8691418`).
14. **Zhang J et al. (2023).** Measuring water exchange on a preclinical MRI system using filter exchange and diffusion time dependent kurtosis imaging. *MRM* (`PMC9892228`). See also Tian X et al. (2017), *MRM* (`DOI: 10.1002/mrm.26515`); Scher Y, Reuveni S, Cohen Y (2026), *NMR Biomed.* 39(3):e70224 (`PMC12883707`).
15. **Uhl Q et al. (2024).** Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients. *Imaging Neurosci.* (`PMC12247613`); Jallais M et al. (2026), *Imaging Neurosci.* (`arXiv:2508.19478`).
16. **Shapson-Coe A et al. (2024).** A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution (H01). *Science* 384:eadk4858 (`PMC11718559`).
17. **Abdollahzadeh A et al. (2024).** Volume electron microscopy in injured rat brain validates white matter microstructure metrics from diffusion MRI. *arXiv:2310.04608*; Etsin Fairdata dataset `29e410dc-5d58-45ac-a716-ce1a38b46037`.
18. **Istratov AA & Vyvenko OF (1999).** Exponential analysis in physical phenomena. *Rev. Sci. Instrum.* 70(2):1233–1257 (`DOI: 10.1063/1.1149581`).
19. **Heinke L, Kortunov P, Tzoulaki D, Kärger J (2007).** Exchange dynamics at the interface of nanoporous materials with the surrounding atmosphere. *Phys. Rev. Lett.* 99:228301. See also Fieremans E & Lee HH (2018), *NeuroImage* (`PMC6175674`); Yu Y et al. (2013), *Sci. Rep.* 3:2745; Bai R et al. (2019), *MRM* (`PMC6289733`).
