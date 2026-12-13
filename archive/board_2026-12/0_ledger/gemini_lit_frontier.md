# Stage 0: Literature Frontier Scout (`Custom_MADI`)

Snapshot: 2026-12-10. Grounded strictly in the scientific domain, methods, findings (`F-*`), and anomalies (`A-*`) recorded in `_board/0_ledger/codex_tests_and_data.md` and `_board/0_ledger/claude_anomalies_and_structure.md`, cross-referenced against recent literature and preprints (emphasizing 2024–2026). No project paper ideas are proposed here.

---

## 1. Consensus Assumptions

Current gray matter (GM) diffusion MRI (dMRI) microstructure and water-exchange modeling—spanning Metabolic Activity Diffusion Imaging (MADI), Neurite Exchange Imaging (NEXI), Standard Model with EXchange (SMEX), Soma And Neurite Density Imaging with Exchange (SANDIX), and free-waveform exchange frameworks—rests on six widely held foundational beliefs.

1. **Isolated, convex, or stick-plus-sphere compartments adequately represent GM neuropil.**
   Standard biophysical models approximate GM either as closed, convex contracted Poisson–Voronoi cells (Springer et al., 2023, *NMR in Biomedicine* 36(1):e4781, Part I) or as randomly oriented, infinitely thin sticks embedded in a Gaussian extracellular space, optionally supplemented by impermeable spheres for somas (Jelescu et al., 2022, *NeuroImage* 256:119277; Olesen et al., 2022, *NeuroImage* 251:118976). Even recent numerical validation studies frame geometric complexity as perturbations—beading, undulation, dispersion, or disconnected spheres—around these canonical primitives (Oliveira et al., 2026, *Imaging Neuroscience* / bioRxiv 10.64898/2026.02.11.705314). This assumption directly collides with the ledger's connected-cell and neuropil findings (`F-17`–`F-20`, `A-20`–`A-22`), where soma–process topology reverses apparent volume scaling and breaks Voronoi transfer.

2. **Time-dependent dMRI exchange rates ($k_{io}$, $1/t_{\mathrm{ex}}$, AXR) primarily reflect transmembrane water permeation—and in MADI, active $\text{Na}^+/\text{K}^+$-ATPase cycling.**
   Following shutter-speed DCE-MRI and diffusion-exchange NMR demonstrations linking steady-state water efflux to $\text{Na}^+/\text{K}^+$-ATPase activity (Bai et al., 2018, *PNAS*; Williamson et al., 2023, *PNAS Nexus* 2(3):pgad056), the MADI framework interprets $k_{io}$ as a direct endogenous biomarker of cellular metabolic rate and sodium-pump flux (Springer et al., 2023, *NMR in Biomedicine* 36(1), Parts I–II). Similarly, NEXI and SMEX attribute diffusion-time signal decay at high $b$ predominantly to barrier-limited transcytolemmal exchange between neurites and extracellular space (Jelescu et al., 2022; Uhl et al., 2024, *Imaging Neuroscience* 2:imag-2-00104). This contrasts sharply with `F-10`, `F-17`, `F-20`, and `A-19`, where impermeable or non-exchanging substrates produce large positive apparent $k_{io}$.

3. **Biophysical microstructure estimates are protocol-invariant tissue properties once pulse width ($\delta$) and Rician noise floors are modeled.**
   A core premise of quantitative dMRI cytometry is that replacing narrow-pulse approximations with finite-pulse formulations (e.g., SMEX over NEXI) and correcting magnitude noise floors yields scanner- and timing-independent estimates of cell size, neurite fraction, and exchange time (Olesen et al., 2022; Uhl et al., 2024; Uhl et al., 2025, arXiv:2509.09513). In `Custom_MADI`, however, finite-pulse modeling and Rician/real-valued reconstruction still leave a ~2× cortical volume shift and massive out-of-sample transfer failure between CDMD ($\Delta=19/49\text{ ms}$) and Connectome 2.0 ($\Delta=13/30\text{ ms}$) (`F-13`–`F-16`, `A-11`–`A-17`).

4. **Compartmental $T_2$ relaxation differences and unequal intrinsic diffusivities ($D_i \neq D_e$) are secondary nuisances.**
   Most production GM dMRI pipelines—including MADI's uniform $D_0 = 3.0\,\mu\text{m}^2/\text{ms}$ simulator without relaxation—assume equal compartment $T_2$ across echo times (TE) and either fix or lightly constrain intrinsic diffusivities (Springer et al., 2023; Jelescu et al., 2022). Only recently have echo-time-dependent extensions such as TENEXI begun jointly resolving compartmental $T_2$ and $t_{\mathrm{ex}}$ on Connectome 2.0 (Lee et al., 2024, *ISMRM*). The ledger's cross-TE amplitude asymmetry (`A-05`), low-$b$ excess (`A-03`), and worsened fixed-$S_0$ fits under $D_i < D_e$ (`A-06`) expose how strongly these omitted physics couple into inferred cytometrics.

5. **High test–retest repeatability (low wCV, high ICC) and tight Cramér–Rao Lower Bounds (CRLBs) imply biological identifiability and accurate recovery.**
   Protocol-design and clinical-translation studies routinely treat low scan–rescan variability and favorable Fisher/CRLB efficiency as sufficient validation that a reduced acquisition preserves parameter accuracy (Uhl et al., 2025, arXiv:2509.09513; Chakwizira et al., 2023, *NMR in Biomedicine* 36(1):e4827). Yet the ledger demonstrates that single-$\Delta$ arms achieve the *lowest* wCV precisely when posteriors are widest and prior-shrunk (`F-04`, `A-08`), that $\phi_{\mathrm{soma}}$ achieves ICC $= 0.924\text{–}0.957$ while correlating at $\rho = -0.083$ with histology (`F-24`, `A-39`), and that Fisher-optimized waveforms can yield worse RMSE and 70.4% nominal 90% coverage (`F-22`, `A-38`).

6. **Fixed-step random-walk Monte Carlo (MC) with local planar crossing probabilities converges cleanly to continuum semipermeable-membrane physics.**
   GPU MC simulators used to build lookup libraries or validate analytical GM models generally adopt fixed microsecond timesteps ($t_s \sim 1\,\mu\text{s}$) and local boundary-crossing rules calibrated to ideal planar or spherical geometries (Springer et al., 2023; Oliveira et al., 2026). The ledger's narrow-cleft bias (+0.0408 baseline signal), non-convergent $t_s^{-1/2}$ soma–process junction scaling (`A-32`), and geometry-dependent $\sqrt{6/\pi} \approx 1.382$ flux factor (`F-21`, `A-23`) reveal that this numerical consensus breaks down in tightly packed, branched geometries.

---

## 2. Active Debates & Bottlenecks

### 2.1 Active Metabolic Cycling vs. Passive Bilayer Permeation vs. Geometric Exchange
Between 2023 and 2026, the biological mechanism behind fast GM water exchange has become a central controversy. Early MADI and DEXSY studies argued that steady-state transcytolemmal water exchange is largely *active* and stoichiometrically coupled to $\text{Na}^+/\text{K}^+$-ATPase turnover (Springer et al., 2023; Williamson et al., 2023, *PNAS Nexus*). However, follow-up work from the Basser group revised this picture: Williamson et al. (2024–2026, bioRxiv, *"Steady-state water exchange in neural tissue is primarily passive and through the phospholipid bilayer"*) showed via tonicity and ouabain perturbations that water exchange is not strictly active per se, but rather dominated by *passive* permeation across the phospholipid bilayer modulated by osmotic/tonicity gradients that $\text{Na}^+/\text{K}^+$-ATPase maintains.

Simultaneously, a second challenge has emerged from geometric modeling: **non-permeative geometric exchange**. Chakwizira et al. (2025/2026, arXiv:2504.21537 / *NMR in Biomedicine*, *"The Role of Dendritic Spines in Water Exchange Measurements with Diffusion MRI"*) demonstrated via MC simulations across single diffusion encoding (PGSE), double diffusion encoding (DDE), and free gradient waveforms that diffusive exchange of water between dendritic spines and shafts—across *completely impermeable* membranes—produces time-dependent kurtosis and signal attenuation signatures that closely mimic transmembrane exchange. This independently parallels `F-20` and `A-19` (impermeable connected soma+process cells rejecting $k_{io}=0$ with zero membrane crossings).

### 2.2 The Order-of-Magnitude Exchange-Time Discrepancy and Restriction–Exchange Cancellation
Published in vivo human cortical exchange times disagree by roughly an order of magnitude across methods and hardware:
- **Connectome 2.0 / 300 mT/m NEXI & SMEX:** $t_{\mathrm{ex}} \approx 10\text{–}16\text{ ms}$ ($k \sim 60\text{–}100\text{ s}^{-1}$) in human cortex (Uhl et al., 2024, *Imaging Neuroscience*; Lee et al., 2024, *ISMRM*; Uhl et al., 2025, arXiv:2509.09513).
- **Free Gradient Waveforms (FWF / ResEx):** $t_{\mathrm{ex}} \gtrsim 100\text{ ms}$ (e.g., ~115 ms in cerebellar cortex, slower in cerebral GM) on 80–300 mT/m systems (Chakwizira et al., 2023, *NMR in Biomedicine*; Chakwizira et al., 2023/2025, *NeuroImage* / Lund Univ. PhD thesis).
- **MADI II vs. `Custom_MADI`:** Springer et al. (2023) reported human GM $k_{io} \approx 6.6\text{ s}^{-1}$ ($V \approx 6.0\text{ pL}$), whereas `Custom_MADI`'s nine-shell CDMD fits return $k_{io} \approx 69\text{ s}^{-1}$ ($V \approx 0.76\text{ pL}$, `F-07`, `A-24`).

As Chakwizira et al. (2023) emphasized, restricted diffusion and exchange exert *opposing* effects on the time-dependent PGSE signal, creating a fundamental cancellation bottleneck—explicitly quantified in `F-10` (where ~80% of the fitted $k_{io}$ is required merely to offset the $k_{io}=0$ restriction ratio). Furthermore, `T-26` highlights an under-discussed methodological split: ROI-averaged signal fits vs. voxelwise fits of SMEX yield 5× different cortical rates (10.2 vs. 51.2 $\text{s}^{-1}$), complicating cross-study comparisons.

### 2.3 Structural Degeneracy, Uncertainty Quantification, and Realistic-Substrate Validation
Recognizing that nonlinear least-squares point estimates hide flat likelihood valleys and multimodal branches, the field has shifted rapidly toward Bayesian posterior estimation and simulation-based inference (SBI). Jallais & Palombo (2024, *eLife* 13:RP101069; arXiv:2312.17293, **µGUIDE**) demonstrated that in multi-compartment GM models (NEXI, SANDIX), extracellular diffusivity and neurite fraction are relatively well constrained, whereas exchange time $t_{\mathrm{ex}}$ and soma radius suffer severe uncertainty and degeneracy under realistic SNR. Oliveira et al. (2026, *Imaging Neuroscience*) similarly found that introducing somas into realistic 3D MC GM substrates creates the largest bias in NEXI $t_{\mathrm{ex}}$ and $D_i$, while finite SNR drives a substantial share of residual bias. This mirrors `F-01`–`F-03`, `A-25` (estimator-specific high-$V$ branches), and `A-27`–`A-29` (Fisher debiasing collapsing single-$\Delta$ identifiability).

### 2.4 Hardware Ceilings, Multidimensional Waveforms, and TE/Relaxation Confounds
Two competing strategies dominate the 2024–2026 push to break restriction–exchange degeneracy:
1. **Ultra-strong PGSE gradients (Connectome 2.0, 500 mT/m)** enabling short diffusion times ($\Delta = 13\text{–}30\text{ ms}$), high $b$ (up to $17.5\text{ ms}/\mu\text{m}^2$), and multi-TE extensions (TENEXI) to separate compartmental $T_2$ from exchange (Lee et al., 2024; Uhl et al., 2025).
2. **Arbitrary/free gradient waveforms (FWF), spherical tensor encoding (STE), and tuned FEXI/DDE** designed to span a 2D restriction–exchange encoding space on clinical or 80–300 mT/m scanners (Chakwizira et al., 2023, 2025).

Both approaches face unresolved bottlenecks: clinical 80 mT/m gradient ceilings severely limit exchange precision (`F-22`, `A-38`), while ultra-short-TE vs. longer-TE cross-scanner comparisons confound diffusion time with compartmental $T_2$ weighting, gradient nonlinearity (`A-07`), and reconstruction noise floors (`F-12`, `A-05`, `A-11`–`A-18`).

---

## 3. Saturated "Methodology Paper" Territory

Several genres of incremental methodology papers are heavily crowded in 2024–2026 dMRI venues (*Magnetic Resonance in Medicine*, *Imaging Neuroscience*, *NeuroImage*, *NMR in Biomedicine*, ISMRM), yielding diminishing scientific return:

1. **Protocol-compression and shell-selection papers.** Using CRLB/Fisher matrices, D-optimality, or explainable AI (XGBoost/SHAP/RFE) to prune a 25–30 minute multi-$\Delta$ or free-waveform protocol down to 10–14 minutes while demonstrating preserved regional wCV or synthetic parameter recovery (e.g., Uhl et al., 2025, arXiv:2509.09513; Chakwizira et al., 2025). These papers rarely test out-of-sample transfer across timing windows or check whether low wCV reflects prior shrinkage rather than identifiability (`A-08`).
2. **Deep-learning / SBI "fast-fitting" wrappers over existing forward models.** Replacing nonlinear least squares or dictionary lookup with neural posterior estimators, normalizing flows, or RBF/PCA surrogates trained on synthetic data from an *unchanged* compartment model (following Jallais & Palombo, 2024, *eLife*). Because these estimators inherit every misspecification of the training simulator, adding yet another neural fitter without confronting model inadequacy (`A-01`) or calibration under shift (`A-38`) is saturated territory.
3. **"One-more-compartment" analytical extensions.** Adding a dot compartment, finite-pulse integral, spherical soma, or single-$T_2$ term to NEXI/SMEX/SANDIX (Olesen et al., 2022; Uhl et al., 2024; Lee et al., 2024) and showing modest in-sample $\chi^2$ or AIC gains on a single scanner protocol—without demonstrating out-of-sample generalization across diffusion-time windows (`F-15`, `F-16`, `F-23`).
4. **Small-cohort clinical-feasibility and repeatability scans.** Applying an existing GM exchange or cytometry model (MADI, NEXI, SANDI) to a small healthy test–retest cohort or a single pathology (e.g., rat glioma MADI, Schlegel/Pike/Springer et al.; human cortex on 3T clinical scanners) and reporting regional contrast or repeatability without histological ground truth, noise-floor controls, or cross-protocol invariance (`A-13`, `A-24`, `A-39`).
5. **Incremental GPU MC speedups validated on isolated primitives.** Reporting 5–10× GPU acceleration for random-walk dMRI simulators benchmarked against analytical spheres/cylinders rather than resolving boundary-crossing convergence in realistic clefts and connected cellular topologies (`A-22`, `A-31`, `A-32`).

---

## 4. Adjacent Fields & Cross-Disciplinary Precedents

Four neighboring scientific fields have confronted structurally identical anomalies and developed formal diagnostics that directly illuminate the bottlenecks observed in `Custom_MADI`.

### 4.1 Information Geometry & "Sloppy Models" (Statistical Physics & Systems Biology)
**Precedent:** Quinn, Abbott, Transtrum, Machta, & Sethna (2023, *Reports on Progress in Physics* 86(3):035901, *"Information geometry for multiparameter models: new perspectives on the origin of simplicity"*).
**Analogy:** Multiparameter mechanistic models in systems biology and physics almost universally map parameter space onto bounded "hyperribbon" signal manifolds whose Fisher Information Matrix (FIM) eigenvalues span many orders of magnitude. Only a few *stiff* parameter combinations (here, packing fraction $v_i = \rho V$) control observable predictions, while *sloppy* directions (here, the constant-$v_i$ hyperbola $(\ln \rho, -\ln V)$ lying 2.95° from the profiled sloppy eigenvector, `F-02`) remain unconstrained—even as estimators appear reproducible due to manifold boundaries and priors (`A-08`, `A-29`). In sloppy-model theory, collecting more data along the same experimental axis merely shrinks noise without lifting the sloppy degeneracy; breaking sloppiness requires orthogonal experimental controls or coarse-graining to an effective low-dimensional theory.

### 4.2 Forward-Model Misspecification & Posterior Collapse in Simulation-Based Inference (Statistics, ML, & Astrophysics)
**Precedent:** Schmitt, Bürkner, Köthe, & Radev (2023/2024, *"Detecting model misspecification in amortized Bayesian inference with neural networks"*); Wehenkel et al. (2024, *ICML*, arXiv:2405.08719, **RoPE**: *"Addressing Misspecification in Simulation-based Inference through Data-driven Calibration"*); Alvey et al. (2024, arXiv:2412.15100, *"Tests for model misspecification in simulation-based inference: from local distortions to global model checks"*).
**Analogy:** In astrophysical parameter estimation (e.g., gravitational-wave inference) and neural SBI, a well-documented failure mode occurs when the forward simulator is structurally misspecified relative to real observations (`A-01`): Bayesian posteriors and Fisher-optimal experimental designs concentrate tightly on *wrong* parameter values, producing severe undercoverage (e.g., 70.4% empirical coverage of nominal 90% intervals and worse RMSE than unoptimized designs, `F-22`, `A-38`) and catastrophic out-of-sample transfer (`F-15`, `F-16`). The SBI literature has responded by separating *global model-discrepancy testing* (Alvey et al., 2024) from parameter estimation and by introducing optimal-transport or generalized-Bayesian calibration layers (Wehenkel et al., 2024) rather than trusting nominal CRLBs under misspecification.

### 4.3 Diffusive Pore-to-Pore Coupling vs. Surface Exchange in Porous Media NMR (Petrophysics & Soft Matter Physics)
**Precedent:** Brownstein–Tarr fast-diffusion breakdown, Song's 2D NMR ($T_2$–$T_2$ / diffusion–relaxation) identification of diffusive pore coupling, and recent multiscale porous-media NMR studies in hierarchical zeolites, shales, and unsaturated rocks (e.g., 2022–2025 multiscale pore-coupling analyses reviewed alongside Grebenkov's restricted-diffusion theory).
**Analogy:** Long before GM dMRI confronted soma–neurite connectivity, petrophysical NMR discovered that when micro- and macropores are *geometrically connected* through open throats, diffusive coupling between pore populations averages their local dynamics and generates apparent exchange cross-peaks even across *completely impermeable* solid pore walls. Applying isolated-pore inversion models (analogous to Voronoi cells or disconnected spheres) to coupled pore networks systematically distorts inferred pore-size distributions—shrinking or merging apparent pore volumes as connectivity increases (`F-20`, `A-20`, `A-21`) and conflating geometric throat conductance with true interfacial exchange (`A-19`).

### 4.4 Encounter-Based Boundary Local Time & Discretization Bias in Reaction–Diffusion Physics (Mathematical Physics)
**Precedent:** Grebenkov (2022, *J. Phys. A: Math. Theor.* 55:045203, arXiv:2110.12181; 2023, *Phys. Rev. E* 107:044105, arXiv:2301.08947; 2023, arXiv:2310.18024, *"Encounter-based approach to target search problems: a review"*).
**Analogy:** In stochastic chemical physics and Brownian motion near partially reactive or semipermeable interfaces, standard fixed-timestep random walks suffer from well-known $\mathcal{O}(\sqrt{\Delta t})$ boundary-crossing bias and geometry-dependent flux prefactors whenever the step length $\sqrt{6D\Delta t}$ is non-negligible relative to local curvature, cleft width, or narrow apertures (soma–process junctions). This mathematical physics literature directly explains the ledger's narrow-cleft step bias, non-convergent $t_s^{-1/2}$ junction transfer (`A-32`), and $\sqrt{6/\pi} \approx 1.382$ planar-vs.-RMS flux discrepancy (`F-21`, `A-23`). Grebenkov's encounter-based framework resolves these discretization artifacts by reformulating membrane permeation in terms of *boundary local time* and exact escape-from-a-layer / walk-on-spheres propagators rather than ad-hoc discrete crossing probabilities.

---

## 5. Reference Index

- Alvey et al. (2024). *Tests for model misspecification in simulation-based inference: from local distortions to global model checks*. arXiv:2412.15100.
- Bai, Springer, Plenz, & Basser (2018). *Fast, $\text{Na}^+/\text{K}^+$ pump driven, steady-state transcytolemmal water exchange in neuronal tissue*. *PNAS* / *Magn. Reson. Med.*
- Chakwizira et al. (2023). *Diffusion MRI with pulsed and free gradient waveforms: Effects of restricted diffusion and exchange*. *NMR in Biomedicine*, 36(1):e4827.
- Chakwizira et al. (2023/2025). *Diffusion MRI with free gradient waveforms on a high-performance gradient system: Probing restriction and exchange in the human brain*. *NeuroImage* / Lund Univ. PhD thesis (2025).
- Chakwizira et al. (2025/2026). *The Role of Dendritic Spines in Water Exchange Measurements with Diffusion MRI*. arXiv:2504.21537 / *NMR in Biomedicine*.
- Grebenkov (2022). *An encounter-based approach for restricted diffusion with a gradient drift*. *J. Phys. A*, 55:045203 (arXiv:2110.12181).
- Grebenkov (2023a). *An encounter-based approach to the escape problem*. *Phys. Rev. E*, 107:044105 (arXiv:2301.08947).
- Grebenkov (2023b). *Encounter-based approach to target search problems: a review*. arXiv:2310.18024.
- Jallais & Palombo (2024). *µGUIDE: a framework for quantitative imaging via generalized uncertainty-driven inference using deep learning*. *eLife*, 13:RP101069 (arXiv:2312.17293).
- Jelescu, de Skowronski, Geffroy, Palombo, & Novikov (2022). *Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange*. *NeuroImage*, 256:119277.
- Lee et al. (2024). *Echo Time-dependent Neurite Exchange Imaging (TENEXI) on Connectome 2.0*. *Proc. ISMRM* 2024.
- Olesen, Østergaard, Shemesh, & Jespersen (2022). *Diffusion time dependence, power-law scaling, and exchange in gray matter*. *NeuroImage*, 251:118976.
- Oliveira, Nguyen-Duc, Brammerloh, & Jelescu (2026). *Validating the neurite exchange imaging (NEXI) model of gray matter using Monte Carlo simulations in numerical substrates*. *Imaging Neuroscience* / bioRxiv 10.64898/2026.02.11.705314.
- Quinn, Abbott, Transtrum, Machta, & Sethna (2023). *Information geometry for multiparameter models: new perspectives on the origin of simplicity*. *Rep. Prog. Phys.*, 86(3):035901.
- Schmitt, Bürkner, Köthe, & Radev (2023/2024). *Detecting model misspecification in amortized Bayesian inference with neural networks*. *GCPR* / arXiv.
- Springer et al. (2023). *Metabolic activity diffusion imaging (MADI): I. Metabolic, cytometric modeling and simulations* & *II. Noninvasive, high-resolution human brain mapping of sodium pump flux and cell metrics*. *NMR in Biomedicine*, 36(1).
- Uhl et al. (2024). *Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients*. *Imaging Neuroscience*, 2:imag-2-00104.
- Uhl et al. (2025). *Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner*. arXiv:2509.09513.
- Wehenkel et al. (2024). *Addressing Misspecification in Simulation-based Inference through Data-driven Calibration* (RoPE). *ICML* 2024 (arXiv:2405.08719).
- Williamson et al. (2023). *Water exchange rates measure active transport and homeostasis in neural tissue*. *PNAS Nexus*, 2(3):pgad056.
- Williamson et al. (2024–2026). *Steady-state water exchange in neural tissue is primarily passive and through the phospholipid bilayer*. *bioRxiv*.
