# Stage 1: Blind Divergent Ideation (`Custom_MADI`)

## Thesis 1 (Conceptual / Mechanistic Bridge)

1. **Working Title & One-Sentence Core Claim**
   *Topological Scale Projection in Branched Neural Tissue: Why Closed-Cell Diffusion Cytometry Inverts Arbor Growth and Shrinks Apparent Cell Size Across Diffusion Times.*
   **Core Claim:** Applying closed-cavity diffusion models to open, branched neural morphologies does not measure cell or soma volume, but instead projects a diffusion-time-filtered, surface-to-volume-weighted local length scale that shrinks both as neuritic arbors expand and as diffusion time shortens.

2. **Field Assumption Challenged or Reframed**
   Challenges the foundational cytometric assumption that gray matter (GM) neuropil can be approximated by closed convex domains (Poisson–Voronoi cells) or disconnected stick-plus-sphere primitives whose inferred size parameters are protocol-invariant morphological constants once finite pulse width ($\delta$) and Rician noise floors are modeled.

3. **Evidentiary Chain**
   Three seemingly unrelated anomalies turn out to be manifestations of one geometric projection law. First, in impermeable connected soma-plus-process phantoms, increasing true cell volume from $1.11$ to $3.93\text{ pL}$ by extending six neuritic processes causes inferred volume $V$ to *fall* monotonically from $0.70 \to 0.43\text{ pL}$ under CDMD timings and $0.71 \to 0.30\text{ pL}$ under Connectome 2.0 (C2) timings (`T-43`, `F-20`, `A-20`), while forcing $V$ near truth inflates fit loss $>200\times$ (`T-44`). Second, in vivo human cortical $V$ drops nearly twofold from $0.75\text{–}0.82\text{ pL}$ on CDMD ($\Delta=19/49\text{ ms}$) to $0.37\text{–}0.40\text{ pL}$ on C2 ($\Delta=13/30\text{ ms}$), surviving magnitude/preprocessing controls and causing catastrophic frozen-Voronoi cross-scanner transfer failure (`T-28`, `T-29`, `T-41`, `F-13`–`F-16`, `A-11`, `A-17`). Third, across $72$ soma-free stick substrates and $1,024$ 3D neuropil phantoms, this exact $\sim 0.53\text{–}0.58$ C2/CDMD volume ratio emerges at cortical soma fractions ($\phi_{\mathrm{soma}} \approx 0.25$) and vanishes only when $\phi_{\mathrm{soma}}$ exceeds $0.6\text{–}0.8$ (`T-34`, `T-35`, `F-17`, `F-18`). The unifying link is diffusive coarse-graining over open pore networks within a $15\text{–}30\,\mu\text{m}$ locality horizon (`T-46`): growing slender processes or shortening $(\delta,\Delta)$ weights spin displacements toward sub-micron process calibers rather than somatic cavities, collapsing the effective isotropic restriction scale (`A-20`, `A-21`).

4. **Why Anyone Outside This Niche Cares**
   Establishes a general physical bound for inverse microstructure imaging across neuro-MRI, porous-media NMR, and cellular biophysics: whenever open throats couple macro-cavities to slender channels, closed-domain inversion systematically misreads arborization or throat proliferation as cavity shrinkage and temporal dispersion.

5. **Single Weakest Link**
   Human CDMD and C2 datasets are unpaired across subjects, scanners, and echo times ($\text{TE}=77$ vs. $53\text{ ms}$; `T-28`, `A-05`, `A-18`), WAND exhibits an unexplained reversed volume ratio (`A-15`), and the connected-cell simulations failed fine-timestep convergence and small-sphere positive-control gates (`T-42`, `A-22`, `A-32`).

---

## Thesis 2 (Second Distinct Conceptual Bridge)

1. **Working Title & One-Sentence Core Claim**
   *The Restriction-Recoil Trap: How Closed-Pore Baselines, Open Neuritic Escape, and Boundary-Local-Time Discretization Manufacture Apparent Metabolic Water Efflux.*
   **Core Claim:** Fast apparent gray matter water efflux ($k_{io} \sim 50\text{–}90\text{ s}^{-1}$) inferred from pulsed-gradient diffusion MRI is predominantly a composite compensation for closed-cavity restriction recoil, non-permeative axial/neck escape, and discrete random-walk flux bias rather than active transmembrane cycling.

2. **Field Assumption Challenged or Reframed**
   Reframes the consensus that time-dependent high-$b$ diffusion attenuation ($k_{io}$, $1/t_{\mathrm{ex}}$) primarily reflects transcytolemmal water permeation—and in MADI, active $\text{Na}^+/\text{K}^+$-ATPase cycling—and that fixed-step ($1\,\mu\text{s}$) planar-crossing Monte Carlo accurately calibrates membrane flux in tightly packed, branched neuropil.

3. **Evidentiary Chain**
   Four disparate findings expose one underlying transport confound. First, in human cortex, raw signal decay from $\Delta=19$ to $49\text{ ms}$ at $b=4250\text{ s/mm}^2$ is modest ($S_{49}/S_{19}=0.903$; `T-27`, `F-08`), whereas an impermeable closed Voronoi cell predicts strong positive restriction recoil ($S_{49}/S_{19}=2.014$ at $k_{io}=0$; `F-10`); roughly $80\%$ of the fitted cortical rate ($68.6\text{ s}^{-1}$; `F-07`) merely cancels closed-wall recoil back to $1.00$. Second, strictly impermeable ($k_{io}=0$ or $t_{\mathrm{ex}}=10^6\text{ ms}$) open geometries—soma-free sticks (`T-34`, `F-17`), zero-exchange NEXI signals (`F-11`), 3D neuropil (`T-35`, `F-18`), and connected cells (`T-45`, `F-20`, `A-19`)—bypass closed recoil via axial/neck diffusion, forcing closed-cell fitters to invent $8\text{–}90\text{ s}^{-1}$ of phantom efflux. Third, the published slow "metabolic" GM rate ($\sim 6.6\text{ s}^{-1}$) is rejected by $\Delta\chi^2=389$ whenever $\Delta=19\text{ ms}$ shells are included (`A-24`), appearing only as an unweighted single-$\Delta_{49}$ MAP branch or $20\text{–}30\%$ CSF artifact (`T-25`, `A-25`). Fourth, matching Grebenkov's encounter-based boundary-local-time theory, fixed $1\,\mu\text{s}$ steps fail convergence in narrow clefts ($+0.0408$ bias; `T-07`) and soma–process necks ($t_s^{-1/2}$ scaling; `T-42`, `A-32`) while miscalibrating planar-versus-RMS flux by $\sqrt{6/\pi}\approx 1.382$ (`T-45`, `F-21`, `A-23`), alongside $T_2$ and phase-reconstruction false positives (`T-39`, `T-49`, `F-12`, `F-30`).

4. **Why Anyone Outside This Niche Cares**
   Establishes a physical separation principle for metabolic MRI and stochastic reaction–diffusion modeling: before attributing time-dependent dispersion to active membrane energetics, forward models must account for open-topology axial escape and replace $\mathcal{O}(\sqrt{\Delta t})$ discrete-step crossing rules with encounter-based local-time propagators.

5. **Single Weakest Link**
   Zero-permeability false positives demonstrate non-specificity rather than zero biological permeability (`T-34`): paired 18-shell neuropil fits still return cortical $\kappa \approx 0.033\text{–}0.038\,\mu\text{m/ms}$ (`T-40`), and $80\text{ mT/m}$ multi-waveform designs lack the precision ($49\%$ vs. $30\%$ target CRLB; `T-38`, `F-22`, `A-38`) to bound true permeation without pharmacological perturbation.

---

## Thesis 3 (Consensus Inversion)

1. **Working Title & One-Sentence Core Claim**
   *The Repeatability–Identifiability Inversion: Why Sloppy-Manifold Pinning and Model Misspecification Turn Low Variance and Optimal CRLBs into Anti-Truth.*
   **Core Claim:** When a microstructural forward model is structurally misspecified, projecting noisy observations onto a bounded, sloppy signal manifold decouples precision from accuracy—causing unidentifiable protocols to achieve minimal scan–rescan variance while inverting biological rankings and causing Fisher-optimized acquisitions to degrade empirical parameter recovery.

2. **Field Assumption Challenged or Reframed**
   Directly overturns Consensus Assumption #5 from the quantitative dMRI frontier: that high in vivo test–retest repeatability (low wCV, high ICC) and tight Cramér–Rao Lower Bounds (CRLBs) demonstrate biological identifiability, safe protocol compression, and accurate parameter recovery.

3. **Evidentiary Chain**
   After debiasing Monte Carlo derivative noise (`T-11`, `A-27`), $0/3,820$ single-$\Delta$ PGSE arms achieve a finite minimax CRLB (`T-12`, `F-01`), leaving $1.15\text{–}2.00$-decade human profile-likelihood ridges (`T-16`, `F-03`) tilted $2.95^\circ$ from constant packing fraction $v_i = \rho V$ (`T-13`, `F-02`, `A-28`). Standard intuition predicts noisy estimates; instead, single-$\Delta$ arms yield the *lowest* scan–rescan wCV across $36/36$ cohort cells ($p \approx 0.0003$; `T-23`, `F-04`, `A-08`) while capturing only $7\%$ of cortical–WM efflux contrast (`T-24`) and producing subject-level cortical $k_{io}$ *anti-correlated* at $r = -0.92$ with identifiable nine-shell estimates (`A-10`). Likewise, human $\phi_{\mathrm{soma}}$ achieves $\text{ICC}=0.924\text{–}0.957$ with null 9-ROI histological correlation ($\rho=-0.083$), whereas shared noise alone generates $r=0.604$ (`T-31`, `T-32`, `F-24`, `A-39`). Sloppy-model information geometry and misspecified simulation-based inference unify these paradoxes: because every arm is rejected at thermal noise (`T-18`, `A-01`, `A-03`, `A-04`), out-of-manifold signals project deterministically onto prior-shrunk ridges or hard grid boundaries—most starkly in glioma, where $79.9\%$ of blow-up voxels pile onto one boundary node at $1/40$th of the CRLB width (`T-47`, `F-29`, `A-29`). Consequently, optimizing multidimensional waveforms to halve $\kappa$ CRLB ($104\% \to 49\%$) concentrates posteriors tightly around the wrong projection point, *worsening* RMSE ($0.0155$ vs. $0.0131$) and dropping $90\%$ interval coverage to $70.4\%$ (`T-38`, `F-22`, `A-38`).

4. **Why Anyone Outside This Niche Cares**
   Challenges biomarker qualification and optimal experimental design across quantitative MRI, systems biology, and neural simulation-based inference: whenever forward simulators omit real physics, D-optimal/CRLB protocol pruning and test–retest ICC benchmarks actively select for boundary-pinned bias rather than ground-truth fidelity.

5. **Single Weakest Link**
   Isolating intrinsic sloppy-manifold projection from implementation artifacts requires re-auditing the refined `_rhoV2x` grid (`T-05`, `A-37`), running the missing independent-seed Fisher replicate (`A-30`), and disentangling spatially uniform empirical $\sigma_m$ scaling ($1.6\text{–}2.2\times$ thermal noise; `A-02`) and historical `--fit-s0`/product-of-means fitter bugs (`T-09`, `A-36`).
