# Dataset & Experimental System Opportunities

Ranked inventory of datasets, codebases, and experimental platforms relevant to physical validation and observability of microscopic water transport in diffusion MRI. Datasets are strictly separated by access and verification status, and prior assessments from `2026-12-16_PI_BRIEFING.md` are explicitly flagged when revised.

---

## 1. Immediately Usable Public Data & Benchmark Code

| Rank | Resource & Identifier | System & Contents | Verified Contents / Access | Strongest Defensible Use | Prior Assessment Status |
|---:|---|---|---|---|---|
| **1** | **H01 Human Temporal Cortex 3D EM** (Shapson-Coe et al. 2024, *Science* 384:eadk4858; `PMC11718559`; HuggingFace `NathanRoll/h01-cortex-snn`; Neuroglancer) | 1.05 mm³ human temporal cortex at 4 × 4 × 33 nm resolution: 57,000 cells, 49,080 segmented somas (excitatory, inhibitory, astrocytes, oligodendrocytes, microglia), spines, blood vessels, myelin across layers 1–6. | Publicly accessible segmented volumes, soma volume distributions, and layer-resolved connectivity. | **C. Independent structural constraint; D. Forward-model validation.** Supplies real human cortical distributions of soma size, $S/V$, spine fraction, and branching to replace synthetic Voronoi priors and build realistic impermeable cortical rivals. | **New to project.** |
| **2** | **Rat Brain Ex Vivo dMRI + 3D SBEM** (Abdollahzadeh, Coronado-Leija, Salo, Sierra, Novikov, Fieremans 2023/2024; `arXiv:2310.04608`; Etsin Fairdata `29e410dc-5d58-45ac-a716-ce1a38b46037`) | 5 adult male Sprague-Dawley rats (3 lateral fluid-percussion TBI, 2 sham); paired ex vivo multi-shell dMRI and 3D serial block-face electron microscopy. | Open cumulative dataset landing page verified on Etsin Fairdata Finland. | **C. Independent structural constraint; D. Forward-model validation.** Enables testing how number-weighted vs. volume-weighted vs. MR-signal-weighted geometry behaves in real paired tissue. (Primarily white-matter validated; gray-matter exchange not directly calibrated.) | **New to project.** |
| **3** | **Dendritic Spine Geometric vs. Permeative Exchange Suite** (Şimşek, Chakwizira, Nilsson, Palombo 2025/2026; `github.com/kdrsimsek/dendriticSpines_exchange`) | Open MATLAB simulation/analysis pipeline for spine-shaft residence times, parallel/perpendicular SDE signals, NEXI bias across permeability × spine-fraction grids, undulated/beaded substrates, and high-$b$ cumulants. | Verified public GitHub repository with self-contained scripts. | **B. Controlled mechanistic discrimination; G. Mathematical identifiability.** Directly tests whether Custom_MADI or free-waveform designs can separate spine-shaft geometric exchange (1–50 ms) from transmembrane permeation. | **New to project.** |
| **4** | **Gray-Matter Exchange & Degeneracy Codebases** (`github.com/QuentinUhl/graymatter_swissknife`; `github.com/mjallais/NEXI_SANDIX_uGUIDE`; `github.com/NYU-DiffusionMRI/RPBM`) | Reference implementations of NEXI, SMEX (with Rician floor correction), SANDIX Bayesian uGUIDE posterior degeneracy mapping, and RPBM grid-search fitting. | Verified public GitHub repositories. | **E. Out-of-sample prediction; G. Identifiability benchmark.** Standardized comparators against Custom_MADI V0 without rebuilding external baselines from scratch. | **New to project.** |

---

## 2. Publicly Listed but Internally Unverified Data

| Rank | Resource & Identifier | System & Listed Contents | Verification Gap | Strongest Defensible Use | Prior Assessment Status |
|---:|---|---|---|---|---|
| **1** | **Williamson et al. (2019) *eLife* Figure 3 Source Data 1** (`elife-51101-fig3-data1-v2.mat`; pulse sequence `github.com/nathanwilliamson/DEXSY_pulse_sequence`) | 5 fixed neonatal mouse spinal cords, 3 repeats × 4 mixing times (0.2, 4, 20, 160 ms) × 21×21 static-gradient (15.3 T/m) DEXSY encodings. | Binary `.mat` file fields, row scaling, and repeat indexing remain uninspected. | **E. Out-of-sample signal prediction (rank-2 test).** **Assessment revised:** Must now be interpreted under **Cai, Williamson & Basser (2026, `arXiv:2603.27907`)**, which proves 15.3 T/m localization ($\ell_g \approx 0.81\ \mu\text{m}$) produces nearly monoexponential apparent exchange even in a single impermeable slab. Passing rank-2 cannot prove membrane permeation; failing rank-2 still falsifies a single-curve reduction. | **Previously #1 recommendation — downgraded in mechanistic scope.** |
| **2** | **Scher, Reuveni & Cohen (2026) Experimental Supplement** (*NMR Biomed* 39(3):e70224, `PMC12883707`) | Yeast (*S. cerevisiae*) and ex vivo optic nerve (fresh vs. fixed) measured with CG-PFG, CG-PGSTE, and FEXSY. | Supporting Information file contents not yet inspected to confirm raw echo availability vs. summary tables. | **B. Mechanistic discrimination; E. Cross-sequence prediction.** Tests whether one recovery model predicts both CG-PGSTE and FEXSY on the same specimens before/after fixation. | **Previously noted as unverified; PMCID now confirmed.** |

---

## 3. Data Available Through Application

| Resource & Identifier | System & Contents | Access Requirement | Strongest Defensible Use | Prior Assessment Status |
|---|---|---|---|---|
| **Connectome Diffusion Microstructure Dataset (CDMD)** (Human cortical dMRI, 300 mT/m) | In vivo human cortex, multi-$\Delta$, multi-$b$, test-retest repeats. | Existing project governance / hold (do not access held-out human outcomes). | **F. Nuisance characterization; Master's reliability paper** (using already-audited summaries only). | **Known baseline; hold unchanged.** |
| **Jallais et al. (2025/2026) Connectom Human Cortex Dataset** (`arXiv:2508.19478`) | Multi-$b$, multi-$T_d$ human cortex for NEXI/SANDIX uGUIDE. | Formal data-sharing agreement + local ethics committee approval. | **E. Out-of-sample prediction** (deferred until nonhuman physical validation succeeds). | **New to project.** |

---

## 4. Data Potentially Obtainable Through Correspondence

| Resource & Identifier | System & Contents | Scientific Value | Strongest Defensible Use | Prior Assessment Status |
|---|---|---|---|---|
| **Obata et al. (2018)** (*Sci. Rep.* `10.1038/s41598-018-36264-9`) | AQP4+ vs. AQP4− HeLa S3 cells: multi-$b$, multi-$T_d$ DWI + single-cell CARS H₂O/D₂O exchange. | Unique paired DWI + optical isotope exchange on AQP4-controlled cells, though MRI (pellet) and CARS (single cell) had temperature/preparation differences producing a 1.4–1.7× offset. | **A. Partial calibration; F. Preparation-mismatch analysis.** | **Previously assessed; unchanged.** |
| **Jensen, Voltin & Falangola (2024)** (*Imaging Neurosci.* `PMC12176371`) | In vivo mouse brain multi-$T_d$ DKI($t$) (cortex & dorsal hippocampus). | Enables independent verification of the $N$-compartment kurtosis lower bound $R_{\text{KM}}$ and diffusion elasticity diagnostic. | **G. Partial-identification observable benchmark.** | **New to project.** |
| **Jelescu et al. (2022) NEXI Rat Brain Data** (*NeuroImage* `PMC10363376`) | 6 in vivo rat multi-$b$, multi-$T_d$ PGSE datasets + histology. | Preclinical gray-matter benchmark comparing NEXI, SANDI, and low-$b$ kurtosis limits. | **E. Out-of-sample signal prediction.** | **New to project.** |
| **Zhang et al. (2023) Ex Vivo Mouse Brain Paired FEXI + DKI($t$)** (*MRM* `PMC9892228`) | Same-specimen ex vivo mouse brain FEXI and DKI($t$) in corpus callosum and cortex. | Directly exposes why FEXI and DKI($t$) agree in radial white matter yet diverge in cortex. | **B. Cross-sequence failure analysis.** | **New to project.** |

---

## 5. Published Aggregate Measurements

| Resource & Identifier | System & Measurements | Strongest Defensible Use | Prior Assessment Status |
|---|---|---|---|
| **Human Erythrocyte Triple-Validation Corpus** (Conlon & Outhred 1972/1978; Andrasko 1976; Brahm 1982 `PMC2215506`; Morariu & Benga 1977) | Human RBCs & ghosts ($\pm$ pCMBS): continuous-flow THO $P_d = 2.35 \times 10^{-3}\text{ cm/s}$, $\text{Mn}^{2+}$ $T_2$ NMR $\tau_i \approx 10\text{ ms}$, PFG NMR $P_d$, independent $A/V$. | **A. Historical physical calibration benchmark** for designing an orthogonal paramagnetic + diffusion + tracer validation protocol. | **New to project.** |
| **Winters et al. (2018)** (*MRM* `PMC6107391`) | WT ($n=22$) and *mdx* ($n=8$) mouse skeletal muscle: multi-$T_d$ DTI RPBM $S/V$ vs. histological perimeter-to-area ratio ($r=0.71$ ex vivo, $r=0.56$ in vivo). | **C/D. Validation benchmark** showing achievable accuracy of time-dependent diffusion $S/V$ in simple 2D geometry. | **New to project.** |
| **Yu et al. (2013)** (*Sci. Rep.* `10.1038/srep02745`) | Spherical MDCK epithelial cysts: repeatable H₂O/D₂O CARS microscopy (4 ms/line) giving $P_d \approx 4.2\text{–}4.9 \times 10^{-3}\text{ cm/s}$. | **H. Reference-assay blueprint** for optical water-turnover measurement without osmotic gradients. | **New to project.** |

---

## 6. Experimental Systems Requiring Collaboration

| Rank | Experimental Platform | Independent Ground Truth & Controls | Key Risk / Limitation | Strongest Defensible Use |
|---:|---|---|---|---|
| **1** | **Human Erythrocytes / Resealed Ghosts ($\pm$ pCMBS AQP1 block, $\pm$ hematocrit/packing variation)** | Orthogonal $\text{Mn}^{2+}$ extracellular $T_2$ NMR $\tau_i$ + diffusion NMR (PGSE/FEXI/FWF) on the **exact same sample**, plus Coulter/optical $A/V$ and hematocrit ($f_e$). pCMBS cuts AQP1 water permeability cleanly at fixed geometry; hematocrit varies $f_e$ at fixed $P_d$. | Simple biconcave/spherical geometry (lacks neuronal branching); fast $\tau_i \approx 10\text{ ms}$ requires short encoding times or lower temperature ($5\text{–}20^\circ\text{C}$). | **A. Direct physical calibration; B. Controlled mechanistic discrimination** (tests $k_{\text{out}} = f_e \lambda$ directly!). |
| **2** | **AQP1-IRES-GFP Engineered Mammalian Cell Pellets** (Miller et al. 2023, `PMC10659288`) | FACS-sorted AQP1 vs. GFP controls (5 cell lines, 79–163% diffusivity jump, verified viability/morphology) paired with extracellular Gd-DTPA/$\text{Mn}^{2+}$ $T_1$/$T_2$ $\tau_i$ or CARS H₂O/D₂O + Coulter size distribution. | Pellet packing and cell viability drift over long scans; requires temperature & osmolarity stabilization. | **A/B. Controlled biological permeability perturbation at matched geometry.** |
| **3** | **Track-Etched Permeable Polycarbonate Film Stack Phantom** (cited in Fieremans & Lee 2018, `PMC6175674`) | Submicron pore diameter, areal pore density, film thickness, and inter-film spacing independently measured by SEM/microscopy; zero biology, zero active transport, zero osmotic swelling; sealed vs. perforated films at identical geometry. | 1D slab geometry; air-bubble/susceptibility control needed during assembly. | **D. Forward-model & solver validation** (tests Robin boundary & localization physics without biological confounders). |
| **4** | **Proliferating *Saccharomyces cerevisiae* Yeast** (Åslund 2009; Eriksson 2017; Armstrong 2021; Schillmaier 2023; Scher 2026) | Easy packing/temperature modulation; can pair FEXSY, $D$-$T_2$, and paramagnetic relaxation. | Cell-wall/vacuole heterogeneity and lack of a clean selective water-channel blocker compared with RBC + pCMBS. | **B/F. Multi-sequence & packing-control testbed.** |

---

## 7. Scientifically Inadequate Candidates (Deprioritized)

- **Uncalibrated Ouabain / OGD Neural Perturbations as "Active Permeability Ground Truth":** Williamson et al. (2025, `PMC12154793`) proved that extracellular osmolytes rescue AXR during persistent ouabain block of $\text{Na}^+/\text{K}^+$-ATPase, showing that cell swelling / ECS shrinkage can produce a 71% AXR drop without changing active water transport.
- **Unpaired Optical-vs-MRI Aquaporin Datasets (e.g., Ravin et al. `PMC13826779`):** Different preparations for optical microscopy and MRI cannot validate paired turnover.
- **Standalone Stopped-Flow Osmotic $P_f$ Assays Without USL & Rupture Controls:** Gabba et al. (2021, `PMC8691418`) and Horner/Pohl show that osmotic $P_f$ differs from diffusional $P_d$ in single-file channels ($P_f/P_d > 1$) and suffers from vesicle rupture, nonlinear fluorophore quenching, and unstirred-layer masking.
- **Generic Multi-Shell Human Cross-Model Tournaments (without external ground truth):** High agreement or repeatability across acquisitions can occur while increasing systematic bias (established in Custom_MADI E-COH/E-RES and confirmed by Jallais et al. 2026 `arXiv:2508.19478`).
