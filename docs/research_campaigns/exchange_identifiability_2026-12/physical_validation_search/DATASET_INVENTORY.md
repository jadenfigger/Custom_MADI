# Dataset inventory: independent physical references for diffusion-MRI exchange

**16 December 2026 · Ranked, deduplicated · Research advice only**

**Bottom line.** No dataset found in this search pairs MRI or NMR exchange signals with an **independently measured water permeability or residence time on the same specimen and is publicly downloadable**. The nearest scientific match (row 1) is available only on request and has one pellet per genotype. The nearest public match (row 2) has an independent optical volume reference but no permeability reference. Every claim here is limited by the [search limitations](SEARCH_LOG.md#7-limitations-absence-of-evidence-versus-limits-of-search).

**Rows are ranked by scientific value, not ease of access.** Scientific value is the expected information about the central question. Access is reported separately.

**Tiers**

- **A:** direct independent physical validation.
- **B:** controlled mechanistic discrimination.
- **C:** independent structural constraint.
- **D:** out-of-sample prediction.
- **E:** context.

**Verification labels**

- **REC:** a quote-verified literature record exists locally.
- **REPO:** the repository listing or metadata was inspected by the lead.
- **REPO-agent:** the listing was inspected by a search agent only.
- **LEAD:** an abstract or secondary source only.

**Human datasets are excluded.** The human encoding datasets ranked by the [December 4 scout](../../../../analysis/neuropil_waveform_pilot/dataset_scout/DATASET_RANKING_REPORT.md) (CDMD, DiB, WAND, Connectome 2.0, ds008771, Hao, BigMac) add more MRI of tissue with no independent reference. They are all Tier D at best for this question.

## Ranked inventory

| # | Candidate | Tier | Access | Verified | Physical reference | Same specimen? | Proposed use |
|---:|---|:-:|---|---|---|---|---|
| 1 | **Obata et al. 2018, *Sci Rep* 8:17954**, DW-MRI vs CARS in CHO cells ±AQP4. [doi](https://doi.org/10.1038/s41598-018-36264-9) · NIRS/QST Chiba | **A** (rank only) | Author request; no data statement in the extract. Same group's Urushihata 2021 data "on reasonable request" | REC | CARS H2O/D2O single-cell exchange time. **Non-diffusion, optical**, line scan every 0.488 ms | **No.** Same cell lines, different preparations: MRI used a packed pellet of 2.5×10⁷ cells in 0.2 ml; CARS used sparse single cells | Ask for the 14 b × 3 Δ signal tables and the per-cell CARS curves. Test whether any forward model reproduces the **ratio** of AQ to noAQ exchange times, after modelling the packing difference. |
| 2 | **Williamson, Ravin, Basser spinal-cord series**: PNAS Nexus 2023 repo · Mendeley 2025 · JMR 2020 ZIP · eLife 2019 source data | **B** | **Public.** [GitHub repo](https://github.com/nathanwilliamson/WaterExchangeMeasuresActiveTransport) (MIT, 10 .mat files, 5.1 MB total: AXR and D under ouabain and OGD, R1 under OGD, live vs fixed, method comparison). [Mendeley rv3jmhb7wz](https://doi.org/10.17632/rv3jmhb7wz.1) (CC BY 4.0, 2025-04-14; file list unverified). [JMR 2020 ZIP](https://github.com/nathanwilliamson/diffusion_exchange_rate) (MIT, 1.45 MB) | REPO (GitHub sizes, Mendeley metadata); records for 2023 and 2025 bioRxiv | None for permeability. Independent **perturbation design**: ouabain; NaCl→sucrose or gluconate; sucrose and mannitol tonicity; temperature; live vs fixed. Ravin 2025/2026 adds same-specimen **optical intrinsic signal** (a volume proxy) and Ca²⁺ | Yes, for NMR and perturbation; optical only in Ravin (data statement unverified) | Test whether one forward model with fixed membrane permeability reproduces the AXR *and* ADC changes across tonicity conditions purely through geometry and volume. This is a computational test of "geometry mimics exchange" on real perturbation data. Encoding is static-gradient DEXSY at 0.32 T, not PGSE. |
| 3 | **Schillmaier et al. 2023, *MAGMA***, yeast FEXI. [doi](https://doi.org/10.1007/s10334-023-01107-w) · TUM | **B** | Request (per agent report) | REC | Microscopy cell diameter, counts and viability. **No permeability reference.** | Yes | Packing alone moved AXR from 1.80 to 3.08 s⁻¹ in one stock at one temperature. The paper contradicts itself on the direction. Batch variation (1.48–2.12 s⁻¹) exceeds repeatability. Use as a geometry-confound benchmark. |
| 4 | **Eriksson et al. 2017, *PLoS ONE***, Pichia ±hAQP1, FEXSY + D–T2. [doi](https://doi.org/10.1371/journal.pone.0177273) · Lund | **B** | Values in the paper only | REC | Genetic permeability switch; no independent assay; cell size not reported | Yes | Clean permeability contrast at constant cell type, with relaxation contrast. One sample per condition. |
| 5 | **Scher, Reuveni & Cohen 2026, *NMR Biomed***, yeast and porcine optic nerve. [doi](https://doi.org/10.1002/nbm.70224) · Tel Aviv | **B/E** | Not stated in the extract | REC | None non-diffusion. Compares two NMR methods (CG-PGSTE vs FEXSY) and adds Monte Carlo with known τ_i | Yes | The same samples give different τ_i by method (fresh yeast ~574 vs ~368 ms). Fixation shortens τ_i. The optic-nerve fit is unstable. Use as a method-disagreement benchmark. |
| 6 | **Tian 2017 / Li 2017 / Jiang 2022** (Vanderbilt), saponin-permeabilised fixed K562 and MEL cells | **B** (weak) | MATI code (BSD-2). The release asset [Examples.zip](https://github.com/jzxu0622/mati/releases) is described in the repo as "patient data"; saponin data presence unverified | REC (Tian, Jiang) | Constant-gradient STEAM, itself a diffusion-Kärger fit; microscopy size (Jiang) | Yes | Permeability changed at near-fixed size, but the reference is not independent. Saponin effect on size and viability not checked (Tian). |
| 7 | **Yang et al. 2018, *MRM* 79:1616**, cultured rat neurons and astrocytes. [doi](https://doi.org/10.1002/mrm.26781) · WashU | **A-reference, no diffusion MRI** | Not stated | REC | **Relaxation-only τ_i**: flow and thin-slice IR-SE, no contrast agent, no diffusion. Neurons 0.75 ± 0.05 s, astrocytes 0.57 ± 0.03 s at 36.5 °C | n/a | Reference values for cell types, not a validation dataset. A diffusion acquisition on the same perfused bead system would create a Tier A test. |
| 8 | **AQP4-knockout natural experiment.** Urushihata 2021 DWI ([doi](https://doi.org/10.1186/s41747-021-00244-y)), Yao 2008 TMA, Gomolka 2023 TMA | **B/C** | Urushihata on request; TMA values in papers | REC (Urushihata); Yao and Gomolka LEAD (upload list) | TMA+ extracellular volume: **knockout raises α from about 0.18 to 0.23** (Yao, LEAD) | No. Different animals and laboratories | Combine published knockout extracellular volume with knockout DWI fits to test whether the τ change is explainable by geometry. Urushihata: about 2.5× longer τ in knockout in ischemia, with F_in, D_ex and contralateral ADC also differing. |
| 9 | **Papaioannou, Novikov, Fieremans, Boutis 2017, *PRE*** + ISMRM 2018 #0737 tunable-permeability phantom (NYU) | **B** | Data not located; full text on upload list | LEAD (full text on upload list) | Pore size and density by AFM, barrier spacing by microscopy; **permeability not independently measured** | Yes | Structural class (long-time D(t) exponent) separated from permeability (amplitude) in a physical system. Closest designed physical platform. |
| 10 | **Thelwall et al. 2002, *MRM***, erythrocyte ghosts (density, size, pCMBS permeability) | **B** (unverified) | Green OA copy exists; on upload list | LEAD | Reportedly independent knobs; unverified | Yes | Highest-priority paper to read: the possible "independent knobs" model tissue. |
| 11 | **Abdollahzadeh et al. 2025, *Nat Commun*** + UEF eRepo dMRI (TBI rats, same-specimen SBEM) | **C** | dMRI: [UEF eRepo](https://doi.org/10.23729/0f41bbec-78cc-43f0-b95a-9e9657cbd2c1) CC BY 4.0 (single Δ). EM and multi-Δ on Fairdata (unverified) | REPO-agent | Serial-block-face EM geometry | Yes | Tests whether **impermeable real geometry** explains time dependence. White-matter axons only; exchange excluded by design. |
| 12 | **Swanson, Malyarenko, Chenevert** lipid-vesicle phantoms (Michigan), ISMRM 2020 #4770 and 2022 #2702 | **B** (potential) | Abstracts only; no paper or data found | LEAD | DLS and TEM size; exchange set by membrane chemistry (reference is the MRI fit itself) | Yes | Seed for a factorial size × permeability phantom. |
| 13 | **Moutal et al. 2019 JMR**, yeast, 4 δ × 6 Δ (24 curves) | **D** | Not stated | LEAD | Known cell radius (~2.5 µm) | Yes | Dense held-out-timing test of model forms on one physical system. |
| 14 | **Li et al. 2023 MRM**, ex vivo mouse FEXI vs DKI(t), n = 7 | **D** | Not stated | REC | None (MRI vs MRI) | Yes | Cross-method consistency only; two equally good kurtosis fits differ ~10× in τ_ex. |
| 15 | **MEMENTO** (ex vivo mouse 16.4 T, DDE/DODE hold-out) | **D** | [GitHub](https://github.com/PROVIDI-Lab/MEMENTO); challenge registration | REPO-agent | None | n/a | Signal-space prediction benchmark. |
| 16 | **Kinney et al. 2013** CA1 neuropil serial EM | **C** | MCell model page (unopened) | LEAD | EM geometry; extracellular fraction was **imposed** at 0.20 after shrinkage correction (circular) | n/a | Geometry for simulation only. |

## Field-level detail for the top two

| Field | Row 1: Obata 2018 | Row 2: Williamson/Ravin series |
|---|---|---|
| System | CHO cells stably expressing mAQP4 M1 vs empty vector; PBS suspension | Ex vivo neonatal (P1–4) mouse spinal cord, viable, aCSF-perfused |
| Replicates | MRI: 5 repeated scans of **one pellet per genotype**. CARS: per-cell (count not in extract) | n per condition reported per paper; repo file contents not opened |
| Field / gradients | 7 T; PGSE δ 7 ms; Δ 40/70/100 ms (T_d 37.7/67.7/97.7 ms); 14 b-values 0–8000 s/mm²; TE 115 ms; ~22 °C air | 0.3239 T; static gradient 15.3 T/m; DEXSY/DEXR t_m 0.2–300 ms; 25 °C (also 11 and 35 °C) |
| Signals available | Fitted parameters in Table 1. Raw signal tables not public | .mat structs (contents unverified; sizes known) |
| Independent measurement | CARS τ: 152 ± 33 ms (noAQ) vs 87.7 ± 22.9 ms (AQ) | Optical intrinsic signal and Ca²⁺ (Ravin); osmolality of baths known by design |
| Main confounds | Packing differs between modalities; heating; T2/T1 ignored; T_d < 152 ms; MRI quantity convention (τ_MRI = F_ex·t_in vs t_in) | Tonicity changes volume, extracellular fraction and pathway weighting together; static-gradient sensitivity to sub-µm structure; not PGSE |
| Compatibility with Custom_MADI | PGSE forward model is directly simulable, but the specimen is a pellet, not a Voronoi tissue | Needs a static-gradient DEXSY forward model, which the simulator does not have |
| Minimum work | Author correspondence; build a pellet substrate; no new MC library | Download about 7 MB; implement DEXSY encoding; fit a multisite model |
| What it can establish | Whether a forward model reproduces the **ratio** of permeability-driven exchange times at fixed geometry | Whether a fixed-permeability, geometry-varying model explains tonicity-driven AXR and ADC changes |
| What it cannot | Absolute accuracy (n = 1 pellet; methods on different preparations) | Membrane permeability truth; anything at clinical PGSE timescales |
