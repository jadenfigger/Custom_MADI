# Preregistered Study Design: Empirical Test of the $\phi_{\text{soma}}$ Cross-Window Invariance Hypothesis on Healthy Human dMRI

- **Date:** 2026-12-06
- **Output Root:** `analysis/phisoma_transect_validation/` (strictly isolated; zero modification of archived outputs)
- **Role Architecture:** Neon (scientific architecture, preregistration, statistical gatekeeping, synthesis) + Hydrogen subagents (data/segmentation processing, compute execution, independent numerical verification)

---

## 1. On-Disk Dataset & Segmentation Inventory

| Dataset | Subjects / Sessions | Resolution (mm) | Protocol $(\delta, \Delta, \text{TE})$ | $b$-Shells ($\text{s/mm}^2$) | Recon / Noise | Anatomical Segmentation on Disk | Role in Study |
|---|---|---|---|---|---|---|---|
| **MGH CDMD** | 14 `part-real` `ses-01` (`sub-001..014`), 7 `part-real` `ses-02` rescans (`sub-001..007`), + 14 paired `magnitude` `ses-01` (26 total mag) | `2.0 × 2.037 × 2.037` | $\delta=8\,\text{ms}$, $\Delta\in\{19, 49\}\,\text{ms}$, **fixed $\text{TE}=77\,\text{ms}$** | 9 primary `A8` shells: $\Delta 19\in\{1500,2400,3450,4750,6000\}$; $\Delta 49\in\{2300,4250,6750,9850\}$ (+ low-$b$ $50,350,800,200,950$ for ADC/free-water) | Phase-corrected `part-real` (Gaussian noise, primary) + paired `magnitude` (Rician control) | Full FreeSurfer `aparc+aseg` in DWI space (113 unique labels per session, zero $b>0$ leakage) + 1.0 mm `T1w` | **Primary within-subject fixed-TE cohort** + **long-$\Delta$ arm** of cross-protocol test |
| **Connectome 2.0 (`C2 sub-01`)** | 1 subject (`sub-01`) with `T1w` + preprocessed DWI (`sub-02`, `sub-03` lack `T1w`/seg on disk) | `2.0 × 2.0 × 2.0` | $\delta=6\,\text{ms}$, $\Delta\in\{13, 30\}\,\text{ms}$, $\text{TE}=53\,\text{ms}$ | Exact matched 9 `A8` $b$-values: $\Delta 13\in\{1500..6000\}$; $\Delta 30\in\{2300..9850\}$ (+ low-$b$) | Upstream MGH MP-PCA Rician-corrected (`mag none`) | 1.0 mm `sub-01_T1w.nii.gz`, DWI-aligned `sub-01_T1w_in_dwi.nii.gz`, and 5-class `sub-01_tissue_seg.nii.gz` (CSF/cGM/sGM/supWM/deepWM) | **Short-$\Delta$ arm** of cross-protocol two-window test via **T1w-only multi-atlas SyN label fusion** |
| **WAND** | 2 subjects (`sub-00395`, `sub-01187`) | `2.0 × 2.0 × 2.0` | $\delta=7\,\text{ms}$, $\Delta\in\{18,30,42,55\}\,\text{ms}$, $\text{TE}=80\,\text{ms}$ | 8 shells ($2200\text{–}15500$) | `part-mag` | **None** (`T1w` and segmentations absent on disk) | **Excluded** from anatomical ROI ladder (cannot define non-circular anatomical ROIs) |

### Non-Circular Homologous ROI Mapping for `C2 sub-01`
Because `sub-01_tissue_seg.nii.gz` only separates 5 broad tissue classes (without separating cerebellum, brainstem, thalamus, striatum, hippocampus, or cortical subregions), we will transfer FreeSurfer `aparc+aseg` labels onto `C2 sub-01` using **strictly T1w-to-T1w multi-atlas registration (zero $b>0$ DWI data touched)**:
1. Register 5 CDMD 1.0 mm bias-corrected `T1w` atlases (`sub-001..005`) to `C2 sub-01` 1.0 mm `sub-01_T1w.nii.gz` via `dipy` Affine + Symmetric Diffeomorphic (SyN) registration (cross-correlation metric).
2. Warp each atlas's 1.0 mm `aparc+aseg` via nearest-neighbor interpolation and fuse by voxelwise majority vote.
3. Map the fused 1.0 mm label volume into `C2 sub-01` 2.0 mm DWI space using the exact `T1w -> b0` rigid+affine transform (matching `sub-01_T1w_in_dwi.nii.gz`), then apply a conservative **tissue-class consistency intersection** with `sub-01_tissue_seg.nii.gz` (excluding CSF label `1`; restricting cortical ROIs to cortical GM label `2`, WM ROIs to WM labels `4,5`, and cerebellar/subcortical GM to non-CSF tissue) plus ADC $\le 1.5\times 10^{-3}\,\text{mm}^2/\text{s}$ (matching CDMD `run_analysis.py`).
4. **Registration QC Gate:** Report Dice similarity between fused-atlas tissue classes and `sub-01_tissue_seg.nii.gz` (target Dice $\ge 0.75$ for WM and GM), voxel counts per ROI, and generate a visual multi-slice QA overlay (`figures/fig0_c2_atlas_fusion_qa.png`).

---

## 2. Locked 12-ROI Cytoarchitectonic Transect & Histological Rank

To respect **Guardrail 1 (Coherent-WM Trap)**—where isotropic-neurite `Neuropil_5D` (`ROT32`) produces poorly identified, upward-biased $\hat{\phi}_{\text{soma}} \approx 0.30\text{–}0.40 \pm 0.17$ in coherent myelinated WM—we preregister an **independent a priori histological soma-fraction rank** (`hist_rank`, 1 = lowest true $\phi_{\text{soma}}$ to 12 = highest true $\phi_{\text{soma}}$) and explicitly partition the ladder into:
- **Group A — Coherent WM / Tract-Dominated ROIs (Ranks 1–3, flagged for isotropic-WM trap):**
  1. `Brainstem` (FS `16`) — longitudinal myelinated tracts + scattered nuclei (true $\phi_{\text{soma}} \approx 0.03\text{–}0.08$)
  2. `Cerebellar_WM` (FS `7, 46`) — dense myelinated tracts ($\phi_{\text{soma}} \approx 0.02\text{–}0.06$)
  3. `Cerebral_WM` (FS `2, 41`, also evaluated as 1-vox eroded deep WM) — coherent myelinated axons ($\phi_{\text{soma}} \approx 0.02\text{–}0.06$)
- **Group B — Grey-Matter Cytoarchitectonic Ladder (Ranks 4–12, Primary Non-WM Test Domain):**
  4. `Thalamus` (FS `10, 49`) — heavily myelinated relay nucleus ($\phi_{\text{soma}} \approx 0.10\text{–}0.16$)
  5. `Putamen` (FS `12, 51`) — striatal GM with myelinated pencil fibers ($\phi_{\text{soma}} \approx 0.14\text{–}0.20$)
  6. `Hippocampus` (FS `17, 53`) — allocortex, pyramidal layer partial-volumed with alveus/fimbria/radiatum ($\phi_{\text{soma}} \approx 0.15\text{–}0.22$)
  7. `Caudate` (FS `11, 50`) — striatal GM, lower myelin than putamen ($\phi_{\text{soma}} \approx 0.16\text{–}0.22$; high CSF-boundary sensitivity—eroded check required)
  8. `Precentral_M1` (FS `1024, 2024`) — agranular motor neocortex, low neuron packing density, large neuropil fraction ($\phi_{\text{soma}} \approx 0.15\text{–}0.22$)
  9. `Cortical_GM_Mean` (FS `1000..1035, 2000..2035`) — whole-neocortex average ($\phi_{\text{soma}} \approx 0.18\text{–}0.25$)
  10. `Postcentral_S1` (FS `1022, 2022`) — granular primary somatosensory koniocortex ($\phi_{\text{soma}} \approx 0.20\text{–}0.28$)
  11. `Pericalcarine_V1` (FS `1021, 2021`) — striate koniocortex with dense layer IV granule/stellate cells ($\phi_{\text{soma}} \approx 0.24\text{–}0.32$ in pure cortex, partially attenuated by 2 mm ribbon PV)
  12. `Cerebellar_Cortex` (FS `8, 47`) — highest soma density in healthy human brain (granule cell layer contains ~80% of all brain neurons, $R_s \approx 3\text{–}4\,\mu\text{m}$, ~55–65% cell-body fraction within the granule layer)

### Spatial Erosion & Boundary Profiles (Partial-Volume Decomposition)
- **Erosion Sensitivity:** Evaluate `0-voxel` (full ROI), `1-voxel` eroded (`scipy.ndimage.binary_erosion` 6-connected), and `2-voxel` eroded (where $\ge 100$ voxels remain) masks for all large ROIs (`Cerebral_WM`, `Cerebellar_WM`, `Brainstem`, `Thalamus`, `Putamen`, `Caudate`, `Hippocampus`, `Cortical_GM_Mean`, `Cerebellar_Cortex`).
- **Continuous Distance-Transform Transect:** On `Cerebral_WM ↔ Cortical_GM ↔ CSF` and `Cerebellar_WM ↔ Cerebellar_Cortex ↔ CSF`, bin voxels by signed Euclidean distance (in voxels) from the WM–GM and GM–CSF interfaces, and compare directly against **synthetic linear-mixing null curves** $S_{\text{mix}}(f) = f\,\mathbf{S}_{\text{WM}} + (1-f)\,\mathbf{S}_{\text{GM}}$ and $(1-f_{\text{CSF}})\,\mathbf{S}_{\text{GM}} + f_{\text{CSF}}\,\exp(-b D_{\text{CSF}})$ ($D_{\text{CSF}} = 3.0\,\mu\text{m}^2/\text{ms}$) to ensure boundary mixing is never mistaken for a cytoarchitectonic $\phi_{\text{soma}}$ gradient.

---

## 3. Biophysical Estimate of Reachable Macro-Voxel $\phi_{\text{soma}}$ & Sobol Phase-Diagram Predictions

At **2.0 mm isotropic voxel resolution**, even the densest healthy human grey matter is partial-volumed with neuropil layers:
- In **neocortex**, EM reconstructions (Shapson-Coe et al. 2024; Braitenberg & Schüz) place neuronal + glial somas at $\sim 12\text{–}20\%$ of total tissue ($\sim 15\text{–}28\%$ of intracellular water), with V1 reaching $\sim 0.25\text{–}0.32$ before 2 mm WM/CSF partial voluming.
- In **cerebellar cortex**, the densely packed granule-cell layer ($\phi_{\text{soma}} \approx 0.55\text{–}0.65$, $R_s \approx 3\text{–}4\,\mu\text{m}$) is interdigitated at sub-millimeter scale ($\sim 0.5\text{–}1.5\,\text{mm}$ folia) with the neurite-dominated molecular layer ($\sim 45\text{–}50\%$ of cortical volume, parallel fibers + Purkinje dendrites) and Purkinje/folial WM (~10%). Volume averaging caps macro-voxel cerebellar cortex at **$\phi_{\text{soma}}^{\max} \approx 0.30\text{–}0.45$**, strictly below the $\phi_{\text{soma}} \ge 0.65\text{–}0.70$ solid-glioma invariance crossover.

### Exact Quantitative Predictions from `sobol_phase_diagram.csv` (Healthy-GM Filter & Full 1,024-Point Sobol)
Over the reachable healthy GM interval $\phi_{\text{soma}} \in [0.15, 0.45]$ (`B2_shared` / `a_fixed`, from `analysis/post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv`):

| Regime | $\phi_{\text{soma}}$ Span | Predicted `V_ratio` (MAP) | Predicted `post_V_ratio` (Bayes) | Predicted `CDMD→C2` $\Delta\chi^2_{\text{tr}}$ | Predicted Short-$\Delta$ Res ($\sigma_m$) |
|---|---|---|---|---|---|
| Mean neocortex (Healthy-GM Sobol) | `[0.15, 0.25)` | `0.455–0.577` | `0.481–0.582` | `27.7–32.5` | `+2.29 to +2.55` |
| Dense granular / Cerebellar macro-voxel (Healthy-GM Sobol) | `[0.30, 0.45)` | `0.730–0.822` | `0.739–0.809` | `14.2–20.7` | `+1.42 to +1.91` |
| **Predicted Healthy-GM Gradient ($\Delta$)** | **`+0.15 to +0.25`** | **`+0.15 to +0.25`** (overall Sobol: `+0.10 to +0.16`) | **`+0.16 to +0.23`** (overall Sobol: `+0.10 to +0.15`) | **`-35% to -50%`** | **`-0.5 to -0.9` $\sigma_m$** |
| Solid glioma core (unreachable in healthy 2 mm macro-voxels) | `[0.70, 0.90)` | `1.000–1.041` | `0.983–1.033` | `1.7–2.2` | `+0.02 to +0.54` |

**Key Pre-Registered Insight:** Even if healthy human anatomy spans $\phi_{\text{soma}} \in [0.15, 0.40]$, Voronoi MADI is predicted to remain **below full invariance** ($V_{\text{ratio}} < 0.85$) everywhere, but **should exhibit a positive monotonic slope** ($V_{\text{ratio}}$ rising by $\sim +0.10\text{ to }+0.22$ and $\Delta\chi^2_{\text{tr}}$ falling) from low-soma GM/neocortex to granule-dense cerebellar cortex—**provided** that macro-voxel $\phi_{\text{soma}}$ actually rises into $[0.30, 0.45]$ and is not masked by fiber orientation, myelin/T2 differences, or CSF/WM partial volume.

---

## 4. Primary Endpoints, Anti-Circularity Protocol & Confound Controls

### A. `Neuropil_5D` Readouts (Paired $2^{19}$ Bank `bank_paired_18_2p19.npz`, `fixed`, `free`, `B2_shared`, `B2_4block`)
- Per ROI (ROI-median signal + voxelwise summary where applicable): posterior mean, median, IQR, and posterior-to-prior SD contraction (`post_sd / prior_sd`, where `prior_sd = span / sqrt(12)`) for $v_i$, $\phi_{\text{soma}}$, $R_s$, $V_{\text{soma}}$, $\kappa_m$, $D_i$, and residence times $\tau_n, \tau_s, \tau_i$.
- Within-dataset $\Delta$-split drift: `D49 - D19` on CDMD (`n=14` `part-real`), `D30 - D13` on `C2 sub-01`.

### B. `Voronoi_MADI` Invariance & Transfer Readouts (`lib_d8_D19-49_allb_rhoV2x.npz`, `lib_d6_D13-30_allb_rhoV2x.npz`)
1. **Cross-Protocol Two-Window Test (`CDMD` $n=14$ `part-real` vs. `C2 sub-01`):**
   - `V_ratio` (MAP & posterior `post_V_ratio` = $V_{\text{C2}}/V_{\text{CDMD}}$), `kio_CDMD`, `kio_C2`, bidirectional frozen transfer excess $\Delta\chi^2_{\text{tr}}$ (`CDMD→C2` and `C2→CDMD`), and short-$\Delta$ residual ($\sigma_m$), across all 4 modes: `a_fixed`, `B2_shared`, `B2_4block`, `a_profiled` (+ `--include-free-water` mass check).
   - Direct overlay on the 1,024-point `sobol_phase_diagram.csv` curve.
2. **Within-CDMD Fixed-TE ($\text{TE}=77\,\text{ms}$, $n=14$ `part-real` + $n=7$ rescans) Multi-$\Delta$ Tests:**
   - `P1.2` effective-volume scaling exponent $\hat{\beta}$ ($V_{49}/V_{19} = (46.333/16.333)^\beta$) per ROI and subject.
   - Model-free high-$b$ time-dependence ratio $S(\Delta_{49}, b=4250) / S_{\text{interp}}(\Delta_{19}, b=4250)$ (log-PCHIP interpolated between $\Delta_{19}$ shells $3450$ and $4750$).
   - Joint-minus-separate $\Delta\chi^2_{A8 - (D19+D49)}$ for `Voronoi_MADI` vs. `Neuropil_5D`.

### C. Mandatory Anti-Circularity Protocol (Guardrail 2)
1. **Primary Hypothesis Test (Zero Shared Noise):** Spearman rank correlation $\rho_S$ (with exact permutation $p$-value) across the **9 GM ROIs (Group B, Ranks 4–12)** between independent a priori `hist_rank` and:
   - (H1) `Neuropil_5D` $\hat{\phi}_{\text{soma}}$ (testing whether `Neuropil_5D` recovers a histologically grounded GM gradient),
   - (H2) Cross-protocol `Voronoi_MADI` `post_V_ratio` (`B2_shared` primary; `a_fixed`, `B2_4block`, `a_profiled` sensitivity) and `CDMD→C2` $\Delta\chi^2_{\text{tr}}$,
   - (H3) Within-CDMD fixed-TE $\hat{\beta}$ and `Voronoi_MADI` $\Delta\chi^2_{A8-(D19+D49)}$.
2. **Cross-Session & Split-Half Pairing (Breaking Voxel/ROI Noise Coupling):**
   - Correlate `Neuropil_5D` $\hat{\phi}_{\text{soma}}$ estimated on CDMD `ses-01` (`sub-001..007`) against `Voronoi_MADI` metrics estimated on independent rescan `ses-02` (`sub-001..007`), and vice versa.
   - Correlate `Neuropil_5D` $\hat{\phi}_{\text{soma}}$ from `sub-001..007` against `Voronoi_MADI` metrics from independent subjects `sub-008..014` (and against `C2 sub-01`, which is already an independent scanner/subject).
3. **Synthetic Fixed-$\phi_{\text{soma}}$ Noise Null Check:**
   - Generate $M = 200$ noisy 18-shell draws ($\sigma = \sigma_m = 0.010934$ and ROI-level $\sigma = 0.002$) around a single fixed cortical substrate (`cortical_GM`, $\phi_{\text{soma}} = 0.25$) and fit both `Neuropil_5D` and `Voronoi_MADI` to measure the spurious shared-noise correlation $r_{\text{null}}(\hat{\phi}_{\text{soma}}, V_{\text{ratio}})$ when the same noisy draw is used vs. independent draws.

### D. Confound & Artifact Controls
1. **CSF / Partial-Volume Control:** 0-, 1-, and 2-voxel eroded ROIs; `Voronoi_MADI` `--include-free-water` posterior mass; low-$b$ log-linear $\text{ADC}_{b\le 1500}$; synthetic WM+GM and GM+CSF linear-mixing curves.
2. **SNR / Rician Control:** Compare CDMD paired `part-real` vs. raw `magnitude` and Rician-debiased `magnitude` (2nd-moment debiasing $\sqrt{\max(\langle M^2\rangle - 2\hat{\sigma}^2, 0)}$ using `desc-b0sd_dwi.nii.gz` / `desc-mppcasigma_dwi.nii.gz`) across all 14 paired subjects; report ROI $\hat{\sigma}_{b0}$ and $\text{SNR}_{b0}$.
3. **TE / $b_0$ Amplitude Scaling Control:** Report all cross-window metrics identically under `a_fixed`, `B2_shared`, `B2_4block`, and `a_profiled`.

---

## 5. Candid Decision Criteria (No Overclaiming)
- **Positive Gradient Supported:** Across the 9 GM ROIs (Group B, eroded 1-vox where available, non-circular `hist_rank` and split-session $\hat{\phi}_{\text{soma}}$), `Neuropil_5D` $\hat{\phi}_{\text{soma}}$ shows a reproducible positive gradient ($\rho_S \ge 0.60$, $p < 0.05$, test–retest ICC $\ge 0.60$), **AND** `Voronoi_MADI` `post_V_ratio` increases monotonically toward 1.0 ($\rho_S \ge 0.60$, $\Delta V_{\text{ratio}} \ge +0.08$ matching the Sobol phase-diagram band) **after** surviving 1-voxel erosion, free-water control, and Rician/SNR checks.
- **Null / Partial-Volume-Capped Result:** If healthy macro-voxel GM $\hat{\phi}_{\text{soma}}$ spans $< 0.10$ (or is dominated by $R_s$ / myelin / CSF partial volume rather than $\phi_{\text{soma}}$) or if `Voronoi_MADI` $V_{\text{ratio}}$ remains flat/non-monotonic across GM ROIs, we will report that honestly as direct empirical evidence that 2.0 mm healthy human anatomy sits too deep inside the neurite-dominated plateau ($\phi_{\text{soma}} < 0.45$) to traverse the $\phi_{\text{soma}} \approx 0.65\text{–}0.70$ phase boundary—sharpening the quantitative case for prospective sub-millimeter / glioma acquisitions.
