# Search Progress & Coverage-Gap Assessment

**Campaign:** Custom_MADI — Deep Literature Investigation (Physical Validation & Observability of Microscopic Water Transport)  
**Date:** 16 December 2026  
**Environment Note:** This investigation operated in a standalone sandbox containing `2026-12-16_PI_BRIEFING.md`, `exchange_identifiability_synthesis.md`, and `task.txt`. Local repository indexes (`docs/literature/master_distilled.md`, `DATASET_INVENTORY.md`, `SEARCH_LOG.md`) and institutional VPN full-text downloads were not mounted; baseline deduplication was anchored to all citations and summaries recorded in the two uploaded project briefings.

---

## 1. Stage A — Coverage-Gap Assessment of the Prior Search

Reviewing the baseline citations in `2026-12-16_PI_BRIEFING.md` and `exchange_identifiability_synthesis.md` revealed six concrete structural blind spots:

1. **Over-concentration on the Basser/Williamson static-gradient DEXSY corpus and recent dMRI gray-matter models:** The prior search leaned heavily on Williamson et al. (2019–2025), Cai et al. (2024), Kiselev & Li (2026), Schillmaier et al. (2023), Eriksson et al. (2017), and Mezzano et al. (2025). It missed **2025–2026 breakthroughs** from the same and neighboring communities—most critically **Cai, Williamson & Basser (March 2026, `arXiv:2603.27907`)** on localization-driven apparent exchange in a single impermeable slab, **Şimşek/Chakwizira/Palombo/Nilsson (2025–2026)** on dendritic-spine geometric exchange, and **Jensen (2024–2025)** on multi-compartment Kärger lower bounds.
2. **Neglect of the historical erythrocyte triple-validation literature (1972–1989):** The prior search treated independent water-turnover calibration as largely unbuilt, overlooking the classic human erythrocyte literature where continuous-flow tritiated water ($P_d$, Brahm 1982), extracellular $\text{Mn}^{2+}$ $T_2$ NMR (Conlon & Outhred 1972, 1978), and PFG NMR (Andrasko 1976) were directly cross-calibrated on the same cell type with pCMBS channel inhibition.
3. **Under-exploitation of mathematical partial-identification and boundary-operator theory:** Prior work focused on linear mixture bounds and Fisher information, missing **Jensen's (2024–2025)** model-free kurtosis lower bound, **Grebenkov's (2020, 2025)** boundary local time encounter-based formalism, **Mitra–Sen–Moutal** short-time $O(\sqrt{t})$ vs. $O(t)$ separation of $S/V$ from $\kappa$, **Novikov–Fieremans RPBM**, **Ning/Chakwizira** restriction-exchange waveform space $(V_\omega, \Gamma)$, and **Istratov–Vyvenko / Bertero** Laplace resolution limits.
4. **Missing cross-disciplinary porous-media and membrane-biophysics transfer:** Zeolite surface-barrier vs. internal-diffusion separation (Kärger, Valiullin, Heinke—pairing PFG NMR with interference microscopy), porous-media REXSY (Washburn & Callaghan 2006), track-etched polycarbonate permeable-barrier phantoms (Fieremans & Lee 2018), and stopped-flow unstirred-layer / vesicle-rupture biophysics (Horner & Pohl; Gabba et al. 2021) were absent.
5. **Unexamined implications of the 2025 Active Water Cycling reversal:** Williamson et al. (2025, `PMC12154793`) was cited only briefly as a multi-site model, missing its decisive experimental lesson: osmolyte rescue overturned the authors' own 2023 *PNAS Nexus* claim of active water cycling under ouabain.
6. **Public structural and paired EM+dMRI datasets omitted:** Open 3D nanoscale EM resources (**H01 human temporal cortex**, Shapson-Coe et al. 2024; **Abdollahzadeh/Sierra paired rat dMRI + 3D SBEM** on Etsin Fairdata) and open simulation/analysis suites (`dendriticSpines_exchange`, `graymatter_swissknife`, `NEXI_SANDIX_uGUIDE`, `NYU-DiffusionMRI/RPBM`) were not inventoried.

---

## 2. Domain-by-Domain Search Yield & Saturation

| Domain | Distinct Queries | Unique Records Logged | Previously Known | Genuinely New | Promoted to Deep Review | Materially New Insights | Saturation Status |
|---|---:|---:|---:|---:|---:|---|---|
| **D1. Direct water transport ($P_d, P_f$, tracer, CARS, USL)** | 6 | 7 | 1 (Obata 2018) | 6 | 5 | Erythrocyte THO vs. $\text{Mn}^{2+}$ vs. PFG triple-benchmark; CARS MDCK cyst repeatability; stopped-flow rupture/USL artifacts. | Saturated for strategic choice |
| **D2. Non-conventional MR & multi-modality comparisons** | 7 | 12 | 5 | 7 | 7 | **Cai 2026** localization artifact in DEXSY; **Zhang 2023** FEXI vs. DKI($t$) cortical divergence; **Tian 2017** FEXI vs. CG bias; **Chakwizira 2023** FWF $(V_\omega,\Gamma)$ space; **Uhl 2024** Rician dot mimic; **Powell 2023** crusher-gradient bias. | Saturated |
| **D3. Controlled physical systems & phantoms** | 5 | 5 | 2 | 3 | 3 | **Miller 2023** AQP1-IRES-GFP 5-cell-line reporter; **Fieremans & Lee 2018** track-etched polycarbonate stack phantom; **Armstrong 2021** yeast thesis. | Moderate (polycarbonate stack primary ref queued in `ACCESS_NEEDED.md`) |
| **D4. Cellular & tissue perturbations** | 4 | 4 | 1 (Williamson 2025) | 3 | 3 | **Williamson 2023 → 2025** ouabain/osmolyte reversal; **Scher 2026** fixation shift in optic nerve; **Bai 2019/2025** shutter-speed AQP4 KO. | Saturated |
| **D5. Independent structural measurements (3D EM + dMRI)** | 4 | 3 | 0 | 3 | 3 | **Abdollahzadeh 2024** public rat dMRI + 3D SBEM; **Shapson-Coe 2024** H01 human cortex 3D EM; **Winters 2018** muscle RPBM vs. histology $P/A$. | Saturated |
| **D6. Transport physics beyond biomedical imaging** | 4 | 4 | 0 | 4 | 3 | **Heinke/Kärger/Valiullin 2007/2011** zeolite IFM + PFG NMR surface-barrier paradigm; **Washburn & Callaghan 2006** REXSY; **Sen 2003** porous-media short-time expansion. | Saturated |
| **D7. Mathematical observability & identifiability** | 8 | 11 | 1 (Kiselev 2026) | 10 | 9 | **Jensen 2024/2025** $N$-compartment kurtosis lower bound; **Şimşek/Chakwizira 2025/2026** dendritic-spine non-identifiability; **Grebenkov 2020/2025** boundary local time; **Istratov & Vyvenko 1999** Laplace resolution limit; **Fieremans 2010** barrier-limited regime; **Jallais 2026** uGUIDE degeneracies. | Saturated |
| **D8. Public datasets & repositories** | 6 | 8 datasets | 2 (CDMD, Williamson .mat) | 6 | 6 | Etsin Fairdata rat dMRI+3D EM; H01 human cortex EM; `dendriticSpines_exchange`; `NEXI_SANDIX_uGUIDE`; `graymatter_swissknife`; `RPBM`. | Saturated for open repositories |

---

## 3. Access Limitations & Unresolved High-Priority Leads

- **Policy/Paywall Constraints:** Direct browsing of `pmc.ncbi.nlm.nih.gov` was blocked by environment policy, and paywalled publisher PDFs (e.g., Sen 2003 *J. Chem. Phys.*, Fieremans 2010 *NMR Biomed.*, Tian 2017 *MRM*, Istratov & Vyvenko 1999 *Rev. Sci. Instrum.*, Conlon & Outhred 1972/1978, Andrasko 1976, Heinke et al. 2007 *PRL*) could not be downloaded in full; all claims in this investigation are strictly grounded in retrieved open-access excerpts, arXiv HTML/PDF snippets, and PubMed/PMC text segments.
- **Unverified External Binaries:** `elife-51101-fig3-data1-v2.mat` (Williamson 2019) and the experimental supplement of Scher et al. (2026, `10.1002/nbm.70224`) remain uninspected at the file-binary level.
- **Queued for Manual Retrieval:** See `ACCESS_NEEDED.md` for the prioritized list of 8 papers/supplements worth obtaining through institutional ASU access.
