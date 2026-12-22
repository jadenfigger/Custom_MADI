# Search log: physical validation and dataset discovery for diffusion-MRI exchange

**16 December 2026 · Literature pipeline Mode B, extended (user-authorised) · Research advice only**

No decision-record change, experiment, simulation, model fit or data download follows from this search. Downloaded papers and the literature corpus stay local and untracked.

## 1. Question and stopping rule

> Can diffusion MRI distinguish a change in transmembrane water transport from changes in tissue geometry, composition, restriction, relaxation, diffusivity and other sources of time-dependent diffusion when physical properties are independently characterized?

A **decision-changing finding** would be one of:

- an existing dataset with MRI or NMR exchange signals and an independent physical reference for the same specimen, usable computationally;
- a publication showing the question is already answered;
- evidence that a different physical target is more defensible.

Context read before designing the search:

- `research_decision_record.md`, read-only;
- `docs/MADI_findings_index.md`, including entry 084, the December 4 dataset scout;
- the campaign synthesis;
- `docs/literature/INDEX.md`;
- the existing records for Williamson 2023/2025, Ravin 2026, Kiselev & Li 2026, Jelescu & Budde 2017 and Schlegel 2026;
- `analysis/neuropil_waveform_pilot/dataset_scout/DATASET_RANKING_REPORT.md`.

## 2. Agent assignments

**Model disclosure.** The six search agents ran on **Sonnet** as requested. Seven additional distillation agents ran on the session's default model (Opus) because the workflow reserves record writing for full-strength models; that part of the work was not requested by name. The lead wrote every catalog, index, guide and deliverable edit. Agents wrote only their own report or record files.

| Agent | Domain | Report | Searches / fetches (self-reported) |
|---|---|---|---|
| 1 | Direct physical validation of MRI exchange | [agent1_direct_validation.md](agent_reports/agent1_direct_validation.md) | ~25 / ~25 |
| 2 | Physical phantoms and controlled systems | [agent2_phantoms.md](agent_reports/agent2_phantoms.md) | ~25 / ~30 |
| 3 | Non-MRI water-transport measurements | [agent3_transport_measurements.md](agent_reports/agent3_transport_measurements.md) | ~45 / ~25 |
| 4 | Dataset-first repository search | [agent4_public_datasets.md](agent_reports/agent4_public_datasets.md) | ~30 / ~25 |
| 5 | Biological perturbations | [agent5_perturbations.md](agent_reports/agent5_perturbations.md) | ~20 / ~25 |
| 6 | Unconventional and adversarial | [agent6_adversarial.md](agent_reports/agent6_adversarial.md) | ~35 / ~25 |

All six received the same [shared brief](agent_reports/_SHARED_BRIEF.md). It contained the context, central question, evidence rules, tiers and restrictions, and did not name a preferred paper, laboratory or conclusion. The agents searched independently and never saw each other's lists.

One lead intervention shaped coverage. After Agent 4 started, the lead told it that the December 4 scout had already verified the human encoding datasets: CDMD, DiB 2019, WAND, Connectome 2.0, ds008771, Hao, BigMac, DRCMR vervet FEXI, Lampinen FEXI and Chakwizira FWF. The lead asked it to spend its budget on datasets with an **independent physical reference**. Those human datasets add more MRI of unknown tissue, and the earlier ranking still stands.

## 3. Sources and queries

Query families, grouped and deduplicated. Each agent's report lists its own queries.

- **Exchange methods and validation.**
  - FEXI, FEXSY and AXR on yeast.
  - DEXSY, REXSY and relaxation-exchange.
  - Kärger versus bi-exponential models.
  - Constant-gradient versus FEXI comparisons.
  - CARS versus diffusion MRI.
  - Shutter-speed, contrast-agent and DCE τ_i (Springer, Quirk, Buckley, Kiser).
  - INDIANA.
  - "What does FEXI measure."
  - Ludwig AXR applicability.
  - DEXSY localization (Cai, Williamson, Basser).
- **Physical systems.**
  - Permeable hollow fibres.
  - Co-electrospun fibres and microspheres.
  - Yeast, including Pichia aquaporin strains.
  - Xenopus oocytes.
  - Erythrocytes and ghosts.
  - Saponin- and ethanol-permeabilised cells.
  - Vesicle and liposome phantoms (Swanson, Malyarenko, Chenevert).
  - Tunable permeable-film phantoms (Papaioannou, Novikov, Fieremans).
  - Double emulsions.
  - Plant tissue (Snaar, Van As).
  - Packed beads and sandstone.
- **Non-MRI references.**
  - Mn-doping NMR (Conlon–Outhred).
  - THO and D2O tracer efflux.
  - Stopped-flow and calcein P_f.
  - CARS and SRS D2O imaging.
  - Single-file P_f/P_d theory.
  - Unstirred layers.
  - TMA+ iontophoresis (α, λ).
  - EM extracellular-space and fixation artefacts (Kinney, Korogod, Pallotto).
  - SUSHI and shadow imaging.
  - H01 and MICrONS.
  - ASL and qBOLD exchange.
- **Perturbations.**
  - AQP4 knockout: DWI, ASL, TMA, glymphatic.
  - TGN-020, HgCl2, NiCl2 and pCMBS.
  - Ouabain, OGD, KCl, sucrose and mannitol, NaCl substitution.
  - Temperature and Arrhenius analysis.
  - Fixed versus live tissue.
- **Repositories.**
  - OpenNeuro, DANDI, Zenodo, Figshare, Dryad, OSF, Mendeley Data, NITRC.
  - GitHub, MEMENTO, Leeds, UEF eRepo, NYU data catalog, Fairdata/Etsin, DRCMR.
- **Theory.**
  - Exchange versus structural disorder (Lee, Novikov, Fieremans).
  - Random permeable barriers and structural universality.
  - Herberthson/Özarslan semipermeable disorder.
  - Chakwizira variable-t_m CTI.
  - Moutal–Grebenkov.
  - Kärger–Ruthven zeolite PFG versus microimaging.

## 4. Lead verification (independent of the agents)

| Action | Result |
|---|---|
| Europe PMC and OpenAlex metadata for 30+ candidate DOIs/PMCIDs | DOIs, PMIDs and open-access status confirmed for every registered paper. Europe PMC REST returned HTTP 503 intermittently, so OpenAlex was used as fallback. |
| OpenAlex discovery queries | Found three items the agents missed or mis-attributed: **Shinotsuka et al. 2023** (SRS D2O imaging of brain water; Agent 3 had reported "no SRS H2O/D2O measurement"); **Scher, Reuveni & Cohen 2026 NMR Biomed** (yeast-to-optic-nerve diffusion-exchange comparison); and the journal version of the Williamson multisite paper (*Magn Reson Lett* 2025; an agent had listed it only as a bioRxiv preprint). Agent 1 attributed bioRxiv 2025.06.01.657299 to Williamson; OpenAlex links that DOI to Scher et al. The Scher distillation agent checked this against the full text. |
| Obata 2018 full text read by the lead | The "inconsistent MRI values" flagged by four agents are **two different quantities**. The Results report the composite τ_MRI = F_ex·t_in (55.1 and 39.2 ms). Table 1 reports the intracellular lifetime t_in (89.5 and 61.1 ms), which the Discussion restates slightly differently as 88.9 and 62.7 ms. The like-for-like comparison with the CARS single-cell time is t_in against τ_CARS: **89.5 vs 152 ms** (no AQP4) and **61.1 vs 87.7 ms** (AQP4). |
| GitHub API listings (file names and sizes; no data downloaded) | WaterExchangeMeasuresActiveTransport: 10 .mat files, 5.1 MB total, MIT. diffusion_exchange_rate: one 1.45 MB ZIP, MIT. MultisiteExchange: code only, MIT. MATI: application installer only; the example data are in a separate v1.0 release asset (`Examples.zip`), size unverified. |
| Mendeley Data public API, dataset rv3jmhb7wz v1 | Metadata verified: title, CC BY 4.0, published 2025-04-14, contributor N. Williamson. The root-folder listing API returned an empty list, so file names and sizes are **unverified**. |
| Built-in browser, Wiley PDF for Quirk 2003 | Cloudflare bot-verification page (HTTP 403). Not bypassed. The browser route was abandoned; all gated papers are on the upload list. |

## 5. Literature acquisition

All candidates were deduplicated against `docs/literature/catalog.json` (52 records before this search). Twenty-one new papers were registered under cluster `I_Physical_Validation_of_Exchange` and fetched with `scripts/lit_fetch.py`.

| Outcome | Papers |
|---|---|
| Fetched, certified complete, distilled (13) | obata_2018, schillmaier_2023, eriksson_2017, tian_2017, scher_2026, shinotsuka_2023, yang_2017, urushihata_2021, li_2023, mougel_2024, jiang_2022, fieremans_2010, williamson_2025_multisite |
| Fetched but failed the completeness check (1) | papaioannou_2017: the PMC manuscript lacks the discussion section or supplement |
| Script refused or source gated (7) | thelwall_2002, ludwig_2021, zhang_2011, quirk_2003, ibata_2011, yao_2008, sehy_2002 |

The eight papers without certified text are listed for manual upload in `docs/literature/MISSING_PAPERS_UPLOAD_GUIDE.md` (Group 5). Several are free to read in a browser, but the script cannot retrieve them through open-access APIs.

## 6. Citation chains followed

- **Obata 2018** → **Ibata 2011** (the CARS method and AQP4 HeLa P_d) → **Potma 2001** (CARS P_d and slow near-membrane layer). Forward: **Urushihata 2021**, same group, in vivo AQP4-KO DWI; and Imaizumi 2022 (lead only).
- **Williamson 2019** → 2020 → 2023 → 2025 bioRxiv → Ravin 2025/2026 → Williamson 2025 multisite. One group's sequence that reverses its own mechanistic reading of the ouabain effect.
- **Tian 2017** → Li 2017 → **Jiang 2022**: the same saponin cell data reused in three papers.
- **Eriksson 2017**, **Schillmaier 2023**, Moutal 2019 and Breen-Norris 2020: Lund/TUM/UCL yeast work, with no independent permeability in any of them.
- **AQP4 knockout:** Yao 2008 (TMA), Gomolka 2023 (TMA, glymphatic), Ohene 2019 (ASL), Urushihata 2021 (DWI), Solenov 2004 (astrocyte P_f).
- **Theory:** Fieremans 2010 → Ludwig 2021 → Khateri 2022 → Kiselev & Li 2026 → Cai, Williamson & Basser 2026.

## 7. Limitations: absence of evidence versus limits of search

1. **Shared search budget.** All six agents reported that one 200-call web-search budget ran out mid-task. Each agent did roughly 20–45 searches.
2. **Topics not searched.** Listed in each agent report's Section 1. The most consequential:
   - Lasič 2011 and Åslund 2009 full texts;
   - Bai 2020 DEXSY;
   - Nilsson 2013 temperature FEXI;
   - Badaut AQP4/ADC;
   - Olesen and Shemesh fixation work;
   - Springer laboratory hydroxyurea and glioma work;
   - digital holographic microscopy of neuronal water flux (Marquet, Jourdain);
   - shadow-imaging in vivo α;
   - sintered glass and Vycor permeability;
   - reverse-osmosis membrane permeance;
   - geophysical exchange.
3. **Blocked sources.** Nature, Springer, eLife and PubMed pages hit cookie walls. bioRxiv returned HTTP 429. Wiley PDFs and the APS PRL were refused. Fairdata pages did not render. Most ISMRM PDF abstracts were unreadable. Repository-native search boxes (OpenNeuro, DANDI, NITRC, OSF) were not used.
4. **How the agents read pages.** Their fetch tool returns a model summary, not verbatim text. Numbers the agents marked VERIFIED-FULLTEXT were rechecked only where the lead or a distillation agent read the certified extract.
5. **Consequence.** A negative statement in the deliverables ("no dataset found") means **none found within this search**, not that none exists. The strongest negatives are the ones several independent agents reached by different routes: no public dataset pairs MRI exchange with an independent permeability measurement on the same specimen.
