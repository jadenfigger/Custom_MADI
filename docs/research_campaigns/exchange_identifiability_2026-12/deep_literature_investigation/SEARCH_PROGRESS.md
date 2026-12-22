# Search progress: deep literature investigation

**16 December 2026 · single agent (Opus 5.5) · research advice only · resume from this file after any interruption**

The registry is [SEARCH_LEDGER.csv](SEARCH_LEDGER.csv): 147 rows. 106 are seeded from the local catalogue and from DOIs cited by the previous search. 41 come from this investigation: 37 new to the project, 3 named before only as unsearched leads, and 1 (Thelwall 2002) already known. Scratch tools (not deliverables) lived in the session scratchpad: `q.py` (PubMed/Crossref), `oas.py`/`oa.py` (OpenAlex), `zen.py` (Zenodo/Figshare), `add.py` (ledger append).

## 1. Coverage-gap assessment (written before expanding the search)

The previous six-agent search (see `../physical_validation_search/SEARCH_LOG.md`) was thorough on **modern diffusion-MRI exchange methods**: FEXI/FEXSY/DEXSY, NEXI/SMEX, yeast, CHO/CARS, AQP4 knockouts, the Williamson/Basser spinal-cord series and modern brain references. Its gaps, by its own account and by inspection:

| Gap | Evidence of gap | Priority given |
|---|---|---|
| **Pre-2000 cell-suspension NMR**, especially erythrocytes | Red cells appear only through a 2023 review and Pirkle 1979. Latour 1994, Kuchel q-space, Andrasko 1976 and Colton-null cells are absent | High: the oldest system with independently adjustable knobs |
| **Short-time asymptotic theory with permeability** | Mitra 1992/93 and Latour 1993 are in the corpus, but no source gives the permeability term or says which encodings can see it | High: bears directly on separating permeability from area |
| **Mathematical identifiability outside MRI** | Agent 6 found "no non-identifiability theorem" but searched only MRI and porous-media terms | High |
| **Physics analogues** (zeolite surface barriers, porous-media coupling, reliability and demography) | Zeolites were touched once; the rest not at all | Medium–high |
| **Engineered-permeability cell lines** (Mukherjee/Shapiro AQP1 reporters) | Listed as "not searched (budget)" | Medium–high |
| **Fixation effects on membrane transport** | Scher 2026 only | Medium: the PI briefing's primary action uses fixed tissue |
| Optical volume methods (digital holographic and quantitative phase microscopy) | Listed as an open lead | Medium |
| Repository-native dataset search | The search tool was snippet-only | Low expected yield, but cheap to check |

Overused terms were "FEXI", "apparent exchange rate", "NEXI" and "aquaporin-4 knockout", so terminology shifted to "red cell", "pulsed field gradient", "diffusional permeability", "aggregated Markov", "heat content", "surface barrier" and "frailty".

## 2. Domains, queries and yield

About 60 logged API queries (PubMed E-utilities, Crossref, OpenAlex with a shared free budget, Zenodo, Figshare) plus about 25 OpenAlex abstract lookups and 8 full-text retrievals. No web-search tool or subagent was used.

| Domain | Distinct queries | Unique records screened | Already known | New primary experiments | New datasets | Promoted | Materially new insight | Saturation |
|---|---|---|---|---|---|---|---|---|
| 1 / 3 Direct transport and controlled systems (red cells, oocytes, glia, capsules) | ~14 + one citation-forward sweep of Latour 1994 (81 citing works on permeability) | ~110 | ~8 | 9 (Latour 1994, Kuchel 1997, Torres 1998, Andrasko 1976, Mathai 1996, Anderson 2000, Pfeuffer 1998 ×2, Qiao 2005) | 0 public | 4 | Yes: red cells are an existing "independent-knobs" platform | Red cells not saturated (full texts missing); oocytes and glia saturated |
| 2 MR techniques outside conventional diffusion MRI | ~6 | ~40 | ~5 | 2 (Stanisz 1998 and Li 1998: joint gadolinium–T2–diffusion on the same blood) | 0 | 0 | Minor | Saturated for same-specimen comparisons |
| 4 Perturbations, fixation | ~5 | ~25 | ~4 | 1 (Shepherd 2009) | 0 | 1 | Yes: fixation raises the fitted exchange rate by 239% | Partial |
| 5 Structural and optical volume | ~5 | ~25 | ~3 | 4 (Boss 2013, Jourdain 2011, Llinares 2020, Murphy 2017) | 0 | 0 | Minor (geometry references for cultured cells) | Partial |
| Engineered permeability lines | ~2 | ~12 | 0 | 4 (Mukherjee 2016, Chacko 2024, Miller 2024, Huang 2024) | 0 public | 1 | Yes: graded permeability and known mixtures | Saturated at abstract level |
| 6 Physics analogues | ~6 | ~35 | 0 | 2 (Tzoulaki 2009, Hibbe 2011) | 0 | 1 | Yes: spatially resolved profiles needed for surface barriers | Partial: petroleum coupling not reached |
| 7 Mathematics | ~10 | ~45 | ~2 | n/a | n/a | 6 | Yes: four transferable results (see NEW_EVIDENCE) | Partial |
| Dataset-first repository search | 6 (Zenodo/Figshare) + 1 manifest | ~60 | ~2 | 0 | 0 | 0 | None | Saturated: generic repository search is uninformative here |

## 3. Citation chains followed

- **Latour 1994 (packed red cells)**: forward citations filtered for erythrocyte or permeability. This found Sen 2003 (exact short-time asymptotics), Laun 2017, Stanisz and Li 1998, Anderson 2000, Thelwall 2002, Regan 2003, Grebenkov 2014 I/II, Kay & Giuggioli 2022 and Avilova 2018 (known).
- **Red-cell q-space (Kuchel group)**: Kuchel 1997 → Torres 1998 (EM correlation) → Regan 2002/2003 (simulation) → Larkin 2009/2013 and Pages 2008/2010 (shape kinetics).
- **Red-cell diffusional permeability**: Andrasko 1976 (pulsed-gradient NMR), Benga's series of species comparisons (Mn-doping NMR, 1989–2010) and Mathai 1996 (Colton-null cells, Pd by NMR, Pf by light scattering).
- **AQP1 reporter line**: Mukherjee 2016 → Chacko 2024, Miller 2024 and Huang 2024 → Chacko 2026 (MAPPER protocol).
- **Ion-channel identifiability**: Fredkin & Rice 1986 → Kienker 1989 → Rydén 1996 → Larget 1998 → Wagner & Timmer 2000 → Bruno 2005.
- **Heterogeneity and selection**: Proschan 1963 → Vaupel 1979 → Vaupel & Yashin 1985.
- **Surface barriers**: Heinke 2007 → Tzoulaki 2009 → Hibbe 2011.

## 4. Access limitations

- **PMC PDFs** return a JavaScript "Preparing to download" bot interstitial. It was not bypassed. Europe PMC full-text XML works for open-access articles but returned HTTP 500 for older scanned items (Latour 1994).
- **APS PDFs** (Kay & Giuggioli) returned an HTML page instead of a PDF.
- **OpenAlex** runs on a shared, unauthenticated daily budget. No API key was requested, because that would send the user's email address.
- **Obtained and stored** in `docs/papers/uploads/` (gitignored, local only): `laun_2017_ogse_t_term_blind.pdf`, `blumich_2023_rexsy_asymmetry.pdf`, `gilkey_kirsten_2003_heat_content_transmittal.pdf` and `mukherjee_2016_aqp1_reporter_dwi.xml` (JATS, CC BY). None is registered in `catalog.json`. Registration and distillation belong to a later literature-pipeline Mode A run.
- **Evaluated from abstracts only:** Latour 1994, Sen 2003, Kuchel 1997, Thelwall 2002, Shepherd 2009, Kienker 1989, Bruno 2005, Stanisz and Li 1998, Anderson 2000, Pfeuffer 1998, Tzoulaki 2009. See [ACCESS_NEEDED.md](ACCESS_NEEDED.md).

## 5. High-priority unresolved leads

1. Latour 1994 full text. Which knobs were actually varied, the Δ range, and the effective-medium permeability against the isolated-cell reference.
2. Sen 2003 full text. The exact coefficient of the permeability term and the erythrocyte data used.
3. Anand & Hirasaki (2007, *Petrophysics*) diffusional coupling between micro- and macroporosity. Not retrieved; a direct analogue of apparent multiplicity in relaxation.
4. Mukherjee laboratory dose-response and mixture data (on request).
5. Grebenkov 2014 II, the localization regime. Whether a static 15 T/m gradient places the Williamson data in that regime.
6. A modern red-cell short-time PGSE dataset with a Mn-doping reference on the same blood. Searched and not found.

## 6. Stopping judgement

Further generic searching is unlikely to change the recommendation. The marginal-value searches left are full-text reads of the leads above, not new queries.

## 7. Second pass (16 December 2026, PI-supplied full texts)

The PI dropped 10 PDFs into this folder. They were moved to `docs/papers/uploads/<paper_id>.pdf` (gitignored) so that copyrighted text is not committed from a tracked folder. They are not registered in `catalog.json`. Text was extracted with PyMuPDF and searched by section; no paper was distilled into the literature-record format.

| Paper | Outcome |
|---|---|
| Latour 1994 | Downgraded. n = 1 per condition; same-membrane κ differs 1.75× with an assumed φ; √t regime not reached; literature reference only |
| Thelwall 2002 | Upgraded. Table 1 packing series: one-way T_e stable (±7%) under biexponential analysis, method-dependent (about 2×) in absolute value |
| Kuchel 1997 | Qualitative. q-space size is permeability-dependent; pCMBS effect size varies by preparation |
| Shepherd 2009 | Formaldehyde 61 → 18 ms; glutaraldehyde not significant; fixative identity matters |
| Sen 2004 tutorial | 2003 formula restated but garbled in extraction; deducibility claim rests on studies that did not fit the t-term |
| Grebenkov 2014 I and II | Localization regime: biological permeability is a sub-percent effect at 15 T/m (calculation) |
| Kienker 1989, Bruno 2005 | Parameter bounds verified; single-molecule data, so ensemble MR is worse |
| Anand & Hirasaki 2007 | Apparent multiplicity flips with the probe fluid at fixed geometry |

**Net effect on the recommendation.** The target is unchanged: one-way turnover in known geometry, measured by a crossed red-cell or ghost experiment. The **immediate step changes**: forward-predict the published Thelwall and Latour tables with the project simulator, which needs separate authorization. The endpoints change too: packing invariance and verified dose ratios, not the short-time t-term.

**Remaining unresolved:**

- Sen 2003 exact coefficient;
- the Williamson fixative;
- Mathai 1996.

**Unrelated item noticed.** A folder `2026-12-16_neon_literature_search/` appeared inside this deliverables directory. It was not created by this investigation and was left untouched.
