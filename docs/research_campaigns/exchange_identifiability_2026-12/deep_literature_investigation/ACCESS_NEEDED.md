# Material that could not be obtained and could change the conclusions

**16 December 2026 · priority order**

> **Second pass.** The PI obtained items 1, 3, 4, 5, 7, 8 and 10, plus Sen's 2004 tutorial (doi:10.1002/cmr.a.20017). They are stored in `docs/papers/uploads/` and read in full; see NEW_EVIDENCE.md, "Second pass".
>
> **Still outstanding, in priority order:**
> 1. **Sen 2003**, *J Chem Phys*. The tutorial's formula did not survive text extraction, so the exact permeability coefficient is unverified.
> 2. **Mathai 1996**, *JBC*. Colton-null Pd/Pf methods.
> 3. **Benga** red-cell Pd series. Reference values and pCMBS dose-response.
> 4. **Fixative used for the Williamson 2019 fixed cords** (eLife 2019 methods). Not in the local corpus. It decides how far Shepherd 2009 applies.
>
> The Kuchel file supplied is the 1997 *MRM* 37:637 paper; the "2005" in its filename is the download stamp.

Drop each file into `docs/papers/uploads/` under the suggested filename; preferred formats follow `docs/agent_workflows/literature_pipeline.md`.

| # | Item | Links | Suggested filename | Scientific question it answers | Why it could change the conclusions |
|---|---|---|---|---|---|
| 1 | **Latour, Svoboda, Mitra, Sotak 1994**, *PNAS* 91:1229 | [doi:10.1073/pnas.91.4.1229](https://doi.org/10.1073/pnas.91.4.1229); free at PMC43130 (the PDF sits behind a browser interstitial that automated fetches cannot pass) | `latour_1994_packed_erythrocytes_dt.pdf` | Were size, permeability and packing actually varied? What Δ range? What isolated-cell Pd reference, and how close was the agreement? | It is the basis of the primary recommendation. If only packing was varied, or the agreement was loose, the red-cell case weakens to a feasibility argument. |
| 2 | **Sen 2003**, *J Chem Phys*, "Time-dependent diffusion coefficient as a probe of the permeability of the pore wall" | [doi:10.1063/1.1611477](https://doi.org/10.1063/1.1611477) (AIP, paywalled) | `sen_2003_dt_permeability_pore_wall.pdf` | The exact coefficient of the κ·S/V t-term and its validity conditions; which red-cell data were used | Sets the precision budget for recovering turnover from short-time D(t) |
| 3 | **Thelwall, Grant, Stanisz, Blackband 2002**, *MRM* 48:649 | [doi:10.1002/mrm.10270](https://doi.org/10.1002/mrm.10270); green OA at Newcastle eprints 28971 | (already listed in `MISSING_PAPERS_UPLOAD_GUIDE.md`) | Was pCMBS effect calibrated? Are signals tabulated? | Could supply a second red-cell-type knob dataset |
| 4 | **Kuchel, Coy, Stilbs 1997**, *MRM* 37:637 | [doi:10.1002/mrm.1910370502](https://doi.org/10.1002/mrm.1910370502) | `kuchel_1997_rbc_diffusion_diffraction.pdf` | How permeability inhibition alters q-space features against independently measured size and spacing | A q-space route to geometry plus permeability in one specimen |
| 5 | **Shepherd, Thelwall, Stanisz, Blackband 2009**, *MRM* 62:26 | [doi:10.1002/mrm.21977](https://doi.org/10.1002/mrm.21977); author manuscript PMC3188415 | `shepherd_2009_aldehyde_fixation_mri.pdf` | Model used for the 239% exchange increase; washout reversibility | Decides how far fixed-tissue DEXSY can inform transport |
| 6 | **Mathai et al. 1996**, *JBC* 271:1309 (Colton-null red cells) | [doi:10.1074/jbc.271.3.1309](https://doi.org/10.1074/jbc.271.3.1309) (JBC is free to read) | `mathai_1996_colton_null_rbc.pdf` | NMR method for Pd, cell size and area, Pf/Pd | Natural AQP1 knockout with near-normal morphology: a geometry-matched permeability contrast |
| 7 | **Grebenkov 2014**, "Exploring diffusion across permeable barriers at high gradients" I and II, *JMR* | [10.1016/j.jmr.2014.07.013](https://doi.org/10.1016/j.jmr.2014.07.013), [10.1016/j.jmr.2014.08.016](https://doi.org/10.1016/j.jmr.2014.08.016) | `grebenkov_2014_permeable_high_gradients_I.pdf`, `..._II.pdf` | Localization-regime signal as a direct permeability probe; whether a static 15 T/m gradient is in this regime | May give the Williamson static-gradient data a transport interpretation the rank test lacks |
| 8 | **Kienker 1989**, *Proc R Soc B*; **Bruno, Yang, Pearson 2005**, *PNAS* 102:6326 | [10.1098/rspb.1989.0024](https://doi.org/10.1098/rspb.1989.0024), [10.1073/pnas.0409110102](https://doi.org/10.1073/pnas.0409110102) | `kienker_1989_aggregated_markov_equivalence.pdf`, `bruno_2005_mir_canonical_form.pdf` | Exact conditions under which non-stationary interventions break equivalence | Needed before writing the identifiability theory note |
| 9 | **Benga** red-cell Pd series, plus a review collecting the species table | e.g. [10.1007/bf01871022](https://doi.org/10.1007/bf01871022) (1989 re-evaluation) | `benga_1989_rbc_water_exchange_reevaluation.pdf` | Reference Pd, temperature dependence and pCMBS dose-response by species | Supplies the independent transport reference for a red-cell platform |
| 10 | **Anand & Hirasaki 2007**, *Petrophysics*, diffusional coupling between micro- and macroporosity | DOI not resolved | (n/a) | Dimensionless criterion for when two relaxation populations merge or split through diffusive coupling | Physical analogue for apparent recovery multiplicity |

**Deliberately excluded:** papers on the Mukherjee follow-ups, quantitative phase microscopy and frailty theory. The abstracts or open full texts are sufficient for the conclusions drawn here.
