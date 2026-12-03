# Shared project brief for subagents (read fully before starting)

You are one of several research assistants supporting a lead scientist. Your assignment is narrow. Do it carefully,
report evidence with pointers, and state uncertainty. Do not pad. Do not invent citations, numbers or quotes: if you
could not verify something, say "unverified". Never put the researcher's name, email or project names into web
searches or URLs.

## The project in one page

- **MADI** (Metabolic Activity Diffusion Imaging; Springer et al., NMR Biomed 2023, parts I and II) fits a diffusion-MRI
  signal decay to a precomputed **library of Monte Carlo random-walk signals** in a contracted Poisson-Voronoi cell
  ensemble. Three parameters per library entry: **k_io** (steady-state cellular water efflux rate constant, s^-1; claimed
  to report Na+/K+-ATPase "active water cycling"), **rho** (cell number density, cells/uL) and **V** (mean cell volume,
  pL). Packing/intracellular fraction v_i = 1e-6 * rho * V, constrained 0.40-0.99. One free diffusivity D0 = 3 um^2/ms
  inside and outside cells. Isotropic cells only (no neurites/sticks). Original MADI used one diffusion time.
- The researcher (a graduate student) built an independent GPU implementation ("Custom_MADI"): a universal library over
  (delta 1-30 ms, Delta 1-80 ms, b up to 12,000 s/mm^2), Bayesian grid posterior fitting, and Fisher/CRLB machinery.
- **ISMRM 2027 abstract (submitted ~28 Oct 2026)**: "A second diffusion time narrows exchange, cell density, and volume
  posteriors in simulation-library diffusion models of human grey matter". Data: public MGH Connectome Diffusion
  Microstructure Dataset (CDMD; Tian et al. 2022; 3T Connectom 300 mT/m, delta 8 ms, Delta 19 and 49 ms, TE 77 ms,
  b up to 17,800), 14 subjects with real-valued data, 7 rescanned. Result: with one Delta, posterior SD/mean of rho and V
  stays 69-101% / 57-130% even with all shells; three shells split over two Delta give 21-48% / 16-34%; nine shells
  8-17% / 9-15%. Test-retest wCV is lowest where posteriors are most prior-like ("repeatable is not identifiable").
- **Post-submission audit (2 Nov 2026)** of that result found: (1) the two-Delta gain is genuine information (prior-free
  profile-likelihood sets shrink 2-8x); (2) the gain lies entirely along ln(rho/V) = the "size versus count" split, while
  packing fraction v_i does not improve; (3) the fixed noise sigma_m = 0.011 is 2.2x the measured thermal noise because it
  absorbs model misfit; (4) **the library model is rejected at the thermal-noise level** (chi2 18-37 on 9 shells), with
  residuals structured in b; a non-exchanging "stick" compartment helps in deep GM and cerebellar cortex but not cortex;
  (5) single-Delta k_io is biased upward by estimator bias on a degenerate ridge, not by Delta-dependent exchange;
  (6) fitted GM values: V ~0.6-0.9 pL (R ~5.4 um), k_io ~35-63 s^-1, far higher than MADI II's cortical k_io ~6.6 s^-1 and
  V ~5 pL; (7) kurtosis decreases from Delta 19 to 49 ms, placing the kurtosis peak at or below ~14-18 ms.
- **Other active strand**: the researcher is developing an in-house diffusion-weighted fast-spin-echo (FSE-DWI) sequence
  on a preclinical scanner and scanning in-vivo rat brain with two diffusion times (delta 5 ms, Delta 15/40 ms,
  b 1000-6000, 6 directions). A per-echo CPMG phase artefact was found that fakes Delta effects.
- Earlier strand: Fisher information / CRLB analysis and protocol optimisation over the universal library (paused; the
  researcher considers it not ready).

## Output rules

- Write your full report as a Markdown file at the path given in your assignment (create it with the Write tool).
- Your final message back should be a compact summary (<= 350 words) of the most decision-relevant findings plus the
  report path. Detailed evidence goes in the file.
- For literature: give full bibliographic detail (authors, title, journal, year, volume, pages, DOI or arXiv/bioRxiv ID,
  URL). Mark each source with how you read it: [full text], [HTML full text], [abstract only], [search snippet only].
  Separate "what the paper establishes" from "your inference". Quote key numbers with their context (field strength,
  species, diffusion times, b-values). Flag anything you could not confirm. Prefer primary sources (journal, PubMed,
  arXiv, bioRxiv) over blogs. If WebSearch / WebFetch are not immediately callable, load them with ToolSearch using the
  query "select:WebSearch,WebFetch".
- For repository/transcript work: give file paths with line numbers and dates. Quote the researcher's own words
  verbatim where they reveal intent, preference or scepticism (short quotes, with timestamps). Label inferences as
  inferences. You are read-only in the repository: do NOT modify, create or delete anything under the repository; write
  only your report file.
- Transcript files are condensed dumps: lines starting "===== USER [timestamp] =====" are user turns (some are automated
  notifications or pasted briefs, not typed by the researcher; say which), "----- ASSISTANT" are assistant text, and
  "[TOOL ...]" lines are truncated tool calls. Files are large: use Grep to locate, then Read with offset/limit.
