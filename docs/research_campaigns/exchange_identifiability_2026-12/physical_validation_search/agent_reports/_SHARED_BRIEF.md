# Shared brief given verbatim to all six research subagents (2026-12-16)

## Scientific context

The project (a diffusion-MRI PhD program) has spent months on Monte Carlo diffusion-MRI models of cellular
tissue (a dictionary approach that fits a one-way outward water exchange rate k_io, plus cell volume,
density and intracellular fraction), multiple diffusion times, acquisition optimisation, estimator bias,
alternative substrates, waveform design and physical counterexamples. All of it is simulation or
re-analysis of existing human data (MGH CDMD Connectome 300 mT/m, delta 8 ms, Delta 19/49 ms).

Internal findings so far (simulation / re-analysis only):
- Repeatable parameter estimates can be physically incorrect (two 3-shell fits of the same 14 people put
  76/91 cortical pairs in opposite order; each is highly repeatable).
- Agreement between acquisition windows does not establish accuracy.
- Impermeable geometries (sealed neuropil, spine/shaft narrow escape, soma-free substrates) can produce
  apparent exchange.
- Changes in geometry (cell size, packing) can mimic changes in exchange in the signal.
- Different measures of exchange (outward flux, first-exit survival, interval escape rates, fitted PGSE
  rates) can order physical systems differently (e.g. heterogeneous mixtures vs pure intermediate).
- More informative acquisitions and better estimators may still leave fundamental physical ambiguity.

The project lacks sufficiently independent evidence connecting MRI-derived exchange estimates to actual
microscopic water transport. We are asking whether existing published work, accessible datasets,
supplements or collaborations can supply that connection before we commission more simulations or build
our own validation platform.

Already in our local corpus (do not just re-report these; you may cite them as context or as starting
points for citation chains): MADI I/II/III (Springer 2023 NMR Biomed; Schlegel 2026), NEXI (Jelescu 2022),
Uhl 2024/2026 NEXI, Chan 2025 NEXI Connectome 2.0, Olesen 2022 SMEX, Palombo 2020 SANDI, Oliveira 2026
NEXI MC validation, Simsek 2026 spines, Chakwizira 2023 ResEx FWF + 2023 NeuroImage human FWF, Chakwizira
2026 spines DDE, Kiselev & Li 2026 FEXI in neurons, Williamson 2023 active water exchange (DEXSY, spinal
cord), Williamson 2025 passive bilayer exchange (bioRxiv), Ravin 2026 real-time NMR + optical,
Jallais 2026 Bayesian exchange, Dong 2025 SANDIX, Jiang 2024 multi-TE IMPULSED, Jelescu & Budde 2017 WM
validation, Novikov 2019 theory, Mitra 1992/1993, Latour 1993, Zielinski & Sen 2003, Grebenkov 2023
encounter/escape, Huang 2022 CDMD dataset, Mezzano 2026 CDMD GM benchmark.

## Central objective

Find the strongest existing opportunities to answer:

> Can diffusion MRI distinguish a change in transmembrane water transport from changes in tissue
> geometry, composition, restriction, relaxation, diffusivity and other sources of time-dependent
> diffusion when physical properties are independently characterized?

Highest-value outcome: an existing dataset permitting a genuinely independent, computationally executable
test of this question. Equally important: discovering that the experiment has already been done, that the
question is already answered, or that a different physical target is more defensible.
Do not assume MADI is correct, that a scalar exchange rate is the right target, or that the solution
involves MADI.

## Evidence requirements (all agents)

- Search with multiple independent query formulations and terminology; include foundational older work
  and recent work (to Dec 2026); preprints, proceedings (ISMRM abstracts), dissertations where useful.
- Follow backward and forward citation chains of important papers; check lab pages and data/software repos.
- Look for negative evidence and failed validations. Identify duplicate publications of one dataset.
- Continue beyond the first plausible results. One decisive, well-characterised dataset beats dozens of
  loosely related papers. Do not discard a candidate because it is paywalled or data are on request.
- Mark every claim as VERIFIED-FULLTEXT (you read the full paper/methods), VERIFIED-REPO (you opened the
  actual repository page/file listing), or LEAD (abstract/snippet/secondary only). Never present a lead
  as verified. Mark unknown metadata as unknown; do not invent DOIs, sizes, b-values, sample counts.
- For each serious candidate critically ask: (1) is the physical reference genuinely independent?
  (2) is it the same physical quantity? (3) could agreement arise by construction? (4) could geometry or
  relaxation changes explain it? (5) does the acquisition distinguish exchange from restricted diffusion?
  (7) have the original authors already answered our question? (8) what result would falsify it?
- Classify: Tier A direct independent physical validation; B controlled mechanistic discrimination;
  C independent structural constraints; D out-of-sample predictive testing; E theory/context.
  Separate scientific value from accessibility.

## Hard restrictions

- Do NOT edit any repository files except your own single report file named in your assignment.
  Do not edit docs/literature/**, catalogs, indexes, research_decision_record.md, code, or experiments.
- Do NOT download PDFs, large datasets or participant-level imaging data. You may open web pages,
  repository landing pages, file listings, README/metadata, and small public documentation.
  (The lead coordinates any paper downloads.)
- Do NOT contact authors, register accounts, accept licenses, submit access requests, or bypass any
  paywall/CAPTCHA/login. Do not read data/subjects/**, **/truth_secret/**, **/truth_cache/**.
- Do NOT run simulations or model fits.

## Required output

Write your report (markdown, <= ~2500 words plus tables) to the file named in your assignment, then
return the same content as your final message. Sections:
1. Queries and sources searched (list them; note limitations, failed/blocked sites).
2. Ranked candidates table: citation, DOI/URL (clickable), type (paper/dataset/both), tier, verification
   status, open-access status (OA / paywalled / unknown), key acquisition and reference-measurement facts,
   what it can and cannot establish.
3. Dataset details for any dataset candidate (repository, accession, access, size, formats, contents)
   — only what you verified.
4. Critical assessment: what is established, contested, missing, already answered.
5. Download candidates: a bibliography list (DOI + best OA URL if known) of the papers the lead should
   try to acquire in full, ranked by relevance (not by open access).
6. Your single most important finding, stated in 3 sentences.
