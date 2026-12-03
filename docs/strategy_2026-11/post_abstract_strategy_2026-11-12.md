# After the ISMRM abstract: recovered state, literature, and a new research strategy

**Date:** 2026-11-12. **Status:** strategy memo for the project owner and for future models. Not a specification; nothing
here changes code, fits or published numbers. **Supporting material:** `analysis/post_abstract_strategy/`
(`agent_reports/` = 23 subagent reports and the two briefs they were given, `sources/` = recovered abstract and brainstorm texts, `probes/` = three small
read-only analyses run today with their outputs).

**How this was produced.** A lead model recovered the project history from session transcripts and repository files,
ran 23 lowest-tier (Haiku) subagents in the morning (5 recovery, 10 literature, 5 independent idea generation, 3 red-team) and 10 more
in the afternoon (execution, digests, controls, literature, red-team; §12), personally read the
pivotal sources, and ran three exploratory probes on data already on disk. Subagent literature work was throttled by
search rate limits, so much of it is abstract-level; the reading level is marked on every source.

**Provenance tags used throughout**

| Tag | Meaning |
|---|---|
| **[P]** | Project result established before today, in a repository document (path given) |
| **[N]** | New today: exploratory probe by the lead on 3 subjects (sub-001/005/010) × 600 grey-matter voxels; not audited, coarse grids; scripts in `probes/` |
| **[L1]** | Literature, primary source fetched and checked by the lead today |
| **[L2]** | Literature, read by a subagent at full-text or HTML level |
| **[L3]** | Literature, abstract/snippet level only, or quoted from an earlier project document |
| **[I]** | The lead's interpretation or inference |
| **[S]** | Speculative hypothesis |
| **[U]** | Unverified; do not rely on it |

---

## 0. One-page summary

> **Update, 13 Nov: the preprocessed-data test (details in §12.9; this paragraph wins over the rest of the box).**
> A third Connectome 2.0 subject (OpenNeuro `ds006181` sub-01), shipped both raw and after the acquiring group's
> preprocessing, was run through the same pipeline (evening of 12 Nov, finished 13 Nov) under a rule written before
> any of its images had finished downloading or been opened
> (ratio ≤ 0.65 in all six variants = the volume shift survives; ≥ 0.85 = raw-data artefact). Outcome: **survives.**
> Fitted V is 0.372 pL in all six preprocessed variants (ratio 0.49 amplitude fixed, 0.42 amplitude free) and
> 0.372–0.402 pL from the same person's raw runs; preprocessing moves the uncorrected class-median signals by under 1%
> on seven of nine shells. The CDMD-fitted cell still misses this subject's signals (χ² 38–46 against 4.4–5.4 for the
> stick–exchange model; 49–50 against 3.6–5.6 in sub-02/03). k_io remains inconsistent. So "raw images" is no longer an explanation; what is left are
> between-dataset differences (subjects, scanner, TE, b-calibration), which only same-subject two-protocol data
> (Chan et al. 2025) can remove. I now rate the protocol dependence of fitted V as likely, still not established.
> Procedural caveats are in §12.9 (the b-scale check passed only on a CSF voxel set redefined after the fits; the
> red team's independent rebuild was not finished).
>
> **Update, afternoon of 12 Nov (details in §12; where this box and the numbered items below differ, the box wins).**
> - **One-subject reanalysis (CDMD sub-002).** The two-diffusion-time advantage survives a free amplitude, a free
>   diffusivity scale and a measured thermal-plus-discrepancy error model: single-Δ over mixed posterior width is at
>   least 1.55× for ρ and 2.4× for V at matched shell counts (arm averages; the worst single pairing is 1.28× for ρ,
>   see the corrections at the end of §12.9). The diffusivity scale is *not* identified (its posterior
>   equals its prior) and no single value repairs the fit, so the morning's "best D₀ ≈ 1.7–1.9" is withdrawn.
> - **Window test on public Connectome 2.0 data (same b-values, Δ 13/30 ms instead of 19/49 ms).** Fitted cell volume
>   is 0.37–0.40 pL against 0.75–0.88 pL in CDMD, a ratio of 0.42–0.58 in every pipeline variant and in both subjects.
>   Fitted exchange rate does not shift consistently (ratio 0.9–1.8 across pipeline variants). So the size the second diffusion time
>   "identifies" depends on which diffusion times are used.
> - **Model race across the four diffusion times.** A cell fitted to CDMD predicts the Connectome 2.0 signals with
>   χ² ≈ 50 (σ_m units; 18–24 in the other direction); a stick–exchange model (SMEX) does so with χ² ≈ 3–6. Adding a stick fraction to the cell library does
>   not rescue it.
> - **Revised calls (§12.6).** (1) Confirm the volume result on preprocessed Connectome 2.0 data and request the
>   same-subject two-protocol data of Chan et al. 2025. (2) Write the paper with a two-part thesis: a second diffusion
>   time identifies the library's size parameter, and in grey matter that parameter is protocol-dependent. (3) Point
>   the library at packed-cell tissue and phantoms, where its geometry can be right. (4) Use it as a referee for
>   analytical exchange models. (5) Redirect the Fisher work to discrimination or to a tissue with stable parameters.
> - **Caveats.** One CDMD subject on the matched side, two Connectome 2.0 subjects, raw Connectome 2.0 images
>   (the raw-image caveat was tested and removed on 13 Nov, see the paragraph above; a third subject was added),
>   different TE and scanner. The rule written before fitting (volume ratio < 0.65 and exchange ratio > 1.3) is met
>   with a free amplitude and not met with the amplitude fixed and noise-corrected data: the volume half always passes,
>   the exchange half depends on the analysis choice.

1. **What was recovered.** The post-submission brainstorm is the document *"Next directions from the two-diffusion-time
   abstract"* (1 Nov 2026, written without access to data or code; 18 ideas), plus the agent brief built from it and the
   session that tested it on 2 Nov 2026 (`analysis/two_delta_hypotheses/FINDINGS.md`). The submitted abstract is the
   28 Oct 2026 version titled *"A second diffusion time narrows exchange, cell density, and volume posteriors in
   simulation-library diffusion models of human grey matter"*.
2. **What the project has actually shown.** With the CDMD data, a second diffusion time (Δ) supplies real, prior-free
   information to the permeable-cell library fit, and it lies along one direction: the size-versus-count split ln(ρ/V).
   The model itself is rejected at the thermal-noise level. **[P]**
3. **What changed today.**
   - A free signal amplitude and a free diffusivity scale both improve the fit and move the "robust" geometry:
     cortical packing fraction falls from 0.91 to about 0.5 and cell volume from 0.76 to about 0.46 pL when the
     diffusivity scale is freed (best scale ≈ 0.55–0.65, i.e. D₀ ≈ 1.65–1.95 µm²/ms). The scale is weakly identified and
     not separable from other causes (§7.9), so the safe statement is that packing and volume are *conditional on D₀*,
     not that D₀ has been measured. **[N]**
   - With the amplitude marginalised, the abstract's headline protocol (three shells over two Δ) loses most of its
     advantage for ρ (SD/mean 0.36 → 0.54–0.69, against 0.79–0.90 for one Δ), while V stays well identified (0.23–0.26 →
     0.29–0.39 against 0.62–1.1). At five shells and nine shells the two-Δ advantage survives (ρ 0.30–0.33 and 0.21,
     against 0.72 for five shells at one Δ). **[N]**
   - At the fitted grey-matter geometry the library predicts S(Δ49)/S(Δ19) = 2.0 without exchange. The data show 0.90.
     A k_io of 50 s⁻¹ is needed only to cancel the model's own restriction; the remaining ~12 s⁻¹ produces the observed
     drop. So about 80% of fitted k_io is a property of the assumed closed-cell geometry. **[P, re-verified N]**
   - Human fits (Δ 19/49 ms) and rat fits (Δ 15/40 ms) return nearly the same *dimensionless* groups, and a published
     same-subject NEXI study found the exchange time growing with the diffusion-time window (Chan et al. 2025). This
     raises a testable possibility: fitted V and k_io are set partly by the acquisition window. **[S]**
4. **What I would do first.** A two-to-three-week analysis block on data already on disk or public: (a) redo the
   protocol comparison with amplitude and D₀ treated as nuisance parameters and matched shell counts; (b) run the
   *window-tracking test* on the public WAND dataset (four Δ), which decides whether V and k_io are tissue properties
   or window properties; (c) write the paper around what two diffusion times do and do not identify.
5. **Ambitious direction to keep alive.** A ground-truth ladder on the 9.4 T scanner: a free-water Δ null, a
   non-exchanging restricted phantom (k = 0 control), a countable-truth cell pellet with switchable permeability, and
   eventually a temperature-controlled *alive-then-dead* rat session. It is the only route in reach that tests the
   "metabolic activity" in the method's name. Red-teaming showed the last two rungs are harder than first proposed
   (§7.9); the first two are cheap and should run at the next scanner session.
6. **What I would drop or defer.** Stand-alone Fisher/CRLB protocol optimisation as the next product; a white-matter
   library; a two-diffusivity walker (until the free-D₀ and window tests are in); an emulator; hierarchical pooling as a
   substitute for a second Δ; more effort on the b ≥ 4000 FSE-DWI artefact before the science at b ≤ 2500 is done.

---

## 1. Source trail

Session transcripts live in `C:\Users\jaden\.claude\projects\C--Miscellaneous-...-Custom-MADI\<id>.jsonl` and the
`...-DWI-FSE-Sequence\` sibling. Condensed text dumps made today were in a temporary scratchpad and are **not** kept;
the session ids below are enough to find the originals.

| Date (2026) | Source | What it is | Where |
|---|---|---|---|
| 26 Sep | Bookkeeping reports | Project state before the abstract | `docs/bookkeeping_2026-09-26/` |
| 5–10 Sep | Fisher phases 2–4 | CRLB/identifiability on the universal library | `docs/fisher_phase{2,3,4}.md` |
| 13 Oct | "MADI optimal acquisition protocol search" | A-optimal protocol search; left unfinished | session `68fbaa04…`; `analysis/adaptive_protocol/` |
| 16–17 Oct | "ISMRM abstract brainstorm: MADI diffusion times" | Pre-submission brainstorm; switch from rat data to public CDMD | session `09c25f9c…` |
| 17–21 Oct | CDMD cohort analysis and forks | 14-subject fits; Springer-gap, NEXI, sphere+exchange side analyses | sessions `36c5be76…`, `412c7c26…`, `cbe0a753…`, `1e8c329d…`, `91b2d162…`, `233015a9…`; `analysis/cdmd_cohort/` |
| 21–24 Oct | "ISMRM abstract review" and fork | The researcher's "help me brainstorm" turn (22 Oct); WM dropped; GM posterior story adopted | sessions `3d3f23df…`, `d8ccaea8…` |
| 25–29 Oct | "ISMRM abstract verification audit" | Number audit, 2× ρ/V library refit, figures, post-submission ADC exploration | session `318a8234…`; `analysis/cdmd_cohort/abstract/`, `finegrid/` |
| 27 Oct | Two feasibility reviews | Library-as-equation; Bretthorst-style posterior | `docs/interpolation_to_equation_review.md`, `docs/option1_bretthorst_posterior_feasibility.md` |
| **28 Oct** | **Submitted abstract** | Best match: `C:\Users\jaden\Downloads\ISMRM Abstract 10-21-2026.docx` (modified 28 Oct 11:29; PDF 11:00). Text copy: `analysis/post_abstract_strategy/sources/abstract_downloads_modified_10-28.txt` | see §2 |
| 26 Oct | Last in-repo draft | `analysis/cdmd_cohort/abstract/ISMRM Abstract 10-26-2026 (final v2).docx` (shorter title; different "future work" sentence) | text copy in `sources/abstract_final_v2_10-26.txt` |
| **1 Nov** | **Original post-submission brainstorm** | "Next directions from the two-diffusion-time abstract", 18 ideas, written blind | `C:\Users\jaden\Downloads\Next directions from the two-diffusion-time abstract.docx`; text copy `sources/blind_report_next_directions.txt` |
| **2 Nov** | **"Two-diffusion-time hypotheses testing"** | Agent brief + test of the report against code and data | session `14897f3a…`; `analysis/two_delta_hypotheses/` (`FINDINGS.md`, `LOG.md`, `SPEC_FROZEN.md`) |
| 28 Oct–6 Nov | FSE-DWI scan sessions | In-vivo rat scans, artefact diagnosis | `DWI-FSE-Sequence` sessions `35c0a2ab…`, `7f89c356…`, `e8d2c91c…`, `21ce2231…`, `307fcbe8…` |
| 29 Oct, 4 Nov | MADI fits of rat data | tm4 (3 Δ) and testE (2 Δ) fits; echo-phase fix | sessions `98ac423f…`, `054c1a48…`; `analysis/fse_v184_testE/README.md` |
| 12 Nov | This memo | | `docs/post_abstract_strategy_2026-11-12.md` |
| 12 Nov (afternoon) | Continuation analyses | One-subject reanalysis; Connectome 2.0 and WAND downloads; window test; model race | §12; `analysis/post_abstract_strategy/{probes,work,agent_reports}`; `data/subjects/connectome2_ds007739`, `data/subjects/wand` |

**Why the 1–2 Nov pair is the brainstorm the owner meant (confidence: high).** It is the only post-submission material
framed as "where this project should go next"; its title names the abstract; the 2 Nov brief quotes the submitted
title verbatim; and no other session after 28 Oct discusses future directions. The 16 Oct and 22 Oct brainstorms are
pre-submission and concern what the abstract should be.

---

## 2. The submitted abstract: claims and limits

**Data and method [P].** MGH CDMD (Tian et al. 2022): 3 T Connectom, δ 8 ms, Δ 19 and 49 ms, TE 77 ms, 2 mm; 14
subjects with real-valued data, 7 rescanned. Direction-averaged shells; nine fitted (Δ19: b 1500, 2400, 3450, 4750,
6000; Δ49: 2300, 4250, 6750, 9850). Independent implementation of the contracted-Voronoi library (18,819 Monte Carlo
entries, interpolated to 74,664), uniform prior in (k_io, ρ, V) on 0.40 ≤ ρV ≤ 0.99, Gaussian likelihood with fixed
σ_m = 0.011, S₀ fixed to the b = 0 mean. Seven protocols: four b-matched three-shell protocols (Δ19-only, Δ49-only,
Mixed A, Mixed B), all shells of each Δ, and all nine.

**Claims.**

| # | Claim in the abstract | Status after the 2 Nov audit and today |
|---|---|---|
| C1 | One Δ leaves ρ and V poorly constrained (SD/mean 69–101% and 57–130%); more shells at the same Δ help < 10% | Holds **[P]**. Reason: a single-Δ decay carries only 2–3 independent numbers |
| C2 | Three shells over two Δ cut ρ and V uncertainty 2–4× (21–48%, 16–34%); nine shells give 8–17%, 9–15% | Holds for V. For ρ at three shells it depends on trusting the b = 0 normalisation: with a free amplitude, ρ SD/mean is 54–69% **[N]**. Holds at ≥ 5 shells either way |
| C3 | Single-Δ posteriors are "prior-dominated" | Wording wrong **[P]**: single-Δ ρ 90% intervals span 0.9–1.7 decades against the prior's 2.7; the loose direction is ln(ρ/V), packing fraction is constrained |
| C4 | Low test–retest wCV where posteriors are widest: "repeatable is not identifiable" | Holds, also voxelwise **[P]** |
| C5 | Δ19-only k_io is 1.6–2.0× the nine-shell value in deep grey matter | An estimator bias of the posterior mean on a degenerate ridge, reproduced in simulation; not Δ-dependent exchange **[P]** |
| C6 | "Previous implementations used only a single diffusion time" | True of published MADI work only. Monte-Carlo-trained permeability estimators with several Δ exist (Nedjati-Gilani 2017; Hill 2021) **[L3; Hill verified at abstract level L1]** |
| C7 | "Simulation-library protocols should sample at least two diffusion times" | Supported, and more robustly than the abstract argues: single-Δ geometry moves 1.3–23× under a small model extension, nine-shell geometry ≤ 1.2× **[P]** |

**Limits the abstract states:** two Δ only, b 1500–9850, one site, grey matter only, "apparent" values, assumed noise
level. **Limits it does not state:** σ_m is 2.2× the measured thermal noise and absorbs misfit; the model is rejected
at thermal noise (χ² 18–37 on nine shells); S₀ and D₀ are fixed; the b = 0 anchor carries part of the three-shell
result; ρ and V are 10× and several-fold away from literal cytometry (§6.6).

**Two versions exist.** The 26 Oct in-repo draft ends "Future work will add diffusion times, voxelwise noise estimates,
and fibre geometries for white matter." The 28 Oct version ends "Future work will add diffusion times and use Fisher
information to optimize acquisition protocols." **[I]** The PI's expectation for the next step is therefore Fisher-based
protocol optimisation; §8 addresses how to honour that without building on a rejected model.

---

## 3. The original brainstorm and what the 2 Nov test did to it

### 3.1 The 1 Nov report (written blind)

Core argument: the headline follows from a counting argument over dimensionless groups (v_i, bD₀, D₀t/V^(2/3), k_io·t,
δ/t). One Δ yields 2–3 shape coefficients for three unknowns; a second Δ adds time derivatives. It proposed five
competing explanations for the narrowing (genuine information; coordinate artefact; noise-model artefact; mismatch
reconciliation; cost artefact) and 18 ideas, with three priorities: (1) dimensionless reduction and a kurtosis-peak rule
for placing diffusion times, (2) prior-free identified sets, (3) the repeatability–shrinkage identity.

### 3.2 Verdict of the 2 Nov test [P] (`analysis/two_delta_hypotheses/FINDINGS.md`)

- **Genuine information carries essentially all of the effect.** Prior-free 95% sets for ρ: 1.2–2.0 decades (one Δ),
  0.26–0.59 (mixed, three shells), 0.12–0.23 (nine shells). With measured noise the advantage grows to about 6–9×.
- **Coordinate description adopted.** All gain is along ln(ρ/V); v_i does not improve at three shells.
- **Noise model.** σ_m = 0.0109 is 2.2× thermal; widths are misfit-tolerance widths; the ratio is conservative.
- **Mismatch.** Refuted for the exchange rate (Δ-specific k_io agree within 2% at fixed geometry).
- **Cost.** Equal volumes change nothing; a short-TE bonus for Δ19 leaves a 3.6–4.3× advantage.
- **Outside the five:** the model is rejected at thermal noise, with residuals structured in b (positive at the lowest
  and highest b, negative between). A non-exchanging stick removes part of the misfit in deep grey matter and
  cerebellar cortex, none in cortex.
- **Corrections to the report:** kurtosis peak at ~14–18 ms, not 30 ms (kurtosis falls from Δ19 to Δ49, so a third Δ
  should be shorter); with fitted values k_io·t is 0.6–1.0 → 1.6–2.9, not 0.11 → 0.31.
- **Its "single most valuable next experiment":** a D_i/D_e mismatch slice of the library (new two-diffusivity walker,
  ~900 entries), after a cheap discrepancy-aware refit. **This memo disagrees with that ordering; see §7.3 and §8.**

### 3.3 Status of the 18 ideas today

| # | Idea (1 Nov) | 2 Nov status | Status today |
|---|---|---|---|
| 1★ | Dimensionless reduction; kurtosis-peak rule | Collapse verified; t_peak constant corrected | **Promoted and extended.** The scaling law gives a free-D₀ fit at no simulation cost (§4.3) and motivates the window-tracking test (§7.2) |
| 2★ | Prior-free identified sets | Adopted | Keep; no published precedent found for microstructure models **[L3]** |
| 3★ | Repeatability–shrinkage identity | Exposed σ_m | Keep as a general diagnostic (§7.8) |
| 4 | Report surface density S_V | Better identified (22–33% vs 68–102%) | Keep, but S_V also depends on D₀ and amplitude; recheck under nuisances |
| 5 | k_io as ECS-weighted composite (multi-site exchange) | Not run | Superseded by the sharper finding that ~80% of k_io offsets modelled restriction |
| 6 | Equal-cost accounting | Advantage survives | Closed |
| 7 | Posterior-predictive residuals by Δ | Residuals are b-structured, not Δ-structured | Closed for the rate; misfit work continues (§7.3) |
| 8 | Race against analytical models on a held-out Δ | MADI part done (degeneracy, not failure) | **Reframed:** needs ≥ 3 Δ so that the held-out Δ is predicted from an identified fit; WAND enables it (§7.4) |
| 9 | Collision census | Supported; predicts widths | Keep as the design metric instead of local CRLB |
| 10 | Hierarchical pooling instead of a second Δ | Not run | Demoted: pooling cannot supply the missing ridge direction; at most a negative control |
| 11 | Re-open low-b shells and low packing fractions | Boundary mass ≈ 0; low-b refit not run | Low-b refit now matters for a different reason: it constrains amplitude and D₀ (§7.3) |
| 12 | Residence-time distribution | Blocked (walker does not record residence) | Deferred; revisit only if the window test shows k_io tracking the window |
| 13 | Joint diffusion–relaxation library | Not run | Deferred; compartment T₂ is a live confound for the amplitude > 1 finding |
| 14 | Design for mechanism discrimination; vary δ | Not attempted | **Promoted** to the design objective (§7.5) |
| 15 | Emulator with simulator error in the likelihood | Killed (MC and interpolation error small) | Stays killed |
| 16 | k_io–V exponent as passive/active discriminator | Not run | Dropped: both quantities are conditional on the geometry model |
| 17 | Osmotic perturbation at fixed cell count | Not run | Kept as one rung of the ground-truth ladder (§7.6) |
| 18 | Estimate the change, not the parameters (BENCH-style) | Not run | Kept as a fallback framing if absolute parameters prove window-dependent |

---

## 4. Developments since the brainstorm

### 4.1 Rat FSE-DWI strand (28 Oct – 6 Nov) [P, from transcripts and `analysis/fse_v184_testE/README.md`]

- Scanner: 9.4 T (MR Solutions). In-house FSE-DWI, ETL 16, TE 54 ms, TR 2500 ms, single 1.5 mm slice, 0.31 mm in plane.
- 29 Oct ("tm4"): in vivo, three Δ (15/25/40 ms) × b 1000/2500/4000/6000 × 24 directions. SNR ~5× below expectation
  (cortex b0 SNR 27); cause not identified; a navigator-mode header bug shortened each shot. Fit: k_io 70.8 s⁻¹,
  ρ 1.97×10⁶/µL, V 0.43 pL.
- 3 Nov ("testE"): in vivo, δ 5 ms, Δ 15/40 ms, four shells, 6 directions; cortex b0 SNR ~125–131. A per-volume,
  gradient-direction-dependent per-echo (CPMG) phase produced a false dorsal/ventral Δ40/Δ15 split. The opt-in
  per-volume echo-phase recon removes it at b ≤ 2500; a residual remains at b ≥ 4000.
- After the fix: posterior relative SD (k_io/ρ/V) Δ15-only 0.47/0.46/0.43, Δ40-only 0.38/0.81/0.98, both Δ
  0.15/0.12/0.11. Direction agrees with the human result. The both-Δ posterior sits on few library entries
  (median n_eff 13.7) and inherits the residual artefact, so it is not yet a clean replication.
- Open on the scanner side: the water-phantom Δ15-versus-Δ40 null test was planned and not run; the low-b signal ratio
  is above or below 1 depending on the mask; effective b uses nominal values.

### 4.2 Pre-submission side analyses that bear on next steps [P] (`analysis/cdmd_cohort/…`; summary in `agent_reports/R3`)

- **MADI k_io versus NEXI on the same voxels.** k_io is 3–8× the NEXI neurite efflux rate (1−f)/t_ex (cortex 70.6 vs
  10.2 s⁻¹) and rank-correlates across regions (Spearman 0.87). Fit: k_io ≈ 13 + 4.4·r_ie. Noise-free NEXI signals
  with *no* exchange return MADI k_io of 27–45 s⁻¹.
- **Restriction offset.** At the grey-matter node the library gives S49/S19 = 2.01 at k_io = 0 and needs k_io ≈ 50 to
  reach 1.0 (`nexi_comparison/outputs/crossmodel.md`). Re-verified today from an all-b extraction of the universal
  library: 2.014 at k = 0, 1.0 at k = 50.1, 0.90 at k = 61.9 (node ρ 1.117, V 0.815, v_i 0.91); at v_i 0.78 the same
  crossings are at 33 and 41 s⁻¹ **[N]**.
- **Sphere + exchange (analytic).** Gives NEXI's regional ordering and MADI's magnitude in white matter and
  cerebellum, but 39 versus 71 s⁻¹ in cortex; the gap is tied to MADI's v_i ≈ 0.9. SANDIX is unidentifiable (t_ex at
  its 1 ms bound).
- **Springer gap.** The nine-shell data reject Springer's MADI II cortical point (k_io 6.6, ρ 0.11×10⁶, V 6 pL) with
  median Δχ² ≈ 389; Δ49 alone does not reject it. Fixed S₀, free water, CSF, low-b shells and interpolation do not
  close the gap. His protocol does not recover his own point at the estimated SNR. Unresolved; needs his decay curves.
- **Anomalies worth remembering.** Single-Δ19 cortical k_io is *anti*-correlated across subjects with the nine-shell
  value (r = −0.92). The b = 50 signal lies above every library entry. Side analyses and the 24 Oct number audit used
  the pre-refit library; nothing has re-audited the `_rhoV2x` numbers that went into the submission.

### 4.3 Probes run today [N] (scripts and logs in `analysis/post_abstract_strategy/probes/`)

All use the 2 Nov shell extractions (`analysis/two_delta_hypotheses/outputs/shells_*.npz`), measured per-shell noise
for χ², and σ_m for posterior widths. Three subjects, 600 voxels each. Exploratory.

**(a) Free amplitude** (S → a·S, a profiled in [0.6, 1.2]). Median χ² on nine shells:

| Region | Base | + amplitude | + stick | + both | Median a |
|---|---|---|---|---|---|
| Cortex | 23.6 | 13.8 | 22.3 | 11.3 | 1.13 |
| Caudate | 27.6 | 21.5 | 20.8 | 15.4 | 1.17 |
| Putamen | 37.0 | 28.8 | 26.2 | 17.6 | 1.14 |
| Hippocampus | 31.8 | 26.8 | 17.5 | 12.2 | 1.05 |
| Cerebellar cortex | 18.0 | 7.9 | 9.8 | 5.1 | 0.98 |

The amplitude is **above 1** in cortex and striatum. CSF partial volume would give a < 1, so this is not CSF. It says
the data extrapolate to b = 0 above the measured b = 0 under any library shape: the library decays too fast at low b.
Nine-shell ρ and V move by about 10% or less; cortical k_io 70 → 60.

**(b) Protocol comparison with the amplitude marginalised** (posterior at σ_m; median over grey-matter voxels):

| Protocol (shells) | ρ SD/mean: a = 1 | a ∈ [0.9, 1.1] | a ∈ [0.6, 1.2] | V SD/mean: a = 1 | a ∈ [0.6, 1.2] |
|---|---|---|---|---|---|
| Δ19 (3) | 0.77 | 0.77 | 0.79 | 0.62 | 0.62 |
| Δ49 (3) | 0.95 | 0.95 | 0.90 | 1.08 | 1.13 |
| Mixed A (3) | 0.36 | 0.42 | 0.69 | 0.26 | 0.39 |
| Mixed B (3) | 0.36 | 0.37 | 0.54 | 0.23 | 0.29 |
| Δ19 (4) | 0.76 | 0.76 | 0.78 | 0.63 | 0.63 |
| Δ49 (4) | 0.84 | 0.84 | 0.82 | 1.01 | 1.02 |
| Mixed (4), two variants | 0.18, 0.21 | 0.20, 0.26 | 0.39, 0.52 | 0.22, 0.19 | 0.25, 0.26 |
| Δ19 (5) | 0.71 | 0.72 | 0.72 | 0.63 | 0.64 |
| Mixed (5), two variants | 0.18, 0.16 | 0.20, 0.18 | 0.30, 0.33 | 0.18, 0.15 | 0.20, 0.21 |
| All nine | 0.12 | 0.15 | 0.21 | 0.12 | 0.14 |

Reading **[I]**: the second Δ identifies **size** almost regardless of the amplitude. **Count** (ρ = v_i/V) also needs
v_i, and v_i trades against the amplitude; at three shells that trade is anchored only by the b = 0 image. The honest
headline is "a second Δ fixes cell size; cell count needs either a trusted b = 0 anchor or about five shells".

**(c) Free intrinsic diffusivity, at zero simulation cost.** The verified scaling law implies
S(b, V, ρ, k_io; αD₀) = S_lib(αb, V·α^(−3/2), ρ·α^(3/2), k_io; D₀) at fixed δ and Δ, so a library for any D₀′ = αD₀ is
the existing library read at b′ = αb with relabelled geometry (V_true = V_lib·α^(3/2)). Profiling α per voxel:

| Region | Best α (IQR) | D₀′ (µm²/ms) | χ²: α = 1 → best | V (pL) | v_i | k_io (s⁻¹) |
|---|---|---|---|---|---|---|
| Cortex | 0.55 (0.50–0.80) | 1.65 | 23.4 → 13.6 | 0.76 → 0.46 | 0.91 → 0.51 | 65 → 50 |
| Caudate | 0.55 (0.45–0.81) | 1.65 | 33.5 → 24.5 | 0.70 → 0.39 | 0.82 → 0.44 | 45 → 40 |
| Putamen | 0.55 (0.50–0.65) | 1.65 | 39.5 → 29.5 | 0.70 → 0.34 | 0.78 → 0.44 | 40 → 35 |
| Hippocampus | 0.65 (0.55–0.95) | 1.95 | 35.5 → 27.5 | 0.70 → 0.47 | 0.70 → 0.42 | 40 → 35 |
| Cerebellar cortex | 0.60 (0.50–0.85) | 1.80 | 23.8 → 10.6 | 0.51 → 0.33 | 0.79 → 0.53 | 35 → 30 |

With amplitude and D₀ both free, cortex reaches χ² 9.6 on nine shells (five parameters). At a fixed α the regional χ²
curve is shallow (cortex 18.0 at α = 0.60 against 25.6 at α = 1.0 on this coarse grid), so α is weakly identified.
Adding the two excluded Δ49 shells (b 13,500 and 17,800, reachable for α ≤ 0.65) gives very poor fits (cortex χ² ≈
34–45, deep grey matter ≈ 80–125 on 11 shells): the very-high-b tail is not library-like.
Reading **[I]**: fitted packing fraction and volume are conditional on D₀ = 3; the cortical v_i ≈ 0.9 is not a tissue
property. k_io is less sensitive (−15 to −25%).

**Superseded in part by §12.1:** on the fine grid with a proper posterior, α is not identified (posterior ≈ prior), and
shell subsets prefer contradictory values. Do not quote a best-fit D₀ from this table.

Notes on (c). (i) The table's V and ρ are relabelled true values, and the best-fitting *library entry* changes with α
(cortex at α = 0.55: V_lib ≈ 1.13 pL, ρ_lib ≈ 0.46×10⁶, v_i ≈ 0.52), so the shifts are not those of one library point.
(ii) k_io here is the first-order efflux rate, which the mapping leaves unchanged; the implied membrane permeability
scales as α^(1/2). (iii) α multiplies b, so it is formally identical to a b-scale error; a value of 0.6 is far too
large to be gradient miscalibration, but the two cannot be separated from these shells alone. (iv) The α = 1 cortical
χ² differs between tables (23.4 per-voxel median on this grid; 25.6 region-median curve; 23.6 on the fine grid in
probe (a)) because the grids and aggregation differ.

**(d) Negative control: polydisperse cells without exchange.** Noise-free lognormal mixtures over V of k_io = 0 library
entries, fitted with the single-size library, return k_io of 0–5 s⁻¹. So size dispersion of closed cells does **not**
manufacture the fitted exchange. The same mixtures do return amplitude ≈ 1.1–1.2 and b-structured misfit (χ² 7–40 at
thermal noise), which resembles the real data's signature. **[S]** Size heterogeneity is a candidate for the
amplitude > 1 finding.

---

## 5. The researcher's post-submission mindset (reconstruction)

Quoted words are from transcripts (session, date). Everything else is inference and is labelled.

- **Wants a paper on the benefit of multiple diffusion times in MADI** (16 Oct: "it would be best to publish a paper of
  just the benefits of multiple diffusion times in MADI"), with Fisher work after it ("this will be a big topic in the
  Fisher information matrix analysis i will do after this analysis", 27 Oct).
- **Doubts the whole approach, and said so** (23 Oct): "we totally disagree with charlies MADI values, we don't agree
  in absolute values with any analystical model but agree in trends. is there even any value to this approach over
  analystical models. and theres the fact that the virtual geometries don't rlly represent any true biological
  envirement at all."
- **Sees k_io as lacking meaning** (22 Oct): "especially considering the lack of meaning of the kio parameter".
- **Prefers one-factor-at-a-time comparisons** ("change only 1 factor between tests so comparisons are fair") and
  metrics that do not shift with protocol (resisted SD/mean because protocols give different means).
- **Has tried:** old versus new library; real versus magnitude data; fit-S0 (found buggy; PR #9 open); low-b shells;
  NEXI/SMEX/SANDIX and sphere+exchange on the same voxels; Springer's protocol in simulation; the 2× ρ/V refinement;
  a Bretthorst-style posterior review; ADC versus MADI on one slice after submission.
- **Trade-offs that matter:** a 16 GB laptop and a 15 GB library; PI preferences (Bayesian framing, mean/SD, Fisher
  next); scanner time spent debugging a custom sequence; wanting the writing to "sound like me".
- **Inference [I]:** after submission the open question in his mind is less "how do I sharpen ρ and V" and more "what,
  if anything, do these numbers mean, and is the method worth more than NEXI". The 2 Nov brief he commissioned asks to
  apportion the effect among explanations and explicitly welcomes a result that weakens the headline. This memo is
  written to that question.

---

## 6. Literature in conversation with the project

Full notes per branch are in `analysis/post_abstract_strategy/agent_reports/L1…L10`. Only consequential connections are
kept here. Reading level is marked; several items need a full-text read before they are cited in a paper.

### 6.1 Grey-matter exchange models and the diffusion-time window

- **Chan K-S, Ma Y, Lee H, Marques JP, Olesen JL, Coelho S, Novikov DS, Jespersen SN, Huang SY, Lee H-H.** In vivo human
  neurite exchange time imaging at 500 mT/m diffusion gradients. *Imaging Neuroscience* 2025;3:imag_a_00544.
  doi:10.1162/imag_a_00544 (PMC12302768). **[L1]** Same subjects, two protocols: Connectome 2.0 (δ 6 ms; Δ 13/21/30 ms)
  gives t_ex ≈ 13 ± 8 ms; a Connectome 1.0-compatible protocol (δ 10 ms; Δ 21/30/40 ms) gives t_ex "about 2.67 times
  longer" with ordinary NEXI on denoised magnitude data and 1.54× with a Rician-mean model. The authors blame residual
  noise floor, and also name "water exchange … across a broad range of times" and unmodelled geometry as possibilities.
  *Connection:* the window geometric means differ by ~1.47×, so the Rician-corrected ratio (1.54×) is what exact
  window-tracking of the exchange time would give. CDMD's real-valued data have no Rician floor, so this project can
  separate the noise-floor explanation from a physical one. This is the nearest prior art for §7.2.
- **Jelescu IO et al.** NEXI. *NeuroImage* 2022;256:119277. **[L3]** Rat cortex in vivo, t_ex 15–60 ms; states exchange
  cannot be estimated from a single diffusion time.
- **Olesen JL et al.** *NeuroImage* 2022;251:118976. **[L3]** SMEX, ex vivo rat, exchange time ≈ 4 ms; a second
  diffusion time is the stated minimum.
- **Uhl Q et al.** *Imaging Neuroscience* 2024;2:1–19, doi:10.1162/imag_a_00104 **[L3]**: human cortex NEXI at 300 mT/m,
  t_ex ≈ 42 ms with the Rician-mean model (104 ms without).
- **Mezzano S et al.** *Magn Reson Med* 2026;96(5):2278–2291, doi:10.1002/mrm.70507 **[L3; cited in the abstract]**: four
  analytical models on the same CDMD real-valued subset; NEXI ranked best by AICc; t_ex 68.8 ms (real-valued) versus
  29.3 ms (Rician-corrected magnitude) per a subagent's reading of the preprint.
- **Dong T et al.** *NeuroImage* 2025;314:121258, doi:10.1016/j.neuroimage.2025.121258 **[U]**: same subjects and Δ,
  exchanging SANDIX-type model. Not read by anyone in this project; read before writing the paper.
- **Lee H-H, Novikov DS, Fieremans E, Huang SY.** Revealing membrane integrity and cell size from diffusion kurtosis
  time dependence. *Magn Reson Med* 2025;93(3):1329–1347, doi:10.1002/mrm.30335. **[L1 for existence and abstract]**
  Kurtosis peaks at a time proportional to the geometric mean of an extracellular correlation time and the
  intracellular residence time; derived and validated for densely packed spheres. The prefactor differs between two
  project notes (√(1.2·t_c·t_r) in the 2 Nov memo; √(3f·t_ex·t_c) in a subagent's reading of the ISMRM abstract).
  **Resolve from the PDF before using the number.**
- **Jallais M, Uhl Q, Pavan T, Molendowska M, Jones DK, Jelescu IO, Palombo M.** Bayesian insights into exchange and
  restriction in gray matter diffusion MRI. arXiv:2508.19478. **[L3]** Posterior uncertainty for NEXI and SANDIX; t_ex
  has high uncertainty. Closest Bayesian-uncertainty neighbour; does not use profile likelihood.
- **Şimşek et al.**, *NMR Biomed* 2026 (doi reported as 10.1002/nbm.70382) **[U]**: impermeable dendritic spines can
  mimic permeative exchange and bias NEXI/SMEX by up to ~80%. If confirmed, it is a second published mechanism by which
  geometry masquerades as exchange.

**What this changes [I].** The field's grey-matter exchange times (≈4 ms ex vivo rodent to ≈40–100 ms human at longer
Δ) co-vary with the diffusion times used. This project's finding that k_io mostly offsets modelled restriction, and its
k_io ≈ 6.9× NEXI's rate on identical voxels, are instances of the same problem: "exchange rate" is conditional on the
geometry model and possibly on the window.

### 6.2 Separating exchange from restriction

- **Chakwizira A et al.** *NMR Biomed* 2023, doi:10.1002/nbm.4827 **[L2]**: any gradient waveform maps to two scalars, a
  restriction weight and an exchange weight Γ, so the two can be varied independently with free waveforms.
- **Ning L et al.** *J Chem Phys* 2018 **[L2]**: Γ = Δ/3 for narrow-pulse single diffusion encoding; double encoding is
  more exchange-sensitive at short times.
- **Khateri M et al.** *NMR Biomed* 2022 **[L2]**: the filter-exchange AXR depends on geometry even without membranes.
- No precedent was found for "vary δ at fixed Δ and b" as a discriminator **[L3, limited search]**.

**What this changes [I].** In a pulsed-gradient experiment, changing Δ moves restriction and exchange weights together.
The library's universal (δ, Δ, b) coverage can be used to *design* for discrimination (§7.5), which analytical
narrow-pulse models cannot do as cleanly.

### 6.3 Active versus passive exchange; the MADI literature

- **Springer CS Jr et al.** MADI I and II. *NMR Biomed* 2023;36(1):e4781 and e4782. **[L3 via project documents]**
  Single diffusion time; cortical k_io 6.6 s⁻¹ (range 3–72), ρ 0.11×10⁶/µL, V 6 pL; its own precision test returned
  k_io 11 (3–15) for an input of 6.6.
- **Schlegel JW et al.** *NMR Biomed* 2026;39(3):e70232, doi:10.1002/nbm.70232 (PMC12859530). **[L2]** Rat RG2 glioma
  at 11.75 T, δ/Δ 7/25 ms, one direction. Contralateral brain k_io 34.9 ± 5.9 s⁻¹, V 2.0 pL, ρ 1.04×10⁶/µL; tumour
  40.7 s⁻¹, 0.46 pL, 2.75×10⁶/µL. Histology validates ρ only (n = 5, R² = 0.40). *Note:* the contralateral medians
  give ρ·V ≈ 2.1, above the physical limit of 1, which suggests they are medians of separate maps rather than a joint
  estimate **[I]**. No independent replication of MADI outside the originating group was found **[L3]**.
- **Bai R, Springer CS Jr, Plenz D, Basser PJ.** *Magn Reson Med* 2018;79:3207 and 2019;81:1280 **[L2/L3]**: relaxometric
  k_io in cortical cultures falls with activity blockade; active pathway "may account for half" of basal flux.
- **Williamson NH et al.** *PNAS Nexus* 2023;2(3):pgad056 **[L2]**: ex vivo neonatal mouse spinal cord, exchange rate
  140 ± 16 s⁻¹ falling ~71% with ouabain; read as mostly active. **Same group**, bioRxiv 10.1101/2024.12.12.628254
  (still a preprint as of today **[L1]**): same ouabain effect, now read as mediated by tonicity and cell swelling;
  sucrose restores the rate; activation energy consistent with bilayer permeation; "active water cycling is not a
  major component".
- Reported intracellular residence times in brain span ~2.5 decades across methods (≈7 ms low-field ex vivo to ≈1 s
  contrast-agent relaxometry) **[L3]**.

**What this changes [I].** The metabolic reading of k_io is disputed by a group that includes a co-author of the active
camp's own papers, and the dispute turns on whether pump inhibition acts directly or through cell swelling. A diffusion
method that reports k_io *and* V in the same fit is, in principle, positioned to separate those, but only if its V and
k_io are not artefacts of the geometry model. That is why §7.2 comes before any biological claim.

### 6.4 Identifiability, uncertainty, and misspecified simulators

- No published use of profile likelihood or identified sets for a microstructure model was found; the nearest are
  µGUIDE's prior-relative "ambiguity" (Jallais & Palombo, *eLife* 2024;13:RP101069) and the two-branch degeneracy of
  Jelescu et al. (*NMR Biomed* 2016;29:33) **[L3, limited search]**. Reference method: Raue et al., *Bioinformatics*
  2009;25:1923.
- No explicit published statement that high test–retest repeatability can be produced by the prior was found; the
  nearest is BENCH (Rafipoor et al., *NeuroImage* 2022, doi:10.1016/j.neuroimage.2022.119452) **[L3]**.
- For a simulator rejected at the noise level there is no consensus remedy. Options and pitfalls: inflated σ (cannot
  represent structured residuals); a learned discrepancy term (Kennedy & O'Hagan 2001; Brynjarsdóttir & O'Hagan 2014:
  confounded with parameters unless the discrepancy prior is informative); tempered or coarsened posteriors (Miller &
  Dunson 2019: tolerance is a tuning choice); robust simulation-based inference (Cannon et al. 2022 find no method that
  works in all cases) **[L3]**.

**What this changes [I].** The project's prior-free sets and the "repeatable is not identifiable" result look like
genuine methodological contributions, with calibrated novelty language. The honest uncertainty statement is nuisance
marginalisation plus a measured discrepancy scale (rescans allow it), not a single inflated σ.

### 6.5 Protocol design

- CRLB/feature-elimination design of (b, Δ) protocols for NEXI exists: Uhl Q et al., arXiv:2509.09513 (journal version
  reported as *Imaging Neuroscience* 2026, doi 10.1162/imag.a.1380 by one subagent and not found by another **[U]**):
  15 → 8 features; a protocol with too little temporal diversity biased t_ex.
- General differentiable CRLB design: Farooq et al., *Commun Biol* 2026, doi:10.1038/s42003-026-10256-2 **[L3]**.
  Bayesian expected-information-gain design for cell-size imaging: Dai et al., *Magn Reson Med*,
  doi:10.1002/mrm.70579 **[L3]**. Multi-model shell design: Ciceri et al., *NMR Biomed* 2024, doi:10.1002/nbm.5141 **[L3]**.
- Not found: design to *discriminate* rival grey-matter models; design over a Monte Carlo library **[L3, moderate
  confidence]**.

**What this changes [I].** Precision-optimal (b, Δ) allocation for grey-matter exchange is occupied ground, and a
local CRLB computed under a model that the data reject optimises the wrong thing. The open ground is design for model
discrimination and design that is robust to nuisance parameters.

### 6.6 What a fitted "cell" is

- Cortex holds roughly 10⁵ cells per mm³ in total (mouse cortex neurons ≈ 9×10⁴/mm³; Keller et al. 2018 **[L2]**), with
  literature counts varying ~2×; neuronal somas are several pL; extracellular space is ≈ 20% (Syková & Nicholson 2008
  **[L3]**). SANDI reports apparent soma radii of order 10 µm in human cortex **[L2]**.
- The fits give ρ ≈ 1.1×10⁶/µL and V ≈ 0.76 pL (equivalent radius ≈ 5.7 µm), and v_i ≈ 0.9 at D₀ = 3 or ≈ 0.5 at the
  best-fit D₀ **[P, N]**.
- IMPULSED and its exchange-aware extension JOINT (Jiang et al., *NMR Biomed* 2022 **[L2]**) separate size from exchange
  by combining short-time oscillating-gradient data (≈3–6 ms) with a long pulsed-gradient time (≈50 ms); ignoring
  exchange biases size by +20%/−10% at 10/20 µm.
- McKinnon et al., *Magn Reson Imaging* 2017;36:121 **[L3]**: direction-averaged high-b signal decays as b^−0.56 in
  white matter and b^−0.88 in grey matter, steeper than a stick.

**What this changes [I].** ρ is ~10× too high and V several-fold too small to be literal cells; the fitted "cell" is a
restriction-scale domain of neuropil. Methods that do separate size from exchange use a time well below the restriction
time. The project's windows (13–46 ms) sit at D₀t/V^(2/3) ≈ 0.6–1.8 and never reach the short-time regime.

### 6.7 Prior art for "simulation-library" inference

- **Hill I, Palombo M, Santin M, et al.** Machine learning based white matter models with permeability. *NeuroImage*
  2021;224:117425 (arXiv:1907.02324). **[L1 abstract level; L2 full text by subagent]** Random forest trained on Monte
  Carlo simulations of permeable cylinders; δ 5 ms with five Δ from 10.8 to 20 ms; states that short and long
  diffusion times are needed for sensitivity to residence time. **Nedjati-Gilani GL et al.**, *NeuroImage* 2017 **[L3]**
  is the same family with a multi-Δ STEAM protocol.
- **Rensonnet G et al.**, *NeuroImage* 2019 (microstructure fingerprinting) **[L3]**: dictionary of Monte Carlo signals,
  impermeable cylinders.

**What this changes.** The paper should say "published MADI applications used a single diffusion time" and cite the
Monte-Carlo-trained permeability estimators as the multi-Δ precedent. The distinct contribution is the posterior and
prior-free analysis of *what* the second Δ identifies.

### 6.8 Public data that can test the next questions

| Dataset | Timing | Use | Status |
|---|---|---|---|
| **WAND** (McNabb et al., *Sci Data* 2025;12:220, doi:10.1038/s41597-024-04154-7; GIN `CUBRIC/WAND`; CC BY 4.0) | 3 T Connectom, δ 7 ms; Δ 18/30/42/55 ms with b 2200/4400, 4000/8000, 5800/11,600, 7750/15,500; 30 directions; TE 80 ms; 170 volunteers | Window-tracking test; held-out-Δ model race; replication of the two-Δ result | Parameters from the paper **[L2]**. README names the first Δ "17p3"; resolve. Whether complex/real data exist is unknown |
| Connectome 2.0, OpenNeuro ds007739 | δ 6 ms; Δ 13/30 ms; 8 b to 17,800; TE 53; 2 subjects | Short-window comparison against CDMD | Licence unverified **[L3]** |
| Chan et al. 2025 data | Δ 13/21/30 and 21/30/40 in the same subjects | Ideal for window-tracking | On request **[L3]** |
| Ex vivo rat multi-Δ (Etsin/Fairdata record `0e2bc207-0a5a-42f4-b563-1359be9ddf11`; paper PMC12592534) | 11.7 T, δ 2.5 ms; Δ 7/15/20/30/40 ms; b 1000–3000; 28 directions; 5 rats | Reaches the short-time regime; needs D₀ rescaling for fixed tissue | Access and licence unverified **[U]** |

---

## 7. New brainstorm

### 7.1 The reframing behind every recommendation [I]

The abstract treats (k_io, ρ, V) as tissue properties that a better protocol estimates more precisely. The evidence now
supports a more careful statement:

1. **The data fix dimensionless shape, and the model converts shape to physical units through assumptions.** The
   library's signal depends on v_i, bD₀, D₀t/V^(2/3), k_io·t and δ/t. Size enters only through D₀t/V^(2/3), so V is a
   time-to-length conversion that inherits D₀ (V ∝ D₀^(3/2)) and the time scale of whatever time dependence the tissue
   has.
2. **k_io is mostly a correction to the assumed geometry.** Closed isotropic cells predict a twofold *rise* of signal
   with Δ at b ≈ 4250; the data show a 10% fall; k_io bridges the difference. A geometry with less restriction
   (neurites, open domains) needs far less exchange for the same data, which is what NEXI returns.
3. **Two diffusion times identify the size-like group robustly; count and packing depend on nuisances** (amplitude,
   D₀) that the abstract fixed.
4. **Therefore the next question is not precision. It is whether the size-like and rate-like outputs are properties of
   tissue at all**, and that has a cheap, decisive test.

### 7.2 Lead direction A: the window-tracking test (unconventional; do first)

**Status: run on 12 Nov against Connectome 2.0 `ds007739` (a cleaner comparator than WAND: identical b-values). Outcome in
§12.2: fitted volume tracks the window, exchange rate does not. The text below is the plan as written beforehand.**

- **Question.** Do fitted V and k_io stay put when the pair of diffusion times changes, or do they scale with the
  window (V ∝ t^(3/2), k_io ∝ 1/t)?
- **Why it might track [S].** A medium without a single characteristic length inside the window (branching neurites,
  spines, a broad distribution of domain sizes and exchange times) has no scale for a single-size model to find. The
  fit then returns constant dimensionless groups, and the window supplies the scale.
- **Evidence so far.**
  - Human (t = Δ − δ/3 = 16.3/46.3 ms): V 0.69–0.76 pL, k_io 44–69 s⁻¹ → D₀t₁/V^(2/3) = 0.59–0.63, k_io·t₁ = 0.72–1.13.
    Rat (t = 13.3/38.3 ms): V 0.41–0.43 pL, k_io ≈ 71 s⁻¹ → 0.70–0.72 and ≈ 0.95 **[P; arithmetic N]**.
    Pure tracking predicts rat V = 0.56 pL from human cortex; identical tissue predicts 0.76; observed 0.41–0.43. The
    direction fits tracking, the size overshoots it, and rodent cortex may truly be finer-grained. Weak evidence.
  - Chan et al. 2025: same subjects, longer window, 1.54× longer exchange time after Rician correction; window ratio
    ≈ 1.47 **[L1]**.
- **Nearest prior art.** Chan et al. 2025 (exchange time only; magnitude data; attributed to noise floor).
  Time-dependent "apparent size" is a known theme in axon-diameter work. No test of window dependence of size *and*
  rate in a restriction-aware model on noise-floor-free data was found.
- **Smallest discriminating test (revised after red-teaming, §7.9).** WAND, library columns at δ 7 ms and
  Δ 18/30/42/55 ms (all on the universal grid). Three arms, in this order:
  1. *Gate: null simulations.* Push a fixed-size library truth (the CDMD cortical fit) and scale-free variants through
     the exact WAND shells, with and without a non-exchanging stick fraction, a free amplitude and a noise floor. A
     time-independent signal deficit (stick, amplitude) may by itself produce apparent tracking; the simulations give
     the null band. If the null band is wider than the predicted effect, stop and say so.
  2. *Primary: out-of-sample prediction.* Take regional parameters fitted on CDMD and predict the WAND shells twice:
     once holding V and k_io fixed (tissue property) and once scaling them with the window (V ∝ t^(3/2), k_io ∝ 1/t).
     Score both against the measured WAND signals with the amplitude free. This avoids fitting under-determined pairs.
  3. *Secondary: pair fits and a model-free curve.* Fit pair (18, 30) against pair (42, 55), and the crossed pairs.
     Tracking predicts V_long/V_short ≈ 3 (band 2.6–4.0 depending on which Δ dominates), k_io ratio ≈ 0.47 and
     ρ ratio ≈ 0.32; a tissue property predicts ≈ 1. The long pair has only three usable measurements (b 15,500 is
     outside the library), so its volume is prior-sensitive once the amplitude is free; treat these fits as supporting
     evidence. Add the model-free time dependence of the low-b apparent diffusivity across the four Δ (a fixed size
     bends toward a plateau; a power law does not).
  - Before any of this: establish whether WAND offers complex or real-valued data and what the b = 0 SNR is; if
    magnitude-only, use a Rician likelihood and repeat with the highest-b shell of each Δ removed.
  - Write the decision rule first, including the uninterpretable outcome (for example ln V posterior SD > 0.5 in the
    long pair, or a null band that covers both predictions).
  - Cross-check: Connectome 2.0 ds007739 (t = 11/28 ms) against CDMD (16.3/46.3 ms) predicts a V ratio ≈ 2.0 under
    tracking.
- **What could make it fail.** A stick-like or amplitude-like deficit that mimics tracking; noise floor in the long
  pair; b and Δ confounded in WAND (b rises with Δ, and the time ratio within a pair is 1.76 or 1.33 against 2.84 in
  CDMD). Statistical power is not the constraint (170 subjects); systematic bias is.
- **How outcomes change the plan.**
  - *V and k_io track the window:* the cytometric and metabolic readings are untenable in grey matter. The paper
    becomes "apparent cell size and exchange rate in simulation-library diffusion MRI are set by the diffusion-time
    window", which also explains the literature's spread of exchange times. Report dimensionless groups and model-free
    quantities; drop histology-validation plans for ρ and V; design effort moves to model discrimination.
  - *V and k_io are stable:* the strongest support the method can get from public data. Then validation against
    histology and precision design (Fisher) become worth their cost.
  - *V stable, k_io tracks (or the reverse):* points to a distribution of exchange times (idea 12 of the 1 Nov report)
    or to geometry respectively.

### 7.3 Lead direction B: nuisance-robust reanalysis of the abstract (rescue and sharpen; do first)

- **Question.** What does the second Δ identify once S₀ (amplitude) and D₀ are not assumed?
- **Rationale.** Probes (a)–(c) show both nuisances are preferred by the data and move v_i and V; the three-shell ρ
  result leans on the b = 0 anchor.
- **Design.** Full 14 subjects, all usable shells including b < 1500 (they constrain amplitude and D₀), fine library,
  measured per-shell noise, a discrepancy variance estimated from the 7 rescans (split residuals into replicable and
  non-replicable parts), matched 3/4/5-shell arms, prior-free sets. Present three tiers side by side: the abstract's
  specification (a = 1, α = 1) as the reference; amplitude free under a stated prior; amplitude and α free as a
  sensitivity analysis. Free-D₀ is implemented by reading the all-b protocol library at αb (no new simulation).
- **Stratified α profile (the follow-up the red team asked for).** Profile α separately on low-b and high-b shells and
  per Δ, with CSF and white-matter voxels as controls. A truly lower single diffusivity gives the same α everywhere;
  a b-scale error gives the same α in CSF; two diffusivities (D_i ≠ D_e) give an α that depends on the b-range;
  geometry mismatch gives an α that depends on Δ. This is the test that decides whether the two-diffusivity walker is
  worth building.
- **Prior art.** None found for nuisance-marginalised protocol comparisons in a simulation library.
- **What could fail.** α, amplitude and v_i are mutually degenerate on nine shells (shallow χ² in α); low-b shells bring
  perfusion and the unexplained b = 50 excess. If α is not identifiable even with low b, report V and v_i as
  conditional on D₀ and give the conversion (V ∝ α^(3/2)).
- **Outcomes.** Expected from the probes: "a second Δ identifies size at any shell count; count needs ≥ 5 shells or a
  trusted amplitude". If the full analysis removed the two-Δ advantage even at five shells, the abstract's
  recommendation would need to be withdrawn at the talk; the probes make that unlikely.
- **Why this comes before the 2 Nov memo's "next experiment".** That memo proposed a two-diffusivity walker and ~900
  new entries. Free D₀ by scaling answers the first-order question (what is fixing D₀ = 3 costing?) in an afternoon,
  and the answer is already "a lot for v_i and V" (§4.3c). Scaling cannot emulate D_i ≠ D_e, so the walker is deferred, not
  cancelled: build it (scoped: D_i free, D_e fixed) if the stratified α profile shows a b-range dependence.

### 7.4 Direction C: an out-of-sample model race on a held-out diffusion time

**Status: run on 12 Nov at class-median level (§12.2, three-way table). The stick–exchange model wins by about an order of
magnitude in χ². The text below is the plan as written beforehand.**

- **Question.** Which model family (permeable cells, sticks with exchange, soma + sticks) predicts a diffusion time it
  was not fitted to?
- **Why now.** On CDMD the held-out-Δ test failed for a trivial reason: one Δ cannot identify the parameters. With four
  Δ in WAND, fit two or three and predict the others, including extrapolation to the shortest and longest.
- **Design.** Same voxels, same noise model, same nuisance treatment for each family; score by held-out log predictive
  density per shell. Existing NEXI/SMEX code is in `analysis/cdmd_cohort/nexi_comparison/`.
- **Prior art.** In-sample AICc ranking on CDMD (Mezzano et al.). Held-out-Δ scoring was not found.
- **Fail modes.** All families predict equally well inside 18–55 ms (then the window is too narrow to discriminate, and
  that is itself the input to §7.5); magnitude noise floor.
- **Outcomes.** A clear loss for closed cells answers the owner's 23 Oct question ("is there even any value to this
  approach over analytical models") in the negative for grey matter and redirects the library toward tissues that are
  packed isotropic cells (tumours, the method's original clinical target). A win or draw justifies continuing.

### 7.5 Direction D: design for discrimination, replacing stand-alone Fisher optimisation

- **Question.** Which added measurement best separates the rival explanations of the same two-Δ data?
- **Method.** For each candidate (δ, Δ, b) in the universal library, compute the predicted signal under (i) the
  library posterior and (ii) the fitted stick-exchange model, per region. Rank candidates by the divergence in units
  of achievable noise (a T-optimal or mutual-information criterion over model index). The library already holds every
  δ from 1 to 30 ms, so "vary δ at fixed Δ" and "add a short Δ" can be compared directly. A subagent proposed the
  same objective independently (mutual information between model index and data; `agent_reports/G3`).
- **Expected answer [I].** A shorter Δ (≈ 6–10 ms) and/or a short δ at fixed Δ: closed cells with fast exchange and
  open neurites with slow exchange agree at 19 and 49 ms by construction and should part company where restriction is
  not yet complete.
- **Prior art.** CRLB designs within one model (Uhl; Farooq); none for discrimination between grey-matter models.
- **Use.** This is the principled way to choose the next rat protocol, and it gives the PI a Fisher-flavoured design
  product that does not rest on a single rejected model. The existing Fisher machinery (`madi/fisher_crlb.py`) supplies
  the within-model term.
- **Fail mode.** The most discriminating points need gradients or SNR the 9.4 T sequence cannot deliver below
  b ≈ 2500; check feasibility arithmetic first (b = 2500 at δ 5, Δ 10 ms needs ≈ 410 mT/m).

### 7.6 Direction E (ambitious; keep alive): a ground-truth ladder ending in "alive, then dead"

The method's name claims metabolic activity. Nothing in reach on public data can test that. The scanner can, in steps
where each rung is cheap and each failure is interpretable.

1. **Null phantom for the sequence.** Free water or agarose at Δ 15 versus 40 ms, all b: the ratio must be 1. This is
   the planned-but-skipped phantom test. Until it passes at the b-values used, no Δ effect from the FSE sequence can be
   trusted. Hours.
2. **k = 0 control with restriction.** A water-in-oil or water-in-fluorocarbon emulsion with micron-scale droplets, or
   packed microbeads: restricted, non-exchanging, size measurable by microscopy. The library must return k_io ≈ 0 and
   the right size. If it returns tens of s⁻¹, the restriction model or the sequence is wrong, and that is known before
   any animal is scanned.
3. **Countable-truth cells.** A packed suspension of roughly spherical cells in which count, mean cell volume and
   packing fraction are measured independently (Coulter counter or haematology analyser), tonicity changes volume at
   fixed count, and permeability can be changed genetically. Best candidate: pellets of one cultured cell line with and
   without aquaporin over-expression (same size, different permeability), plus an osmotic series. Red blood cells are
   the classic object for time-dependent diffusion (Latour et al., *PNAS* 1994 **[L3]**) but fail as a *first* test
   for the reasons in §7.9; keep them, as carbon-monoxide-saturated cells at haematocrit ≥ 0.6, for a later stress test
   of the single-D₀ assumption. Room-temperature D₀ is handled by the scaling law.
4. **Alive, then dead (only with temperature control).** One terminal session: repeated in-vivo blocks for the null
   distribution, euthanasia in the magnet, repeat for 30–60 min with brain temperature clamped or measured and
   corrected through the scaling law, plus a sham animal.
   - *Invariance check:* true cell count cannot change in minutes. If the fit is doing cytometry, swelling should
     appear as V and v_i rising together at constant ρ; a move in ρ measures residual degeneracy.
   - *Mechanism:* both readings of exchange predict k_io falling; they differ in size (collapse if ATP-dependent
     transport dominates; a change explained by swelling and temperature if exchange is passive). The contrast is
     quantitative, so it needs the temperature control to mean anything.
- **Prior art.** Ouabain and osmotic manipulations with low-field exchange NMR ex vivo (Williamson et al.); kurtosis
  time dependence in stroke (Lampinen et al., *Magn Reson Med* 2021;86:754 **[L3]**). No first-hour, temperature-corrected
  post-mortem series with a size-and-exchange model was found **[L3, limited search]**.
- **Why keep it alive rather than start it.** Rungs 1–2 are cheap and gate everything else, so they go ahead now.
  Rungs 3–4 depend on a sequence trusted at more than two Δ, on temperature control, and on §7.2: if V and k_io track
  the window, the readout must be the dimensionless groups, and the biological question has to be re-posed.

### 7.7 Direction F: the paper

Working title: *What a second diffusion time does and does not identify in simulation-library models of grey matter.*

- Content: the two-Δ result in prior-free form; the ln(ρ/V) decomposition; "repeatable is not identifiable"; nuisance
  marginalisation (amplitude, D₀); measured-noise misfit; the restriction-offset decomposition of k_io; WAND
  replication with the window-tracking test; honest statement of what remains apparent.
- Corrections to carry: drop "prior-dominated"; restate the Δ19 k_io sentence as estimator bias; narrow the "single
  diffusion time" novelty claim; add Chan 2025, Lee 2025, Dong 2025, Hill 2021, Nedjati-Gilani 2017, Jallais 2025.
- Before submission: re-audit the `_rhoV2x` numbers (the 24 Oct audit predates the refit); read Dong 2025 and Lee 2025
  in full; merge or close PR #9 (fit-S0 weighting).

### 7.8 Other ideas preserved (not on the shortlist, with reasons)

| Idea | Source | Why not now | Revisit if |
|---|---|---|---|
| Matched-q ratio: compare S(Δ49, b 4250) with S(Δ19, b 1500), and b 9850 with b 3450 (equal q), a model-free statistic in which closed-cell restriction cancels at long times | G1 | Cheap; worth adding to the paper's model-free figure, but not decisive alone | Always: include in §7.3 |
| Repeatability–shrinkage diagnostic as a stand-alone, model-agnostic method paper (apply to NODDI, SANDI, NEXI on CDMD rescans) | 1 Nov #3; G3 | Needs fits of other models with stated priors; second paper, not first | After the main paper; no prior statement found in print |
| Replicate-residual decomposition (cross-scan residual products) to size the discrepancy term | G3 | Folded into §7.3 | — |
| Residual-subspace analysis: PCA of nine-shell residuals over all voxels, matched against signatures (amplitude, D₀, stick, dot, polydispersity) | lead | Useful once nuisances are in; may show the misfit is 1–2 dimensional | If misfit persists after amplitude + D₀ |
| Polydispersity as the source of amplitude > 1 | probe (d) | Suggestive only | If residual-subspace analysis points to it |
| Transfer prior: learn regional geometry from a two-Δ cohort and apply to legacy single-Δ data (e.g. the Mayo glioma set) | lead | Tumour geometry is the thing that changes; valid only in normal-appearing tissue | If single-Δ clinical data must be used |
| Refit with v_i restricted to 0.75–0.85 from independent ECS values | G5 | Superseded by free-D₀ finding that v_i is not robust | — |
| Impermeable-emulsion and AQP1-pellet phantoms | G2 | Part of §7.6 | — |
| Histology-registered stereology for ρ | G2, L6 | ρ is 10× from literal counts; correlation would reflect anatomy gradients | If window test shows stable V |
| Two-diffusivity (D_i ≠ D_e) walker and library slice | 2 Nov memo | Days of development plus HPC; first-order answer available by scaling | If scaled D₀ + amplitude leave misfit that D_i ≠ D_e predicts |
| Residence-time recording in the walker; non-exponential dwell times | 1 Nov #12 | Blocked by design in the build | If k_io tracks the window |
| Joint diffusion–relaxation library | 1 Nov #13 | Two more axes | If amplitude > 1 traces to compartment T₂ |
| Oscillating-gradient or double-diffusion-encoding libraries | L2 | New simulator physics and sequences | If §7.5 shows PGSE cannot discriminate within hardware limits |
| Springer gap: digitise his decay curves or ask for them | R3 | Blocked on data | An email is cheap; send it |
| Bretthorst-style hybrid posterior | 27 Oct review | Review found posteriors no sharper than production | If the lab's Bayes toolbox needs a MADI demo |
| BENCH-style change inference | 1 Nov #18 | Fallback framing | If absolute parameters are window-dependent |
| Tumour application as the library's natural home | lead | Needs two-Δ tumour data (none public found) | If §7.4 goes against closed cells in grey matter |

### 7.9 Red-team outcomes

Three subagents were asked to break the lead proposals (`agent_reports/T1…T3`). The lead also tried to break two of
them with data (probes c and d). What survived and what changed:

**Window-tracking test (T1): worth running, in revised form.**
- *Hit that landed.* A time-independent signal deficit (a non-exchanging stick fraction, an amplitude error) could
  produce the same constant-dimensionless-group signature as a scale-free medium. Tracking is therefore not unique
  evidence of scale-free structure; it would show only that V and k_io are not tissue constants. The null simulations
  in §7.2 exist to bound this.
- *Hit that landed.* The long WAND pair has three usable measurements; with a free amplitude its volume is set by the
  prior. Pair fits were demoted to a secondary arm and an out-of-sample prediction made primary.
- *Correction.* The predicted ratio is a band (2.6–4.0), not 3.2. The rat-versus-human cortex comparison implies an
  exponent near 2.9 rather than 1.5, and k_io barely differs (rat/human ≈ 1.03), which mildly disfavours pure
  tracking. The cross-species coincidence is a prompt for the test, not evidence.
- *Not answered by reasoning.* The direction of the noise-floor bias in the long pair.

**Free diffusivity and amplitude (T2): the identity holds; the interpretation was trimmed.**
- The scaling identity is exact for finite δ. What is invariant is the efflux rate; the implied permeability scales
  with α^(1/2).
- With structured misfit present, the χ² gain from α alone is modest once residual variance is accounted for; α and the
  amplitude are partial substitutes (each removes ≈ 10 χ² in cortex, together ≈ 14). "D₀ is 1.8" is not defensible;
  "volume and packing are conditional on D₀, and the data prefer a scale below 1" is.
- Alternatives that also give α < 1: non-exchanging anisotropic compartments, two diffusivities, size dispersion,
  geometry mismatch. The stratified α profile was added to §7.3 to separate them.
- Skipping the two-diffusivity walker outright was judged unjustified; it is now deferred with an explicit trigger.
- A point for the paper: independent extracellular-space estimates (≈ 20%) imply v_i ≈ 0.8, between the α = 1 and
  α = 0.6 fits; an external prior on v_i would effectively choose α.

**Polydispersity as a source of spurious exchange (probe d): refuted.** Non-exchanging size mixtures return k_io ≤ 5
s⁻¹. Within the closed-cell family, the fitted exchange is not produced by size dispersion.

**Ground-truth experiments (T3): the ladder stands; two rungs were rebuilt.**
- *Red blood cells are a poor first countable-truth object.* Intracellular diffusivity (≈ 0.65 µm²/ms) against plasma
  (≈ 3) is exactly the asymmetry a single-D₀ library cannot represent; the biconcave shape has S/V = 0.72 µm⁻¹ against
  1.08 for the equal-volume sphere (Latour et al., *PNAS* 1994, abstract level), which moves the fit along the very
  ln(ρ/V) axis under test; water-accessible packing at haematocrit 0.45 is ≈ 0.32, below the library floor; deoxygenated
  haemoglobin at 9.4 T adds a Δ-dependent decay that mimics exchange; the inhibitor pCMBS changes the activation
  energy and is not a clean permeability lever. A failure would not say whether the model or the phantom was wrong.
- *Alive-then-dead is confounded as written.* Brain temperature falls after death (D₀ ≈ −2.2% per K; a 5 K drop moves
  fitted V by ≈ −16% and k_io by ≈ −12%, the size of the predicted effects); blood deoxygenation adds
  susceptibility-driven Δ dependence; and both camps predict k_io down and V up, differing only in magnitude. It needs
  temperature held within ≈ 0.5 K or measured and corrected, an alive-state null block, and a sham animal. No published
  first-hour, temperature-corrected exchange time course was found, so the experiment would be new, but it is not the
  clean discriminator first claimed.
- §7.6 above is written in the revised form.

---

## 8. Ranking, recommendation, decision criteria

**This section is the morning's ranking, written before the window test was run. §12.6 supersedes it where they differ:
directions A and C are done, the recommendation to avoid high b on the rat scanner is withdrawn, and the two-diffusivity
walker is dropped rather than deferred.**

Scores are the lead's judgement on a 1–5 scale: value of what it could teach, fit with the project, and (inverted)
work to a decisive answer.

| Rank | Direction | Value | Fit | Effort to decisive answer | Notes |
|---|---|---|---|---|---|
| 1 | **B. Nuisance-robust reanalysis** (§7.3) | 4 | 5 | ~1 week, data on disk | Protects the abstract's claim before the talk; needed for any paper |
| 2 | **A. Window-tracking test on WAND** (§7.2) | 5 | 4 | ~1–2 weeks incl. download and prep | Decides what V and k_io mean; either outcome is publishable |
| 3 | **F. Paper** (§7.7) | 4 | 5 | 3–5 weeks after 1–2 | The owner's stated goal |
| 4 | **C. Held-out-Δ model race** (§7.4) | 4 | 4 | +1 week on top of A | Answers "value over analytical models" |
| 5 | **D. Discrimination design** (§7.5) | 4 | 5 | ~1 week in silico | Chooses the next rat protocol; satisfies the Fisher expectation |
| 6 | **E. Ground-truth ladder** (§7.6) | 5 | 3 | rungs 1–2: days; rungs 3–4: months | Only route to the metabolic claim; rungs 3–4 weakened by red-teaming and gated on temperature control |
| — | Stand-alone CRLB optimisation; WM library; emulator; pooling; D_i ≠ D_e walker now | ≤ 2 | — | — | Drop or defer (below) |

**What I would do first.** B and A together, in that order of start, because B's machinery (nuisances, noise,
discrepancy) is what A needs to be believable.

**The ambitious direction I would keep alive.** E, with rung 1 (water-phantom Δ null) run at the next scanner session
regardless of anything else, because it also gates every rat result already on disk.

**What I would drop or defer, and why.**
- *Stand-alone Fisher/CRLB protocol optimisation.* Occupied ground for grey-matter exchange, and a local bound under a
  model rejected at the noise level. Keep the machinery; point it at discrimination (§7.5).
- *White-matter library.* Large build; analytical models already do well there; the PI agreed the model does not apply.
- *Two-diffusivity walker now.* Superseded for the moment by scaling.
- *Emulator; hierarchical pooling as a substitute for Δ.* Reasons in §3.3.
- *Polishing FSE-DWI at b ≥ 4000 before doing science.* The counting argument says time diversity beats b range: a
  protocol of four Δ at b ≤ 2500 is predicted to be informative and lies inside the range where the sequence already
  works. Verify that prediction in silico (collision census) before scanning.
- *Further work on the Springer gap without his data.*

**Evidence that would change these calls.**

| If… | then… |
|---|---|
| WAND shows V and k_io stable across windows (ratios within ~1 ± 0.3 after controls) | Raise histology validation and precision design; the cytometric reading earns its keep |
| WAND shows tracking | Drop ρ/V validation plans; lead the paper with the window result; E's readout becomes dimensionless groups |
| Full-cohort reanalysis shows no two-Δ advantage at five shells with nuisances free | Withdraw the acquisition recommendation; the paper becomes a cautionary identifiability study |
| α is well identified with low-b shells and near 0.6 | Report D₀ as a fitted quantity; revisit D_i ≠ D_e only if misfit remains |
| Closed cells lose the held-out-Δ race decisively | Move the library to packed-cell tissues (tumour, phantoms); stop grey-matter interpretation |
| The water-phantom Δ ratio is not 1 | All rat Δ comparisons are suspended until the sequence is fixed |
| The k = 0 phantom returns k_io ≫ 0 | The restriction model (or sequence) is wrong at the root; fix before any biology |

---

## 9. Unresolved questions

1. Is fitted V a tissue property or a window property? (§7.2)
2. What produces amplitude > 1: too-fast low-b decay from D₀ = 3, size heterogeneity, compartment T₂ at TE 77 ms, or
   something in the b = 0 images? Do the b < 1500 shells settle it?
3. Is D₀′ ≈ 1.7–1.9 a real intrinsic diffusivity or a stand-in for unmodelled geometry?
4. Why does the very-high-b tail (b 13,500 and 17,800) fit so badly, and is it stick-like or dot-like?
5. Why do Springer's cortical values disagree by ~10× (needs his curves)?
6. Why is single-Δ19 cortical k_io anti-correlated with the nine-shell value across subjects (r = −0.92)?
7. What is the b = 50 excess?
8. Does the rat two-Δ narrowing survive the residual b ≥ 4000 artefact and a fine library (n_eff 13.7)?
9. Which Lee et al. 2025 prefactor is right, and where does the kurtosis peak sit for these tissues?
10. Do the submitted `_rhoV2x` numbers pass the same audit as the 24 Oct draft?

---

## 10. Gaps in source access

- The chat that *produced* the 1 Nov report is not accessible from this environment; only its exported document and
  the 2 Nov brief are. The "Diffusion MRI Atlas" vault it cites (notes in double brackets) was not found on disk.
- No submission receipt was found; "submitted version" is inferred from file dates and the title quoted on 2 Nov.
- Web search was rate-limited for most of the session. Consequences: many sources are abstract-level (marked **[L3]**);
  Dong 2025, the Lee 2025 full text, the three-site exchange preprint (bioRxiv 10.1101/2025.05.27.655493), the
  Uhl 2026 journal record, Şimşek 2026 and the post-mortem diffusion literature were not read (Latour 1994 at
  abstract level only); the
  "no precedent found" statements in §6.4–6.5 carry moderate confidence only.
- MADI I/II were not re-read today (PDFs are in `docs/papers/`); their values are quoted from project documents.
- WAND file-level details (complex data, Δ label 17.3 versus 18 ms, session counts) and access to the ex vivo rat
  dataset are unverified.
- Today's probes use three subjects, coarse α and amplitude grids, the coarse ρ/V grid for the D₀ probe, and no
  low-b shells. They are pointers, not results to cite.

---

## 11. Reproducing today's probes

From the repository root, with an output directory `OUT` outside the repository:

```
PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/amp_probe.py   OUT   # (a), part of (b); ~8 min
PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/amp_matched.py OUT   # (b) matched arms; ~10 min
PYTHONUTF8=1 python scripts/prepare_protocol_library.py --output OUT/lib_d8_D19-49_allb.npz \
    --pairs 8,19 8,49 --b-values 0 500 1000 ... 12000                           # all 25 grid b-values
PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/d0_probe2.py   OUT   # (c), (d), restriction offset; ~4 min
```

The scripts import `analysis/two_delta_hypotheses/core.py` and read `outputs/shells_*.npz` and
`outputs/a3_noise_splits.csv` from that folder. They write only to `OUT`. Logs of today's runs are in
`analysis/post_abstract_strategy/probes/outputs/`.

---

## 12. Continuation, afternoon of 12 Nov: one-subject reanalysis and the window test

Run after the owner asked for the investigation to continue on one or two subjects. Execution was delegated to Haiku
subagents (reports `agent_reports/X1…X6`, `L11`, `L12`, `T4`, `D1`); design, interpretation and decisions are the lead's.
Scripts: `analysis/post_abstract_strategy/probes/`. Outputs and logs: `analysis/post_abstract_strategy/work/`. New
public data downloaded: Connectome 2.0 `ds007739` (CC0, 1.25 GB) to `data/subjects/connectome2_ds007739/`; WAND
AxCaliber series for two subjects (320 MB) to `data/subjects/wand/`. Everything in this section is tagged **[N2]**:
new, exploratory, one CDMD subject (sub-002) unless stated, coarse parameter grids, not audited beyond one subagent
fact-check.

### 12.1 One-subject nuisance-robust reanalysis (CDMD sub-002, real-valued, 600 grey-matter voxels, fine library)

Script `cdmd_one_subject.py`; digest `agent_reports/X2_one_subject_digest.md`.

- **b-value scale is right.** CSF in eroded lateral ventricles has apparent diffusivity 3.18 (Δ19) and 3.20 µm²/ms
  (Δ49), in the 3.0–3.2 range expected for free water at body temperature. So a diffusivity scale below 1 in tissue is
  not a b-calibration error. (If 3.2 is right, the library value D₀ = 3.0 is slightly low for free water; not verified.)
- **Thermal noise and model discrepancy per shell.** Thermal SD of a shell average is 0.0038–0.0062 on the nine
  analysis shells. The replicable
  (model) part of the nine-shell residual, from cross-products of odd/even half residuals, has SD 0.0031–0.0138, i.e.
  0.74–2.97× thermal; largest at Δ19 b 1500 and Δ49 b 9850. Median nine-shell χ² at thermal noise is 30.8 (regions
  19.8–43.7). This replaces the single σ_m with a measured two-part error model.
- **The two-Δ advantage survives every nuisance treatment in this subject.** Posterior SD/mean, median over voxels,
  likelihood σ_m, tiers T0 (a = 1, α = 1) / T1 (amplitude free) / T2 (amplitude and diffusivity scale free):

  | Protocol | ρ: T0 / T1 / T2 | V: T0 / T1 / T2 |
  |---|---|---|
  | Δ19 (3) | 0.80 / 0.81 / 0.89 | 0.63 / 0.63 / 0.79 |
  | Δ49 (3) | 0.96 / 0.96 / 1.16 | 1.10 / 1.11 / 1.24 |
  | Mixed A (3) | 0.37 / 0.51 / 0.70 | 0.27 / 0.30 / 0.46 |
  | Mixed B (3) | 0.37 / 0.42 / 0.63 | 0.24 / 0.24 / 0.39 |
  | Δ19 (5) | 0.72 / 0.73 / 0.84 | 0.63 / 0.64 / 0.79 |
  | Δ49 (4) | 0.85 / 0.85 / 1.02 | 1.05 / 1.06 / 1.17 |
  | Mixed (4) | 0.19 / 0.25 / 0.34 | 0.22 / 0.24 / 0.34 |
  | Mixed (5), two variants | 0.19, 0.17 / 0.24, 0.22 / 0.34, 0.28 | 0.19, 0.15 / 0.19, 0.17 / 0.33, 0.31 |
  | All nine | 0.13 / 0.18 / 0.24 | 0.12 / 0.13 / 0.30 |

  Single-Δ over mixed, at matched shell count: ρ 2.4 / 1.9 / 1.6 at three shells and 4.0–4.4 / 3.1–3.5 / 2.7–3.0 at
  four to five shells; V 3.4 / 3.2 / 2.4 at three shells. With the measured-noise-plus-discrepancy likelihood every
  ratio is larger (ρ 2.8–5.6, V 2.5–5.9). The smallest ratio anywhere is 1.55. **Reading [I]:** within the model, the
  abstract's protocol claim is safe. The morning probe's worry about three-shell ρ is confirmed in size (ratio falls
  from 2.4 to 1.6 when amplitude and diffusivity are freed) but the advantage does not vanish.
- **The diffusivity scale is not identified, and is not a single number.** With α free, its posterior is essentially
  its prior (mean 0.74–0.82, SD 0.17–0.19 on a flat 0.5–1.1 grid). Profiled on shell subsets it disagrees with itself:
  cortex prefers 0.75 on b ≤ 3450 and 1.20 on b ≥ 3450; cerebellar cortex the reverse. **This withdraws the morning's
  "best D₀ ≈ 1.7–1.9" (§4.3c).** What remains true: fitted V and v_i are conditional on the assumed D₀, and no single
  D₀ repairs the fit. That pattern is what a geometry or two-compartment mismatch gives, not a wrong free diffusivity.
- **Amplitude above 1 is general.** Across all 14 CDMD subjects (class-median fits from the 2 Nov extractions) the
  free amplitude is 1.11 ± 0.06 (above 1 in 13 of 14; one subject at 1.00).
- **The "real-valued" data are not floor-free.** In CSF, where the true signal is zero for b ≥ 2400, the real-valued
  mean is 0.55–0.76 σ (magnitude data: 1.25 σ). In tissue with S/σ above about 1.3 no positive bias is detectable
  against the magnitude data. Per-volume σ (as a fraction of the b = 0 signal of the voxel) differs by region: 0.020
  in cortex, 0.045–0.047 in putamen, hippocampus and thalamus. Consequences: where S/σ < 1 the real-valued mean is
  biased upward (in this subject only hippocampus, at b ≥ 6750, falls below 1); a single noise level for all regions
  is wrong by more than 2×.

### 12.2 The window test: Connectome 2.0 (Δ 13/30 ms) against CDMD (Δ 19/49 ms)

**Design.** `ds007739` uses exactly the CDMD b-values at shorter diffusion times (δ 6 ms; t = 11.0 and 28.0 ms, against
16.3 and 46.3 ms), TE 53 instead of 77 ms, 2 subjects, raw magnitude data (parameters from the README and sidecar
files of the dataset). Both datasets were pushed through one
pipeline: per-volume noise from the odd/even split of the b = 50 shell; second-moment floor correction; one
grey-matter-like voxel rule applied over the whole brain; protocol-matched 2× libraries; nine shells. A decision rule
was written before fitting (`work/WINDOW_TEST_PREREGISTRATION.md`) after null simulations
(`work/window_null_sims.log`): a tissue property predicts V and k_io ratios of 1; pure window-tracking predicts 0.51
and 1.57; fixed cells contaminated by 10–20% sticks, a dot, amplitude or D₀ errors, or size mixtures give V ratios
0.73–1.17 and k_io ratios 0.75–1.18.

**Result (matched whole-brain comparison, `work/window_test_matched.log`, report X5).**

| | CDMD sub-002 (magnitude, whole-brain class) | C2 sub-02 | C2 sub-03 |
|---|---|---|---|
| Class voxels | 36,743 | 38,772 | 40,798 |
| V (pL), class median, a = 1 / a free | 0.754 / 0.882 | 0.402 / 0.372 | 0.372 / 0.402 |
| k_io (s⁻¹), a = 1 / a free | 75 / 60 | 70 / 80 | 90 / 85 |
| ρ (10⁶/µL), a = 1 | 1.25 | 1.93 | 2.28 |
| v_i, a = 1 | 0.94 | 0.78 | 0.85 |

- **Fitted volume halves.** V(C2)/V(CDMD) = 0.42–0.58 in every variant: both C2 subjects; three floor corrections;
  amplitude fixed or free; class-median, voxel-MAP and voxel-posterior-mean summaries; cortex-like and striatum-like
  sub-classes; with the highest one or two shells dropped; with the C2 noise map scaled by 0.7–1.3; against CDMD
  magnitude or real-valued data. Across the 14 CDMD subjects V is 0.754 ± 0.033 pL (range 0.70–0.82; region-balanced
  sample), so the C2 values (0.37–0.40) are about eleven between-subject SDs away.
- **Exchange rate does not track consistently.** Against CDMD magnitude data, k_io(C2)/k_io(CDMD) is 0.93–1.20 with
  the amplitude fixed and noise-corrected data and 1.1–1.6 with a free amplitude (0.93–1.31 and 1.2–1.8 against the
  real-valued data; 0.93–1.8 over all 72 variant rows). It also moves with the assumed C2 noise level (60 to 105 s⁻¹
  for a 0.7–1.3 noise scale, amplitude fixed). The pre-registered conjunction (V ratio < 0.65 **and** k_io ratio >
  1.3) is therefore **met with a free amplitude and not met with the amplitude fixed and noise-corrected**: the
  volume half passes everywhere, the exchange half depends on the analysis choice. I treat the exchange half as not
  established. The first, unmatched run (CDMD as a 379-voxel
  region-balanced sample) did meet it (k_io ratio 1.5–2.0); that was a voxel-composition artefact on the CDMD side
  and is superseded.
- **b-scale checked in C2 as well:** eroded-ventricle CSF diffusivity 3.18 (Δ13) and 3.12 (Δ30) in sub-03 (71
  voxels; an ad-hoc check by the lead that was not saved to a log. The logged, looser "CSF-like" medians are 2.8–2.9
  for C2 and 2.95–2.98 for whole-brain CDMD, lower because of partial volume).
- **A cell fitted to one dataset fails on the other.** The CDMD-fitted entry, evaluated at the C2 timings, misses the
  C2 class-median signals with χ² ≈ 49–50 (σ_m units; C2's own fit 0.8–0.9); the reverse gives 18–24. One entry for all
  18 shells gives χ² 14–16 against 1.2 for two separate entries, and lands at k_io 100–110, V 0.44 pL, v_i 0.94.

**Model-free view (matched class medians).** Signal at b = 4250 s/mm² (short-Δ value interpolated between b 3450 and
4750): 0.106 at t = 11 ms (C2), 0.093 at 16.3 ms (CDMD), 0.091 at 28 ms (C2), 0.081 at 46.3 ms (CDMD): a slow,
monotone decline. As a power law S ∝ t^−ν the exponent is 0.19 from first to last, 0.17 within C2 (11 → 28 ms) and
0.13 within CDMD (16.3 → 46.3 ms); consecutive points that mix the two datasets are uneven (0.35, 0.03, 0.24), which
is the size of the dataset offset. At b ≈ 2400 the signal changes by under 4% across the four times. The
closed-cell model at CDMD-fitted parameters predicts something qualitatively different: a large *rise* from 11 to
16 ms (restriction completing) followed by a fall. The same slow decline appears within one scanner and one TE in
WAND: ν = 0.20 and 0.17 between Δ 18 and 30 ms at b = 4000 (two subjects, uncorrected magnitude; signal ≈ 0.10,
above the floor under either noise estimate).

**Three-way model race on the matched signals (`work/matched_models.log`, report X6).** χ² in σ_m units, amplitude
fixed, all class voxels, C2 sub-02 / sub-03:

| Model (joint parameters) | Separate fits (CDMD + C2 summed) | One parameter set, 18 shells | Out of sample CDMD → C2 | Out of sample C2 → CDMD |
|---|---|---|---|---|
| Cell library (3) | 1.2 / 1.2 | 16.4 / 14.4 | 50 / 49 | 24 / 18 |
| Cell library + non-exchanging stick (4) | 0.6 / 0.6 | 8.7 / 8.4 | 50 / 49 | 14 / 10 |
| Stick–exchange model, finite-pulse SMEX (4) | 1.2 / 1.1 | 3.3 / 2.3 | 5.6 / 3.6 | 4.3 / 2.8 |

- The stick–exchange model predicts a diffusion-time window it was not fitted to 9–14 times better than the cell
  library in one direction (CDMD → C2) and about 6 times better in the other, with one more parameter. Its joint fit
  is 2–3 times its summed separate fits, against about 13 times for the cell library.
- Adding a non-exchanging stick to the cell library does not rescue it: the joint fit improves (16 → 8.5) but pushes
  k_io to the library maximum (125–130 s⁻¹) with a 7.5–10% stick fraction; CDMD → C2 prediction is unchanged (50/49)
  and C2 → CDMD improves only to 14/10.
- The stick–exchange model's own parameters are **not** well determined: separate fits give t_ex ≈ 69 ms (CDMD) and
  17–18 ms (C2) on the earlier unmatched signals (34 ms for CDMD on the matched signals); the joint fit gives 22 ms
  (D_i at its bound) or 28 ms (free amplitudes); in the cortex-like sub-class joint fits range from 1.6 to 12 ms and
  separate fits from 1.7 to 58 ms. It describes the signal across windows; it
  does not deliver a stable exchange time from these shells. That agrees with Chan et al. 2025 and Dong et al. 2025.

**WAND fits are not usable yet.** Without a b = 50 shell the noise estimate (from the b = 2200 split) is 2.7–4.2× the
CSF-floor estimate, the floor correction zeroes the high-b shells, every amplitude-fixed fit sits at the library
maximum (k_io 125–130), and one subject shows
7–10 mm apparent shifts between series. Only the model-free exponent above is quoted. Doing WAND properly needs a
real noise map and motion/eddy correction.

### 12.3 What the red team did to the claim (report T4)

- Verified in code: Δ-to-library matching, identical entry ordering across libraries, t = Δ − δ/3.
- Weaknesses it found: the two datasets originally used different noise estimators and voxel selections (fixed by the
  matched rerun); C2 is raw data with rigid b = 0 registration only; the pre-registration's tracking arithmetic used
  a geometric-mean shortcut (it gives the same 0.51 and 1.57 to two digits as averaging the per-Δ predictions); the
  sub-class analysis was added after the rule was written; the header time in the rule file ("~13:50") is wrong (the
  file was written at 13:41, before the first C2 maps at 13:47); the null simulations were not conditioned on the
  observed CDMD fit. On that last point the red team ran its own conditioned null (CDMD-like cell plus 10% stick: V
  ratio 0.73, k_io ratio 1.11), which still excludes the observed volume ratio.
- Its counter-test (one cell plus a common stick fraction fits both datasets "nearly as well" as two cells) was rerun
  on matched signals as the middle row above: it helps the joint fit (16 → 8.5) and the C2 → CDMD prediction (24/18 →
  14/10), leaves the CDMD → C2 prediction at 50/49, and pins k_io at the library edge.
- Its TE-free point stands: within C2 alone (one TE, one subject) the short-versus-long contrast contradicts the
  CDMD-fitted cell, so the mismatch cannot be put down to TE or cohort alone.
- Wording it judged defensible, adopted here: the library returns about half the cell volume for the shorter
  Connectome 2.0 timings; the protocols also differ in TE, subjects, scanner and preprocessing; attribution to
  diffusion time is probable, not established.

### 12.4 Literature added this afternoon

- **Lee et al. 2025** (kurtosis peak), full HTML read by a subagent: t_peak = √((6/5)·t_c·t_r), t_c = R²/D₀ with the
  sphere radius and extracellular diffusivity, t_r the intracellular residence time; valid for barrier-limited
  exchange; validated on packed spheres only. The 2 Nov memo's constant is the right one. **[L2]**
- **Dong et al. 2025** (*NeuroImage* 314:121258; PMC12270005), full HTML: "In vivo cortical microstructure mapping
  using high-gradient diffusion MRI accounting for intercompartmental water exchange effects"; CDMD, 13 adults,
  Δ 19/49; SANDIX with voxelwise MCMC; cortical t_ex ≈ 25 ms; the authors say the protocol lacks sensitivity to
  estimate soma radius and exchange jointly (a subagent adds, as its own reading, that the two Δ constrain t_ex mainly
  within about 19–49 ms). **[L2]**
- **Ramos-Llordén et al.**, *Nat Biomed Eng* 2026;10:309–324 (online 2025), doi:10.1038/s41551-025-01457-x: the
  Connectome 2.0 paper; reports apparent axon diameter 2.45 versus 4.04 µm and apparent soma radius 8.52 versus
  9.26 µm between the Connectome 2.0 and 1.0 protocols. Published evidence that single-size estimates move with the
  protocol. **[L2; check which protocols before citing]**
- **Lee et al. 2020** (*NeuroImage* 222:117054): human cortex, t = 21–100 ms, b ≤ 1500; kurtosis decays as a power
  law with exponent ≈ 0.56, read as structural disorder along neurites rather than exchange. The subagent flagged that
  the sections of the paper disagree on the predicted exponent and that the time range came from the abstract; verify
  before citing. **[L2/L3]**
- **Three-site exchange model** (Williamson et al., bioRxiv 10.1101/2025.05.27.655493): theory; fast transmembrane
  rate 300 s⁻¹ and slow geometric rate 30 s⁻¹; apparent rate 140 → 40 s⁻¹ under simulated pump inhibition (read from
  v1 of that preprint; confirm the DOI before citing). **[L2]**
- Not found (moderate confidence): a fixed-b signal exponent in human cortex over 11–46 ms; a controlled
  demonstration that a single-size permeable-cell fit returns a protocol-dependent volume.
- Post-mortem and ischaemia time courses remain unread beyond abstracts; one abstract (Does et al. 2003) reports ADC
  rising by up to 24% in vivo and 50% post mortem as the diffusion time shortens from 9.75 ms to 375 µs, which needs
  the full text.

### 12.5 What this changes [I]

1. **The abstract's protocol claim holds; its cytometric reading does not, in grey matter.** A second diffusion time
   is what identifies the size-like parameter of the library, and that survives free amplitude, free diffusivity and
   a measured error model in one subject. But the volume so identified is about 0.75 pL at Δ 19/49 ms and about 0.4 pL
   at Δ 13/30 ms. A parameter that halves when the diffusion times shorten by a third is a property of the fit, not a
   cell volume. Cell density inherits the problem (ρ = v_i/V).
2. **The morning's "window-tracking" hypothesis is half right.** Size moves with the window by about the predicted
   amount. Exchange rate does not move as predicted; it is simply unstable (noise level, amplitude, voxel mix). The
   scale-free reading is not needed: a tissue with a large stick-like (neurite) component explains why closed cells
   cannot describe more than one window.
3. **The owner's 23 Oct question now has an evidence-based answer for grey matter.** On held-out diffusion times a
   four-parameter stick–exchange model beats the three-parameter cell library by 6–14 times in out-of-sample χ². The
   library has no demonstrated advantage over analytical models in grey matter. Its natural territory is tissue made
   of packed, roughly isotropic cells (tumours; cell pellets; phantoms), and its unique asset is exact finite-pulse
   simulation over all (δ, Δ, b), which can be used to test analytical models rather than compete with them.
4. **No model here yields a trustworthy exchange rate.** The cell library's k_io mostly offsets its own restriction;
   the stick–exchange t_ex spans 1.6–69 ms depending on window and fitting choices. Any "metabolic" reading of an
   exchange parameter in grey matter is premature on these data.
5. **The discriminating information sits at b ≥ 3500 and at short diffusion times.** Class-median signals at b ≤ 2400
   barely differ between windows. This reverses one morning recommendation: an in-house rat test of window dependence
   cannot be done at b ≤ 2500, so either the FSE sequence must be made reliable at b ≈ 4000–6000 or the test should
   use a vendor spin-echo or EPI diffusion sequence.

### 12.6 Revised recommendations (these supersede §8 where they differ)

| Rank | Action | Why | Effort |
|---|---|---|---|
| 1 | **Firm up the volume result on properly preprocessed data.** *(Done 13 Nov for sub-01, §12.9: the result survives. The request to Chan et al. is still open and is now the most valuable missing piece.)* OpenNeuro `ds006181` is Connectome 2.0 sub-01 with the group's preprocessed images; rerun the matched comparison on it, and on preprocessed versions of sub-02/03 if their pipeline can be run. Ask the authors of Chan et al. 2025 for the two-protocol, same-subject data. | Removes the largest remaining objections (raw data, different subjects). Decides whether the paper's second half is solid | Days; one email |
| 2 | **Write the paper with a two-part thesis:** (i) a second diffusion time identifies the size-like parameter of a simulation library (prior-free sets, nuisance tiers, measured error model); (ii) in grey matter that parameter depends on the diffusion-time pair, and a stick–exchange model predicts across windows far better. Run the full 14-subject version of §12.1 only when writing. | More honest and more useful than the abstract; all on public data. The May talk should already carry part (ii) | 4–6 weeks |
| 3 | **Point the library at tissue where its geometry holds.** Design, in silico, a window-stability test for packed-cell tissue (rat glioma or cell pellet): three diffusion times, b to 4000–6000; predicted outcome if the model is right is a volume ratio of 1 across pairs. Run the free-water and non-exchanging-phantom rungs of §7.6 at the next scanner session. | Gives the method a place to succeed or fail cleanly; uses the scanner the lab has | Phantoms: days. Animals: months |
| 4 | **Use the library as a referee for analytical models.** Fit SMEX to library signals (known k_io, V, finite δ) and map where its t_ex is biased; extend the null simulations to stick-with-exchange truths. | Unique capability; speaks to the whole field's unstable t_ex | 1–2 weeks in silico |
| 5 | **Redirect the Fisher work.** Not precision design for (k_io, ρ, V) in grey matter. Either discrimination design (which (δ, Δ, b) best separates cells from sticks-with-exchange: now known to be short Δ at b ≥ 3500) or precision design for a tissue where rank 3 shows the parameters are stable. | A bound computed under a model that fails across windows optimises nothing | After 3 |

**Dropped or deferred, with reasons updated.** A grey-matter cell library with a non-exchanging stick add-on (tested:
does not rescue); a two-diffusivity walker (no single-D₀ signature to chase; §12.1); hierarchical pooling; the emulator;
WAND as a decisive test until it is properly denoised and corrected; "alive then dead" in brain with this model (its V
and k_io are not tissue properties there). The "polish b ≥ 4000 later" advice from §8 is withdrawn (item 5 of §12.5).

**What would change these calls.** If preprocessed Connectome 2.0 data or the Chan et al. same-subject data give V
ratios near 1, part (ii) of the thesis falls and the cytometric reading regains standing. If a packed-cell tissue also
shows a window-dependent volume, the library's geometry or D₀ assumption is wrong at the root and rank 3 becomes a
negative result worth publishing. If SMEX fitted to library signals is biased in the same direction as its real-data
instability, rank 4 becomes the paper.

### 12.7 Known weaknesses of this afternoon's evidence

- One CDMD subject on the whole-brain side (the 14-subject spread comes from a region-balanced sample with a different
  voxel mix); two Connectome 2.0 subjects.
- Connectome 2.0 data are raw: no eddy-current, distortion or motion correction beyond rigid b = 0 registration
  (0.4–2.2 mm between runs); nominal b-values; gradient nonlinearity uncorrected. *(13 Nov, §12.9: tested on a third
  subject shipped raw and preprocessed; preprocessing does not change the fitted volume. Nominal b-values and
  uncorrected gradient nonlinearity of the b-value remain.)*
- TE differs (53 versus 77 ms); compartment T₂ differences could change apparent fractions.
- χ² values are in units of σ_m = 0.011, a tolerance, not a noise level; class-median noise is far smaller, so every
  joint fit is formally rejected and the comparison between models is relative.
- Library fits are on a discrete grid; V and k_io move in steps (V 0.372, 0.402, 0.435 …; k_io in steps of 5).
- The voxel rule is signal-based, not anatomical; "cortex-like" and "striatum-like" are labels of convenience.
- The pre-registered rule is met with a free amplitude and not met with the amplitude fixed and noise-corrected. The
  conclusion rests on the volume ratio and the out-of-sample comparison, both promoted to primary only after seeing
  that k_io did not behave consistently.
- The matched whole-brain comparison, the three-way model race and the sub-class split were all added after the first
  look at the data. They are controls and follow-ups, not pre-specified tests.

### 12.8 Reproducing the continuation

From the repository root (each writes only under `analysis/post_abstract_strategy/work/`):

```
python analysis/post_abstract_strategy/probes/refine_lib.py <all-b library> <output>     # 2x rho/V refinement of an extracted library
python analysis/post_abstract_strategy/probes/cdmd_extract_one.py sub-002 ses-01 real    # and: ... mag
python analysis/post_abstract_strategy/probes/cdmd_one_subject.py sub-002                # 12.1
python analysis/post_abstract_strategy/probes/cdmd_floor_bias.py sub-002                 # floor of the real-valued data
python analysis/post_abstract_strategy/probes/window_null_sims.py                        # gate
python analysis/post_abstract_strategy/probes/multi_run_prep.py c2 sub-02                # and sub-03; wand <sub>
python analysis/post_abstract_strategy/probes/cdmd_maps_prep.py                          # whole-brain CDMD maps
python analysis/post_abstract_strategy/probes/window_test_matched.py                     # 12.2 table
python analysis/post_abstract_strategy/probes/matched_models.py                          # three-way model race
python analysis/post_abstract_strategy/probes/cdmd_between_subject_spread.py             # 14-subject spread
```

Prefix each with `PYTHONUTF8=1`. All-b libraries are extracted with `scripts/prepare_protocol_library.py --pairs …
--b-values 0 500 … 12000`. `window_test.py`, `time_dependence.py` and `nexi_window_test.py` are the first, unmatched
versions and are kept for the record.

### 12.9 Preprocessed-data test of the volume shift (evening of 12 Nov to morning of 13 Nov)

Run because §12.6 rank 1 and §12.7 named raw Connectome 2.0 images as the largest objection to §12.2. Tagged **[N3]**:
new, one more Connectome 2.0 subject, rule written before any image was opened, executed by Haiku subagents
(reports `agent_reports/P1…P6`, `T5`), pivotal numbers recomputed by the lead (`probes/c2_sub01_lead_checks.py`,
`probes/c2_sub01_robustness.py`).

**Data.** OpenNeuro `ds006181` (CC0; 0.86 GB; now in `data/subjects/connectome2_ds006181/`): one subject (sub-01)
scanned with the `ds007739` protocol (δ 6 ms, Δ 13/30 ms, same b-values and directions, TE 53 ms, 2 mm), shipped as
four raw AP runs, a reverse-phase-encoded b = 0 run, a T1w image and one merged preprocessed 4D file (896 volumes;
per-volume b-value, direction, diffusion-time and phase-encoding files). No JSON sidecars, masks, noise map or
gradient-deviation file. The group's pipeline (github.com/Connectome20/Diffusion-PreProcessing-Pipeline-for-Distribution)
runs Gibbs removal, topup, eddy and gradient-nonlinearity unwarping with a Jacobian intensity correction; MP-PCA
denoising is optional and off by default. Which optional steps were applied to the shipped file is not stated, so it
was measured (below). Neither dataset says whether sub-01 is a different person from sub-02/sub-03; an image-based
check found no pair that looks like a repeat scan, with low confidence (report P5).

**Rule, written first.** `work/PREPROCESSED_TEST_PREREGISTRATION.md` (file time 18:57:24 on 12 Nov). At that moment
only metadata had been read; the image download had just been started and the first image files completed seconds
later (18:57:30 onwards; the preprocessed file at 19:01), maps at about 19:07, fits 19:16–19:24. Primary statistic:
class-median fitted V of preprocessed sub-01 divided by the CDMD sub-002 value (0.754 pL amplitude fixed, 0.882 pL
amplitude free), pipeline unchanged from `window_test_matched.py`. Six primary variants: three noise-floor treatments
(second-moment with the preprocessed data's own σ, "P-own"; Rician-mean inversion with σ rescaled to the raw level,
"P-rawsig"; none, "P-none") × amplitude fixed or free. Ratio ≤ 0.65 in all six = survives preprocessing; ≥ 0.85 in
all six = raw-data artefact; otherwise ambiguous. The same subject's raw runs go through the identical pipeline as
the control.

**What the preprocessing did to the images.**
- Scatter of the b = 50 shell (the σ estimate) falls by only 7% (σ_pre/σ_raw = 0.926 from mask medians, 0.958 as the
  median voxelwise ratio), so no strong denoising was applied; the temporal SD of the b = 0 volumes falls from 4.3% to
  2.7% of the b = 0 signal, as expected from eddy and motion correction.
- The noise floor is still there: in pure-CSF voxels the mean signal on the long-Δ shells with b ≥ 6750 is the same
  in preprocessed and raw images (F = 1.00 on identical voxels, the 41 common to both CSF-core sets; 1.04 and 0.94 on
  the two separately defined sets). So all three floor treatments count as primary.
- b-scale: CSF apparent diffusivity 3.12 (Δ13) and 3.04 µm²/ms (Δ30) in the preprocessed images (80 voxels), 3.07 and
  2.97 in the raw ones (111 voxels); sub-02 3.04/2.94; sub-03 3.11/3.06. The looser "CSF-like" median of the
  unchanged pipeline is 2.81 in both raw and preprocessed sub-01 (2.80 and 2.86 in sub-02/03).
- Raw runs needed rigid shifts of 0.13, 1.80 and 0.55 mm; the preprocessed file needed none. 0.004% of preprocessed
  voxels are negative (spline interpolation).
- **Procedural caveats (raised by the red team, T5).** (i) The ventricle mask first specified for the b-scale and
  floor checks (brain mask eroded a further 16 mm) left 1–6 voxels and gave 2.5–2.8 µm²/ms and F = 0.81; read
  literally, the rule's "uninterpretable" clause (CSF diffusivity outside 2.8–3.5) was triggered by that set. The lead
  replaced it, after the fits were known, by CSF-like voxels eroded one voxel within the filled brain mask. I judge a
  one-voxel set not to be a measurement and the replacement to be the check that was intended, but it is a post-hoc
  choice. (ii) The rule's text has no explicit branch for F ≥ 0.8 (it is implied; both the first value, 0.81, and
  the later ones, 0.94–1.04, fall in it). (iii) The rule defines the σ
  ratio ambiguously; 0.926 was used; 0.958 gives the same fits. None of the three changes the verdict, because all six
  variants agree.

**Result (`work/preproc_test.log`, report P3; class-median fits, 2× library, nine shells).**

| | CDMD sub-002 | C2 sub-02 (raw) | C2 sub-03 (raw) | C2 sub-01 raw | C2 sub-01 preprocessed |
|---|---|---|---|---|---|
| Class voxels | 36,743 | 38,772 | 40,798 | 37,481 | 33,381 |
| V (pL), a = 1: second-moment / Rician-mean / none | 0.754 / 0.754 / 0.815 | 0.402 / 0.402 / 0.402 | 0.372 / 0.402 / 0.402 | 0.402 / 0.372 / 0.402 | 0.372 (P-own) / 0.372 (P-rawsig) / 0.372 (P-none) |
| V (pL), a free: same order | 0.882 / 0.882 / 0.815 | 0.372 / 0.402 / 0.402 | 0.402 / 0.402 / 0.402 | 0.402 / 0.372 / 0.402 | 0.372 / 0.372 / 0.372 |
| V ratio to CDMD (÷ 0.754; ÷ 0.882) | 1 | 0.53; 0.42–0.46 | 0.49–0.53; 0.46 | 0.49–0.53; 0.42–0.46 | **0.49; 0.42** (all six variants) |
| k_io (s⁻¹), a = 1 / a free, second-moment | 75 / 60 | 70 / 80 | 90 / 85 | 80 / 80 | 95 / 90 (P-none: 80 / 80) |
| χ² of the CDMD-fitted cell on these signals (own fit) | — | 50.4 (0.85) | 49.2 (0.85) | 40.6 (0.19) | 39.2 P-own, 37.8 P-rawsig, 45.7 P-none (0.5–0.7) |

- **Verdict against the rule: the result survives preprocessing.** All six primary ratios are 0.42–0.49, against a
  threshold of 0.65. (Against the CDMD fit with the same floor treatment, P-none is 0.46 instead of 0.49.) Voxel-MAP
  and voxel-posterior-mean summaries give 0.46–0.53. The cortex-like and striatum-like sub-classes give 0.42–0.49 and
  0.46–0.49.
- **Preprocessing changes almost nothing in one person.** V(preprocessed)/V(raw) is 0.92–1.00 (at most one grid step);
  class-median signals without floor correction differ by +0.5 to +0.8% on seven shells and by −1.9% and −3.2% on
  the two highest long-Δ shells. After floor correction those two shells differ more (−9% and −15% with each image's
  own second-moment correction; −3% and −8% with the Rician-mean inversion at the raw noise level), because
  interpolation lowers the scatter that the second-moment correction relies on; the fitted volume is the same either
  way. The pre-stated artefact scenario (preprocessed moving up towards 0.75 pL) did not
  happen.
- **Subject variation is small.** Raw sub-01 falls in the same two grid cells (0.372, 0.402) as sub-02 and sub-03. Its
  class medians are 4–13% below theirs at b ≥ 4250, which lowers the cross-prediction misfit from about 50 to about 40
  but leaves the fit where it was.
- **Neighbouring grid cells are not distinguished; the two protocols are.** For the preprocessed class median the
  best χ² per volume cell is 3.0 (0.293 pL), 1.8 (0.318), 1.1 (0.344), 0.7 (0.372), 0.8 (0.402), 1.3 (0.435),
  2.6 (0.470), 4.8 (0.509), in σ_m units; forcing V ≥ 0.64 pL costs χ² 18 with the amplitude fixed and forcing V ≥ 0.75 pL costs 23 with it free
  (raw: 18 and 24). So "0.37 versus 0.40" means nothing; "about 0.4 versus 0.75" does.
- **Robustness (`work/c2_sub01_robustness.log`, lead; class-median fits).** Preprocessed and raw alike, the ratio stays
  at 0.39–0.53 when the two highest long-Δ shells are dropped, when only b ≤ 4750 is used, when the class-rule
  windows are narrowed or widened (24,546 to 43,618 preprocessed voxels), in left/right, anterior/posterior and
  superior/inferior halves, and with σ scaled by 0.7 or 1.3. With only the four shells at b ≤ 2400 the
  amplitude-fixed fit stays at 0.40 pL and the amplitude-free fit drifts lower (0.29–0.32 pL, k_io at or near the
  library maximum): at low b the size is weakly determined, but nothing moves it towards the CDMD value (χ² 10–13 for
  V ≥ 0.64/0.75 even there).
- **Exchange rate still does not settle.** k_io(sub-01)/k_io(CDMD) is 0.93–1.27 with the amplitude fixed and 1.17–1.5
  with it free (raw and preprocessed, three floor treatments); the perturbations above move it to 1.07–2.0 (2.17
  with only four shells). No change to
  the §12.2 reading.

**Three-way model race repeated (`work/matched_models_preproc.log`, report P4; sub-02 reproduces the earlier log
`work/matched_models.log` to two decimals).** χ² in σ_m units, amplitude fixed, all class voxels; sub-01 raw / preprocessed P-own / P-rawsig / P-none:

| Model | Separate fits summed | One parameter set, 18 shells | Out of sample CDMD → C2 | Out of sample C2 → CDMD |
|---|---|---|---|---|
| Cell library | 0.6 / 1.1 / 0.9 / 0.9 | 12.6 / 11.8 / 11.5 / 15.2 | 40.6 / 39.2 / 37.8 / 45.7 | 18.1 / 17.7 / 17.7 / 21.7 |
| Cell library + stick | 0.6 / 0.9 / 0.9 / 0.8 | 7.1 / 7.6 / 7.6 / 7.7 | 40.6 / 39.2 / 37.8 / 45.7 | 18.1 / 9.9 / 17.7 / 8.9 |
| Stick–exchange (SMEX) | 1.2 / 1.1 / 1.1 / 1.2 | 3.2 / 3.5 / 3.7 / 3.4 | 4.4 / 4.6 / 4.9 / 5.4 | 5.0 / 5.4 / 6.0 / 5.0 |

- The pre-stated reading holds: SMEX out-of-sample χ² is 7.7–9.3 times smaller than the cell library's from CDMD to
  Connectome 2.0 (rule: at most one third) and 2.9–4.4 times smaller in the other direction. With free amplitudes the
  pattern is the same (cell 37–42 and 16–21; SMEX 2.7–5.3 and 1.8–3.3).
- The stick add-on again fails to rescue the cell library (joint k_io 120–125 s⁻¹ with a 5–7.5% stick fraction;
  CDMD → C2 prediction unchanged).
- SMEX parameters remain unusable as tissue numbers: separate-fit t_ex is 6.5 ms (preprocessed), 12.3 ms (raw) and
  15.8 ms (preprocessed, no floor correction) for the same person; the amplitude-fixed joint fit gives 3 ms or 22 ms
  depending on the floor treatment; D_i sits at its upper bound (3.5 µm²/ms) in every amplitude-fixed fit.

**Improvements on §12.7 that were tried.**
- *Anatomical grey-matter selection:* not achieved. The T1w image registers to the preprocessed b = 0 image only
  approximately, and an intensity-only three-class segmentation at 2 mm without bias correction mislabels much of the
  cortical ribbon (report P6; judged unusable by the subagent and by the lead). The voxel rule is still signal-based.
  That report's "48% of rule voxels are white matter" comes from the failed segmentation and should not be quoted.
- *Gradient nonlinearity:* the pipeline corrects geometry and intensity; it does not correct the b-value per voxel,
  and no gradient-deviation map is shipped. Not improved.
- *Raw data, registration between runs, distortion:* removed as objections for sub-01 by the within-subject control.

**Red team (report T5; partial).** Code review found no mapping error: preprocessed volumes match the raw runs by
exact b-value sequence and direction; b = 2401 is handled; no short/long-Δ swap. It raised the three procedural
caveats listed above and the same-correction denominator for P-none. Its independent rebuild of the maps from the
NIfTI files and its own refit had not finished when this section was written (**pending**); the robustness checks it
planned were run by the lead instead. Its recommended wording, paraphrased and adopted: fitted V stays near
0.37–0.40 pL in preprocessed data, one grid step from raw, and well below the CDMD value; that is a statement about
the fit, with the caveats above, and not a validated mechanism.

**What this changes in §12.5–12.7.**
- §12.5 item 1 stands and is firmer: three Connectome 2.0 subjects now give 0.37–0.40 pL, one of them with and
  without the group's preprocessing. "Raw images" is no longer a live explanation of the halving.
- §12.5 item 3 quotes the stick–exchange advantage as "6–14 times" from sub-02/03. For sub-01 it is 7.7–9.3 times
  (CDMD → C2) and 2.9–4.4 times (C2 → CDMD), so over all three subjects the range is about 3–14 times. The stick
  add-on numbers also differ by subject: joint k_io 125–130 s⁻¹ with a 7.5–10% stick fraction for sub-02/03 (§12.2),
  120–125 s⁻¹ with 5–7.5% for sub-01.
- §12.6: rank 1 is half done. What remains of it is the same-subject two-protocol data of Chan et al. 2025 (an email
  from the owner or the PI), which is now the single most valuable missing piece because every remaining objection
  (different people, scanner, TE, b-calibration, gradient nonlinearity) is a between-dataset difference. Rank 2 (the
  paper) can proceed with part (ii) as a finding rather than a hypothesis, worded as below.
- §12.7: strike "Connectome 2.0 data are raw" as the leading weakness (it holds for sub-02/03 only, and the
  within-subject control shows it does not matter for sub-01). Still open: one CDMD subject on the denominator side;
  TE 53 versus 77 ms; nominal b-values and uncorrected gradient nonlinearity; a signal-based voxel rule; χ² in σ_m
  units; a discrete grid; unknown identity of sub-01 relative to sub-02/03. New: the b-scale check passed only on a
  voxel set chosen after the fits.
- **Wording now justified:** "In three Connectome 2.0 subjects (Δ 13/30 ms), one of them analysed both raw and after
  the acquiring group's preprocessing, the library returns a cell volume of 0.37–0.40 pL, about half the 0.75–0.88 pL
  it returns for CDMD (Δ 19/49 ms) with identical b-values and pipeline. Preprocessing does not explain the
  difference. Subjects, scanner and echo time still differ between the two datasets, so attribution to diffusion time
  is well supported but not proven." I would now call the protocol dependence of fitted V *likely* rather than
  *probable*, and keep "not established" until same-subject data exist.

**Corrections to earlier sections found while drafting the paper (13 Nov; consistency check, report F4).**
- §12.1 and the section 0 box say the smallest single-Δ over mixed width ratio is 1.55. That number is the ratio of
  the *mean* of the two single-Δ three-shell arms to the *mean* of the two mixed arms (ρ, tier T2). The least
  favourable single pairing in the same table (Δ19 three shells against Mixed A, T2) is 0.89/0.70 = 1.28. The
  advantage still never vanishes, but "at least 1.55×" should read "at least 1.55× on arm averages, 1.28× for the
  worst single pairing".
- §12.2 quotes the simulated null band for the k_io ratio as 0.75–1.18; that pools all protocol columns. For the
  Connectome 2.0 protocol alone it is 0.89–1.18. The signal change at b ≈ 2400 across the four diffusion times is
  about 5%, not "under 4%".
- §12.5 item 4 gives the SMEX t_ex span as 1.6–69 ms; the logs contain joint-fit values from 1.3 to 67 ms in the
  voxel sub-classes and 69 ms in a separate fit, so "under 2 to about 69 ms" is the safe wording.

Reproduce (from the repository root, `PYTHONUTF8=1`; all paths below are under `analysis/post_abstract_strategy/`):
`probes/c2_sub01_prep.py raw`, then `pre`; `probes/c2_sub01_noise_diag.py`; `probes/window_test_preproc.py`;
`probes/c2_sub01_lead_checks.py`; `probes/c2_sub01_robustness.py`; `probes/matched_models_preproc.py`. Outputs:
`work/preproc_test*.csv|log`, `work/c2_sub01_*.log`, `work/matched_models_preproc.*`.
