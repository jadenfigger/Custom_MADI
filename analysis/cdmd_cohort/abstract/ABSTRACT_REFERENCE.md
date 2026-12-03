# ISMRM 2027 abstract: reference sheet

Keep this open while writing. Every number below was checked against the result tables listed next to it (2026-10-21). The data are part-real only; n = 14 subjects for cohort values and n = 7 test-retest pairs. Submission window: closes about 28 Oct 2026. Check the current ISMRM word and figure limits.

---

## ISMRM 2027 submission requirements (Standard Abstract; checked 2026-10-21 on ismrm.org/27m/call and /27m/call/standard)

| Item | Requirement |
|---|---|
| Deadline | **28 Oct 2026, 23:59 UTC** (16:59 MST). Submission opened 1 Oct |
| Platform | ECHO (echo.ismrm.org). Make an account early; it is separate from the ISMRM membership account |
| Title | ≤ 125 characters (the working title is 124, right at the limit) |
| Impact | ≤ 40 words; stand-alone; text only: no equations, images, references or citations |
| Synopsis | ≤ 100 words in total across 4 sections: **Motivation, Goal(s), Approach, Results**. Text only, no references. Plain language for non-specialists; use keywords |
| Body | ≤ **750 words**, references not counted. Suggested sections: Introduction, Methods, Results, Discussion, Conclusion |
| Figures | Up to **5**, each with a caption ≤ **500 characters**. Tables go in as image files. Animations allowed but must be silent |
| Preview figure | 1 required, no caption and no small text, legible on a phone, **3:2 aspect ratio, ≤ 1 MB**. Public and not reviewed |
| Logo | Optional; ≤ 1 MB, max 300×300; multiple institutions combined into one image |
| References | Vancouver style: superscript numbers in order of citation, listed in that order at the end. Include DOIs or PMIDs |
| Acknowledgements | Grants, code, data and links go **only** here (hidden from reviewers, to keep review blinded) |
| Categories | Primary category + subcategory, and secondary category + subcategory (different subcategories), plus 1 general keyword; up to 5 keywords. Likely choice: Diffusion → Diffusion Modeling / microstructure, plus a Neuro or Contrast Mechanisms subcategory. Check the category PDF |
| Originality | No prior publication with a date before the deadline; no overlapping duplicate abstracts |
| Ethics | Ethical approval where required. Here the data are public (CDMD); cite the dataset |
| AI use | Allowed for writing; authors are responsible for accuracy; AI cannot be an author |
| Co-authors | All must approve before submission; disclosures are completed after submission |
| Presentation | Rank oral / digital poster / paper poster. Must be presented **in person** in Vancouver (8–13 May 2027), or withdrawn. The withdrawal deadline is listed as 25 Feb 2027 in the policy and 22 Apr 2027 in the dates table; assume 25 Feb |
| Key dates | Acceptance 9 Feb 2027 · confirmation 25 Feb 2027 · proceedings 23 Apr 2027 |
| Review criteria | Adherence to guidelines, no duplication, no prior publication, quality (substantive results, statistics), impact (incremental work less likely accepted) |
| **New for 2027** | **"Deep Dive into New Dimensions" oral sessions**: they cover MR sensitivity along specific dimensions, *explicitly including exchange*. This abstract fits; select a standard ISMRM abstract |

---

## Working title (placeholder)

**Mixing diffusion times at a fixed shell budget resolves the restriction–exchange trade-off in simulation-based diffusion MRI**

Shorter alternative: *One diffusion time is not enough: water-exchange estimates depend on the Δ chosen.*
Do not put "MADI" in the title.

## The one-sentence message

Water exchange is a time-dependent effect. At a fixed number of shells, a single diffusion time cannot separate exchange from restriction, so the estimated exchange rate depends on which Δ was used. Mixing two Δs removes this trade-off at no extra cost.

## Story arc: four beats, one thread

1. **Motivation.** Exchange shows up as diffusion-time dependence. Analytical exchange models (Kärger-based NEXI/SMEX, FEXI, IMPULSED + exchange) therefore always sample several diffusion or mixing times. Simulation-library (Monte Carlo cell-ensemble) approaches have been applied at a single Δ, implicitly assuming that the b-dependence at one Δ carries enough exchange information. *Is a single Δ enough?*
2. **The data contain a Δ effect** (model-free). At matched b, a longer Δ lowers the signal in grey matter but not in white matter.
3. **Matched-budget test.**
   - With 3 shells, single-Δ fits trade cell size against exchange rate, so k_io depends on Δ.
   - Two mixed-Δ protocols, also 3 shells, agree with each other and with the full 9-shell fit, and recover the tissue contrast.
4. **Context, one sentence.** All protocols are repeatable, so the gain is in accuracy and identifiability, not noise.

**Conclusion:** simulation-library exchange estimates need at least two diffusion times, which costs nothing at a fixed shell count.

## Roles

- **k_io (exchange rate):** the protagonist; most of the abstract is about it.
- **ρ and V:** one or two sentences, only as the *mechanism*. With one Δ, a decay can be explained by small cells with fast exchange or larger cells with slow exchange; that trade-off is why single-Δ k_io shifts with Δ. Do not interpret ρ or V biologically.
- **v_i:** omit.

---

## Data and methods: facts to state

| Item | Value | Source |
|---|---|---|
| Dataset | MGH Connectome Diffusion Microstructure Dataset (CDMD), Tian et al. 2022, Sci Data 9:7, doi:10.1038/s41597-021-01092-6 | dataset paper |
| Scanner | 3 T Connectom, G_max 300 mT/m | |
| Timing | δ = 8 ms; Δ = 19 and 49 ms; TE 77 ms, the same for both Δ | prep JSON |
| Voxel | 2 mm isotropic (2.0 × 2.04 × 2.04 mm) | NIfTI header |
| Shells used | Δ19: b = 1500, 2400, 3450, 4750, 6000; Δ49: b = 2300, 4250, 6750, 9850 s/mm² (32–64 directions, direction-averaged) | `outputs/shell_deviations.csv`, prep |
| Subjects | 14 healthy adults with phase-corrected real-valued data (sub-001..014); 7 of them have a same-day rescan after repositioning. The cohort's group demographics are 22–72 y, 17 F / 9 M for all 26 subjects; per-subject values are not public | `demographics.md` |
| Data type | "Phase-corrected real-valued data", with Gaussian noise and no Rician floor. One line only | — |
| Protocols compared (3 shells each) | Δ19-only {2400, 4750, 6000}; Δ49-only {2300, 4250, 6750}; Mixed A {Δ19: 2400, 6000; Δ49: 4250}; Mixed B {Δ49: 2300, 6750; Δ19: 4750}. Reference: all 9 shells | `run_arms.py` |
| Model / fit | Monte Carlo cell-ensemble library (MADI framework; Springer 2023 refs) with finite-pulse phase. Bayesian posterior mean over 18,819 library entries, prior uniform in (ρ, V, k_io), σ_m = 0.0109, S0 fixed to b0 | `docs/fitting_methods.md` |
| Regions | FreeSurfer: cortical GM, cerebral WM, thalamus (optionally putamen and caudate); CSF excluded (ADC ≤ 1.5 µm²/ms) | `scripts/common.py` |
| Statistics | Regional medians per subject. Ratios between protocols (mean ± SD over subjects). Test-retest within-subject CV over 7 pairs | — |

---

## Results with numbers

### Result 1: a model-free Δ effect
S(Δ49)/S(Δ19) at matched b = 4250 s/mm², median over 14 subjects of the region-mean signal [range]. Source: `nexi_comparison/outputs/delta_ratio.csv`.

| Region | Ratio |
|---|---|
| Hippocampus | 0.88 [0.82–0.91] |
| Caudate | 0.88 [0.85–0.93] |
| Cortical GM | 0.90 [0.87–0.95] |
| Putamen | 0.91 [0.84–0.94] |
| Thalamus | 0.94 [0.88–1.00] |
| Brainstem | 0.99 [0.93–1.01] |
| Cerebral WM | 0.99 [0.94–1.03] |

- **Interpretation:** < 1 means less signal at the longer Δ. Closed restricting compartments give ≥ 1; exchange gives < 1. So grey matter shows exchange-like time dependence and white matter does not.

### Result 2a: single-Δ k_io depends on Δ, through a cell-size/exchange trade-off
k_io (s⁻¹) and V (pL), cohort mean ± SD, n = 14. Source: `outputs/intersubject.csv` (set real_only).

| Region | Δ19 only | Δ49 only | Mixed A | Mixed B | All 9 |
|---|---|---|---|---|---|
| Cerebral WM k_io | 57.0 ± 1.9 | 27.2 ± 1.3 | 23.1 ± 1.8 | 23.4 ± 1.0 | 22.3 ± 1.3 |
| Cerebral WM V | 0.25 | 0.44 | 0.44 | 0.53 | 0.52 |
| Thalamus k_io | 71.2 ± 1.9 | 36.1 ± 1.4 | 35.9 ± 3.4 | 31.8 ± 2.0 | 30.0 ± 1.8 |
| Thalamus V | 0.31 | 0.59 | 0.52 | 0.62 | 0.62 |

- **Single-Δ disagreement** (Δ49/Δ19 ratio, mean ± SD over subjects; `outputs/delta_consistency.csv`):
  - WM: k_io 0.48 ± 0.01, V 1.74 ± 0.04.
  - Thalamus: k_io 0.51 ± 0.01, V 1.87 ± 0.10.

  Δ19 picks smaller cells exchanging about 2× faster.
- **Mixed-pair agreement** (Mixed B / Mixed A): WM k_io 1.02 ± 0.04, thalamus 0.89 ± 0.05.
- **Ratio to the 9-shell fit** (k_io; `outputs/agreement_with_A8.csv`):

  | Region | Δ19 | Δ49 | Mixed A | Mixed B |
  |---|---|---|---|---|
  | WM | 2.56 | 1.22 | 1.04 | 1.05 |
  | Thalamus | 2.38 | 1.20 | 1.19 | 1.06 |

- **Caveat:** cortical GM does not show the trade-off cleanly. Its k_io is 60 (Δ19) vs 62 (Δ49), and the two differ mainly in ρ (Δ49/Δ19 = 1.99 ± 0.20). Lead with WM and thalamus.

### Result 2b: mixed Δ recovers the tissue contrast
GM−WM k_io difference relative to the 9-shell fit's difference (1 = same contrast; `outputs/discriminability.csv`):
- Δ19 only: **0.07**. The contrast essentially disappears: GM−WM = 3 s⁻¹ against 46 s⁻¹ for all 9 shells.
- Δ49 only: 0.76.
- Mixed A: **0.99**; Mixed B: 0.84.

### Result 2c (optional): voxel-level agreement with the 9-shell fit
Median voxelwise Pearson r across regions and parameters (`outputs/agreement_with_A8.csv`):

| Δ19 | Δ49 | Mixed A | Mixed B |
|---|---|---|---|
| 0.53 | 0.70 | 0.81 | 0.76 |

### Result 3: all protocols are repeatable (one sentence)
Test-retest within-subject CV of regional medians, median over regions × parameters, 7 pairs (`outputs/multidelta_summary.csv`):

| Δ19 | Δ49 | Mixed A | Mixed B | All 9 |
|---|---|---|---|---|
| 1.9% | 1.7% | 2.7% | 2.4% | 3.0% |

- **Wording:** "All protocols were highly repeatable (wCV 2–3%); the differences between protocols are systematic, not noise."
- Do **not** claim multi-Δ is *more* repeatable; it isn't.

### Optional one-liner on precision
Median relative posterior SD over k_io, ρ and V: Δ19 60%, Δ49 84%, Mixed 21–24%, all 9: 11% (`outputs/multidelta_summary.csv`, relsd_real).
- If used, phrase it as "posteriors were 3–4× narrower with mixed Δ".
- Avoid the "posterior SD / prior SD" metric: its log-space version is incomplete (see Pending).

---

## Figure plan (3, at most 4)

1. **Model-free Δ effect:** `pi_update/figure_7.png`. S(Δ49)/S(Δ19) by region, 14 subjects.
2. **The trade-off:** a new compact panel for WM and thalamus. k_io and V per protocol (Δ19 / Δ49 / Mixed A / Mixed B / All 9), subjects as points. Can be cut down from `pi_update/figure_1.png` (k_io) and `figure_3.png` (V). *To make.*
3. **Agreement / contrast:** the bottom row of `pi_update/figure_6.png` (ratio to the 9-shell fit), or a small bar chart of the GM−WM contrast relative to all 9. *To make or trim.*
4. **Optional maps:** `figures/map_grid_representative.png`, trimmed to the k_io row, or k_io + V (sub-002).

---

## Wording

**Use:**
- "apparent exchange rate k_io"
- "simulation-library (Monte Carlo cell-ensemble) fitting"
- "matched shell budget"
- "restriction–exchange trade-off"
- "Δ-dependent"

**Avoid:**
- "cell density" or "cell volume" as biological truths; say "model cell size".
- "metabolic", "sodium pump", "accurate"; use "consistent" or "protocol-independent" instead of accurate.
- "posterior equals the prior" (this was overstated).

**Positioning:** methodological. We test an acquisition assumption; we do not dispute anyone's values. Cite MADI I/II neutrally in Methods.

## Out of scope (paper material, not this abstract)
- Springer MADI II discrepancy, likelihood tests, protocol simulation.
- NEXI / SANDIX / sphere+exchange comparison. At most one clause in the Discussion: "the same regional ordering is obtained with an analytical sphere–exchange model".
- Magnitude vs part-real bias; residual-vs-noise analysis; FOV-edge artifact.
- Absolute-value comparisons with histology or literature; ICC; Fisher/protocol optimization; rat data.

## Limitations (one or two sentences in the Discussion)
- Two Δs only (19, 49 ms), one site, healthy adults, n = 14 (7 rescans).
- Fit residuals are about 1.6× the noise, so model misfit remains.
- The 9-shell fit is a reference, not ground truth: it contains every protocol's shells.

## Key references (DOIs verified in `literature_expected_values.md`)
- Kärger J. Adv Colloid Interface Sci 1988;23:129 (two-site exchange).
- Jelescu IO et al. NEXI. NeuroImage 2022;256:119277, doi:10.1016/j.neuroimage.2022.119277.
- Uhl Q et al. Human NEXI on Connectom. Imaging Neurosci 2024;2:1–19, doi:10.1162/imag_a_00104.
- Olesen JL et al. SMEX/SANDIX. NeuroImage 2022;251:118976, doi:10.1016/j.neuroimage.2022.118976.
- Lasič S et al. FEXI. Magn Reson Med 2011, doi:10.1002/mrm.22782.
- Jiang X et al. IMPULSED + exchange. NMR Biomed 2022;35:e4799, doi:10.1002/nbm.4799.
- Springer CS Jr et al. MADI I/II. NMR Biomed 2023;36:e4781 / e4782, doi:10.1002/nbm.4781, 10.1002/nbm.4782.
- Schlegel J et al. NMR Biomed 2026;39:e70232, doi:10.1002/nbm.70232. A single-Δ library study in rat; supports "applied at a single Δ".
- Tian Q et al. CDMD. Sci Data 2022;9:7, doi:10.1038/s41597-021-01092-6.

## Pending / to decide
- [ ] Final title.
- [ ] Make figure 2 (WM/thalamus trade-off panel) and trim figure 3.
- [ ] The log-space prior-width metric (`scripts/s03b_logspace.py`) stopped at about 14/105 fits; rerun only if precision or identifiability is used beyond the one-liner.
- [ ] Decide whether putamen and caudate appear, or only WM, thalamus and cortex.
