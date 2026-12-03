# F4: consistency check of the paper drafts (13 Nov 2026)

Run by a Haiku subagent on `analysis/post_abstract_strategy/paper/`. The subagent returned its report as a message and
did not write this file; this is the lead's condensed transcription of its findings (every WRONG, IMPRECISE and
NOT FOUND item is kept; the long tables of OK items are summarised). All corrections listed under "Applied" were made
by the lead on 13 Nov.

## Coverage

About 280 items: every cell of Table 4 and Table 5 and about 60 text numbers in `RESULTS_B_draft.md`; about 30 result
numbers and 14 citations in `INTRO_DISCUSSION_draft.md`; Methods-versus-Results protocol and threshold items; 25
spot-checked source tags (22 M, 3 A); a voice scan of the four drafts. Not checked: tag M64 (`pas.py` docstring),
the `window_controls.log` item, literature numbers in the Discussion (Chan 2.67x / 1.54x; Ramos-Llordén sizes).

## OK (summary)

- Table 4: all class-voxel counts, V, k_io, ρ, v_i and same-treatment ratio cells match the CSVs and logs.
- Table 5: all 48 cells match `matched_models.log` and `matched_models_preproc.log`.
- Volume-ratio range over 72 variants (0.4213-0.5769); k_io ranges (0.93-1.20 fixed and corrected; 1.12-1.64 free,
  12 of 18 above 1.3; 0.93-1.80 overall); 14-subject spread; preprocessed/raw V (0.9243-1.0000) and per-shell signal
  ratios; robustness range (0.390-0.533); forced-volume χ² (0.71 to 18.01; 0.23 to 23.09); residuals (2.26-3.51 short
  Δ; -1.02 to +1.14 long Δ); stick add-on values; SMEX exchange times; time-dependence signals and exponents; WAND
  exponents.
- No hype or filler words; novelty claims limited to the two allowed items.

## WRONG (all applied)

1. Results 3.8: SMEX out-of-sample C2 → CDMD "2.8-5.4" omits the 6.01 of the raw-level-σ variant; over six variants
   it is 2.8-6.0, and the cell library's CDMD → C2 range is 38-50 over six variants (39-50 for the four in Table 5).
2. Null band for the k_io ratio: for the Connectome 2.0 column and grey-matter-like truths it is 0.89-1.18, not
   1.00-1.18; 0.75-1.18 pools all protocol columns (`window_null_sims.log` lines 33-48).
3. Results 3.4 "amplitude 1.11 ± 0.06 not sourced": it is in `work/cdmd_between_subject_spread.log` (amplitude column,
   mean 1.111, SD 0.064).
4. Results 3.4 "smallest ratio anywhere in the table is 1.55": 1.55 is the ratio of arm means; the least favourable
   single pairing in Table 3 (Δ19 three shells against Mixed A, tier T2) is 1.28.
5. Discussion, Limitations: the matched comparison uses magnitude data of sub-002, not real-valued data.
6. Discussion, Limitations: the 14-subject spread is used (as context) in Results 3.7, not "not used".
7. Abstract and Conclusion stated the protocol dependence as a finding; the outline allows "likely".
8. Sources tag M160 / Methods: "before any image was downloaded" is not supported (download started in parallel;
   first image completed six seconds after the rule was saved); "before any image was opened" is.

## IMPRECISE (applied unless marked)

- Sub-class range 0.42-0.58 mixed two sources: 0.46-0.58 (sub-02/03) and 0.42-0.49 (preprocessed sub-01).
- "0.42-0.49 in six variants" uses the fixed denominators; Table 4 shows 0.46 for the uncorrected variant against the
  uncorrected CDMD fit.
- CSF floor "the same in both": 1.003 on the 41 common voxels; 1.000 and 1.080 on each image's own set.
- "identical fits" for the two σ ratios: V and k_io identical, χ² differs slightly.
- Free-amplitude ranges in 3.8 are for the four Table 5 datasets (now labelled).
- Preprocessed sub-01 exchange time 6.5 ms omitted the 15.8 ms without floor correction.
- Exponent 0.19 is sub-02 (0.18 for sub-03); "0.091 at 28 ms" is sub-02.
- Discussion "3 to 14 times" cited the memo instead of Results 3.8.
- "exact finite-pulse signals": Monte Carlo, median standard error 0.028 σ_m.
- "at least ... 2.4 for V": the value is 2.38, and the ratio was undefined (arm means).
- R22 is the MADI modelling paper; the applications are R23 and R24.
- Methods described three different CSF voxel sets without saying which applies where.
- Methods 2.7 omitted the outcomes of the two secondary readings of the second rule (both met: cell χ² 38-50, at
  least 25; SMEX/cell 0.07-0.13, at most one third).
- NOT applied: `REFERENCES.md` entry R15 (Mezzano 2026) lacks a "not verified" tag for its journal details;
  "independent implementation" in the abstract draft is unverified (Methods 2.2 [TO VERIFY]); several SOURCES
  locators are off by one line (M9-M11, M24, M144, M173, M176, M177); `SOURCES_results_B.md` tag B22 lists 16 of the
  18 rows it counts.

## NOT FOUND

- "1.6 to 69 ms" for the SMEX exchange time does not appear in the Results drafts; the logs contain joint-fit values
  from 1.34 ms (`matched_models_preproc.log` line 1034) to 66.9 ms (line 1465). Applied: wording changed to "under
  2 ms to about 69 ms", and the sub-class range added to Results 3.8.

## Consequence for the memo

Item 4 above also affects memo §12.1 and the section 0 box ("at least 1.55×"). A correction paragraph was added at the
end of memo §12.9 and a pointer in the box.
