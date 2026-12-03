# Analyses the paper still needs

Lead's list, 13 Nov 2026. Nothing below has been run for the paper. Items marked **[needs Jaden]** must not be started
without the owner's go-ahead.

## Must have before submission

1. **14-subject version of the nuisance analysis (memo §12.1).** [needs Jaden: he asked not to rerun the cohort
   without being asked.] Tiers T0/T1/T2 and the measured thermal-plus-discrepancy error model for all 14 CDMD
   subjects, so that Results 3.4 and 3.5 stop resting on sub-002. Script exists for one subject
   (`probes/cdmd_one_subject.py`); cost is mainly extraction of shell signals per subject.
2. **Re-audit of the `_rhoV2x` abstract numbers.** The 24 Oct audit predates the 2x ρ/V refit that produced the
   submitted numbers (memo §7.7). Every number tagged [RE-AUDIT] in `RESULTS_A_draft.md` has to be regenerated from
   `analysis/cdmd_cohort/abstract/` and compared with the abstract text.
3. **Whole-brain matched CDMD fits for more subjects.** The cross-protocol denominator is one subject (sub-002; V
   0.754/0.882 pL). The 14-subject spread quoted next to it (0.754 ± 0.033 pL) comes from a region-balanced sample.
   Run `probes/cdmd_maps_prep.py` and the matched fit for at least the 14 subjects, or state the limitation.
   [needs Jaden: this is a cohort run.]
4. **Same-subject two-protocol data.** Request to the authors of Chan et al. 2025 (Imaging Neuroscience,
   doi 10.1162/imag_a_00544). [needs Jaden or the PI: an email.] Without it, claim H stays "likely".
5. **An anatomical grey-matter class for the cross-protocol comparison.** FreeSurfer exists for CDMD; for Connectome
   2.0 it needs a proper T1 pipeline (bias correction, skull-strip, boundary-based registration to the preprocessed
   b = 0). The quick attempt failed (report P6). Alternative: apply the signal rule and report cortex/deep-grey
   sub-classes, as now, and say so.
6. **Complete the red team's independent rebuild** of the sub-01 maps from the NIfTI files and its refit
   (`probes/redteam_preproc_maps.py`, `redteam_preproc_fit.py`; report T5 is partial).
7. **χ² in noise units for the cross-protocol comparison.** All χ² are in σ_m units (a tolerance). For the class
   medians a bootstrap over voxels, or the per-shell thermal-plus-discrepancy model, would give uncertainty on the
   fitted V and on the model-race differences.
8. **Finer V grid or continuous interpolation near 0.3-0.5 pL**, so that the Connectome 2.0 volumes are not quoted
   from two grid cells (0.372, 0.402).

## Should have

9. **Preprocess sub-02 and sub-03** with the group's pipeline (needs FSL and MRtrix; not available on this laptop), or
   state that only sub-01 was tested both ways.
10. **Gradient-nonlinearity b-value correction** for Connectome 2.0 (needs the gradient coefficient file or a
    gradient-deviation map from the authors).
11. **TE dependence.** TE 53 versus 77 ms differs between datasets; a two-compartment T2 sensitivity calculation
    (how much could apparent fractions shift) would bound the confound in silico.
12. **WAND with proper denoising and correction** (four diffusion times in one scanner and one TE): currently only
    the model-free exponent is usable (memo §12.2).
13. **SMEX fitted to library signals** (known k_io, V, finite δ): where is t_ex biased? Supports the Discussion's
    "library as referee" paragraph (memo §12.6 rank 4).
14. **Figures 5, 7, 8, 9, 10** have to be drawn; Figures 8 and 10 need small additional computations
    (`FIGURES_TABLES.md`).

## Reading still owed before citing

- Dong et al. 2025 and Lee et al. 2025: read at HTML level by a subagent only. Olesen et al. 2022: not read in full.
- Ramos-Llordén et al. 2026: confirm which protocols give the quoted apparent sizes.
- Lee et al. 2020: the predicted exponent and time range were flagged as inconsistent by the subagent.
- Williamson et al. preprint: confirm DOI and version.
- Everything marked L3 or U in `REFERENCES.md`.

## Housekeeping

- PR #9 (fit-S0 weighting) to merge or close (memo §7.7).
- Nothing from 12-13 Nov is committed; `docs/INDEX.md` is not updated (deliberate, owner's call).

## Disagreements between repository files found while drafting (to resolve during the re-audit)

From the Results A subagent (details in `RESULTS_A_draft.md`, last section):
- Single-Δ ρ SD/mean range: abstract 69-101%, audit (`FINDINGS.md`) 68-102%. Mixed ρ ratio: 0.94-1.28 against 0.93-1.28.
- Nine-shell wCV: 4.6 / 5.1% in the `_rhoV2x` table against 4.5 / 5.2% in the pre-refit audit table.
- Mixed ln(ρ/V) SD over prior: `FINDINGS.md` 0.09-0.19, its CSV 0.09-0.18.
- `FINDINGS.md` calls the Δ19 five-shell χ² of 4.4 on 2 degrees of freedom a rejection; p is about 0.11.
- Thermal-plus-discrepancy width ratios: memo §12.1 gives ρ 2.8-5.6 and V 2.5-5.9; report X2 gives ρ 2.79-7.78 and
  V 2.45-6.92. Decide which set of ratios (matched shell counts or all) the paper quotes.
- Memo "the data show 0.90" for S(Δ49)/S(Δ19) is the library value at k_io ≈ 62; the measured band is 0.88-0.92.
- The prior-free sets and the coordinate table come from the 2 Nov audit, before the 2x ρ/V refit.
- No file was found for the 14-subject amplitude (1.11 ± 0.06) or for the restriction-offset arithmetic (2.01 / 50 / 62).

From the Methods subagent (`SOURCES_methods.md`):
- Prior V range: abstract 0.04-92 pL; `SPEC_FROZEN.md` 0.04-99 pL.
- Thermal noise of 32-direction shells: memo 0.0038-0.0062 (one subject, shell averages); `FINDINGS.md` 0.0065-0.0071.
- SMEX constraint D_i ≥ D_e: stated in the `nexi_comparison` README, not enforced in the window-test fits; docstring
  says "≥ 24 starts", code uses 30.
- Monte Carlo ensembles per entry: config default 4, production 40; which code built the parent library is not recorded.
- First rule file header says "~13:50"; the file was written at 13:41 (already noted in memo §12.3).

From Results B (`RESULTS_B_draft.md`, last section):
- Memo §12.2 "under 4%" change at b ≈ 2400 across the four diffusion times recomputes to about 5%.
- Memo §12.2 null band for the k_io ratio (0.75-1.18) is 1.00-1.18 for the Connectome 2.0 column of the simulation log.
- Memo §12.2 "k_io 125-130 with 7.5-10% stick": sub-03 with free amplitudes gives 120.

## State of checking (13 Nov)

- `RESULTS_B_draft.md` was written by the lead after the drafting subagent was stopped by the account usage limit;
  the subagent may have left a partial draft that was overwritten. An independent number check (report F4) was
  launched afterwards; see `agent_reports/F4_paper_consistency.md` if it exists, otherwise it is still owed.
