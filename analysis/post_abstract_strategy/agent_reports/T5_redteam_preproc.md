# T5 red-team of the preprocessed-data test (PARTIAL, written on the lead's request)

Status: partial. Sections A (independent refit), C (robustness, flatness) and the CSF-definition part of B are NOT done.
The fit script `probes/redteam_preproc_fit.py` was written but never run (no log exists). The only live python.exe
process was the NIfTI rebuild `probes/redteam_preproc_maps.py` (PID 7052, 245 MB), which is still in its volume loop
and is not hung: its log is growing (`work/redteam_preproc_maps.log`). A first run was killed by my own 580 s timeout
(exit 124); it was rerun in the background without a timeout.

## A. Code review (partly done)

Verified by reading and by the rebuild log:
- Volume-to-block mapping in the preprocessed file: exact bval-sequence matches (after snapping to the nominal shells,
  since raw b-values jitter by up to 50 s/mm^2 and the preprocessed file carries nominal values) at indices
  [10,125) D30 low, [125,470) D30 high, [470,746) D13 high, [746,896) D13 low. Each unique match, bvec |dot| median 1.000
  between raw and preprocessed bvecs. Indices [0,10) are the 10 reverse-phase (pe = -1) b0 volumes, not used.
  Delta (diffusionTime) and phase-encoding checks pass in every block. No block or shell mis-assignment found.
- b = 2401 is treated as the nominal 2400 shell in both prep and rebuild. No short/long Delta swap. Normalisation is
  per-run by that run's own b0 mean.
- `c2_sub01_prep.py` pre(): code path as described, no bug found by reading.
- `window_test_preproc.py`: P-rawsig uses sigma / R with R = 0.926405, which is the RATIO OF MEDIANS over each mask.
  The pre-registration asks for the MEDIAN OF THE VOXELWISE RATIO. The noise-diag JSON reports that value as
  R_sigma_voxelwise_median = 0.958332 (computed, not used). Using 0.958 instead of 0.926 changes sigma by 3.4%; the
  effect on the verdict is not yet computed (planned in the fit script, section B).
- Denominator for P-none and for the 'none' variants is the CDMD 2nd-moment value (0.7539). The CDMD 'none' class-median
  V is 0.8153 (a=1) and 0.8154 (a free) (`window_test_matched_fits.csv`). Same-correction ratio for P-none is therefore
  0.3717/0.8153 = 0.456, not 0.493. Verdict direction unchanged.
- Rebuild not yet compared numerically with the npz (pending).

## B. Was the rule met (partly done)

- R_sigma: rule says median over the mask of the sigma ratio; the lead used ratio of medians (0.926) for P-rawsig.
  Deviation. Verified from `work/c2_sub01_noise_diag.json`.
- F: the rule's CSF definition ("eroded-ventricle CSF") had 0 voxels with the eroded set, so the un-eroded fallback was
  used (1 voxel PRE, 6 voxels RAW). F = 0.8129 from that fallback (`work/c2_sub01_noise_diag.json`). The rule has no
  branch for F >= 0.8; this is a gap in the rule.
- CSF diffusivity: the rule's window (2.8-3.5) was not met by the pre-registered fallback set (2.52-2.64 on 1 voxel).
  Under the rule's "uninterpretable" clause that alone is a failure. The lead's later CSF-core sets (80 PRE voxels,
  111 RAW voxels, defined after the fits, `work/c2_sub01_lead_checks.log`) gave 3.04-3.12. These are different voxel
  sets for PRE and RAW, so their F (1.037 and 0.940) is not a like-for-like floor ratio. This redefinition was made after
  the fits existed, so it is goalpost-moving unless justified by a pre-registered alternative. Not yet recomputed with
  my own alternative definitions (planned).
- Verdict dependence on the F branch: all three corrections (P-own, P-rawsig, P-none) give class-median V = 0.3717 pL
  (lead's log), so the branch choice does not change the verdict on the lead's numbers.
- Timestamps (`ls -l --time-style=full-iso`): rule file last written 2026-11-12 18:57:24.05. The T1 (18:57:30),
  PA-b0 (18:57:32) and D13-low (18:57:47) NIfTI files completed after that, and the preprocessed bval/bvec/diffusionTime
  files in `data/subjects` completed at 18:57:27-30. Metadata copies also exist in `_survey` written at 15:26-15:29,
  which supports the claim that metadata were read before the rule. The rule's statement "download started in parallel"
  is consistent with the timestamps. The fit log (19:16-19:24) and lead checks (19:26) are later than the rule file.
  `work/PREPROCESSED_TEST_STATUS.md` now has mtime 2026-11-13 06:17 (it was rewritten later), so its contents cannot be
  dated from its mtime; use the logs for dating.

## C. Robustness and flatness (NOT DONE)

Script ready (`probes/redteam_preproc_fit.py`, section C: drop b6750/b9850, b<=4750 only, rule thresholds, halves, sigma
x0.7 / x1.3, flatness over library). Not run.

## D. Alternative explanations (text only, not computed)

- Different subject and scanner; TE 53 vs 77 ms: not addressed by any file here.
- Gradient nonlinearity changes the true b-value; no grad-deviation map is shipped; the pipeline corrects geometry and
  intensity, not b.
- The class rule is signal-based and selects on the fitted signals. The T1-based attempt (P6) labelled 48% of rule
  voxels as white matter and is not usable; it should carry little weight as evidence either way.
- Real vs magnitude processing differences in CDMD; one CDMD subject in the denominator (0.754 +/- 0.033 pL spread).
- Discrete library grid: V steps 0.3717 -> 0.4021 -> 0.4349; the verdict thresholds (0.49 / 0.64 pL) are not near steps.
- Sub-01 identity versus sub-02/03: P5 found no same-person signature, but its registrations were not robust.
- The 2nd-moment correction is sensitive at the long shells: PRE/RAW 2nd-moment ratio is 0.846 at b9850 and 0.910 at
  b6750 (lead's table), while 'none' changes by only -3%. This matters for the robustness work.

## E. Verdict (provisional)

Provisional: the rule's threshold for "survives preprocessing" is met on the lead's numbers for all six primary
variants (V 0.3717 pL, ratio 0.42-0.49). Met with caveats: the CSF-window clause was not met by the pre-registered set,
R_sigma uses a non-pre-registered definition, the F >= 0.8 branch is undefined, and the CSF redefinition came after the
fits. Those caveats do not change the verdict direction on the lead's numbers, which have not yet been independently
reproduced. Strongest remaining objection: the grid-level V change between raw and preprocessed data is one step, but
the out-of-sample chi2 (38-46) still says the CDMD cell does not describe sub-01 at C2 timings.

Scripts: `probes/redteam_preproc_maps.py` (running; log `work/redteam_preproc_maps.log`; rebuilt maps in the scratchpad
folder, not in the repo), `probes/redteam_preproc_fit.py` (written, not run).
