# Results, subsections 3.7 to 3.9 (draft B)

Written by the lead on 13 Nov 2026 from `SOURCES_results_B.md` (compiled by a Haiku subagent against the logs and CSVs
before it was stopped by the account's usage limit) and from the logs themselves. Every number carries a tag [Bn]
pointing to that file. This section has NOT yet had the independent number-by-number check that the other drafts are
due to get (it has since been checked: report F4, corrections applied 13 Nov). CDMD: sub-002, δ 8 ms, Δ 19/49 ms, TE 77 ms. Connectome 2.0 (C2): δ 6 ms, Δ 13/30 ms, TE 53 ms, same
b-values; sub-02 and sub-03 raw images, sub-01 raw and preprocessed. All fits are class-median fits of the 2× library
on nine shells unless stated; χ² is in units of σ_m = 0.0109 [B63].

## 3.7 The fitted volume depends on the diffusion-time pair

**Table 4.** Class-median fits. V in pL, k_io in s⁻¹; "a = 1 / a free" = amplitude fixed / free in 0.8–1.25. Floor
treatments: second-moment / Rician-mean / none. For preprocessed sub-01 the three treatments are those fixed in
advance (second-moment with its own σ; Rician-mean with σ at the raw level; none). Sources [B1–B15].

| | CDMD sub-002 | C2 sub-02 (raw) | C2 sub-03 (raw) | C2 sub-01 (raw) | C2 sub-01 (preprocessed) |
|---|---|---|---|---|---|
| Class voxels | 36,743 | 38,772 | 40,798 | 37,481 | 33,381 |
| V, a = 1 | 0.754 / 0.754 / 0.815 | 0.402 / 0.402 / 0.402 | 0.372 / 0.402 / 0.402 | 0.402 / 0.372 / 0.402 | 0.372 / 0.372 / 0.372 |
| V, a free | 0.882 / 0.882 / 0.815 | 0.372 / 0.402 / 0.402 | 0.402 / 0.402 / 0.402 | 0.402 / 0.372 / 0.402 | 0.372 / 0.372 / 0.372 |
| V ratio to CDMD, same treatment, a = 1 | 1 | 0.53 / 0.53 / 0.49 | 0.49 / 0.53 / 0.49 | 0.53 / 0.49 / 0.49 | 0.49 / 0.49 / 0.46 |
| V ratio to CDMD, same treatment, a free | 1 | 0.42 / 0.46 / 0.49 | 0.46 / 0.46 / 0.49 | 0.46 / 0.42 / 0.49 | 0.42 / 0.42 / 0.46 |
| k_io, a = 1 | 75 / 75 / 45 | 70 / 80 / 70 | 90 / 80 / 70 | 80 / 95 / 70 | 95 / 95 / 80 |
| k_io, a free | 60 / 55 / 45 | 80 / 85 / 65 | 85 / 90 / 70 | 80 / 90 / 70 | 90 / 90 / 80 |
| ρ (10⁶/µL), v_i; second-moment, a = 1 | 1.25, 0.94 | 1.93, 0.78 | 2.28, 0.85 | 2.04, 0.82 | 2.28, 0.85 |

In CDMD the library returned a class-median volume of 0.754 pL with the amplitude fixed and 0.882 pL with it free
[B1]. In the three C2 subjects it returned 0.372 or 0.402 pL, which are neighbouring cells of the library grid
[B4–B13]. Over all 72 analysis variants of the first comparison (two subjects, three floor treatments, amplitude fixed
or free, three summary levels, against CDMD magnitude or real-valued data) the volume ratio C2/CDMD was 0.42–0.58
[B20]. Simulations of fixed cells with plausible contaminants (a 10–20% stick fraction, a dot compartment, amplitude
or diffusivity errors, a mixture of sizes) had given ratios of 0.73–1.17 [B24]; pure tracking of the diffusion-time
window predicted 0.51 [B26]. Across the 14 CDMD subjects the fitted volume was 0.754 ± 0.033 pL (range 0.70–0.82) in a
region-balanced sample of 328–418 voxels per subject, a different voxel mix from the whole-brain class used here [B23].

*Raw versus preprocessed images in one person.* For sub-01 the volume from the preprocessed file divided by the volume
from the raw runs was 0.92–1.00, that is, the same grid cell or the next one [B30]. Without floor correction the
class-median signals of the preprocessed file differed from the raw ones by +0.5 to +0.8% on seven shells and by −1.9%
and −3.2% on the two highest long-Δ shells [B31]. The noise floor measured in CSF had a preprocessed-to-raw ratio of 1.00 on the 41 voxels common to both CSF sets
(1.00 and 1.08 when both images are evaluated on the preprocessed or on the raw CSF set) [B32]. All six pre-specified
variants for the preprocessed file gave volume ratios of 0.42–0.49 against the fixed CDMD denominators (0.754 and
0.882 pL; against the CDMD fit without floor correction the uncorrected variant gives 0.46, as in Table 4) [B33]; voxelwise summaries gave 0.46–0.53 [B34].

*Sub-classes and robustness.* Splitting the class at S(b = 4750) into a cortex-like and a striatum-like part gave
ratios of 0.46–0.58 for sub-02 and sub-03 and 0.42–0.49 for preprocessed sub-01 [B35]. For sub-01 (raw and preprocessed) the ratio stayed at 0.39–0.53 when the two highest
long-Δ shells were dropped, when only b ≤ 4750 s/mm² was used, when the class windows were narrowed or widened, in
each half of the brain, and with σ scaled by 0.7 or 1.3 [B27]. With only the four shells at b ≤ 2400 s/mm² the
amplitude-fixed fit stayed at 0.40 pL and the amplitude-free fit moved lower, to 0.29–0.32 pL [B27]. Forcing a volume
of at least 0.64 pL (amplitude fixed) raised χ² from 0.7 to 18.0 for the preprocessed class median; forcing at least
0.75 pL (amplitude free) raised it from 0.2 to 23.1 [B29].

*The two rules written in advance.* The first rule asked for a volume ratio below 0.65 together with an exchange-rate
ratio above 1.3 [B36]. The volume condition was met in every variant. The exchange condition was not met with the
amplitude fixed and noise-corrected data (k_io ratio 0.93–1.20) [B21] and was met in 12 of 18 amplitude-free variants
(1.12–1.64) [B22]. We therefore do not claim a shift in exchange rate. The second rule concerned the preprocessed file
only and asked for a volume ratio of at most 0.65 in all six variants [B37]; it was met. Three procedural points
qualify it [B38]: the CSF voxel set used for its b-value check was redefined after the fits, because the set first
specified contained one to six voxels; the rule had no explicit branch for a floor ratio of 0.8 or more; and it
defined the noise ratio between preprocessed and raw images ambiguously (0.926 or 0.958, with identical V and k_io).

*Exchange rate.* For sub-01 the k_io ratio to CDMD was 1.07–1.27 with the amplitude fixed and 1.33–1.50 with it free
in the six primary variants [B33]. Over all subjects and variants it ranged from 0.93 to 1.80 [B20]. It did not shift
consistently.

Fitted volume therefore differs about two-fold between the two diffusion-time pairs, in all three C2 subjects and
with or without preprocessing; the two datasets also differ in subjects, scanner and echo time.

## 3.8 A cell fitted at one diffusion-time pair does not predict the other

**Table 5.** χ² (σ_m units, amplitude fixed, all class voxels) for CDMD paired with each C2 dataset. "Joint" = one
parameter set for the 18 shells of both datasets. "Out of sample" = parameters fitted to one dataset applied to the
other's nine shells. Preprocessed sub-01 with second-moment correction. Sources [B50–B53].

| Model (joint parameters) | C2 dataset | Separate fits summed | Joint | Out of sample CDMD → C2 | Out of sample C2 → CDMD |
|---|---|---|---|---|---|
| Cell library (3) | sub-02 | 1.23 | 16.45 | 50.36 | 24.00 |
| | sub-03 | 1.24 | 14.40 | 49.16 | 17.89 |
| | sub-01 raw | 0.58 | 12.61 | 40.59 | 18.11 |
| | sub-01 preprocessed | 1.09 | 11.76 | 39.24 | 17.71 |
| Cell library + non-exchanging stick (4) | sub-02 | 0.57 | 8.70 | 50.36 | 13.68 |
| | sub-03 | 0.61 | 8.37 | 49.16 | 9.95 |
| | sub-01 raw | 0.58 | 7.15 | 40.59 | 18.11 |
| | sub-01 preprocessed | 0.95 | 7.58 | 39.24 | 9.93 |
| Stick–exchange, SMEX (4) | sub-02 | 1.17 | 3.26 | 5.61 | 4.28 |
| | sub-03 | 1.08 | 2.35 | 3.60 | 2.81 |
| | sub-01 raw | 1.16 | 3.22 | 4.37 | 5.00 |
| | sub-01 preprocessed | 1.09 | 3.51 | 4.60 | 5.38 |

Each model fitted each dataset alone about equally well (separate χ² 0.6–1.2). They differed when one parameter set
had to describe both diffusion-time pairs. For the four datasets of Table 5, the cell fitted to CDMD missed the C2 signals with χ² 39–50, against 3.6–5.6
for the stick–exchange model: 8.5–13.7 times smaller. In the other direction the values were 17.7–24.0 against
2.8–5.4: 3.3–6.4 times smaller [B55]. Including the other two floor treatments of preprocessed sub-01, the ranges are
38–50 against 3.6–5.6 and 17.7–24.0 against 2.8–6.0, and the factors 7.7–13.7 and 2.9–6.4. Both readings stated before
the preprocessed-data fits were met: the cell library's out-of-sample χ² stayed above 25, and the stick–exchange
model's was at most one third of it (0.07–0.13). With free amplitudes, for the same four datasets, the cell library gave 37.4–40.3 and 13.8–17.8, and the
stick–exchange model 2.8–5.9 and 1.8–3.5 [B54]. The CDMD-fitted cell underpredicted every short-Δ shell of C2 by
2.3–3.5 σ_m and was within about 1 σ_m on the long-Δ shells [B62].

Adding a non-exchanging stick to the cell library lowered the joint χ² to 7.1–8.7 but drove k_io to 120–130 s⁻¹, at
or next to the library maximum, with a stick fraction of 5–10% [B56]. It left the prediction from CDMD to C2 unchanged
and improved the reverse prediction in some datasets only.

The stick–exchange model's own parameters were not stable. Its exchange time from separate fits was 34.2 ms for CDMD
and 17.8, 17.0, 12.3 and 6.5 ms for sub-02, sub-03, raw sub-01 and preprocessed sub-01 (amplitude fixed; 15.8 ms for
preprocessed sub-01 without floor correction), with the intra-neurite diffusivity at its upper bound of 3.5 µm²/ms
in every amplitude-fixed fit [B57]. Joint fits gave 3.0–22.5 ms with the amplitude fixed and 17.7–28.3 ms with it
free [B59–B61]. In the voxel sub-classes the joint-fit exchange time ranged from 1.3 to 67 ms
(`work/matched_models_preproc.log` lines 1034 and 1465; found by the checker, not yet tabulated).

A stick–exchange model thus predicts across diffusion-time pairs several times better than the cell library with one
more parameter, without yielding a stable exchange time.

## 3.9 Signal change across four diffusion times (supporting)

This subsection uses class medians from two datasets and is supporting evidence only. At b = 4250 s/mm² (the short-Δ
value interpolated between b = 3450 and 4750) the class-median signal was 0.106 at t = 11 ms (C2 sub-02), 0.093 at
16.3 ms (CDMD), 0.091 at 28 ms (C2 sub-02) and 0.081 at 46.3 ms (CDMD) [B70]. As a power law S ∝ t^−ν the exponent was 0.19
(sub-02; 0.18 with sub-03) from the first to the last point, 0.17 within C2 and 0.13 within CDMD [B71]. Exponents between neighbouring points that
mix the two datasets were uneven (0.35, 0.03, 0.24), which shows the size of the between-dataset offset [B73]. At
b ≈ 2400 s/mm² the signal changed by about 5% across the four times [B74]. A closed cell with CDMD-fitted
parameters (the entry of the earlier region-balanced fit: k_io 45 s⁻¹, V 0.754 pL) predicts a different shape: 0.074, 0.106, 0.105 and 0.094 at the four times, that is a rise from 11 to 16 ms
followed by a slow fall [B75].

In two subjects of the WAND dataset (one scanner, one TE; uncorrected magnitude images) the exponent between Δ 18 and
30 ms at b = 4000 s/mm² was 0.20 and 0.17 [B76]. Library fits of WAND were not usable: the noise estimate from the b = 2200 split was 2.7–4.2 times the CSF-floor
estimate, the floor correction zeroed the high-b shells, every amplitude-fixed fit sat at the library maximum
(k_io 125–130 s⁻¹), and one subject showed 7–10 mm apparent shifts between series (`work/wand_test.log`; memo §12.2).

## Numbers not yet independently checked

This section was checked on 13 Nov (report F4: all Table 4 and Table 5 cells and about 60 text numbers; corrections
applied). Still combined by the lead rather than read from one log line: the ranges assembled across subjects (0.6–1.2 for separate fits; 7.2–8.7 and
120–130 s⁻¹ for the stick add-on; 2.3–3.5 σ_m residuals) were combined by the lead from the per-dataset values in
`SOURCES_results_B.md`.

## Disagreements between the memo and the logs (from the sources table)

1. Memo §12.2 says the signal at b ≈ 2400 changes "by under 4%" across the four times; recomputed from the matched
   signals it is about 5% [B74, B77].
2. Memo §12.2 quotes the null band for the k_io ratio as 0.75–1.18; for the C2 column of the simulation log the band
   is 0.89–1.18 for grey-matter-like truths (the 0.89 is the deep-grey size-mixture row); 0.75–1.18 pools all protocol
   columns [B25, B88].
3. Memo §12.2 says the stick add-on pushes k_io to "125–130 s⁻¹ with a 7.5–10% stick fraction"; with free amplitudes
   sub-03 gives 120 s⁻¹ [B56, B82].
4. Memo §12.9 gives the floor ratio on separately defined CSF sets as 1.04 and 0.94 (`c2_sub01_lead_checks.log`: each
   image on its own voxel set); `c2_sub01_robustness.log` gives 1.00 and 1.08 when both images are evaluated on one
   set. Both are correct for their definitions; the paper should quote the identical-voxel value (1.00) [B32, B85].
5. `window_controls.log` reports k_io ratios of 1.33–3.00 for some controls; these use the superseded 379-voxel CDMD
   reference and are not used [B39].
