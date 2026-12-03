# Audit of the ISMRM 2027 grey-matter abstract against its analysis outputs

Audited 2026-10-24. Inputs: `ISMRM Abstract 10-21-2026.docx` (original) and `ISMRM_Abstract_Refined.docx` (revised).
Recomputation: [audit_abstract.py](audit_abstract.py) produces 191 checks in [audit_values.csv](audit_values.csv) and the
new paired check in [audit_paired_width.csv](audit_paired_width.csv). Corrected text:
[abstract_corrected.md](abstract_corrected.md). Counts: [count_words.py](count_words.py).

```
PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/audit/audit_abstract.py
PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/audit/count_words.py
PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_table1.py      # regenerates figures_v3/table1.png
```

Versions and inputs: repo `main` at 1b79968. The cohort analysis is uncommitted (`analysis/cdmd_cohort/` is
untracked), so the outputs are identified by path and timestamp. Library `data/libraries/madi_cdmd_d8_D19-49.npz`
(18,820 entries, built 2026-10-16). Fits are in `data/subjects/cdmd/derivatives/madi-fits/*/*_bayes_sigopt`, run with
`--sigma-m 0.010934`, the default v_i limits 0.40–0.99, fixed S0 and no free water. `posterior_width.csv` was
regenerated 2026-10-24 09:18 (seed 20261024) and `table1_retest_medians.csv` 09:44. The numbers in both drafts match
these regenerated files.

---

## 1. Verdict

**Confirmed numerical errors: none.** Every number in the prose (both drafts), the 105 Table 1 cells and the 15 Fig. 3 labels
reproduce from source outputs at the precision written. Two independent pipelines agree:
- `outputs/region_medians.csv` and the `sd_region_medians_allrois.csv` cache differ by at most 5e-5.
- wCV from `multidelta_cells.csv` and from the recomputation differ by at most 2e-4 percentage points.

**Confirmed reporting problems** (definition, label or interpretation, not arithmetic):
1. **σm provenance.** The code's σm = 0.010934 is the sub-001 median tissue MAP residual (README, "sigma_m decision"),
   not a measured 1/SNR_b0.
   - Measured single-volume b0 noise is SD/S0 = 0.047, i.e. SNR ≈ 21.
   - Implied noise of the direction-averaged shells is 0.0084 (32 directions) and 0.0059 (64 directions).
   - So σm is 1.3–1.8 × the thermal shell noise and also absorbs model misfit.
   - The value, its use as a fixed SD (`exp(−SSE/2σ²)`) and the b0 = 1 normalization all match the author's
     clarification. Writing "σm = 1/SNRb0" reads as a measured SNR of 91, which the data contradict.
   - Correction: "fixed σm = 0.011 … (b0 = 1; assumed SNRb0 ≈ 91)".
2. **Prior support unstated.** The prior is uniform in physical (k_io, ρ, V), but only on the band 0.40 ≤ ρV ≤ 0.99.
   - The weights are q = ρ·V·dlnρ·dlnV·dk (`madi/library.py`, `LogGridDefinition`).
   - Because of the band, the marginals of ρ and V are ≈ 1/ρ and 1/V, i.e. near log-uniform. That is why the Fig. 2
     prior looks flat on log axes.
   - "Uniform prior in ρ and V" without the band invites the wrong reading. Correction: add "within 0.40 ≤ ρV ≤ 0.99".
3. **Table 1 width label.** The width entries are medians over 70 subject × region values, each a 400-voxel median,
   not medians over 5 regions. The value happens to be the same for the headline entry (Δ49 (3) ρ: 0.578 either way).
   - The Table 1 image header said "1 = prior". It is regenerated.
4. **"Most repeatable" (original draft only).** Not uniform:
   - Pooled, Δ49 (4) at 1.80% beats Δ19 (3) at 2.14%.
   - For V, Mixed B at 2.5% beats Δ19 (3) at 3.1%, and Δ49 (4) is 5.6%.
   - The revised wording ("could nevertheless be highly repeatable") is supported.
5. **Fig. 2 subject.** Fig. 2 used sub-001, while Figs. 1B and 3 use sub-002, the subject closest to the cohort A8
   medians. By that score sub-001 is the *least* representative of the 14 (0.178 vs 0.034), and "one subject's" in
   all three captions implied the same person. **Resolved (2026-10-25):** Fig. 2 is regenerated for sub-002. About 4%
   of pixels changed, all on the curves; the region-averaged posteriors of the two subjects are close.
6. **Interpolation label.** The Δ19 signal is interpolated by PCHIP in log S over all retained Δ19 shells, not
   linearly between the neighbouring shells. Linear log interpolation gives slightly lower ratios (§3G).
7. **WM ratio.** It is 0.999 at b = 2300 and 0.994 at b = 4250, so "0.99–1.00", not "0.99".

**Apparent discrepancies resolved:**
- Original wCV prose vs Table 1. The prose uses the median over all 15 region × parameter cells; Table 1 uses
  parameter-wise medians over 5 regions. Both are correct. For All 9 the pooled median is 3.52% and the median of the
  three Table 1 entries is 4.5%; these are different statistics, not an error.
- Fig. 3 vs Table 1 (71 vs 69, 1.16 vs 1.15, 61 vs 60, 2.62 vs 2.59): Fig. 3 shows the **median** over 14 subjects,
  Table 1 the **mean ± SD**. Both are reproduced exactly.
- Nine-shell ratios: every range reproduces as a **ratio of cohort medians**. That is, per region, the median over
  subjects of the regional median, single-Δ divided by All 9.
  - With ratios of cohort means the mixed ρ range becomes 0.95–1.28 and the Δ49/mixed k_io range 0.88–1.35.
  - Readers cannot reproduce these ratios from Table 1, which shows means. Hence "cohort-median" in the correction.
- Original Δ49-only density claim (wCV 0.7–1.4%, width 0.52–0.61): Δ49 **3-shell** only, range over the 5 regions.

**Remaining unknowns / not verified:**
- Ref. 12: volume, pages and DOI. The preprint (bioRxiv 10.1101/2025.06.19.660512) and its MRM publication were found;
  MRM 2026;96(5):2278–2291, doi:10.1002/mrm.70507 could not be confirmed. Ref. 8 issue number (3) is not confirmed;
  the volume, article number and DOI are.
- Fig. 2 medians and intervals were re-executed for sub-002 and printed ([fig2_stdout.txt](fig2_stdout.txt)); they were not compared with an independent implementation.
- Spatially varying b-values from gradient nonlinearity. The `.bval` files hold nominal shell values (mean raw b =
  nominal) and no per-voxel b correction is used. Its effect was not assessed.
- The Δ19 inflation of k_io relative to All 9 is region-specific: in cortex it is 0.85–0.87 and in caudate 1.07–1.12.
  This is consistent with the abstract, which names the three regions concerned.

---

## 2. Calculation pipelines

| Output | Pipeline |
|---|---|
| Fit | Voxel signal → per-shell direction mean → ÷ shared b0 (mean of 50 b0 volumes, the same volume for both Δ) → posterior weights ∝ q_i·exp(−‖m − s_i‖²/2σm²) over 18,819 entries → posterior mean and SD maps |
| Regional value | Voxel posterior mean → median over voxels of the region in the inclusion mask (brain mask, b0 > 0, ADC(1500) ≤ 1.5 µm²/ms) |
| Table 1 estimates | Regional value → mean ± SD (ddof 1) over 14 subjects (ses-01, part-real) |
| Fig. 3 labels | Regional value (cortex, both hemispheres) → median over 14 subjects |
| Fig. 3 maps | sub-002 voxel posterior means sampled onto a left-hemisphere surface built from the DWI-space aparc+aseg |
| Ratios to All 9 | Per region: cohort median of the arm ÷ cohort median of All 9 → range over regions × arms |
| Posterior width | ≤ 400 random voxels per region and subject (seed 20261024, the same voxels for every arm) → per voxel the equal-tailed 5–95% interval from the discrete weighted CDF (entries sorted; log10 for ρ and V, linear for k_io) ÷ the prior's 5–95% interval (k_io 6–125 s⁻¹; ρ 10^−1.86–10^0.86 × 10⁶/µL; V 10^−1.04–10^1.69 pL) → median over voxels → stored per subject × region |
| Width, prose ranges | → median over 14 subjects per region → min–max over 5 regions × the arms in the group (3-shell single = Δ19 (3) and Δ49 (3); "all retained" = Δ19 (5) and Δ49 (4); mixed = A and B) |
| Width, Table 1 | → median over all 70 subject × region values |
| wCV | Regional value at ses-01 and ses-02 for 7 subjects → wCV = √(meanᵢ[sᵢ²/mᵢ²]), sᵢ² = (x₁ − x₂)²/2, mᵢ = pair mean → ×100 → Table 1: median over 5 regions per parameter; original prose: median over 15 region × parameter cells |
| Signal ratio (Fig. 1C) | Per subject and region: mean S/S0 over voxels → PCHIP in log S over Δ19 shells (b ≥ 1500) evaluated at the Δ49 b → S49/S19 → points = subjects, bars = median over 14 |
| Signal ratio (Fig. 1B) | sub-002 voxelwise PCHIP ratio → sampled on the surface with smoothing (σ 3 mm, radius 7 mm, 6 iterations) |
| Fig. 2 | sub-002 region-averaged signal (cortex, putamen) → posterior at the voxel σm (illustrative common-noise convention) → weighted Gaussian KDE in plotted coordinates (per log10 unit for ρ and V; prior drawn in the same measure) |

Voxel selection: random within the inclusion mask, without replacement, one seed per subject. The same voxel indices
are used in every arm, so width comparisons between protocols are paired. No values were missing: n_vox = 400 for all
490 subject × arm × region rows.

---

## 3. Audit table

Status codes: **V** verified; **L** label or definition fix; **I** unsupported or overstated interpretation;
**U** unverifiable from the available inputs. Sources: `PW` = `pi_update/posterior_width.csv`; `SD` =
`pi_update/sd_region_medians_allrois.csv`; `RT` = `abstract/table1_retest_medians.csv`; `DR` =
`nexi_comparison/outputs/delta_ratio.csv`.

### A. Repeatability

| Location | Claim | Source / code | Calculation | Recomputed | Status | Minimal correction |
|---|---|---|---|---|---|---|
| Orig. Results | 3-shell single-Δ 1.7–2.1% | RT; `common.wcv_pairs` | median of 15 region × parameter wCVs | Δ49 1.67, Δ19 2.14 | V (pooled) | Define as pooled if reused |
| Orig. Results | mixed 2.8–3.5% | same | same | B 2.80, A 3.46 | V | — |
| Orig. Results | nine shells 3.5% | same | same | 3.52 | V | — |
| Orig. Results | all shells Δ49 1.8%, Δ19 3.8% | same | same | 1.80, 3.76 | V | — |
| Orig. Results | Δ49-only ρ wCV 0.7–1.4%, width 0.52–0.61 | RT, PW | Δ49 (3), range over 5 regions | 0.69–1.35%; 0.517–0.614 | V | — |
| Orig. Results | 3-shell single-Δ "the most repeatable" | RT | order of pooled medians | Δ49(3) 1.67 < Δ49(4) 1.80 < Δ19(3) 2.14 < …; V: Mixed B 2.47 < Δ19(3) 3.06 | I | Removed in the revision (supported) |
| Revised Results | Δ49 (3) density wCV 1.0% | RT | median of 5 regional wCVs | 1.02 | V | — |
| Revised Results | width 0.58 | PW | median of 70 subject-region values | 0.578 (median of regional medians also 0.578) | V | — |
| Table 1 | 21 wCV cells | RT | median over 5 regions per parameter | all match | V | — |

### B. Estimates

| Location | Claim | Source | Calculation | Recomputed | Status | Correction |
|---|---|---|---|---|---|---|
| Table 1 | 63 cells (3 regions × 3 parameters × 7 arms) | SD | regional median → mean ± SD over 14 | all match | V | Caption: "Regional medians of voxelwise posterior means" |
| Fig. 3 | 15 labels (e.g. All 9 k_io 71, ρ 1.16; Δ49 (4) 61, 2.62) | SD | regional median → median over 14 | all match | V | Caption: "cohort median (14 subjects) of the regional median cortical posterior mean" |
| Fig. 3 vs Table 1 | 71 vs 69 ± 5, etc. | SD | median vs mean over subjects | 70.58 vs 68.62 | V (different statistics) | — |
| Methods | "Regional medians were taken" | `make_protocol_sd_allrois.py` | median over voxels of posterior means | — | V | (Table caption carries the detail) |

### C. Posterior widths

| Location | Claim | Recomputed (unrounded) | Status | Note |
|---|---|---|---|---|
| Results | 3-shell single ρ 0.35–0.61, V 0.34–0.62 | 0.3507–0.6136; 0.3371–0.6245 | V | range over 5 regions × {Δ19 (3), Δ49 (3)} |
| Results | all retained ρ 0.32–0.60, V 0.31–0.60 | 0.3157–0.5960; 0.3122–0.5995 | V | {Δ19 (5), Δ49 (4)} |
| Results | mixed ρ 0.09–0.19, V 0.07–0.17 | 0.0876–0.1929; 0.0750–0.1749 | V | |
| Results | nine shells ρ 0.04–0.07, V 0.05–0.07 | 0.0350–0.0702; 0.0499–0.0750 | V | 2–4 grid steps (one ρ step = 0.0175 of the prior width): resolution-limited |
| Results | k_io Δ19 0.71–0.98; Δ49 0.32–0.86; mixed 0.26–0.66; nine 0.08–0.42 | 0.714–0.983; 0.319–0.861; 0.261–0.656; 0.084–0.420 | V | Δ19 and Δ49 ranges include the 5/4-shell arms |
| Results / Discussion | "changed this little" (ρ, V) | median regional change Δ19 3→5: ρ −0.035, V −0.013; Δ49 3→4: ρ −0.083, V −0.075 | V for ρ, V | Not for k_io: Δ49 3→4 shells −0.22 (0.61→0.39). The text limits the claim to ρ and V, which is correct |
| Methods | posterior-to-prior 90% width | `posterior_width.py` `interval_width` | V | Equal-tailed on the discrete weighted CDF; the denominator is the prior's 90% interval, not its full support; log10 width (base-independent ratio) |
| Table 1 | "1 = equal interval widths" | — | L (fixed) | The image header said "1 = prior"; regenerated |
| Caption | "medians over five GM regions" (widths) | 70-value median | L | "medians over 14 subjects × five GM regions" |

Multimodality: k_io posteriors are multimodal (Fig. 2). The equal-tailed width spans any gaps, so a k_io width near 1
means "spread over most of the prior range", not prior domination or non-identifiability as such. The abstract avoids
both stronger claims.

### D. Ratios to the nine-shell reference

| Claim | Ratio of cohort medians | Ratio of means | Median of within-subject ratios | Status |
|---|---|---|---|---|
| Single-Δ ρ 1.0–2.9 | 0.990–2.890 | 1.013–2.901 | 0.972–2.899 | V (cohort medians) |
| Mixed ρ 0.93–1.28 | 0.932–1.283 | 0.948–1.275 | 0.938–1.268 | V only as cohort medians → L |
| Δ19 k_io 1.6–2.0 (putamen, hippocampus, cerebellar cortex; 3 and 5 shells) | 1.566–2.000 | 1.600–2.003 | 1.558–2.006 | V |
| Δ49 + mixed k_io 0.86–1.38 | 0.861–1.384 | 0.878–1.352 | 0.862–1.360 | V only as cohort medians → L |

Correction: "Single-Δ cohort-median ρ estimates …". The text already avoids calling these differences bias; keep it
that way. All 9 shares every protocol's shells and is a reference, not ground truth.

### E. Cohort, protocols and acquisition

| Item | Recomputed | Status |
|---|---|---|
| 14 subjects, 7 same-day pairs | 14 unique (sub-001…014), 7 with ses-02 (sub-001…007); 21 sessions, not 21 people | V |
| 3 T Connectom, 300 mT/m, δ 8 ms, Δ 19/49 ms, TE 77 ms | BIDS sidecar (TR 3.8 s per Tian et al.; the NIfTI header reads 3.6 s) | V |
| 2 mm isotropic | 2.0 × 2.04 × 2.04 mm | V (nominal) |
| Retained shells | Δ19 1500, 2400, 3450, 4750, 6000; Δ49 2300, 4250, 6750, 9850. Excluded by the [1000, 12000] window: Δ19 50, 350, 800; Δ49 200, 950, 13 500, 17 800 | V ("all retained", not "all available") |
| Arm shells | Arm `.bval` files match the drafts' lists for all 7 arms | V |
| Direction-weighted volumes | Δ19 (3) 192, Δ49 (3) 160, Mixed A 192, Mixed B 160, Δ19 (5) 288, Δ49 (4) 224, All 9 512 | V: matched pairs Δ19(3)/Mixed A and Δ49(3)/Mixed B have equal volumes; Δ19-only vs Δ49-only are not equal in time |
| One deviation | sub-002 ses-02 Δ19 b6000 has 60 of 64 directions (`shell_deviations.csv`) | V (accepted) |
| Isolated Δ effect? | Mixed A replaces Δ19 b4750 with Δ49 b4250; Mixed B replaces Δ49 b4250 with Δ19 b4750. Both b and Δ change | The text claims a protocol effect at a fixed shell count, not a pure Δ effect: OK |

### F. Prior, likelihood and library

| Item | Recomputed | Status |
|---|---|---|
| 18,819 entries | 18,819 cellular + 1 free-water atom (excluded) | V |
| k_io 0–130 s⁻¹ | 0–130 | V |
| ρ 10⁴–10⁷ cells/µL | 9.95 × 10³–10⁷ | V |
| V 0.04–92 pL | 0.041–91.6 | V |
| v_i band | realised 0.400–0.987; candidates 0.40–0.99 | L: add to Methods |
| D0 3 µm²/ms | library metadata / README | V (documented, not re-derived) |
| Prior measure | uniform in physical units on the v_i band; marginal of log10 ρ flat to within ±15% over the inner bins | V + L |
| Library signals | 7 of 9 b-values PCHIP-interpolated (log S) from a 500 s/mm² grid; 2300 and 2400 lie below the validated window (expected error ~1e-4 vs noise ~6e-3); Monte Carlo noise not in the likelihood | Caveat; no change needed for the abstract |
| σm | SD (not variance), fixed, the same for all shells (32 and 64 directions) and both Δ; shared-b0 correlation not modelled | L (see verdict 1) |
| Feasibility | Cortex E[ρ]E[V] vs E[ρV] (from joint draws, `vi_map`): Δ19(3) 1.22 vs 0.80; Δ49(3) 2.83 vs 0.78; Mixed A 0.87 vs 0.82; Mixed B 0.92 vs 0.85; All 9 0.88 vs 0.89 | V: all E[ρV] ≤ 0.99. The large single-Δ gap means strongly negative ρ–V posterior covariance (new check, not in the text) |

### G. Signal ratio

| Claim | PCHIP region-mean (Fig. 1C) | Linear log interpolation | Voxel median | Status |
|---|---|---|---|---|
| GM b2300 0.96–0.97 | 0.956–0.969 | 0.950–0.965 | 0.956–0.970 | V |
| GM b4250 0.88–0.92 | 0.876–0.917 | 0.859–0.908 | 0.870–0.915 | V |
| WM "0.99" | 0.999 (2300), 0.994 (4250) | 0.993, 0.984 | 0.999, 0.993 | L → "0.99–1.00" |
| Non-positive samples | — | — | ≤ 0.065% of voxels dropped (voxel median only) | V |

The ranges cover the five GM regional cohort medians. Linear interpolation lowers every ratio by 0.004–0.017,
including WM. The GM − WM contrast is the robust part. "Consistent with previous findings¹²" is appropriately
modest; a ratio below 1 is not by itself proof of exchange.

### H. Figures, captions and references

| Item | Finding | Status |
|---|---|---|
| Fig. 1A | Matches the arm files | V |
| Fig. 1B | sub-002, voxelwise ratio, surface-smoothed | L: "voxelwise", "representative subject" |
| Fig. 1C | Ratio of region-mean signals, not the mean of voxel ratios | L: "Ratios of region-mean signals" |
| Fig. 2 | Was sub-001 (≠ Fig. 1B/3); marginal KDEs in plotted coordinates, prior in the same measure | **Regenerated** for sub-002; caption "the representative subject's" |
| Fig. 3 | 5-/4-shell single-Δ arms (A6/A7), not the 3-shell arms; left hemisphere maps; labels use both hemispheres | V; caption clarified |
| Table 1 image | Header "1 = prior", "median over 5 GM regions" | **Regenerated** (`make_table1.py`, numbers unchanged) |
| WM excluded | Only from library fitting; WM is used in the model-free ratio | V (the revised wording is explicit) |
| Ref. 6, Fig. S3c | "hyperbolic iso-v_i contours" in ρ–V space (`docs/papers/nbm4781-sup-0001…docx`) | V: supports the qualified sentence; does not show this study's joint posterior |
| Ref. 1 | Kärger 1985, 23:129-148 | V (the repo sheet's "1988" is wrong; the abstract is right) |
| Ref. 8 | NMR Biomed 2026;39:e70232, doi:10.1002/nbm.70232 (PMC12859530) | V (issue number U) |
| Ref. 12 | Preprint found; MRM volume, pages and DOI not confirmed | U: author to check |
| Funding / links in the body | None present | V |
| Superscript citations | Present | V |

---

## 4. New check (not part of the original analysis): paired posterior-width ratios

Per subject: the median width over 5 GM regions; ratio of a mixed protocol to its shell-count-matched single-Δ
protocol; median over 14 subjects; 95% CI from 10,000 subject resamples (pairing retained). This is a summary of
within-subject ratios.

| Mixed / matched single | ρ | V | k_io |
|---|---|---|---|
| Mixed A / Δ19 (3) | 0.41 [0.39, 0.41] | 0.40 [0.40, 0.45] | 0.62 [0.61, 0.65] |
| Mixed B / Δ49 (3) | 0.27 [0.27, 0.29] | 0.25 [0.22, 0.25] | 0.89 [0.86, 0.95] |
| Mixed A / Δ19 (5) | 0.45 [0.43, 0.45] | 0.43 [0.43, 0.47] | 0.67 [0.66, 0.69] |
| Mixed B / Δ49 (4) | 0.33 [0.32, 0.36] | 0.29 [0.26, 0.29] | **1.40** [1.33, 1.52] |

ρ and V narrow by 2.2–4× in every one of the 14 subjects; the subject maxima are 0.25–0.50. That supports
"substantially". The CIs are tight partly because widths are quantized by the grid. For k_io, Mixed B is *wider* than
Δ49 (4): do not extend the "second Δ narrows" claim to k_io. The abstract does not.

---

## 5. Corrections applied in `abstract_corrected.md` (relative to the revised draft)

| Section | Revised | Corrected |
|---|---|---|
| Methods | "a uniform prior in kio, ρ, and V and a Gaussian likelihood with fixed σm = 1/SNRb0 = 0.011 for normalized, direction-averaged data (b0 signal = 1)" | "a prior uniform in kio, ρ, and V within 0.40 ≤ ρV ≤ 0.99 and a Gaussian likelihood with fixed σm = 0.011 for normalized, direction-averaged data (b0 = 1; assumed SNRb0 ≈ 91)" |
| Methods | "interpolating Δ19 signals in log space between neighbouring shells" | "interpolating Δ19 signals in log space (PCHIP)" |
| Results | "against 0.99 in WM" | "against 0.99–1.00 in WM" |
| Results | "Single-Δ ρ estimates were 1.0–2.9 times" | "Single-Δ cohort-median ρ estimates were 1.0–2.9 times" |
| Fig. 1 | "(B) Signal ratio … on one subject's left cortical surface. (C) Regional mean ratios in …" | "(B) Voxelwise signal ratio … on a representative subject's left cortical surface. (C) Ratios of region-mean signals in …" |
| Fig. 2 | "fitted to one subject's region-averaged cortex and putamen signals" | "fitted to the representative subject's region-averaged cortex and putamen signals" (figure regenerated for sub-002) |
| Fig. 3 | "on one subject's left cortical surface … cohort median of the cortical posterior mean (14 subjects)" | "on the representative subject's left cortical surface … cohort median (14 subjects) of the regional median cortical posterior mean" |
| Table 1 | "Regional estimates …; posterior-to-prior 90% interval-width ratios …; Width and wCV entries are medians over five GM regions." | "Regional medians of voxelwise posterior means …; equal-tailed posterior-to-prior 90% interval-width ratios …; Width entries are medians over 14 subjects × five GM regions; wCV entries are medians over five GM regions." |

Everything else in the revised draft is supported as written. That includes the qualified trade-off sentence, "same
shell count" (not equal time), the internal-reference framing, "little effect" limited to ρ and V, and the
repeatability example.

Optional (not applied; the author's choice):
- Discussion: one sentence could cite the joint-posterior evidence for the trade-off (cortex Δ49 (3) E[ρ]E[V] = 2.83
  vs E[ρV] = 0.78), labelled as such.
- "Previous applications of this library" → "of this simulation-library approach": the study uses an independent
  reimplementation.

## 6. Final counts (`count_words.py`)

Counting rules: superscript citation markers are removed. *Standard* counts whitespace-separated tokens, including
symbols such as "=" and "+"; a hyphenated term or a numeric range is one word. *Conservative* also splits at every
hyphen and en dash. "+ slashes" also splits at slashes (S(Δ49)/S(Δ19), mT/m, s/mm²). The synopsis includes its four
labels; the body includes the five headings.

| Item | Revised (as supplied) | Corrected | Limit |
|---|---|---|---|
| Title | 114 characters | 114 characters | 125 |
| Impact | 36 words (conservative 37) | 36 (37) | 40 |
| Synopsis | 90 words (conservative 93) | 90 (93) | 100 |
| Body | 685 words; conservative 741; + slashes 751 | **691; conservative 749; + slashes 758** | 750 |
| Fig. 1 caption | 352 characters | 384 | 500 |
| Fig. 2 caption | 315 | 330 | 500 |
| Fig. 3 caption | 290 | 321 | 500 |
| Table 1 caption | 340 | 432 | 500 |

The standard and conservative counts of the supplied revision reproduce the stated 685 and 741. Figures: 3 plus
Table 1 = 4 of 5. The separate preview figure (3:2, no caption) still has to be prepared.

## 7. Images to replace in the docx

- `figures_v3/table1.png`: regenerated today with the corrected width header. Replace the docx table image.
- `figures_v3/fig2_posteriors.png`: regenerated 2026-10-25 for sub-002 (`make_abstract_v3_figures.py fig2`, which
  now sets the subject to `REP`). Replace the docx Fig. 2 image.
- Figs. 1 and 3: no image change required; the caption edits suffice.
