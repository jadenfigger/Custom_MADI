# Alternative-substrate comparison: can a soma-free tissue make MADI look like the human data?

*18 November 2026. Analysis folder: `analysis/post_abstract_strategy/alternative_substrate_comparison/`. All numbers below are
recomputed from the saved tables by `summarize.py` and checked against them by hand.*

## The short answer

**Yes, in large part.** We simulated tissue that contains only neurites (sticks) and extra-neurite water, with no closed
cell bodies. Its properties were identical on both scanners. MADI was then fitted to these synthetic signals, and the
fits reproduced three of the four human patterns over most of the declared grid:

| Human observation | Reproduced by the soma-free tissue? |
|---|---|
| Smaller fitted volume on Connectome 2.0 (ratio ≈ 0.42–0.58) | **Yes.** Median ratio 0.58 with amplitude fixed and with amplitude profiled. The ratio is below the 0.65 gate in 62/72 tissues (amplitude fixed) and 71/72 (profiled). |
| Substantial MADI exchange in tissue whose real exchange is ≈ 0 | **Yes.** MADI k_io = 20–90 s⁻¹ (CDMD) and 35–90 s⁻¹ (Connectome) for every one of the 18 non-exchanging tissues (amplitude fixed; 20–40 and 30–70 s⁻¹ profiled). |
| A CDMD-fitted entry predicts Connectome data poorly, mostly in the short-Δ shells | **Yes, including the shape.** The transfer misfit is ≥ 9 χ² units in 67/72 tissues (fixed) and 72/72 (profiled). The residual sits in the short-Δ block (median +3.4 σ_m), as in the humans (+3.0 σ_m). |
| Sensitivity to amplitude treatment | **Partly.** Profiling the amplitude changes the joint "volume and rate" verdict for 22/72 tissues. However, the synthetic data ask for a similar amplitude (≈ 1.15–1.2) on both protocols, whereas the human fits ask for different amplitudes (1.10 on CDMD versus 0.92–0.97 on Connectome). That asymmetry is **not** reproduced, and a follow-up adding each protocol's echo time with compartment T2 or CSF does not produce it either (section 4.6). |

So a structural mismatch between a soma-free substrate and a closed-cell model **is sufficient to generate** the volume
shift, the apparent exchange and the transfer failure. It does not show that this is what happens in human cortex. The
human comparison also changes scanner, echo time, processing and participant, and none of that was simulated here.

---

## 1. What was simulated, and what stayed fixed

**The tissue.** Each synthetic tissue is the stick-plus-exchange (SMEX/NEXI) model. Neurites are sticks with axial
diffusivity Di and no radial diffusion, with signal fraction f. The surrounding water diffuses freely with diffusivity De.
Water swaps between the two at a rate set by the exchange time tex. There is **no finite, closed cell body**. That is why
this is a "substrate without closed somas" and not "cell-free tissue": neurites are still cells.

The grid was declared before any fitting (`config.json`): 3 × 3 × 2 × 4 = **72 tissues**.

- f = 0.30, 0.40, 0.50
- Di = 1.5, 2.0, 2.5 µm²/ms
- De = 0.6, 1.0 µm²/ms
- tex = 10, 30, 70 or 10⁶ ms. The last is practically no exchange.

**Exchange convention (generating model).** 1/tex = r_ie + r_ei. The outward neurite rate is r_ie = (1 − f)/tex per ms,
which is **1000 (1 − f)/tex in s⁻¹**; r_ei = f/tex. Across the grid r_ie is 50–70 s⁻¹ (tex 10 ms), 16.7–23.3 (30 ms),
7.1–10 (70 ms), and 0.0005–0.0007 s⁻¹ (10⁶ ms). This is a different quantity from MADI's k_io (section 3); the two
are never equated in this report.

**What stayed fixed across protocols:** every tissue parameter and every signal fraction. Signals are noise-free,
normalised (amplitude exactly 1), and computed with the repository's finite-pulse SMEX forward model
(`analysis/cdmd_cohort/nexi_comparison/nexi_model.py::smex_signal`, not modified). Its parameter order is
(tex, Di, De, f), b is in ms/µm² (the s/mm² values ÷ 1000), and it uses a rectangular-pulse PGSE waveform (no ramps; q² = b/(Δ − δ/3); the pulses integrated with a
4th-order Magnus scheme, the gap between them exactly) with each
protocol's own δ and Δ. No relaxation, echo-time or normalisation difference exists between the two simulated
acquisitions, by design. Any difference between the two MADI fits therefore comes only from the gradient timing and the
model mismatch.

## 2. What changed between the two protocols

Only the gradient timing. Both protocols use the same nine b-values.

| Protocol | Pulse width δ | Short Δ (b = 1500, 2400, 3450, 4750, 6000 s/mm²) | Long Δ (b = 2300, 4250, 6750, 9850 s/mm²) | Effective times t = Δ − δ/3 |
|---|---|---|---|---|
| CDMD | 8 ms | 19 ms | 49 ms | 16.3 / 46.3 ms |
| Connectome 2.0 (C2) | 6 ms | 13 ms | 30 ms | 11.0 / 28.0 ms |

## 3. What the MADI fitter could change

MADI chooses one entry from a pre-computed library of permeable Voronoi-cell tissues. Each entry has a cell density ρ,
a cell volume V, a packing v_i = ρV and an exchange rate k_io. k_io is the library's nominal intracellular→extracellular
rate (MADI I, Eq. 5). Each protocol has its own library, built from the same simulations at that protocol's δ and Δ:

- CDMD: `work/lib_d8_D19-49_allb_rhoV2x.npz`
- C2: `work/lib_d6_D13-30_allb_rhoV2x.npz`

The fitter's settings were:

- **Admissible set:** 0.40 ≤ v_i ≤ 0.99, with the free-water entry excluded. This leaves 74,613 entries per library:
  k_io 0–130 s⁻¹, V 0.041–99 pL.
- **Diffusivity scale:** fixed at the library value (D0 = 3.0 µm²/ms) in this primary experiment.
- **Amplitude:** either (1) fixed at 1, or (2) profiled, meaning the best value in 0.80–1.25 is chosen per entry.
- **Primary estimate:** the minimum-error entry. Scores are χ² = Σ(y − a·S_entry)²/σ_m² with σ_m = 0.010934. These are
  *tolerance-scaled squared residuals*, not calibrated χ² statistics, because σ_m is about twice the thermal noise.
- **Bayesian summaries:** posterior means and SDs, using the existing prior (library weights) and likelihood
  (`probes/pas.py::posterior_moments`). In the Bayes columns, "amplitude profiled" means the amplitude is
  **marginalised** over a flat prior on 0.80–1.25, not profiled.

**Entry correspondence was verified before any transfer.** In both files the arrays k_io, ρ, V, v_i, weights,
free-water flags and the interpolation flags are identical and in the same order. Each pair's (δ, Δ) matches its
protocol. All nine queried b-values lie inside the stored 0–12,000 s/mm² grid. Seven of them (2300, 2400, 3450, 4250,
4750, 6750, 9850) fall between grid points and are read by PCHIP interpolation of log-signal, as in all earlier probes.
**Transfer** means taking the source protocol's best entry and its fitted amplitude, and predicting the target protocol
from the same entry index with no refit. A secondary column (`chi2_tr_*_tgtamp`) lets the amplitude re-adjust on the
target with the entry frozen.

## 4. What happened

Tables: `tables/primary_pairs.csv` has one row per tissue × amplitude mode; `tables/primary_fits.csv` has one row per
tissue × protocol × mode, with per-shell residuals and Bayes summaries. Grid-wide counts are in
`tables/summary_grid.csv`, `summary_by_tex.csv`, `summary_amplitude.csv` and `summary_transfer_pattern.csv`.

### 4.1 Volume: smaller on Connectome 2.0, almost regardless of the tissue

![Figure 1](figures/fig1_volume_exchange.png)

*Figure 1. (A) Best-entry volume ratio V(C2)/V(CDMD) for all 72 tissues, grouped by generating exchange time, with
amplitude fixed (blue) and profiled (orange); black diamonds are the archived human class-median fits re-run with the same
code. (B) MADI k_io from the CDMD and C2 fits, against the generating outward neurite rate printed below each group.
(C) Posterior-mean volume ratio against the best-entry ratio, showing that the shift is not an artefact of choosing the
single best entry.*

| | Amplitude fixed | Amplitude profiled |
|---|---|---|
| Median V(C2)/V(CDMD) (best entry) | 0.577 | 0.577 |
| Ratio < 1 | 69/72 | 72/72 |
| Ratio < 0.65 (pre-registered gate) | 62/72 | 71/72 |
| Ratio inside the human range 0.42–0.58 | 52/72 | 65/72 |
| Posterior-mean ratio, median (range < 0.65) | 0.575 (62/72) | 0.566 (72/72) |
| Human, same estimator (CDMD + C2 sub-02 / sub-03) | 0.533 / 0.493 | 0.456 / 0.493 |

Typical fitted volumes for the non-exchanging tissues are 0.47–0.75 pL on CDMD and 0.27–0.44 pL on C2. The human values
are 0.75–0.82 pL and 0.37–0.40 pL. **These volumes describe no structure in the generating tissue, which has no somas.**
They are the size of closed cell that best imitates a stick-plus-Gaussian signal at each timing. They are not a recovered
soma size.

The ratio hardly depends on f, Di, De or tex once exchange is not fast. Its values sit on a few library grid steps
(0.493, 0.533, 0.577, 0.624, 0.675), because neighbouring volume nodes differ by about 8%. This quantisation limits the
precision of any single ratio to roughly ±8%.

**Where the volume pattern fails.** All ten amplitude-fixed failures (ratio ≥ 0.65) and the single amplitude-profiled
failure have fast exchange (tex = 10 ms), apart from one tex = 70 ms case (tissue 2, ratio 0.675). The extreme cases are
De = 0.6 with tex = 10 ms (tissues 0, 8, 16). There the ratio *rises above 1* (1.27–1.73), k_io sits at the 130 s⁻¹
upper bound, and MADI fits poorly even within one protocol (χ² 15–22). With profiled amplitude these cases fall back to
0.53–0.62, so in this corner the volume verdict depends on the amplitude treatment.

**Candidate interpretation, not established.** At fixed b, the finite-pulse motional-narrowing argument gives
V_fit ∝ (D0 δ t)^{3/4}. This predicts C2/CDMD ratios of 0.60 (short-Δ block) and 0.55 (long-Δ block). The simpler
window law V ∝ t^{3/2} predicts 0.55 and 0.47. The observed 0.49–0.62 is consistent with both. Two protocols that change
δ and t together cannot separate the two laws, or isolate pulse width from timing; that needs a design that varies δ at
fixed t.

### 4.2 Apparent exchange in tissue that does not exchange

| Generating tex | Generating r_ie (s⁻¹) | MADI k_io CDMD, median (fixed / profiled) | MADI k_io C2, median (fixed / profiled) | k_io ratio C2/CDMD, median (fixed) |
|---|---|---|---|---|
| 10 ms | 50–70 | 118 / 95 | 115 / 110 | 1.02 |
| 30 ms | 16.7–23.3 | 53 / 45 | 73 / 63 | 1.44 |
| 70 ms | 7.1–10 | 40 / 35 | 60 / 50 | 1.43 |
| 10⁶ ms | ≈ 0.0006 | 29 / 28 | 50 / 45 | 1.63 |

For the 18 non-exchanging tissues, best-entry k_io is 20–90 s⁻¹ (CDMD) and 35–90 s⁻¹ (C2) with amplitude fixed, and 20–40
and 30–70 with amplitude profiled. **All 18 exceed the declared "substantial" threshold of 20 s⁻¹** on CDMD. Posterior
means agree: 21–67 s⁻¹ (CDMD) and 34–97 s⁻¹ (C2). The human values are 40–45 s⁻¹ (CDMD) and 70–90 s⁻¹ (C2).

MADI's rate rises with the generating rate, but it never falls to zero. It is also systematically higher on C2. The
k_io ratio exceeds the 1.3 gate in 39/72 tissues (fixed) and 45/72 (profiled); among the 18 non-exchanging tissues it
does so in 14 (fixed) and 18 (profiled). This extends the earlier CDMD-only control (`nexi_comparison/outputs/crossmodel.md` §B, Di = 3.5, k_io 27–45 s⁻¹)
to both protocols and to plausible Di. The apparent exchange is the closed-cell model cancelling the restricted-signal
rise it would otherwise predict at the longer Δ. It is not a measurement of membrane transport in this tissue.

### 4.3 Transfer between protocols

![Figure 2](figures/fig2_signals_transfer.png)

*Figure 2. Row 1: a tissue where the mechanism reproduces the human pattern (tissue 15; f 0.30, Di 2.0, De 1.0, no
exchange). Row 2: the clearest failure (tissue 0; f 0.30, Di 1.5, De 0.6, tex 10 ms). Row 3: the human class-median
reference (CDMD sub-002 with C2 sub-02). Left: signals (points) and each protocol's own MADI fit (lines). Middle: residual
of the C2 data under its own fit (grey) and under the frozen CDMD entry (violet). Right: the reverse direction. Amplitude
fixed. Selection rule for row 1 (declared before plotting): among the no-exchange tissues that meet all three criteria
in both amplitude modes, the one closest to the human signals. Row 2: the largest volume ratio on the grid.*

Within each protocol, MADI fits the soma-free signals well. The median separate-fit χ² is 3.9 (CDMD) and 4.1 (C2) with
amplitude fixed, and 1.5 and 1.1 profiled. Humans give 1.7 and 0.85. **A good fit within one protocol therefore does not
reveal the model mismatch.** Transfer does:

| | Synthetic, fixed | Synthetic, profiled | Human (sub-02 / sub-03), fixed |
|---|---|---|---|
| CDMD → C2 excess χ² (transfer minus C2 own fit), median | 60 | 67 | 46 / 47 |
| C2 → CDMD excess χ², median | 23 | 30 | 22 / 23 |
| Tissues with CDMD → C2 excess ≥ 9 | 67/72 | 72/72 | both |
| CDMD → C2 mean residual, short-Δ block (σ_m) | +3.4 (p10–p90 2.0–4.8) | +3.7 | +3.0 / +3.0 |
| CDMD → C2 mean residual, long-Δ block (σ_m) | +0.06 (−0.19 to 0.27) | +0.05 | −0.57 / −0.71 |
| C2 → CDMD short / long block (σ_m) | −1.6 / +1.4 | −1.8 / +1.7 | −0.9 / +2.1 |

In 68/72 tissues (fixed) every short-Δ residual of the CDMD→C2 transfer is positive, as in the humans. The closed cell
fitted at CDMD timing predicts too much short-Δ attenuation at C2 timing; the soma-free tissue keeps more signal. The
asymmetry also matches: CDMD → C2 fails worse than C2 → CDMD.

The five tissues where the CDMD → C2 transfer stays below 9 χ² units all have tex = 10 ms, and all use amplitude fixed.
Letting the amplitude re-adjust on the target with the entry frozen (secondary analysis, `chi2_tr_*_tgtamp`) absorbs part
of the misfit: the CDMD → C2 excess falls from a median of 60 to 27 (amplitude fixed source), with the target amplitude
rising to a median of 1.12, and 60/72 tissues still exceed 9. So roughly half of the transfer misfit behaves like an
amplitude offset, and half does not. This was not computed for the human pair.

### 4.4 Amplitude: what moved and what did not

Profiling the amplitude (`tables/summary_amplitude.csv`) has these effects:

- It lowers the CDMD rate by a median of 5 s⁻¹ and by up to 80 s⁻¹ (tissue 2, De 0.6, tex 70 ms). In the De = 0.6
  non-exchanging tissues k_io falls from 80–90 to 40 s⁻¹.
- It raises the k_io ratio in 37 tissues and lowers it in 30.
- It changes the joint "V < 0.65 and k_io ratio > 1.3" verdict in **22/72 tissues** (14 fail → pass, 8 pass → fail).
  Most of these are at tex 30 or 70 ms, where the rate ratio sits close to 1.3.

So a model mismatch alone makes the rate verdict amplitude-sensitive, as in the archive. In the class-median human rows
re-run here, both modes pass the joint rule. The archived amplitude flip comes from other variants (the original
Connectome subjects, where the CDMD rate moved from 75 to 60 s⁻¹).

What the synthetic tissues do **not** reproduce is the human amplitude itself. The profiled amplitude is 0.96–1.25 on
both protocols (medians 1.15 CDMD, 1.17 C2), with median C2 − CDMD difference +0.006; only 1/72 tissues reach −0.10. The human fits give 1.10 for CDMD
and 0.92–0.97 for C2, a difference of −0.14 to −0.18. That asymmetry needs something this simulation omits by
construction: echo-time-dependent compartment weighting, normalisation, CSF, or processing. Section 4.6 tests the first
and third of these.

### 4.5 How closely do the synthetic signals resemble the human signals?

This was assessed separately from the pattern reproduction (`tables/human_resemblance.csv`). The human reference is the
archived window-test class-median signals: `work/window_test_signals.csv`, columns "CDMD mag 2nd-moment" (sub-002),
"C2 sub-02 mag 2nd-moment" and "C2 sub-03 mag 2nd-moment" (ds007739). These are the inputs to
`work/window_test_ratios.csv`. Re-fitting them with this code reproduces the archived class-median rows exactly (for
example V 0.754 → 0.402 pL, ratio 0.533, k_io 45 → 70 s⁻¹, transfer χ² 47).

- **Most of the grid is far from the human signals.** The median χ² is about 190 per protocol at amplitude 1.
- **A few tissues are close.** The best single fixed tissue (tissue 5: f 0.30, Di 1.5, De 1.0, tex 30 ms) fits CDMD +
  C2 sub-02 with χ² = 11.7 over 18 shells at amplitude 1, about 0.8 σ_m per shell. Five tissues reach χ² < 18.
- For comparison, a free SMEX fit to the same human pair reaches χ² 2.7, but only with Di at its 3.5 µm²/ms bound
  (`work/nexi_window_test.log`). MADI's two separate fits total 2.6.

So soma-free tissues with plausible diffusivities exist that are close to, though not indistinguishable from, the human
signals. The reproduced patterns are not confined to signals unlike the data. The tissues that resemble the humans most
(tissues 5, 6, 37, 45, 68) all reproduce the volume ratio (0.53–0.58 with amplitude fixed), and three of the four
non-fast-exchange ones give a k_io ratio > 1.3.

### 4.6 Follow-up: can echo time and T2 explain the amplitude miss?

*Added after the main analysis (same day), at the user's request. The settings and predictions were written into
`config.json` → `te_arm` before the arm was run. One extra exploratory setting was added afterwards and is labelled
post hoc.*

**What changed.** The same 72 tissues were "acquired" at each protocol's echo time: CDMD 77 ms and C2 53 ms
(`agent_reports/L10_public_datasets.md`). Each was normalised by its own b = 0 at that echo time, as in the human data.
Each water pool now relaxes with its own T2 before encoding:

- neurite T2ᵢ;
- extra-neurite T2ₑ;
- optionally, a CSF pool with proton fraction φ, T2 1500 ms and D 3.0 µm²/ms.

The signal is y = (1 − w)·SMEX(f_eff) + w·e^(−b·3.0). Here f_eff is the T2-weighted neurite fraction and w is the CSF
share of the b = 0 signal (`run_te_arm.py`). This is exact for the non-exchanging tissues. For exchanging tissues it is
an approximation, because relaxation is applied before encoding and not coupled to exchange. The non-exchanging tissues
are therefore the primary readout.

![Figure 4](figures/fig4_te_t2_arm.png)

*Figure 4. Echo-time / T2 arm, amplitude profiled. (A) Profiled amplitude difference C2 − CDMD for the 72 tissues in
each declared setting, plus three post hoc extreme-T2 settings (non-exchanging tissues only). The grey band is the human
range, −0.18 to −0.14. (B) Mean long-Δ residual when the CDMD-fitted entry predicts C2; human −0.60 to −0.74. (C) Volume
ratio; human band 0.46–0.49 (amplitude profiled). Outlined points are non-exchanging tissues; bars are medians.*

| Setting (amplitude profiled) | CSF share of b0, CDMD / C2 | Neurite fraction f_eff, CDMD / C2 (f = 0.40) | Median a(C2) − a(CDMD), all / no-exchange | Tissues ≤ −0.10 | Long-Δ transfer residual, median (σ_m) | V ratio, median |
|---|---|---|---|---|---|---|
| Control, T2ᵢ = T2ₑ = 70 ms | 0 / 0 | 0.40 / 0.40 | +0.006 / −0.003 | 1/72 | +0.05 | 0.577 |
| T2ᵢ 90 > T2ₑ 60 ms | 0 / 0 | 0.51 / 0.47 | +0.028 / +0.009 | 0/72 | **−0.64** | 0.577 |
| T2ᵢ 60 < T2ₑ 90 ms | 0 / 0 | 0.30 / 0.33 | −0.001 / −0.014 | 1/72 | +0.56 | 0.533 |
| CSF 5% | **0.131 / 0.098** | 0.40 / 0.40 | **+0.035** / +0.007 | 1/72 | +0.42 | 0.577 |
| CSF 15% | **0.335 / 0.266** | 0.40 / 0.40 | **+0.056** / +0.079 | 0/72 | +0.84 | 0.533 |
| Post hoc T2ᵢ 40 / T2ₑ 120 (no-exchange only) | 0 / 0 | — | 0.000 (min −0.045) | 0/18 | — | — |
| Post hoc T2ᵢ 30 / T2ₑ 150 (no-exchange only) | 0 / 0 | — | 0.000 (min −0.045) | 0/18 | — | — |
| Post hoc T2ᵢ 120 / T2ₑ 40 (no-exchange only) | 0 / 0 | — | +0.099 | 0/18 | — | — |
| **Human** (CDMD + C2 sub-02 / sub-03) | | | **−0.18 / −0.14** | | **−0.60 / −0.74** | 0.456 / 0.493 |

What this shows:

1. **The equal-T2 control reproduces the primary experiment exactly** on all 144 rows, so T2 cancels on b = 0
   normalisation when every pool relaxes alike.
2. **CSF pushes the amplitude the wrong way, as predicted before the run.** CSF relaxes far more slowly than tissue, so it
   keeps *more* of the b = 0 signal at CDMD's longer echo time: 13.1% versus 9.8% at 5% CSF, a ratio of 1.34. That lowers
   CDMD's normalised tissue signal, so CDMD needs the *smaller* amplitude, which is the opposite of the human data.
   **This corrects a statement in `docs/council_review_2026-11/HUMAN_READABLE_SYNTHESIS.md` §5, Hypothesis C**, which says CSF gets about
   1.3 times more relative weight at Connectome's *shorter* echo time. The factor is right but the direction is
   inverted. Any CSF contribution would therefore make the human amplitude asymmetry harder to explain, not easier.
3. **Compartment T2 cannot produce the asymmetry either.** No declared setting moves the median difference beyond
   ±0.06. Even the post hoc extremes (T2 ratios of 3–5) never get below −0.045, against the human −0.14 to −0.18. Within
   this model, the human amplitude asymmetry needs something other than T2-weighted compartment fractions or CSF. Likely
   candidates are the b = 0 normalisation and noise-floor handling of the raw C2 magnitude data, scanner calibration, or
   voxel selection.
4. **A side result: neurite T2 longer than extra-neurite T2 reproduces the human long-Δ transfer residual.** With
   T2ᵢ 90 > T2ₑ 60 ms, the long-Δ block of the CDMD → C2 transfer moves from ≈ 0 to −0.64 σ_m, matching the human −0.60
   to −0.74. This was one of the two shape details the T2-free substrate missed (section 7). The short-Δ block stays
   about +3.3 σ_m, and the volume shift and apparent exchange persist (V ratio 0.577; k_io ratio > 1.3 in 66/72
   tissues). One parameter choice matching one residual block is suggestive, not evidence that grey-matter neurites
   have the longer T2.
5. **The main conclusions are unchanged by T2 or CSF.** The volume ratio stays at 0.53–0.58 in every setting, with
   71–72/72 tissues below 0.65.

## 5. Robustness to noise (limited follow-up)

![Figure 3](figures/fig3_robustness_controls.png)

*Figure 3. (A) Volume ratio under 100 Gaussian noise realisations for six tissues chosen before results were inspected
(median and 5–95% range; thermal-estimate level, with the illustrative σ = 0.0109 level as lighter lines; × = noise-free).
(B) MADI k_io under noise, amplitude fixed. (C) Fraction of realisations meeting each criterion. (D, E) Amplitude
sensitivity across all 72 tissues (profiled against fixed, same tissue), shaded by exchange time; black diamonds are human.
(F) Positive controls: MADI-generated signals are recovered exactly and transfer with zero error.*

**Tissues** (declared in `config.json`): the four exchange times at f 0.40, Di 2.0, De 1.0 (tissue ids 36–39), plus tex
30 ms at (0.30, 1.5, 0.6) (id 1) and (0.50, 2.5, 1.0) (id 69).

**Noise levels**, as per-shell SDs of the normalised direction-averaged signal:

1. *Thermal estimate.* CDMD uses the measured b0-temporal-SD/S0/√n_dir (sub-001 ses-01): 0.0084 at the 32-direction
   shells and 0.0059 at the 64-direction shells. C2 has no measurement for the ds007739 subjects. The same estimator from
   the ds006181 sub-01 raw data (b0 SD 4.3% of S0) gives 0.0076 and 0.0054. This is a borrowed approximation; the noise
   map in the same file gives about half of it.
2. *Illustrative, not measured.* σ = 0.010934 on every shell (the misfit tolerance, about 2× thermal).

Each tissue × protocol × level has its own recorded seed (`tables/noise_seeds.csv`; base 20261118).

| Tissue (thermal level) | Median V ratio, fixed / profiled | Fraction V ratio < 0.65, fixed | Median CDMD k_io, fixed | Fraction CDMD→C2 excess ≥ 9 | Fraction joint gate |
|---|---|---|---|---|---|
| 36: tex 10 ms | 0.62 / 0.53 | 0.61 | 105 | 0.88 | 0.13 |
| 37: tex 30 ms | 0.53 / 0.58 | 0.94 | 45 | 1.00 | 0.66 |
| 38: tex 70 ms | 0.53 / 0.53 | 0.94 | 35 | 1.00 | 0.75 |
| 39: no exchange | 0.58 / 0.58 | 0.95 | 25 | 1.00 | 0.91 |
| 1: f .30, De 0.6, tex 30 | 0.53 / 0.58 | 0.65 | 130 (bound) | 0.98 | 0.15 |
| 69: f .50, Di 2.5, tex 30 | 0.53 / 0.53 | 0.98 | 35 | 1.00 | 0.68 |

**The main patterns survive thermal-level noise.** For the four tissues with tex ≥ 30 ms and De = 1.0 (37, 38, 39, 69),
the volume ratio is below 0.65 in 91–98% of realisations, CDMD k_io ≥ 20 s⁻¹ in 100%, and the CDMD → C2 transfer
excess is ≥ 9 in 100%, in both amplitude modes. Noisy medians match the noise-free values to
within one library step. The fast-exchange tissue (36) and the De = 0.6 tissue (1) are again the weak cases: with
amplitude fixed, only 61–65% of realisations pass the volume gate, and the joint gate passes 13–15%.

At the illustrative σ = 0.0109 the volume ratio spreads more (fraction < 0.65 falls to 0.80–0.86 for the slow-exchange
tissues), but the direction holds. The rate gate is the fragile part: for those four tissues the joint-gate pass fraction is 0.48–0.95 at the thermal
level and 0.45–0.75 at the illustrative level, because the rate ratio sits near 1.3 and k_io moves in 5 s⁻¹ steps.

## 6. Validation, and who did what

### Checks I (the main model) performed personally

- **Design.** I wrote `config.json` (declared before fitting), `asc.py` (generation, fitting, Bayes, transfer) and
  `run_primary.py`. I ran the final primary analysis and re-ran it after the last edit; the results were bit-identical.
- **Independent recomputation.** I wrote `summarize.py`. It rebuilds every ratio from `primary_fits.csv` and agrees with
  `primary_pairs.csv` on all 144 rows. It checks that every stored χ² equals the sum of its stored squared residuals
  (288/288). It recomputes all grid counts, the amplitude-flip counts and the transfer block patterns, and recomputes the
  noise summary from the 2,400 realisation rows, which agrees with the worker's `noise_summary.csv` on all 24 rows.
- **Human anchor.** Running my estimator on the archived human signals reproduces `work/window_test_ratios.csv`
  class-median rows and the archived CDMD→C2 transfer χ² of 47.
- **Forward model.** I checked SMEX quadrature convergence: the default (20 orientations, 6 ramp steps) differs from
  (200, 64) by ≤ 5×10⁻⁷; the primary run uses (64, 16). The worker flagged a 1.7–2.2×10⁻⁶ difference from the analytical
  no-exchange limit at tex = 10⁶ ms. I traced it: it scales exactly as 1/tex (1.7×10⁻⁷ at 10⁷ ms, 1.7×10⁻¹⁰ at 10¹⁰ ms),
  so it is the real residual exchange, not numerical error. It is 2×10⁻⁴ σ_m, so tex = 10⁶ ms is "practically zero
  exchange" for this purpose.
- **Echo-time follow-up.** I declared the settings and predictions, wrote `run_te_arm.py` and `make_fig4.py`, and checked
  that the equal-T2 control reproduces the primary experiment on all 144 rows.
- **Review.** I read every line of the three worker scripts (`validate.py`, `run_noise.py`, `make_figures.py`), all
  result tables and every figure, and checked the figures against the tables and against this text.

### Delegated tasks (Haiku 5.5 workers, separate files: three in the main analysis, one in the follow-up)

| Worker | Task | Result |
|---|---|---|
| 1 | `validate.py`: SMEX convergence (including a scipy ODE reference), an independent analytical no-exchange check, library correspondence, an **independent re-implementation of the minimum-error fit** (own PCHIP interpolation directly from the npz files), and the positive controls | All passed. ODE vs (200, 64): 6.9×10⁻¹⁰; (64, 16): 1.0×10⁻⁸. 23/23 library checks. Independent fit: 0 entry mismatches in 288 fits, max χ² difference 3.6×10⁻¹². Positive controls: 12/12 recovered exactly (no ties), transfer χ² ≤ 10⁻²⁸, V ratio 1.000000. |
| 2 | `run_noise.py`: 2 levels × 6 tissues × 2 amplitude modes × 100 realisations | Ran as specified (40 s). I reviewed the code against the specification and recomputed its summary. |
| 3 | `make_figures.py`: three figures from saved tables only | See the figure review below. |
| 4 (follow-up) | `validate_te_arm.py`: independent check of the echo-time arm, with no shared code. It recomputes the T2/CSF weights and the analytic no-exchange signals, rebuilds the library fit from the npz files, and recomputes the amplitude differences. | All passed. Weights agree to 10⁻¹⁶; signals to 2.2×10⁻⁶ (the 1/tex residual); 0 of 180 fits differ; per-setting medians and CSF weights (0.131 / 0.098) identical to `run_te_arm.py`. I read the script. |

**Worker errors resolved.** Worker 1's first run reported a failed library check. It had tested pair_deltas and
pair_Deltas for identity across libraries, but these differ by design (8 vs 6 ms; 19/49 vs 13/30 ms); it corrected
the check itself. It also flagged the no-exchange residual, which I diagnosed (above). Worker 2 needed no corrections.
I read all of worker 3's `make_figures.py` and checked the plotted numbers against the tables. Examples: the figure-1 counts
52/72 and 65/72; the figure-2 χ² values 6.2/50.1 and 6.3/42.7 for tissue 15, and 47.3/24.1 for the human pair; the
figure-3 noise fractions. I then made three readability edits myself: moved the figure-1A gate label off the data, stopped
the figure-3C bars at 1.0 being clipped (and added "amplitude fixed" to that panel's title), and separated the colliding
human labels in figure 3D. The worker's "CDMD sub-002" label was confirmed against `probes/window_test.py`.

**Positive controls.** These are three library entries, (ρ, V, k_io) = (1.12, 0.75, 70), (1.18, 0.70, 45) and
(0.37, 2.09, 20) (the library nodes nearest the requested values), generated through both protocols. The minimum-error fit returns the generating entry in all 12
protocol × mode cases with amplitude 1.000 and no ties, and frozen-entry transfer is exact. The libraries therefore do not
by themselves create a volume shift: **the ~0.55 ratio appears only when the generating tissue is not a MADI tissue.**
The Bayesian posterior means of these exact signals are offset from the truth (for example V 0.71 for 0.75, k_io 81 for
70). That offset is an estimator effect, which is why best-entry estimates are the primary quantities here.

## 7. What was reproduced, what was missed, what remains open

**Reproduced by the soma-free substrate** (over most of the grid, and robust to thermal-level noise):

1. A Connectome 2.0 volume about half the CDMD volume, with ratios inside the human range in most tissues.
2. Substantial MADI k_io from tissue with no exchange. The rate is higher on C2, as in the humans, in 16/18
   non-exchanging tissues (amplitude fixed) and 18/18 (profiled).
3. Poor cross-protocol transfer, worse from CDMD to C2, with the human residual signature: positive in the short-Δ
   shells, near zero in the long-Δ shells.
4. Good within-protocol fits that conceal the mismatch.
5. A rate verdict that depends on amplitude treatment for about a third of tissues.

**Missed:**

1. The human amplitude asymmetry (C2 needs about 0.15 less amplitude than CDMD). The echo-time follow-up (section 4.6)
   shows that compartment T2 and CSF do not supply it either; CSF pushes the opposite way.
2. The sign of the long-Δ block in CDMD → C2 transfer (synthetic ≈ 0, human ≈ −0.6 σ_m) and the size of the C2 → CDMD
   long-block misfit (synthetic +1.4, human +2.1). The first is recovered when neurite T2 exceeds extra-neurite T2
   (90 vs 60 ms; section 4.6).
3. Fast exchange (tex = 10 ms), especially with low De, breaks the pattern: the volume ratio can exceed 1, and MADI fits
   poorly within one protocol.

**Unresolved:**

- *Is this the human mechanism?* A sufficient mechanism is not the only one. The human comparison also differs in
  scanner, echo time (77 vs 53 ms), participant, processing and voxel selection. The amplitude miss points to at least
  one of these contributing.
- *Which timing law?* Narrowing (δt)^{3/4} and window t^{3/2} both predict ≈ 0.5–0.6 here. Separating them needs pulse
  width varied at fixed effective time.
- *Where the amplitude asymmetry comes from.* Not compartment T2 or CSF (section 4.6). The b = 0 normalisation and
  noise-floor handling of the raw C2 magnitude data, scanner calibration and voxel selection remain candidates.
- *Exchange coupled to relaxation, soma-plus-neurite mixtures and an MADI diffusivity scale ≠ 1* were not simulated.
- *Precision.* Library quantisation (about 8% in V, 5 s⁻¹ in k_io above 30 s⁻¹) limits single ratios. The C2 noise
  level is borrowed, not measured.

## 8. Reproduce

Run from the repository root, in this order (total about 3 minutes):

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/run_primary.py
```

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/validate.py
```

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/run_noise.py
```

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/summarize.py
```

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/make_figures.py
```

Echo-time / T2 follow-up (section 4.6):

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/run_te_arm.py
```

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/validate_te_arm.py
```

```bash
PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/make_fig4.py
```

Configuration and seeds are in `config.json` and `tables/noise_seeds.csv`; per-script logs are in `logs/`; `RUN_LOG.md`
records the run. Existing inputs (libraries, human signal tables, probe scripts) were read only. Nothing outside this
folder was modified.
