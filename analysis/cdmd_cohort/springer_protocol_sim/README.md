# Does Springer's MADI II protocol and matcher turn our cortical GM into his GM values?

**Question.** In CDMD sub-001, our cortical GM posterior sits near k_io 60 s⁻¹, ρ 1.1e6 cells/µL, V 0.8 pL. Springer et al. 2023 (MADI II, NMR Biomed 36:e4782, Table 2) report GM at k_io 6.6, ρ 0.11e6, V 6.0. Suppose the tissue is what our multi-Δ data say. Would his single-Δ protocol plus noniterative library matching still return his GM values?

**Answer: no.** Under our forward model, his protocol and matcher do not map our GM tissue to his GM values. This holds at every SNR, every PGSE stand-in for his twice-refocused encoding, with or without his v_i window, and with MAP or Bayes.

**Recovered values, our GM tissue through his protocol:**
- At realistic SNR (SNR0 12–48), the MAP medians are k_io 30–65, ρ 0.64–5.2e6, V 0.12–1.1 pL.
- The Bayes medians are k_io 41–71, ρ 2.3–3.2e6, V 0.5–1.3 pL.
- At most 3.8% of voxels land in the ±30% box around his GM point (median 0–1%). Bayes puts at most 1.0% of its posterior mass there.

**Degeneracy is real, but it does not decide the outcome.** At SNR0 12, his narrow-pulse protocol cannot tell our GM from his GM point: the noiseless Δχ² is < 4 for 83% of our GM truths. However:
- Noise plus the matcher sends our tissue to small cells, high ρ and lower k_io, not to his point.
- At the same SNR, his protocol **does not recover his own GM point either**. A true (7, 0.11, 6.3) comes back as MAP k_io 27–45, ρ 0.33–1.9e6, V 0.23–1.5, which looks like our GM.

**The CDMD A8 protocol, by contrast, recovers his GM point:**
- MAP median 7 / 0.111 / 6.30.
- Bayes 10.4 / 0.128 / 6.3.
- Our GM tissue stays at 55 / 1.12 / 0.7 under that protocol.

So our A8 data would have seen his GM point if it were the tissue.

**The only mechanism found that drives our GM tissue toward his values is CSF partial volume.** Matched by his narrow-pulse library with no free-water compartment, it moves our GM toward his point, but only at high SNR:
- With a 20–30% CSF **signal** fraction at SNR0 ≥ 48, the MAP is 7–13 / 0.10–0.17 / 3.9–5.4, and 60–79% of voxels fall in his large-cell regime.
- At SNR0 12 the same voxels return 25–28 / 0.33–0.42 / 1.5.

MADI II itself notes this effect: acellular water in a voxel "seems to cause artifactual V increases", because the library has no v_i < 0.5. The mechanism is plausible for his 1.6 × 1.6 × 3.2 mm voxels at TE 92 ms. It is a **conditional** explanation, not a confirmed one: it needs his SNR to be about 4× our estimate.

Everything here is conditional on our forward model. These simulations generate and fit with the same Monte-Carlo library. They cannot test whether Springer's own library maps a given signal to different (k_io, ρ, V); that remains the other open explanation.

---

## Setup

### Protocol (`build_springer_library.py` → `libraries/springer_protocols.npz`)

Springer's acquisition (MADI II Methods, p. 4):
- Prisma 3 T, single-shot SE-EPI with "bipolar (twice-refocused)" diffusion gradients, G up to 80 mT/m.
- Three orthogonal directions applied sequentially, giving trace data.
- TE 92 ms, TR 9.5 s, 16 evenly spaced b from 0 to 5000 s/mm².
- "Δ_ap = 36 ms" with the vendor b = γ²M_enc²Δ_ap and M_enc = δG. For PGSE that makes Δ_ap = Δ − δ/3, the effective diffusion time.
- His library is "constant t_D" with b = q²t_D, i.e. narrow-pulse.

The universal library is PGSE only, so the encoding is approximated by PGSE pairs:

| name | δ / Δ (ms) | rationale |
|---|---|---|
| **eff_d30** (primary) | 30 / 46 | Δ − δ/3 = 36. A twice-refocused waveform is effectively one long +G block and one long −G block separated by the second 180° pulse, so δ is long and Δ is close to δ. At TE 92 the effective lobes are about 25–30 ms; δ = 30 is the library maximum. |
| eff_d20, eff_d10 | 20 / 43, 10 / 39 | Δ − δ/3 = 36; δ sensitivity |
| lit_d10/20/30 | 10, 20, 30 / 36 | Δ = 36 taken literally |
| narrow_d1 | 1 / 36 | his narrow-pulse constant-t_D model, used as a fit library for data generated with finite δ ("forward-model mismatch") |

**b interpolation.** The 16 target b values are interpolated per entry from the 500-spaced source grid. The kernel is a not-a-knot cubic spline on log S over each row's leading run of nodes with S > 0.005; past that run it is piecewise log-linear.
- b = 0, 1000, …, 5000 are copied exactly; this is asserted in the script.
- **Leave-one-out validation:** every node from b = 500 to 5000 was dropped in turn, a gap of 1000, twice the real gap. Over the 18,819 fit candidates, the worst p99 |error| is 0.0036–0.0045 and the worst max is 0.0056.
- For comparison, the noise per b-point at SNR0 12 is 0.058, and the library's own MC sd is about 0.002.
- **Superseded first attempt:** a whole-row linear-S fallback for rows that reach the MC floor gave p99 0.067 at b = 500. It was replaced before any fits; see `logs/_superseded_build_wholerow_fallback.log`.

**CDMD control.** The A8 control columns (δ 8; Δ19 b 1500/2400/3450/4750/6000; Δ49 b 2300/4250/6750/9850) are copied unchanged from `data/libraries/madi_cdmd_d8_D19-49.npz`.

### Ground truth (`sample_ground_truth.py` → `outputs/ground_truth_A8_posterior_draws.csv`)

**ourGM and ourWM.**
- 2,000 random voxels each of cortical GM and cerebral WM from sub-001 ses-01 part-real.
- For each voxel, the A8_all_bayes_sigopt posterior is reproduced exactly; posterior means match the production maps to ≤ 5.9e-8 relative. One library entry is then drawn per voxel from that posterior.
- The draws carry the posterior spread:
  - GM medians: k_io 55, ρ 1.117e6, V 0.70, v_i 0.87.
  - WM medians: 24 / 1.117 / 0.51.

**sprGM and sprWM.** 2,000 uniform draws from the library entries in the ±30% box around his GM point (88 entries) and WM point (286 entries). These are the same boxes as `springer_discrepancy` Test A.

### Noise (`simulate_and_fit.py`)

**His data are magnitude data.**
- Each direction image gets complex Gaussian noise with sd 1/SNR0, and its magnitude is taken.
- The three direction magnitudes per b are combined by geometric mean (Siemens TRACEW). An arithmetic-mean variant was also run (below).
- The b = 0 is a single magnitude image, and the data are S(b)/S(0).
- NEX = 1: 7.8 min at TR 9.5 s gives about 49 volumes, against 1 + 15 × 3 = 46 needed.

**SNR0 = 12 is the primary value.** It is derived from the CDMD per-image b0 noise, σ/S0 = 0.0474 (madi-prep JSON), i.e. SNR about 21 at 8 µL, TE 77 ms, 64-channel Connectom coil. The adjustments for his acquisition:

| factor | effect on SNR |
|---|---|
| acquired voxel 1.6 × 1.6 × 3.2 mm = 8.2 µL, the same volume | — |
| TE 92 ms, GM T2 about 90 ms | × 0.85 |
| TR 9.5 s instead of 3.8 s | × 1.07 |
| 20-channel instead of 64-channel coil in cortex | ÷ 1.5–2 |

That gives SNR0 ≈ 9–13. The ladder inf / 48 / 24 / 12 / 6 covers the uncertainty.

**CDMD control noise.** Part-real data, Gaussian. The per-shell sd is 0.0474/√n_dir (n_dir = 64 for every A8 shell except Δ19 b1500, which has 32), with S0 exact. A second variant uses σ_m = 0.010934.

### Matchers

All matchers use the b > 0 points only (b = 0 is identically 1 after normalisation).
- **MAP:** argmin ‖m − s_i‖². This is his "least-squares comparison … with all library entries in a noniterative analysis".
- **Bayes:** posterior mean with the library quadrature prior.
  - Springer protocols: σ = rms(m − s_true) at that protocol and SNR0, pooled over the ourGM and ourWM truths; this is an oracle sigopt.
  - Noiseless data: the SNR0 12 value of σ (about 0.058; `outputs/sigma_fit.csv`).
  - CDMD: σ_m 0.010934.
- **Candidate windows:** v_i 0.40–0.99 (ours) and 0.50–0.95. The second is his library floor plus his "v_i ≤ 0.95" constraint.

## Results

Full tables are in `outputs/sim_tables.md`, with every scenario in `outputs/sim_summary.csv` and every voxel in `outputs/sim_voxels.csv.gz`. Cells are medians as k_io / ρ (10⁶/µL) / V (pL). "in box" is the fraction of MAP matches inside the ±30% box around his GM point. "regime" is the fraction with ρ ≤ 0.25e6 and V ≥ 3 pL.

### Headline: primary protocol eff_d30, his v_i window 0.50–0.95

| truth | fit library | SNR0 | MAP | Bayes | in box | regime |
|---|---|---|---|---|---|---|
| **ourGM** (55 / 1.12 / 0.70) | eff_d30 | inf | 55 / 1.117 / 0.70 | 65 / 2.94 / 0.78 | 0.000 | 0.001 |
| | eff_d30 | 48 | 55 / 1.245 / 0.60 | 59 / 2.85 / 0.66 | 0.003 | 0.070 |
| | eff_d30 | 24 | 50 / 1.245 / 0.60 | 56 / 2.83 / 0.74 | 0.001 | 0.111 |
| | eff_d30 | **12** | **45 / 1.551 / 0.51** | 50 / 2.84 / 0.70 | **0.000** | 0.051 |
| | eff_d30 | 6 | 28 / 2.994 / 0.20 | 41 / 3.06 / 0.57 | 0.000 | 0.001 |
| | narrow_d1 | inf | 60 / 1.731 / 0.51 | 62 / 2.81 / 1.08 | 0.000 | 0.044 |
| | narrow_d1 | 48 | 50 / 1.001 / 0.82 | 52 / 2.55 / 0.99 | 0.015 | 0.196 |
| | narrow_d1 | 24 | 40 / 0.720 / 1.12 | 50 / 2.49 / 1.12 | 0.025 | 0.242 |
| | narrow_d1 | **12** | **35 / 0.803 / 0.82** | 44 / 2.45 / 1.08 | **0.007** | 0.160 |
| **sprGM** (7 / 0.111 / 6.30) | eff_d30 | inf | 7 / 0.111 / 6.30 | 69 / 1.49 / 1.82 | 0.827 | 0.870 |
| | eff_d30 | 48 | 23 / 0.215 / 2.87 | 50 / 1.04 / 1.83 | 0.082 | 0.490 |
| | eff_d30 | 24 | 50 / 0.720 / 0.70 | 56 / 1.34 / 1.35 | 0.018 | 0.164 |
| | eff_d30 | **12** | **40 / 0.720 / 0.70** | 50 / 1.57 / 1.04 | **0.000** | 0.013 |
| | narrow_d1 | inf | 10 / 0.080 / 8.64 | 67 / 1.47 / 2.57 | 0.000 | 0.862 |
| | narrow_d1 | 12 | 30 / 0.464 / 1.31 | 42 / 1.11 / 1.79 | 0.010 | 0.044 |
| **ourWM** (24 / 1.12 / 0.51) | eff_d30 | 12 | 25 / 1.245 / 0.51 | 30 / 2.88 / 0.53 | 0.000 | 0.009 |
| | narrow_d1 | 12 | 21 / 0.720 / 0.70 | 26 / 2.41 / 0.86 | 0.000 | 0.104 |
| **sprWM** (22 / 0.72 / 0.82) | eff_d30 | 12 | 27 / 0.720 / 0.70 | 34 / 2.54 / 0.61 | 0.000 | 0.001 |
| | narrow_d1 | 12 | 22 / 0.720 / 0.82 | 29 / 2.06 / 1.01 | 0.001 | 0.113 |

**Reading the table:**
- **Noise pulls our GM away from his point, not toward it.** With magnitude noise, k_io falls (55 → 45 → 28 from inf to SNR0 12 to 6) and the MAP drifts to small cells and high ρ. The Rician floor at b ≥ 3000 reads as restricted signal.
  - This matches the cohort finding that magnitude data bias GM k_io low by 21–35%.
  - It is a drop of 1.2–2×, not the 8× needed to reach 6.6.
- **The forward-model mismatch is small.** Fitting finite-δ data with his narrow-pulse library (narrow_d1) moves ρ down and V up slightly (1.55 → 0.80, 0.51 → 0.82 at SNR0 12). The noiseless misfit is χ² ≈ 0.01, which is nowhere near enough.
- **Bayes is not informative here.** With a single Δ, ρ is poorly identified. The posterior means sit at ρ about 2.5–2.9e6 with n_eff 25–400, far from both groups' values. His GM box gets ≤ 1% posterior mass.
- **WM is consistent.** Our WM truth comes back as k_io 21–25, ρ 0.7–1.2e6, V 0.5–0.7 at SNR0 12, close to his WM point (22 / 0.69 / 0.91). His WM point is recovered at k_io 22–27, ρ 0.72e6, V 0.70–0.82. WM agreement needs no special mechanism.

### δ / Δ sensitivity (SNR0 12, window 0.50–0.95; `sim_tables.md` tables 3 and 4)

**Our GM**, across all 7 generating pairs, each fitted with its own library and with narrow_d1:
- MAP k_io 30–50, ρ 0.80–3.34e6, V 0.17–0.82 pL.
- In-box fraction ≤ 0.009; regime fraction ≤ 0.166.

**Over every Springer-protocol scenario** (5 SNRs × 13 generate/fit combinations × 2 windows), our GM's in-box fraction never exceeds 0.038. That maximum is eff_d10 → narrow_d1 at SNR0 24, where the MAP median is 50 / 0.72 / 1.12.

**His own GM point at SNR0 12:** MAP 27–45 / 0.33–1.93 / 0.23–1.53, in-box fraction ≤ 0.016. At SNR0 48 the in-box fraction is still only 0.00–0.17.

### Trace sensitivity (table 6)

Using the arithmetic instead of the geometric mean of the three directions changes the MAP medians by ≤ 5 s⁻¹ and ≤ 0.4e6. The in-box fraction stays ≤ 0.01.

### CDMD A8 control (table 5)

| truth | noise | MAP | Bayes | in box (GM) | Bayes mass in GM box |
|---|---|---|---|---|---|
| ourGM | thermal | 55 / 1.117 / 0.70 | 62.5 / 1.124 / 0.73 | 0.000 | 0.000 |
| sprGM | none | 7 / 0.111 / 6.30 | 10.4 / 0.124 / 6.47 | 1.000 | 0.136 |
| sprGM | thermal | 7 / 0.111 / 6.30 | 10.4 / 0.128 / 6.30 | 0.156 | 0.121 |
| sprGM | σ_m 0.0109 | 7 / 0.111 / 6.30 | 10.7 / 0.129 / 6.16 | 0.098 | 0.106 |
| sprWM | thermal | 22 / 0.720 / 0.95 | 22.9 / 0.695 / 0.89 | — (WM box 0.858) | — |

(Window 0.40–0.99.) The CDMD protocol recovers both of his points. The in-box fraction for his GM point is only 0.10–0.16 because MAP spreads across neighbouring entries, but the medians are exact and the Bayes median is 10 / 0.13 / 6.3. So if the CDMD GM tissue were his GM point, our A8 fits would have found it.

### Degeneracy (noiseless; `outputs/degeneracy.csv`, table 7)

For each of our GM and WM truths, Δχ² = min over his box of ‖s_true − s_box‖²/σ². σ is 0.058 for the Springer protocols (SNR0 12) and σ_m 0.0109 for CDMD.

| protocol | our GM → his GM box: median Δχ² | fraction Δχ² < 4 |
|---|---|---|
| narrow_d1 | 0.4 | 0.83 |
| lit_d20 / lit_d30 | 1.2 / 1.7 | 0.63 / 0.61 |
| eff_d30 | 7.4 | 0.39 |
| eff_d10 | 14.1 | 0.30 |
| cdmd_A8 | 384 | 0.001 |

The CDMD value of 384 matches Test A's 389 on the real data.

So at his SNR his protocol **cannot distinguish** our GM from his GM, while ours separates them by about 20σ. Degeneracy alone does not make the matcher *choose* his point, though. From our-GM data, the noise-plus-MAP path lands elsewhere (table above).

### CSF partial volume (`simulate_csf_pv.py` → `outputs/csf_pv_summary.csv`)

Our GM truth is mixed with a free-water signal fraction f (D0 = 3 µm²/ms, the library's free-water atom). It is generated with eff_d30 and matched by his narrow-pulse library, window 0.50–0.95. Cells are MAP medians, with the regime fraction in parentheses.

| f (CSF signal) | SNR0 inf | SNR0 48 | SNR0 24 | SNR0 12 |
|---|---|---|---|---|
| 0 | 60 / 1.73 / 0.51 (0.04) | 45 / 0.80 / 0.82 (0.22) | 40 / 0.72 / 1.12 (0.25) | 35 / 0.80 / 0.82 (0.16) |
| 0.10 | 16 / 0.19 / 4.60 (0.65) | 20 / 0.24 / 2.87 (0.47) | 27 / 0.33 / 2.10 (0.35) | 29 / 0.72 / 1.12 (0.17) |
| 0.20 | 9 / 0.14 / 4.60 (0.76) | 13 / 0.17 / 3.93 (0.60) | 23 / 0.24 / 2.10 (0.39) | 27 / 0.42 / 1.53 (0.14) |
| 0.30 | **7 / 0.10 / 5.39** (0.77) | **11 / 0.14 / 4.60** (0.65) | 20 / 0.24 / 2.10 (0.38) | 25 / 0.33 / 1.53 (0.09) |

**What CSF does to the match.** A CSF admixture lowers ρ and k_io and raises V, with the matched v_i pinned near the 0.50 library floor. That is the artifact MADI II itself describes. Even then, at most 12% of voxels land inside the strict ±30% box, so his values are reached as a regime, not a tight cluster.

**How much CSF that takes.** For T2 90 vs 2000 ms and PD 0.8 vs 1, a 10% CSF **volume** fraction is roughly a 25% signal fraction at TE 92 ms. That is plausible for cortical-ribbon voxels 3.2 mm thick.

**The catch is SNR.** At our SNR0 estimate of 12, noise dominates and the effect mostly disappears. Through the eff_d30 library, CSF moves results less (f 0.3, noiseless: 10 / 0.22 / 2.45).

The `springer_discrepancy` Test C found only a 1–5% free-water fraction in our 2 mm data. That says nothing about his voxels.

## Conclusion

1. **Protocol degeneracy plus his matcher does not explain the GM gap.** Our GM tissue run through his protocol comes back near our values, with somewhat lower k_io from the Rician floor. It does not come back near 6.6 / 0.11 / 6.0, at any SNR, δ, window or matcher. His GM point is statistically indistinguishable from our GM under his protocol, but nothing in the acquisition-plus-matching chain selects it.
2. **At the estimated SNR, his protocol cannot return his GM values for any tissue we tried.** That includes his GM point itself. Under our forward model, his reported GM values therefore require one of:
   - (a) much higher effective SNR than estimated, together with a large-cell signal (his GM point or CSF-contaminated tissue);
   - (b) a library that maps the measured decay differently from ours;
   - (c) a data feature absent from both simulations, such as CSF or perfusion at low b, or real-data noise structure.
3. **The only mechanism found that moves our GM tissue onto his values** is CSF partial volume (20–30% signal fraction), matched by a narrow-pulse, free-water-free library with v_i ≥ 0.5, at SNR0 ≥ 48. This is a candidate explanation, conditional on SNR. It is not confirmed.
4. **Testing (b) needs his library's signal for a given (k_io, ρ, V)**, for example digitised Figure 2 or 3 decays, to compare against ours at Δ_ap 36 ms. That is not something this simulation can do.

## Caveats

- **One forward model for both generation and fitting.** "His library" is our library at his protocol (or at narrow-pulse). Differences between his Monte-Carlo cells and ours are not modelled.
- **Twice-refocused encoding is approximated by PGSE.** The δ ladder brackets the effect, and the conclusions hold across it; the library has δ ≤ 30 ms.
- **SNR0 is an estimate** from CDMD noise scaled by TE, TR and coil factors, uncertain by about 2×. The ladder covers 6–∞. The CSF result depends on it.
- **Simplifications in the signal model:**
  - The library is orientation-averaged, so all three directions carry the same signal (GM is near-isotropic; the WM trace is approximated).
  - No IVIM or perfusion term at low b.
  - Equal T2 in all tissue compartments.
  - Free water enters only through the CSF arm.
- **Low b** (333, 667) is interpolated across one 500-gap. The LOO bound is ≤ 0.0056 abs, against noise ≥ 0.014 even at SNR0 48.
- **The Bayes σ is an oracle** (true rms residual, Rician bias included). Bayes results are reported, but the single-Δ posteriors are prior-heavy (ρ about 2.5–2.9e6), so MAP is the relevant emulation of his method.
- **Ground truth is one subject** (sub-001), and 2,000 voxels per region.

## Files

| file | content |
|---|---|
| `build_springer_library.py` | protocol sub-library + LOO validation → `libraries/springer_protocols.npz` (+ `.json`, LOO table, fallback counts, MC sd) |
| `sample_ground_truth.py` | A8 posterior draws for GM/WM → `outputs/ground_truth_A8_posterior_draws.csv` (validated against A8_all_bayes_sigopt to ≤ 5.9e-8) |
| `simulate_and_fit.py` | main sweep → `outputs/sim_summary.csv`, `sim_voxels.csv.gz`, `degeneracy.csv`, `sigma_fit.csv`; `--trace arith --tag arith --only-primary` → `*_arith.*` |
| `simulate_csf_pv.py` | CSF partial-volume arm → `outputs/csf_pv_summary.csv` |
| `tabulate_sim.py` | Markdown tables → `outputs/sim_tables.md` |
| `logs/` | run logs; `_superseded_build_wholerow_fallback.log` is the first interpolation attempt (replaced, its library deleted) |

Rerun everything from the repo root with `export PYTHONUTF8=1` and `python analysis/cdmd_cohort/springer_protocol_sim/<script>.py`, in this order: build, sample, simulate (about 16 min on CPU), arith, csf, tabulate. Every script refuses to overwrite its outputs.
