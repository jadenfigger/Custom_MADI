# Williamson 2019 DEXSY: dataset feasibility audit for the shared-recovery test

**Date:** 2026-12-16 · **Scope:** PI briefing 2026-12-16, §5 (primary action) and §8 (technical note). This is a feasibility audit only. No exchange model was fitted, no recovery curve, rank, singular value or residual was computed, and no hypothesis test was run on the experimental signals. The research hold is unchanged.

---

## A. Executive verdict: **REVISE**

The measurements exist and are good enough to do the comparison. The proposed comparison would not be interpretable as briefed.

**What is good about the data**
- The primary file holds **linear real-channel echo sums** (2000-echo CPMG train), unnormalized, for every individual repeat.
- There are **six** fixed cords × 3 repeats × 4 mixing times on a 21 × 21 grid, plus a stored imaginary channel and the exact τ/b coordinates.
- It also holds **four Triton-X-delipidated cords** (11 repeat sets) with identical timing. The briefing did not know about these. They are a matched technical control.

**Why the test as briefed would mislead.** Three features would let it reject for technical reasons that look like physics:
1. **An aCSF bath with a different T₁.** The bath T₁ is 1870 ms against 972 ms for the cord. That gives about 8 % differential decay over 160 ms. It is a non-exchanging third pool, and it lands in the low-b corner where the free-water exchange signal also lives.
2. **Mixing-time grids acquired sequentially over about 8 h, in an order the files do not record.** Shape-changing drift can line up with mixing time in every repeat.
3. **Expected precision.** Per-point noise is about 0.1–0.3 % of I₀ before pooling. At that precision the test is likely to detect departures far smaller than these nuisances.

A failure also cannot separate multi-site membrane exchange from restriction and localization eigenmodes with zero permeability (Cai et al. 2022 and 2026). A pass only bounds a 4-time-point, 2-D subspace.

**Changes required (section D):**
- Recast the test as a symmetric rank-2 subspace test with errors in variables.
- Declare in advance a mask for the bath-affected region, set from physics.
- Use the delipidated cords as the negative control.
- Base the decision on a residual pattern that reproduces across repeats and across cords, with a scale set by the size of the transient.
- Run a synthetic calibration with the real coordinates before opening the signals.

---

## B. Verified data inventory

Full output: [inspection_output.txt](inspection_output.txt). Script: [inspect_dataset.py](inspect_dataset.py). Hashes and provenance: [data_manifest.json](data_manifest.json).

### B.1 Files retrieved

All files are under `data/external/williamson_2019_dexsy/`. The folder is gitignored through `.gitignore:3 data/*` (checked with `git check-ignore`), and nothing is staged. The article is eLife version 2 (VOR, 2020-01-23) under a CC0 licence. The authors' repositories are MIT-licensed.

| File | Content (per eLife caption) | Relevance |
|---|---|---|
| `elife-51101-fig3-data1-v2.mat` (805,862 B, sha256 `62ec8eec…4080`) | Full 2-D DEXSY, all repeats | **Primary** |
| `fig4-data1-v2.mat` | Rapid 4-point exchange: raw I (3 rep × 10–11 t_m × 4 points), exchange fractions | Same cords, denser t_m to 300 ms. Possible external check on the time window |
| `fig1-data1-v2.mat` | 1-D decays: cord wet, cord dry (bath removed), aCSF | **Bath fraction**, but for one unnamed cord only |
| `fig1-data2`, `fig2-data1` (174 serial 1-D decays, about 54 min apart), `fig6`, `fig7` | 1-D repeatability, stability, live/fixed, delipidation | **Drift and stability bound** (fig2) |
| `DEXSY_pulse_sequence` repo (2021, commit `752f8dd`) | Prospa pulse program, phase table, rapid-exchange driver macro | Sequence physics |
| `diffusion_exchange_rate` repo (JMR 2020 supplement) | T₁-normalization code; cord 20181214 rapid data to t_m = 1000 ms | Mixing-time-dependent T₁ evidence |

**Failed or blocked retrievals** (details in the manifest):
- The eLife figures page served a JavaScript challenge. I did not bypass it and used the eLife public API instead.
- The PMC OA endpoint returned 404.
- The PMC `.mat` link served an HTML interstitial.
- The **"Supporting Zip Document"** named in the eLife Methods is not published on eLife or PMC. It is described as holding the full-DEXSY Prospa macros and the MATLAB routines that compile and fit the data.

### B.2 Structure of the primary file

The file is MATLAB Level-5 (not v7.3) and loads with `scipy.io.loadmat`. Its top level is `S(1×10)`:

```
S(j).sample          'SpinalCord_Fixed_YYYYMMDD' | 'SpinalCord_FixedTritonX10_…' | 'SpinalCord_FixedTritonX_…'
S(j).taulist1        21×1, ms: 0.200 … 3.300 (steps 0.154/0.155/0.160 from 3-decimal rounding)
S(j).taulist2        21×1, ms: 0.213 … 3.313; taulist2 − taulist1 = 0.013 ms exactly
S(j).b1Axis, b2Axis  21×1, ms/µm² (= 10⁹ s/m²): 0.0890 … 399.7 and 0.1075 … 404.5
S(j).MixingTimelist  [0.2 4 20 160] ms (all 10 elements)
S(j).set(r).MixingTime(k).I      21×21 float64, real channel
S(j).set(r).MixingTime(k).ImagI  21×21 float64, quadrature channel
S(j).set(r).MixingTime(k).SNR    scalar, definition undocumented (values 15–26)
```

**Units.** b equals (2/3)(γG)²τ³ with τ in ms, to within a constant factor of 0.99593. That factor is exactly (2π·650 kHz/mm ÷ γ·15.3 T/m)². So the authors used G = 650 kHz/mm, and b runs from 89 to about 400,000 s/mm². Coordinates are identical across all specimens.

### B.3 Mapping to `signal[specimen, repeat, mixing_time, enc1, enc2]`

| Dimension | Stored as | Status |
|---|---|---|
| specimen | `S(j)`, j = 0…5 fixed; 6–9 delipidated | Verified. **6 fixed cords**: 20181207, 20181214, 20190104, 20190118, 20190125, 20190129. The paper says "five" for full DEXSY. The Fig. 4 rapid file has 5 cords and lacks 20190104. The discrepancy is undocumented. |
| repeat | `set(r)` | 3 per fixed cord. Delipidated cords: 3, 3, 3 and **2** (20181212). These are individual repeats, **not averages**. All 116 grids have distinct payloads. |
| mixing time | `MixingTime(k)` ↔ `MixingTimelist(k)` | Verified: 0.2, 4, 20, 160 ms. |
| enc1, enc2 | rows and columns of `I` | **Axis assignment is not recorded.** The paper says τ₁ was looped inner and τ₂ outer, but the MATLAB compile step is unpublished. Rank and subspace tests do not depend on transposition. Interpreting τ₁/τ₂ asymmetry and row-wise drift does. |

The 5-D array **can be built without inventing values**. Only the enc1/enc2 axis label is an assumption, and it can be handled by symmetry: run both orientations or use orientation-invariant statistics.

### B.4 Preprocessing history (what was done before the file)

| Step | Evidence | Linear? |
|---|---|---|
| 8-step phase cycle, averaged within each point | Pulse program phase table matches App. 5 Table 1 exactly | Yes |
| CPMG train (2000 echoes, 25 µs) integrated to one number per point | App. 5: "Signal from the CPMG train is summed up as one data point". Prospa saves per-echo data, and the summation was done in the unpublished MATLAB step | Yes (window not verified) |
| Real channel taken, not magnitude | App. 5. The files contain negative values at high b (0–186 per grid): zero-mean noise, no Rician floor | Yes |
| Phasing | Methods: real maximized and mean imaginary set to zero. Per-grid mean ImagI is −4.9 to +15.2 (≤ 0.3 % of I₀), so phase was not set per grid | Constant phase = gain |
| Normalization | **None.** I[0,0] ranges 3276–5070 (raw receiver units), with the maximum at (0,0) in 116/116 grids | Raw amplitudes preserved |
| Inversion to P(D₁,D₂) | Not in this file | n/a |

**Disclosure.** The I[0,0] column of the inspection output necessarily shows the low-b corner falling with mixing time, as expected from T₁ during storage. That is the nuisance gain g_t, not the quantity to be tested. No other cross-mixing-time quantity was examined.

**Integrity flags (recorded, not acted on):**
- **Cord 20190118, set 0, t_m = 0.2 ms.** I[0,0] = 4591 against about 4950 in its other grids, and ImagI SD is 21.0 against 7–10. This may be a first-acquisition or equilibration effect.
- **20181212, set 1, t_m = 160 ms.** ImagI SD is 70.7.
- **Delipidated cord 20190111.** ImagI SD reaches 35.

Any exclusion rule must be declared in advance, for example a phase or quadrature QC threshold. It must not be chosen after viewing the data.

### B.5 Precision information available without analysis

- **Per-point noise.** ImagI SD over the grid is 4.4–31 (one outlier at 70.7), or about 0.1–0.8 % of I₀. This is an **upper bound**: it includes phase-leaked signal.
- **Published noise.** The paper gives SD/I₀ ≈ 0.002 from 1-D repeats (App. 2, Fig. 2—S1). The JMR 2020 paper gives SNR ≈ 200 for 4-point DEXSY.
- **Acquisition time.** Each grid takes 441 × 8 scans × TR 2 s ≈ 1.96 h, so one set of 4 mixing times takes about 7.8 h. This agrees with the paper's "8 hr".
- **Stability.** 174 serial 1-D decays about 54 min apart (fig2) give an independent stability series on a fixed cord.

---

## C. Physical and mathematical assessment

### C.1 Is "rank ≤ 2" a necessary prediction? Yes, under narrower conditions than stated.

Write the measured grid as Y_t = D · e^{L t} · P. P is the fixed linear map from the first encoding block (including any exchange and T₂ during the finite τ₁ block) to the stored longitudinal state. L is the generator during storage (exchange plus each pool's R₁). D is the fixed second-encoding-plus-CPMG readout.

**For two pools**, e^{Lt} = Σ_{k=1,2} e^{−λ_k t} Π_k. So Y_t = e^{−λ₁t}M₁ + e^{−λ₂t}M₂ lies in a fixed 2-plane, whatever the pool T₁ values, T₂, CPMG weighting or finite-encoding exchange. This is the Bloch–McConnell result.

**Two consequences the briefing does not state:**
- **The unknown gain g_t costs no falsifiability.** The 2-plane already allows two free coefficients per grid. So "g_t(A + B h_t)" is exactly a subspace test. It is blind to the *shape* of recovery: any two-pool system, exponential or not in its observed fractions, passes.
- **It does need a fixed preparation state at the start of each scan.** With TR = 2 s and the macro timing each scan from its start, longer t_m shortens recovery by up to about 0.16 s. This is inferred from `keaRun:checkTimeAndAbort(guipar,t1,…)`. The Prospa core is not public, so it is **unverified**. A pool whose saturation recovery differs, such as the bath, then gets a t_m-dependent preparation vector.

**Which systems satisfy it:**
- Any two-site Kärger or Bloch–McConnell system with pool-specific R₁ and R₂.
- Any mixture of sub-systems whose visible modes have equal rates, or proportional encoding loadings.
- Any system whose extra modes are much faster than 1/0.2 ms (gone before the first grid) or much slower than 1/160 ms. Those look nearly constant across the window and are absorbed into A. **The four mixing times resolve extra modes only between about 6 and 250 s⁻¹.**

**Which genuine systems violate it:**
- Three or more exchanging pools. The paper itself partitions A, B and C with different AXRs, and App. 7 shows the exchange "rises quicker and plateaus slower" than one rate.
- Restricted pores with several excited Laplacian modes and **zero permeability**. Cai et al. 2026 show the apparent rate tracks the first non-zero eigenvalue, and higher modes add rank.
- Any added non-exchanging pool with its own T₁: bath, Triton micelles, glue or coil-coating signal (App. 2 reports a 0.1 % immobile floor in aCSF).

**Conclusion.** Rejection is the *expected* outcome on physical grounds alone. It is uninformative unless its size and location can be separated from technical sources.

### C.2 Effects that change with mixing time, classified

| Effect | Changes with t_m? | Class | Physical reason |
|---|---|---|---|
| Diffusion encoding (τ₁, τ₂, b) | No | A | Static gradient; τ lists identical for every t_m |
| T₂ during encoding (TE = 2τ, 0.4–6.6 ms per block) | No | A | Fixed encoding-dependent weight; enters P and D |
| CPMG readout weighting (pool-specific T₂ sum) | No | A | Fixed readout vector |
| Gradient during storage | Only on transverse remnant | A | The z-stored state is unaffected. Transverse pathways through t_m are removed by the φ₃/receiver alternation: I derived from the pulse-program phase table that Δp-odd paths flip with φ₃ and Δp-even paths cancel |
| T₁-recovered magnetization during t_m | Yes (grows with t_m) | A if the phase cycle is ideal | Cancels within each 4-scan half-cycle (φ₃ with the receiver pattern π,0,0,π). An imperfect cycle would add an unencoded, t_m-dependent third vector (C: bounded only by phantom tests in App. 5) |
| Pool-specific T₁ in a two-pool tissue | Yes | A | Two eigenvalues; still rank 2 |
| **Bath aCSF T₁ (1870 ms) vs cord (972 ms)** | Yes: about 8.2 % relative over 160 ms (e^{−0.16/1.87}/e^{−0.16/0.972} = 1.082) | **B partly, D otherwise** | Separate pool, so a third temporal factor. Bath echo ∝ e^{−(b₁+b₂)D₀} is confined to about 13 entries with b₁+b₂ ≤ 4.3 ms/µm², which is also where free-water exchange shows. Bath T₁ and D₀ are published. The bath fraction exists for one unnamed cord only (fig1 wet/dry). Bath–tissue surface exchange makes the bath not cleanly separable |
| Recovery-time shortening (TR start-to-start; unverified) | Yes, up to about 0.16 s less recovery | A for well-mixed tissue, B/D for bath | Same pool-specific argument |
| Effective diffusion time of each block | No (it is τ) | A | — |
| Exchange during encoding (2τ up to 6.6 ms vs 1/AXR ≈ 9 ms) | No | A | Fixed P and D maps. The t_m = 0.2 ms grid is already exchange-weighted, so the early anchor is not a t = 0 reference |
| Stimulated-echo artefact near b₁ = b₂ | Possibly (stored pathway) | C | Authors offset τ₂ by 13 µs, larger than the ~4 µs echo width, and report the artefact gone with the solenoid coil |
| Phase errors | Constant per grid → A. Varying within a grid → B | B | ImagI is stored, so complex rephasing is possible |
| Magnitude bias | None | — | Real channel; negative values present |
| **Instrument drift** (temperature, tuning, bath evaporation, fixation) | Each t_m grid is acquired about 2 h apart, **order unknown** | **C/D** | Pure gain → A. Shape drift → rank > 2. If the t_m order is the same in every set (likely, given a looped macro), repeats do not average it out. Bounded only through fig2 stability data and the delipidated controls |
| Within-grid drift along the outer loop (2 h per grid) | Differs between grids | C | Row-structured gain, not absorbed; detectable as row/column structure if the orientation were known |
| Shared normalization reference | None applied | — | No shared-reference correlation is introduced. It would be introduced if an analyst normalized by I[0,0], so avoid that |
| Compartment-specific T₁ and T₂ in tissue beyond two pools | Yes | D | Indistinguishable from the multiplicity the test seeks |

### C.3 Is the four-time-point anchor prediction well posed?

**Partly. Its weaknesses:**
- **Asymmetric noise.** The anchors are as noisy as the targets, so least squares on anchors is an errors-in-variables problem. The anchor-based prediction also gives two grids a special status for no physical reason. A symmetric rank-2 approximation of the 441 × 4 matrix, with a noise model estimated from repeats, uses the same information and propagates noise correctly.
- **Only two informative grids.** There are 2 × (441 − 2) residual degrees of freedom per repeat, but physics concentrates the exchange transient in a few low-b strips. Free water is attenuated to about 7 × 10⁻⁴ at b ≈ 3.3 ms/µm², the fourth grid index. Most entries probe restricted ↔ restricted behaviour, where the paper found f_AB does not grow. **The effective number of informative entries is small.** "Withheld regions spanning weak, mixed and strong encodings" will mostly withhold near-constant entries unless the low-b strips are split deliberately.
- **No interior check of the anchors.** The 0.2 ms anchor sits at the edge of the authors' validated range (App. 7: 0.1 ms "not well behaved"). The 160 ms anchor is near the plateau, where T₁ effects dominate any further change.

**The four mixing times can produce an intrinsically weak test** for extra modes whose rate is near AXR. Two exponentials at 50 and 200 s⁻¹ separate well at 4 ms (0.82 vs 0.45), so heterogeneity in that range is resolvable. Modes slower than about 5 s⁻¹ are almost linear over the window and project mostly onto the anchors. That is exactly the bath/T₁ class, so it is **partially hidden, not removed**.

### C.4 Can a failure distinguish physical multiplicity from technical effects?

**Not as briefed.** With the changes in section D, partly:
1. A residual confined to the declared bath mask, or matched in shape by the delipidated controls, is technical. It is not evidence.
2. A residual outside the mask that reproduces in sign and location across independent repeats *and* cords, and is absent from the delipidated cords, is evidence of more than two visible modes.
3. Even then, membrane multi-site exchange and restriction or localization modes remain confounded. That needs a different experiment: variable gradient, or the sealed/permeable controls in the briefing's §4.

### C.5 Is the comparison scientifically informative?

**Modestly.** The prior expectation of rejection is high:
- the paper's own multi-rate curve (App. 7, Fig. 3—S1);
- JMR 2020 §5.5, which reports that the AXR depends on the chosen t_m set;
- Cai 2026's localization modes.

So the information is in *where* and *how large* the departure is, relative to the transient. Whether it rejects at all is not informative. A pass would bound the window but would not certify a rate. Neither outcome bears on the CDMD human ranking reversal. That matches the briefing's own "strongest objection". I see no reason to rank this above the Master's paper.

### C.6 Better-justified invariants

- **Primary:** a symmetric rank-2 subspace test with an explicit noise model, outside a declared bath mask, with *pattern reproducibility* (residual-map correlation across repeats and cords) as the evidential criterion. Do not use the p-value.
- **Secondary (as the briefing proposed):** the rank-1 (outer-product) structure of difference grids reshaped as filter × detector. Expect failure from restriction and finite encoding (A_shared_clock §10). Keep it descriptive.
- **Not recommended:** scalar AXR or exponential-shape comparisons. These are already published and add little.

---

## D. Recommended experiment (if the PI authorizes analysis)

**Primary hypothesis (H₀).** Within each fixed cord, after excluding a declared bath region, the four mixing-time grids of each repeat lie in a common 2-D subspace up to measurement noise. Grid gains are free.

**Competing explanations for departure:**
- ≥ 3 exchanging pools;
- restriction or localization modes with zero permeability;
- bath and other non-exchanging T₁ pools;
- shape-changing drift aligned with mixing time;
- phase errors;
- an imperfect phase cycle at short t_m.

**Observable.** The residual of the best rank-2 fit, in units of I/I₀, where I₀ is the specimen's mean t_m = 0.2 corner, used for scale only and not to normalize the fit. Report it as a fraction of the transient norm ‖Ŷ₀.₂ − Ŷ₁₆₀‖ over the same entries.

**Training and withheld data.** Use the symmetric subspace fit on all 4 grids of 2 repeats. Predict the third repeat's grids, rotating repeats without retuning. As a secondary check, use the briefing's anchor design, with the low-b strips split between training and withheld entries in a mask fixed from coordinates alone.

**Bath mask.** Declare in advance: e^{−(b₁+b₂)D₀} > 10⁻⁴, with D₀ = 2.15 µm²/ms, which is b₁+b₂ ≤ 4.28 ms/µm² (13 entries). Add a sensitivity analysis with a bath-T₁ correction using the published T₁ and the fig1 wet/dry fraction.

**Independent units.** The cord is the unit: n = 6 fixed. Repeats are technical, sequential and order-confounded. Report per cord, plus leave-one-cord-out. Make no prevalence claim.

**Controls:**
- *Negative/technical:* the 4 delipidated cords (11 sets) under the same pipeline. Their full-DEXSY grids are not described in the paper, so state that provenance limitation.
- *Synthetic null:* a two-pool Bloch–McConnell model with the real τ grid, noise from repeats, gain jitter, the bath term and drift.
- *Synthetic positive:* add a third mode at 30, 100 and 300 s⁻¹ and report the smallest detectable amplitude.

**Noise treatment.** Use the between-repeat variance per entry, pooled with a low-dimensional covariance model (row, column and smooth gain terms). Use ImagI only for phase QC. Fix QC exclusions before unblinding.

**Required sensitivity.** Set it before unblinding. My suggestion: a departure of at least 5 % of the transient norm outside the mask counts as consequential, provided the synthetic calibration shows ≥ 80 % power at that size and the delipidated controls stay below it.

**Expected outcomes and consequences:**

| Outcome | Reading | Consequence |
|---|---|---|
| No reproducible residual above the controls; power adequate | Two visible modes suffice in 0.2–160 ms for this encoding | Bound only. Keep a shared-recovery descriptor for this window. No rate interpretation |
| Reproducible residual outside the mask, absent in delipidated cords | > 2 visible modes in tissue | Specifies which encoding pairs a future model must fit. Does not separate membrane from localization |
| Residual only in the mask, or also in delipidated cords | Technical | Report a sensitivity limit and stop |

**Compute and effort.** The arithmetic takes seconds on a CPU. Budget about 2 days for synthetic calibration and preregistration, and 2–3 days for analysis and review.

**Abandon the experiment if any of these holds:**
- synthetic calibration shows < 80 % power for a 5 % departure;
- the bath and drift nulls exceed that size;
- the delipidated controls show a departure comparable to the size of interest.

---

## E. Remaining uncertainties

| Uncertainty | Impact | Smallest resolving action |
|---|---|---|
| **Acquisition order and timestamps of the t_m grids and repeats** (not in the files; full-DEXSY driver unpublished) | Decides whether drift is confounded with t_m in every repeat. **The most important uncertainty** | Not resolvable from public sources without contacting the authors (not authorized). Workaround: bound drift with fig2 and the delipidated controls; treat the order as unknown |
| Bath fraction per cord | Size of the bath rank-3 term | fig1 wet/dry gives it for one cord; use it as the prior range in the synthetic null |
| enc1/enc2 axis assignment | Interpreting asymmetry and row drift only | Report orientation-invariant statistics |
| CPMG summation window; whether TR is start-to-start | Small; linear vs t_m-dependent preparation | Bound both in the synthetic null |
| Definition of the stored `SNR` | None for the test | Ignore; estimate noise from repeats |
| 6 vs 5 fixed cords; undocumented delipidated full DEXSY | Provenance | State both and run sensitivity excluding 20190104 |

---

## F. References and reproducibility

**Primary paper.** Williamson NH, Ravin R, Benjamini D, … Basser PJ. eLife 2019;8:e51101, [doi:10.7554/eLife.51101](https://doi.org/10.7554/eLife.51101), [PMC6977971](https://pmc.ncbi.nlm.nih.gov/articles/PMC6977971/).

| Section used | Content |
|---|---|
| Methods "NMR experimental methods" | TR, CPMG, phasing, 21 × 21 loop order, t_m list, T₁/T₂ (cord 55 ± 13 / 972 ± 53 ms; aCSF 275/1870 ms) |
| Statistical analysis | n = 5 for full DEXSY |
| Fig. 3 and 3—S1 | — |
| Fig. 4—S1 | — |
| App. 2 | Noise, SNR 500, 0.1 % floor |
| App. 5 | Pulse sequence, phase table, CPMG summation, b₁ = b₂ artefact |
| App. 6 | T₁, T₂ |
| App. 7 | Multi-rate curve; t_m = 0.1 ms ill-behaved |

**Source files.** `https://cdn.elifesciences.org/articles/51101/elife-51101-fig{1,2,3,4,6,7}-data*-v2.mat`. The file list came from `https://api.elifesciences.org/articles/51101`. Hashes are in [data_manifest.json](data_manifest.json). The primary file's sha256 is `62ec8eecc1b3d01ebfbb75a0ad5a8c386aad4a9c3bdf8a0dfa0f6bd19d1f4080`.

**Author repositories (MIT):**
- [DEXSY_pulse_sequence](https://github.com/nathanwilliamson/DEXSY_pulse_sequence) `752f8dd`. Its pulse program is dated April 2018 and is labelled as used for the *rapid* exchange data. Its phase table matches App. 5 exactly. No full-grid driver is included, so version compatibility for the full grids is **plausible, not verified**.
- [diffusion_exchange_rate](https://github.com/nathanwilliamson/diffusion_exchange_rate) `c231f0f`.

**Prior work checked (focused).** None of these tests a common recovery across encoding pairs, a rank or separability constraint on measured echoes, or held-out prediction of encodings:
- **Williamson et al., JMR 2020** ([PMC7427561](https://pmc.ncbi.nlm.nih.gov/articles/PMC7427561/)). §2.6, Eq. 9: decay with t_m differs with diffusion weighting when D and R₁ are correlated, which is direct evidence of encoding-dependent T₁ weighting. Also: an apparent R₁ that depends on the encoding, and an AXR that depends on the chosen t_m set. Does not use the 21 × 21 grids.
- **Cai et al., Front Phys 2022** ([PMC10104504](https://pmc.ncbi.nlm.nih.gov/articles/PMC10104504/)). Restriction produces illusory exchange. **Reanalyses slices of these fixed-cord DEXSY data** (a t_m series at one b_s). No common-curve or rank test.
- **Cai et al., DEXR preprint** ([PMC11451752](https://pmc.ncbi.nlm.nih.gov/articles/PMC11451752/)). The ratio cancels the shared T₁ decay. Assumes a common f_exch(t_m). No held-out test.
- **Cai et al., JMR 2026** ([PMC13387582](https://pmc.ncbi.nlm.nih.gov/articles/PMC13387582/)). Localization modes give apparent exchange with zero permeability. Simulations only.
- A web search found no DEXSY-specific rank or separability test.

**The proposed comparison is genuinely new** but incremental. It applies a subspace test to data whose departure from one exchange rate is already documented. The new element is the *spatial pattern* of the departure across encoding pairs, against a matched delipidated control.

The literature reads above used fetched pages, and some parts were truncated or model-summarized (marked in the session). Verify any decisive claim against the full texts before relying on it in a preregistration.

**Reproduce:**
```
set PYTHONDONTWRITEBYTECODE=1
python -I analysis/2026-12-16_williamson_dexsy_feasibility/inspect_dataset.py data/external/williamson_2019_dexsy > analysis/2026-12-16_williamson_dexsy_feasibility/inspection_output.txt
```
Environment: Python 3.11.9, NumPy 2.1.0, SciPy 1.14.1.
