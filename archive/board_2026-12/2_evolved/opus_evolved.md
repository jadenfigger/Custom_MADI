# Stage 2 — Evolved Theses (Opus)

Inputs: `_board/0_ledger/*` and `_board/1_blind/{astra,opus,gemini}_theses.md`. There is no `carbon_theses.md`; `gemini_theses.md` is the third Stage 1 file.

---

## 1. Hybrid Synthesis

**Parents:** the evidentiary chain comes from **Opus T1** (zero-crossing phantoms, the F-10 offset, F-20), with its k·V^{2/3} law removed. The framing comes from **Astra T3**: an exchange estimate means something only above the flux floor that impermeable geometries can already produce.

**1. Title & core claim.** *No permeability floor: gray-matter PGSE "exchange" lies inside the impermeable-geometry envelope.* For CDMD-type high-b timing contrasts, the cortical rate (69 s⁻¹) falls inside the range that geometries with zero membrane crossings already produce. These data therefore set no positive lower bound on membrane water flux.

**2. Assumption reframed.** Consensus 2 reads k_io as permeation, and in MADI as pump flux. The right test is not "is k > 0 under a closed-cell model?" It is "does the joint signal still need flux once the fit may use any impermeable connected geometry?" Rates should be reported as a geometry interval [k_min, k_max], not as a point.

**3. Evidentiary chain.**
- The closed-cell null is extreme. At k = 0, S49/S19 = 2.014. About 50 s⁻¹ is needed just to bring the ratio to 1.00, so roughly 80% of the rate fitted to the observed 0.903 only cancels restriction (F-08, F-10).
- Tissues with zero flux fill that band:
  - effectively non-exchanging sticks: 20–90 s⁻¹ (T-34);
  - impermeable neuropil: 8–18 s⁻¹ (F-18);
  - connected cells: 3–19 s⁻¹ with zero crossings, and every one rejects k = 0 (T-45, F-20);
  - NEXI signals generated with no exchange: 27–45 s⁻¹ (F-11).
- The rate label is itself geometric: flux/label = 1.382 ≈ √(6/π), and the factor depends on geometry (F-21, A-23).
- Precedents: spine–shaft exchange across impermeable membranes (lit §2.1) and pore-coupling cross-peaks in porous-media NMR (lit §4.3).

**Decisive test:** over a family of impermeable connected substrates (soma, processes, spines, sticks), find the lowest k compatible with both the human nine-shell GM signal and the 14/14 negative convexity (T-27). The prediction is k_min ≈ 0 in GM.

**4. Why outsiders care.** Water-exchange MRI is being promoted as a readout of metabolism and pump activity. The active-versus-passive debate (lit §2.1) presumes the imaging rate is a membrane rate. A floor-based reporting rule applies equally to NEXI, SMEX, FEXI and porous-media NMR.

**5. Weakest link.** No impermeable substrate yet matches the human multi-shell signal within noise. Every model is rejected (A-01), the stick tissues are analytic SMEX limits rather than geometries, and the connected-cell signals failed timestep convergence (T-42, A-32). If converged impermeable geometries cannot reach S49/S19 < 1 at fixed TE, positive flux is required and the thesis fails.

---

## 2. Out-of-Box Mutation

**Hidden shared assumption.** All nine theses place the anomaly below the voxel: in micron-scale geometry, relaxation, MC discretization, or the curvature of a single voxel's likelihood. Each treats the reported regional number as a scale-neutral summary of that voxel-level physics. None treats the voxel → ROI → study aggregation step as something that generates the numbers. **Discard it.**

**1. Title & core claim.** *Fit-then-average ≠ average-then-fit.* The estimator is nonlinear on a bounded, multimodal manifold, while signal averaging is linear. The order and set of aggregation is therefore a hidden protocol parameter that can shift published GM rates and volumes several-fold, independent of tissue.

**2. Assumption challenged.** Cross-method comparisons assume that each reported value estimates the same tissue quantity. Examples are t_ex ≈ 10–16 ms versus ≳ 100 ms (lit §2.2) and MADI II's 6.6 s⁻¹ versus this project's 69 s⁻¹. That assumption fails when the summary statistics differ.

**3. Evidentiary chain.**
- Same data, same model family: SMEX cortex gives 10.2 s⁻¹ from the ROI-mean signal and 51.2 s⁻¹ from voxel posteriors, a 5× gap (T-26).
- The voxel set alone moves CDMD V from 0.815 to 0.754 pL and k from 45 to 75 s⁻¹ (A-13).
- The volume profile has two non-overlapping wells, 0.596–0.955 and 0.271–0.551 pL (A-17). A mean of voxel estimates lands between the modes, while an ROI-signal fit picks one.
- The estimator branch matters. Unweighted Δ49 MAP puts 50% of cortical voxels at V ≥ 3 pL, against 0.04% for A8 (A-25). Its smoothed mode is about 6 pL (T-25), which is MADI II's published GM V (A-24). Δ49-only fits accept that published point in 44% of voxels.
- Boundary piling and spatial pooling: 79.9% of glioma blow-up voxels sit on one node (F-29), and shared noise alone yields r = 0.604 (T-32).

**Mechanism:** a Jensen gap on a curved, bounded manifold, amplified by multimodality (lit §4.1–4.2).

**Prediction:** in the existing CDMD cohort, the gap between the two aggregation orders scales with within-ROI posterior width. It should be large in single-Δ arms (posterior SD 60–84%) and small in A8 (11%; F-04). The MADI II discrepancy should shrink sharply when both analyses use the same summary statistic.

**4. Why outsiders care.** Any nonlinear biomarker pooled across voxels, subjects or studies inherits an aggregation-order bias that better biophysics cannot remove. This covers meta-analyses, normative atlases and harmonization.

**5. Weakest link.** T-26 mixes aggregation with different rate definitions (one-way rate versus k_io), and A-13 reflects voxel selection rather than order. If ROI-signal and mean-of-voxel fits agree within about 20% once definitions are matched, the thesis shrinks to the estimator-branch observation (A-25).

---

## 3. Dead-End Log

- **Gemini T3: kill (c, a).** It duplicates Opus T3, and its weakest link is a to-do list of MADI audits (`_rhoV2x`, `--fit-s0`, W4), which is taboo #4.
- **Opus T3: kill (b).** It is well known that a prior shrinks estimates and so lowers retest variance. A single-Δ ρ posterior/prior SD of 1.06–1.10 (F-04) means the "repeatable" number is mostly the prior. The claimed general flag rests on one model with a hard v_i band (assumption 8), and the paper drifts toward taboo #3.
- **Astra T2: kill (b).** The r = −0.92 comes from one side analysis (A-10), in an arm whose posterior roughly equals its prior. A k–geometry ridge trade-off can produce that anti-correlation with no between-person biology. Its proposed packing mechanism is contradicted by F-02, because the weak direction preserves packing.
- **Gemini T1: kill (c, b).** It merges Astra T1 and Opus T1, then attributes the human 2× shift to topology. That ignores the unpaired TE 77/53 data (A-18) and the fixed-amplitude k ratio of 0.93–1.20 (A-11). The "general physical bound" is never derived.
- **Gemini T2: kill (c, a).** It is a kitchen sink of Astra T3, Opus T1 and Grebenkov discretization. Folding MC timestep bias into a biological claim turns it into a simulator-fidelity paper (taboo #1/#4). Its own weakest link (cortical κ ≈ 0.033–0.038, T-40) undercuts it.
- **Opus T1's k·V^{2/3} law: kill (b).** A-11 breaks it, and the F-02 ridge can produce it artificially. Its evidence now lives in the hybrid.
- **Survivors:**
  - Astra T1, but only after a converged, sphere-calibrated connected simulator exists.
  - Astra T3, absorbed into the hybrid.
  - Opus T2, which rests on sign arguments until a same-subject two-TE scan exists.
