# Connected-cell validation of Voronoi MADI V_app — Stage 2 report

**Date:** 2026-12-06.
**Lead:** Opus 5.5. **Auditor (Role 4):** Sonnet 5.5; Terra could not be selected, see §10.
**Status:** complete, with one failed numerical gate (G9). Its consequences are stated in §2 and §3.

> **Scope.** These are idealized Monte Carlo simulations of fixed, impermeable model cells (plus one permeable lattice control), fitted with the project's Voronoi banks. Nothing here is evidence about human metabolic activity, disease or glioma.

## 0. Answer in one paragraph

**When a finite soma is physically connected to processes, the fitted Voronoi V_app does not track whole-cell volume.**
- Across the thick ℓ-series, V_cell rises 3.6-fold while V_app *falls* (slope of ln V_app on ln V_cell: β = −0.36, 90% CI [−0.38, −0.34], CDMD; −0.68 for C2).
- V_app lies below the soma volume in every R_s = 6 cell.
- Cutting the junctions (capped twin) changes V_app by only 0.03–0.06 in ln V, although the signals differ by up to 9.7 σ_m.

**What V_app does report** (exploratory, A19): the V_app of the cell's *disconnected compartments mixed by volume*. A soma-sphere plus isolated-capsule signal mixture reproduces every connected cell's V_app within 0.02–0.14 in ln V.

**What the open junctions add instead is apparent exchange.**
- Every process-bearing cell gets k_io > 0 at zero permeability: median 3–19 s⁻¹, Δχ²(k = 0) = 16–156, posterior mass at k = 0 below 0.001.
- So does an isolated capsule with no junction at all.
- Compact spheres stay at k = 0.

**Timing.**
- The two protocols agree (within ±0.223) for short-process cells.
- They disagree for process-dominated cells: ℓ160, 0.36; small soma, 0.47.
- For the small-soma cell, the raw signals barely depend on timing: copy-at-matched-b error is 0.8 σ_m.
- Agreement and accuracy are separate: where the protocols agree, both are wrong by a factor of about 3.

**Fit quality.** Every connected-cell fit is statistically *acceptable* (χ²_min 0.5–3.1 against 16.9). Fit quality therefore gives no warning.

## 1. Provenance and identity (Stage 2 step 1)

- `stage2/check_returns.py sol_returns` passed **123/123** checks (`stage2/out/check_returns.json`):
  - archive sha256 `b2da2dd6…` matches its sidecar; the six member checksums match
  - unpacking refused absolute paths, `..` and links
  - local code sha `edc43e0f…`, DESIGN, INTERFACES and the three manifests are unchanged since Stage 1
  - each phase's QC json: phase, manifest sha, code sha, merged sha, `complete: true`, exit 0
  - each merged npz embeds the exact local manifest
  - every sidecar: manifest/code sha, version, scale 1, `npz_sha256` equal to the QC runs table
  - every manifest run is present exactly once.
- **Phases:**

  | Phase | Runs | Finished (UTC) |
  |---|---|---|
  | preflight | 4 | 19:29 |
  | pilot | 9 | 19:32–19:42 |
  | production | 64 | 19:46–20:24 |

  All on 2026-12-06, on NVIDIA A100-SXM4-80GB in partition `htc`, with numpy 1.26.4 and numba 0.65.0.
- **Preflight and pilot are not used as evidence anywhere below.**

## 2. Numerical gates (DESIGN §3)

`stage2/validate_merged.py` → `stage2/out/gates_production.json` and `gates_pilot.json`.

| Gate | Result |
|---|---|
| G1 b = 0 | pass (exactly 1, all runs) |
| G3 sphere M2 | pass. Gated R ≥ 6: rel. error ≤ 0.6%. R = 4/5 reported: 0.7–1.3% |
| G6 equilibrium | pass (max \|z\| 2.7, auditor) |
| G7 rotation | pass (pilot) |
| G8 continuity, twin transfer | pass (0 cell/outside violations; 0 soma↔process transfers in capped twins) |
| **G9 step convergence** | **FAIL at the signal level** (see below) |
| G10 locality | pass. 0 identity violations; 0 bound violations; nearby power z = 465–1055 |
| Lattice | pass. 0 crossings at k = 0; k_phys = 10.006, 29.99, 60.02 s⁻¹ vs 10, 30, 60 |
| G2, G4, G5, G11, G12 | verified in Stage 1 by local tests and self-checks (A14); not rerun on Sol data |
| Angular convergence | 64-direction means pass (≤ 1.6e-3 < σ_m/5); 32-direction subsets fail (≤ 0.04). As preregistered, fits were repeated on acquisition-matched arithmetic means (`arith`): r_cell changes ≤ 0.04 |

**G9 detail.**
- max |S(1 µs) − S(0.25 µs)| at the nine shells: thick ℓ40 4.4e-3, `rad_thin` 7.2e-3, against the threshold σ_m/5 = 2.2e-3.
- S(1 µs) > S(0.25 µs) at every shell, so the bias is systematic (`fig6_g9.png`).
- **Preregistered consequence (DESIGN §3):** E1–E5, E7 and E8 for junction-containing cells are **invalid as preregistered**. All such calls below are **EXPLORATORY** (A17).
- **The failure is immaterial at the endpoint scale:**
  - Posterior-mean ln V of thick ℓ40 moves by 0.0035 (CDMD) and 0.002 (C2) between ts = 1 and 0.25 µs.
  - Every endpoint evaluated directly on the ts = 0.25 µs signals reproduces the ts = 1 µs value within 0.01: r_cell −1.102 vs −1.100.
  - A conservative G9 term (largest |Δ ln V| over ts = 1 vs 0.25 and Richardson extrapolations with p = ½ and 1) is 0.008 (CDMD) and 0.024 (C2). It is folded into every exploratory SE_num.
  - No call changes.
- **The G9 sub-criterion on transfer rate is ill-posed** (A18). The soma→process crossing count scales as ts^(−½): 0.337, 0.482 and 0.688 per walker per ms at 1, 0.5 and 0.25 µs. Lead and auditor agree.

**Bank-grid quantization** (A16, post hoc).
- The bank's V nodes are 0.077 apart in ln V, so the preregistered posterior median is quantized and its jackknife SE is exactly 0.
- Every call is therefore reported three ways:
  - "prereg": median, SE_MC + G9
  - "median": adds a grid term of 0.022
  - "mean": posterior mean with its jackknife SE.
- The three agree on every call below.

## 3. Volume endpoints (D = 3, v_i = 0.80, fixed amplitude, bank prior)

Full tables: `stage2/out/summary_tables.md` and `stage2/out/tables/cells_*.csv`.

**Known vs recovered** (posterior mean; volumes in pL; r = ln(V_app/V_true)):

| Cell | V_cell | V_soma | f_p | V_app CDMD | r CDMD | V_app C2 | r C2 | χ² CDMD / C2 | k_io med CDMD / C2 [s⁻¹] |
|---|---|---|---|---|---|---|---|---|---|
| sph_R4 | 0.268 | 0.268 | 0 | 0.146 | −0.60 | 0.166 | −0.48 | 1.2 / 5.2 | 0 / 1 |
| sph_R5 | 0.524 | 0.524 | 0 | 0.334 | −0.45 | 0.389 | −0.30 | 3.8 / 8.2 | 0 / 0 |
| sph_R6 | 0.905 | 0.905 | 0 | 0.687 | −0.28 | 0.788 | −0.14 | 8.8 / **25.1** | 0 / 0 |
| sph_R8 | 2.145 | 2.145 | 0 | 2.051 | −0.04 | 2.219 | +0.03 | **35.4 / 40.2** | 0 / 1 |
| sph_match | 1.672 | 1.672 | 0 | 1.517 | −0.10 | 1.722 | +0.03 | **26.5 / 40.8** | 0 / 0 |
| caps_iso (1 capsule) | 0.130 | — | 1 | 0.317 | +0.89 | 0.178 | +0.32 | 6.3 / 3.8 | 10 / 16 |
| rad_thick ℓ10 | 1.107 | 0.905 | 0.18 | 0.697 | −0.46 | 0.705 | −0.45 | 3.1 / 1.4 | 3 / 4 |
| rad_thick ℓ20 | 1.295 | 0.905 | 0.30 | 0.601 | −0.77 | 0.617 | −0.74 | 0.5 / 1.2 | 4 / 5 |
| rad_thick ℓ40 | 1.672 | 0.905 | 0.46 | 0.557 | −1.10 | 0.501 | −1.21 | 1.2 / 1.1 | 6 / 9 |
| rad_thick ℓ80 | 2.426 | 0.905 | 0.63 | 0.489 | −1.60 | 0.386 | −1.84 | 1.2 / 2.3 | 8 / 13 |
| rad_thick ℓ160 | 3.934 | 0.905 | 0.77 | 0.428 | −2.22 | 0.298 | −2.58 | 1.9 / 2.6 | 10 / 17 |
| rad_thin | 1.672 | 0.905 | 0.46 | 0.550 | −1.11 | 0.511 | −1.18 | 1.2 / 0.6 | 4 / 7 |
| branched | 1.672 | 0.905 | 0.46 | 0.559 | −1.10 | 0.520 | −1.17 | 0.6 / 0.7 | 6 / 9 |
| small_soma | 1.672 | 0.268 | 0.84 | 0.297 | −1.73 | 0.186 | −2.19 | 2.4 / 1.7 | 12 / 19 |
| cap_thick_l40 (7 compartments) | 1.672 | 0.905 | 0.46 | 0.525 | +0.79 vs count-mean 0.239 | 0.485 | +0.71 | 1.4 / 1.6 | 3 / 5 |
| cap_thin (13 compartments) | 1.672 | 0.905 | 0.46 | 0.526 | +1.41 vs count-mean 0.129 | 0.498 | +1.35 | 1.5 / 0.7 | 3 / 5 |

- **Numerical vs scientific scale.**
  - SE_MC of ln V_app is 0.0002–0.0034, against a margin of 0.223.
  - SE_num including G9 and grid is ≤ 0.04 everywhere, so every call below is numerically conclusive.
  - Under scanner noise (σ_m, 200 draws) the SD of ln V_app is 0.03–0.11, smaller than every effect reported.
- Bold χ² values exceed the χ²₉ 95% limit of 16.9 (model discrepancy).
- Edge mass is ≤ 0.02 for every cell, so no estimate is bank-edge-limited.

### Endpoint calls

**E6 compact recovery (precondition): FAILS.**
- CDMD:
  - R4, R5 and R6 are *inaccurate*: −0.62, −0.42 and −0.26 (prereg median; 90% CI outside ±0.223).
  - R8 and sph_match are *accurate* but their fits are *not acceptable* (χ² 35 and 27).
- C2: R4 and R5 are inaccurate; R6, R8 and match are inside the margin, with unacceptable χ² for R6 and above.
- `caps_iso` is +0.89 (CDMD) / +0.32 (C2).
- **Consequence (preregistered):** E1–E5 are *conditional on fitter bias*. They are re-expressed relative to `sph_match` and, exploratorily, relative to the isolated sphere of the same soma radius.

**E1 accuracy (Q1): inaccurate, every connected cell, both protocols, D = 2 and D = 3.**
- r_cell runs from −0.46 (ℓ10) to −2.22 (ℓ160) for CDMD, and −0.45 to −2.58 for C2.
- Relative to `sph_match`, CDMD runs from −0.37 to −2.12. All 90% CIs lie outside ±0.223.
- The fitter's own noise-free shrinkage (A0, 0.08) and the sphere bias (−0.26 at R6) are an order of magnitude too small to explain r ≈ −1.1.

**Capped-twin truth (auditor note, adopted).**
- Uniform spin sampling weights compartments by volume. The volume-weighted mean compartment volume is 0.548 pL (thick) and 0.519 pL (thin).
- Against it, capped-twin V_app is close: ln ratio −0.04 / +0.01 (CDMD).
- This may be a coincidence of opposite biases: the R6 soma alone reads −0.28 and the capsule alone +0.89.
- The preregistered count-mean comparator (+0.79 / +1.41) is kept, and both are reported.

**E2 ℓ-slope: negative.**
- CDMD β = −0.361, 90% CI [−0.383, −0.339]; C2 β = −0.680 [−0.747, −0.613]; D = 2 CDMD β = −0.589.
- The CI lies below every preregistered category. The rule maps this to "inconclusive", but the CI excludes all four categories: V_app *decreases* as process volume is added at fixed soma.
- Descriptive slope over ℓ ≤ 40: −0.52 (CDMD).

**E3 connectivity: connectivity-blind.**

| Contrast | ln(V_app,connected / V_app,capped) | SE_num | 90% CI |
|---|---|---|---|
| thick ℓ40 (CDMD, mean) | +0.060 | 0.008 | [0.046, 0.074] |
| `rad_thin` (CDMD, mean) | +0.045 | 0.008 | — |
| thick ℓ40 (C2, mean) | +0.033 | 0.024 | — |
| `rad_thin` (C2, mean) | +0.026 | 0.024 | — |

- Every CI is inside ±0.223, in every estimator.
- **Signal-only test** (no fit):
  - connected vs capped differ by up to 9.7 σ_m (thick ℓ40, CDMD; χ² 434 over nine shells) and 5.2 σ_m (thin).
  - The data *do* carry connectivity. The Voronoi V_app does not read it.

**E4 shape at matched volume: shape-dependent.**
- Range of ln V_app across the five matched cells: 1.63 (CDMD) and 2.22 (C2), from `sph_match` 1.52 pL down to `small_soma` 0.30 pL.
- Thick ℓ40, thin and branched cells with the same soma give the same V_app (0.550–0.559 pL CDMD).
- Process radius (1 vs 0.5 µm), number (6 vs 12) and branching do not matter. Soma size and process fraction do.

**E5 soma vs cell.**
- `small_soma` "reports its soma" in CDMD: ln(V_app/V_soma) = +0.10, r_cell = −1.73.
- It does *not* in C2 (−0.36) or at D = 2 (−0.26 CDMD).
- Thick ℓ40 reports neither soma nor cell: ln(V_app/V_soma) = −0.48.
- "V_app = soma volume" is therefore not a robust description.

**E8 timing agreement (Q4)**, ln(V_CDMD/V_C2), posterior mean, paired jackknife:
- *Agree*: ℓ10 −0.01, ℓ20 −0.03, ℓ40 +0.11, thin +0.07, branched +0.07, both twins +0.06–0.08, all spheres −0.08 to −0.15.
- *Inconclusive*: ℓ80 +0.235, 90% CI [0.19, 0.28].
- *Disagree*: ℓ160 +0.36, small_soma +0.47, caps_iso +0.58.
- **Crossed control on the universal bank** (same bank for all four timings): the disagreement is mostly a Δ effect. For ℓ160:
  - Δ effect at δ = 8: +0.28; δ effect at Δ = 13/30: +0.08
  - Δ effect at δ = 6: +0.28; δ effect at Δ = 19/49: +0.08.
- The refined and universal banks agree within 0.04 for every connected cell (larger only for small spheres).
- **Minimum shared-fit loss** ΔL_shared (one parameter set for both protocols, minus the separate minima):
  - 0–4 for ℓ ≤ 40, thin, branched and twins
  - 9.8 for ℓ80, 17.9 for ℓ160, 21.6 for small_soma, 35.9 for caps_iso
  - 7.7–16 for spheres.
- **Agreement ≠ accuracy:** the cells that agree are wrong by a factor of about 3.

**Secondary conditions (`tables/sensitivity.csv`).** For connected cells r_cell moves ≤ 0.17 under each of:
- v_i ∈ {0.65, 0.90}
- D_e ∈ {1, 2, 3}
- free amplitude [0.9, 1.1]
- flat prior
- fixed cell density
- arithmetic direction means.

At D = 2 the α = 2/3 bank gives the same picture (thick ℓ40 r = −1.21 CDMD). The misspecified unscaled bank shifts r by +0.2 to +0.45 (thick ℓ40 −0.95) and leaves k_io > 0.

## 4. What V_app tracks instead (Q2; EXPLORATORY, A19)

**Compartment-mixture test** (`endpoints.json → mechanism_exploratory`, `fig1_cytometry.png` B).
- Construction: (1 − f_p)·S(isolated sphere of the same soma radius) + f_p·S(isolated r = 1 capsule), mixed by volume as disconnected compartments would be, then fitted identically.

| Cell | ln V_app(cell) − ln V_app(mixture), CDMD | C2 |
|---|---|---|
| ℓ10 | +0.135 | +0.038 |
| ℓ20 | +0.044 | +0.037 |
| ℓ40 | +0.059 | +0.030 |
| ℓ80 | +0.045 | +0.028 |
| ℓ160 | +0.036 | +0.017 |
| thin (approx.) | +0.047 | +0.051 |
| branched (approx.) | +0.061 | +0.068 |
| small_soma | +0.131 | +0.076 |

- All are inside ±0.223, with jackknife SE ≤ 0.004.
- Control: the capped twin equals its mixture (−0.001; signal difference 0.1 σ_m).
- The connected cells' *signals* differ from their mixtures by 5–11 σ_m. The Voronoi fit converts that difference mainly into extra k_io: cell minus mixture is +2 to +8 s⁻¹.

**Soma-relative contrast**, ln V_app(cell) − ln V_app(isolated R6 sphere), CDMD:

| ℓ10 | ℓ20 | ℓ40 | ℓ80 | ℓ160 |
|---|---|---|---|---|
| +0.02 | −0.13 | −0.21 | −0.34 | −0.47 |

- So V_app starts at the isolated-soma value and moves toward the process-only value as f_p grows.

**Descriptor correlations** (all 16 D = 3 cells, descriptive): ln V_app correlates with ln V_soma (r = 0.92 CDMD, 0.90 C2) far better than with ln V_cell (0.51, 0.45). ln V/A gives 0.50 / 0.66.

**Interpretation.** At these timings, V_app is a *local-confinement* quantity: a signal-weighted blend of how restricted each compartment looks over ~20–60 ms.
- **Whole-cell integration does not occur in the fitted parameter.** This holds despite open junctions that walkers demonstrably cross: 0.34 soma→process transfers per walker per ms at ts = 1 µs.
- The locality control (§6) shows why. A walker samples only ~15–30 µm of arbor within the waveform, so distant volume cannot enter the signal.

## 5. Apparent exchange at zero permeability (Q3)

**E7.** Spurious exchange (Δχ²(k = 0) > 3.84 and 95% CrI excluding 0) in:
- all eight connected cells: CDMD k medians 3–12 s⁻¹, Δχ² 19–156; C2 4–19 s⁻¹, Δχ² 4.7–111
- both capped twins: Δχ² 16.5 / 19.8
- `caps_iso`: k = 10 / 16, Δχ² 117 / 106.

Posterior mass at k = 0 is < 0.001 in each. Spheres are supported at zero, except C2 R4: k = 1, Δχ² 7.9.

- Under scanner noise, the spurious call is made in 96–100% of draws for connected cells and 0–1% for spheres.
- **No walker crossed a membrane** (G8; accepted crossings = 0).
- **Three geometric sources of apparent exchange**, separable here:
  1. elongated compartments alone (isolated capsule)
  2. size heterogeneity of disconnected compartments (capped twin = mixture: k = 3)
  3. open junctions on top (connected minus mixture: +2 to +8 s⁻¹)
- k_io grows with process fraction: thick series 3 → 10 s⁻¹ (CDMD).

**Junction transport is not k_io.**
- Soma↔process transfers are tabulated in `tables/junction_transfer.csv` as step-dependent descriptors (A18).
- They are never reported as k_io, and the MADI Eq. 5 label was not applied to them.

**E9 positive control: exchange sensitivity demonstrated** (`fig3_exchange.png` B; explicit-ECS sphere lattice, R = 5, v_i = 0.452).

| k_true | k_phys (measured flux) | Eq. 5 label (same p) | k_fit CDMD (mean) | k_fit C2 (mean) |
|---|---|---|---|---|
| 0 | 0 | 0 | 0.9 | 1.3 |
| 10 | 10.006 ± 0.02 | 7.24 | 8.8 | 8.7 |
| 30 | 29.99 ± 0.03 | 21.71 | 27.4 | 26.7 |
| 60 | 60.02 ± 0.05 | 43.42 | 64.5 | 57.7 |

- k_fit(60) − k_fit(0) = 63.5 ± 0.5 (CDMD) and 56.4 ± 0.3 (C2).
- The fitter's k tracks the physical flux rate within about 10%, not the Eq. 5 label.
- **Measured for this geometry and step:** k_phys/k_Eq5 = 1.382. This is a property of this p and ts. It is not assumed as a universal correction.
- **Balance checks:**
  - Detailed balance: out vs in crossings 270,364 vs 270,904 at k = 10.
  - Time fraction inside: 0.452 = v_i.
  - First-exit survival at 57 ms for k = 30: 0.186 vs exp(−k·t) = 0.181.
- The lattice V_app (0.25–0.29 pL vs 0.524 pL) shows the same small-sphere underestimate as `sph_R5`.

## 6. Locality control (conditional local experiment)

`tables/locality.csv`, `fig2_locality.png`. 24 coupled runs (extent and connectivity variants × 6 distances × D ∈ {2, 3}).

- **Identity:** 0 violations. Walkers that never reach the modified region have bitwise-identical paths.
- **Bound:** |ΔS| ≤ 2·UCB95(P_enc) at every pair and b. The largest |ΔS|/(2·UCB95) is 0.21.
- **Nearby power:** at d_enc = 1 µm, |ΔS| up to 0.17 (extent) and 0.38 (connectivity), z up to 1055.
- **Encounter probability.** The measured P_enc matches 1-D first passage at d_enc + 2r_p (A8) within 0.01–0.10 absolute. Examples for d8_D49, D = 3:

  | d_enc | 7.5 | 15 | 30 | 60 µm |
  |---|---|---|---|---|
  | P_enc | 0.575 | 0.328 | 0.071 | 0.0005 |

- **Distance where |ΔS| (+2 SE) < σ_m/5:** between 15 and 30 µm for every variant, D and protocol. The grid cannot localize it further (auditor m2).
- **Scope.** This is a conditional, start-in-window experiment. Its bound is not applied to voxel sampling (§3–5), where distant arbor *does* change the spin population if it lies inside the voxel.

## 7. Comparators and prediction error (fit one protocol, predict the other)

`tables/prediction_errors.csv`. RMS prediction error over the nine shells, in σ_shell units, CDMD → C2 / C2 → CDMD:

| Cell | MADI posterior predictive | Stick + ball | Copy at matched b | Neuropil surrogate (posterior) |
|---|---|---|---|---|
| sph_R6 | 2.3 / 2.0 | 17.0 / 17.1 | 14.1 | 0.9 / 0.8 |
| rad_thick ℓ10 | 0.5 / 1.0 | 10.5 / 10.7 | 8.8 | 0.6 / 1.6 |
| rad_thick ℓ40 | 0.8 / 1.5 | 7.3 / 7.2 | 6.0 | 0.7 / 0.8 |
| rad_thick ℓ160 | 2.1 / 2.5 | 3.1 / 3.1 | 2.6 | 1.1 / 1.0 |
| small_soma | 2.6 / 2.4 | 1.0 / 0.9 | 0.8 | 1.2 / 1.2 |
| caps_iso | 3.4 / 3.0 | 1.4 / 1.6 | 1.2 | 1.8 / 1.8 |

- For soma-dominated cells, MADI transfers across timings far better than the timing-blind comparators.
- For process-dominated cells, the *copy* null (no timing dependence) beats MADI. MADI predicts a timing effect that the signals do not have, which is the E8 disagreement seen from the signal side.
- The neuropil surrogate (spheres + cylinders, used read-only as a comparator) transfers best overall. It is fitted on a different, 5-parameter model, and its fitted κ_m is not interpreted here.

## 8. Hardware feasibility (separate from the idealized results)

Ideal rectangular-pulse G (`tables/hardware.csv`; no ramps, so real waveforms need more):

| Protocol | Max G | Fits within |
|---|---|---|
| CDMD | 104–283 mT/m | Connectome 1.0 (300 mT/m) |
| C2 | 179–460 mT/m | Connectome 2.0 (500 mT/m) |
| Crossed δ8/Δ13–30 | up to 356 mT/m | Connectome 2.0 only |
| Crossed δ6/Δ19–49 | up to 370 mT/m | Connectome 2.0 only |

No protocol is feasible at 80 mT/m. The crossed control is an idealized decomposition, not a proposed acquisition.

## 9. What would contradict this interpretation

1. **The bank's V does not mean whole-cell volume.** A connected-cell library built with the same simulator as the bank (closed Voronoi cells with appended processes) recovering V_cell would show that the failure lies in the *closed-cell model class*, not in MADI's inversion. This is the interpretation we hold, but our cells were not built with the bank's own simulator.
2. **Longer windows integrate.** Here, L_D ≈ 32 µm over 57 ms. If E2's slope turned positive at Δ ≫ ℓ²/D (≥ 200 ms for ℓ = 40), "integration" would be a timing regime, not an impossibility. This is untested here.
3. **Real tissue is unlike the idealized one.** If whole-cell V tracks V_app once ECS is explicit (here it is an effective Gaussian compartment) or cells are densely packed, the conclusion is specific to the effective-medium construction. The sphere results, which fail the χ² test for R ≥ 7, already show an ECS/shape discrepancy.
4. **The k_io artefact disappears under realistic geometry.** If physical exchange in real tissue dominates the 3–19 s⁻¹ geometric floor, apparent exchange from geometry would be a minor bias, not the main signal.

## 10. Audit (Role 4) and model routing

- **Model routing.** Terra could not be selected (the Agent tool offers sonnet, opus, haiku and fable only). Role 4 ran as **Sonnet 5.5**, matching the Stage 1 disclosure. The lead (Opus 5.5) wrote all Stage 2 code and made every call.
- **Independent recomputation** (`docs/AUDIT_STAGE2.md`, `stage2/audit/`), using the auditor's own code and own fitter:
  - locality P_enc, UCB, bound and thresholds
  - lattice k_phys and Eq. 5 ratio
  - G9 differences and transfer scaling
  - closed-form volumes, equilibrium and normalization
  - six cell fits, including E3.
- **Agreement:** all gate numbers matched. For the D = 3 fit files available at its first check, χ², k quantiles, Δχ²(k = 0) and jackknife SE matched to printed precision.
- **Auditor findings and lead actions:**

  | Finding | Lead action |
  |---|---|
  | M1: ln V stored in pL | Already handled: truth converted to pL in `endpoints.py` |
  | M2: quantized median | A16 |
  | M3: G9 transfer criterion ill-posed | A18 |
  | m1: small-sphere bias | E6 fails → E1–E5 conditional, as reported |
  | m2: locality threshold "(15, 30] µm" | Wording adopted |

- **Step 2 comparison** (`docs/AUDIT_STAGE2.md` §5, `stage2/audit/step2.py`). The auditor's fitter reproduced:
  - lnV_med, lnV_mean, χ², k quantiles, Δχ²(k = 0) and jackknife SE for the six CDMD cells, with \|diff\| < 1e-5
  - E3 (0.0605 / 0.0448 by mean; 0.0784 by median)
  - E2 β = −0.360661 ± 0.001541
  - the exploratory mechanism test: cell − mixture 0.0590 (thick ℓ40), 0.1305 (small_soma); mixture Δχ²(k = 0) 16.2 / 83.1.
- The auditor's SEs are smaller only because the lead's include the G9 term.
- The jackknife row ordering is verified to 2e-14. The E8 pairing is correct on the CDMD side; C2 shares the code path and was not separately checked.
- **No blocker or major issue remains.**

## 11. Reproduce

Run from `analysis/connected_cell_validation`. Local CPU; about 15 min for the fits.

```
python stage2/check_returns.py sol_returns
python stage2/validate_merged.py sol_returns/unpacked/out/ccv_v1_merged.npz sol_returns/unpacked/out/ccv_v1_qc.json stage2/out/gates_production.json
python stage2/validate_merged.py sol_returns/unpacked/out/pilot_merged.npz sol_returns/unpacked/out/pilot_qc.json stage2/out/gates_pilot.json
python -c "import sys; sys.path.insert(0,'stage2'); import fitlib; fitlib.cache_universal()"
python stage2/run_fits.py
python stage2/endpoints.py
python stage2/make_tables.py
python stage2/figures.py
```

**Outputs** (`stage2/out/`):
- `check_returns.json`, `gates_*.json`
- `fits/*.npz` (760 fits; row 0 point, rows 1–16 jackknife, rows 17+ noise; noise draws in `fits/noise_draws.npy`)
- `endpoints.json`, `summary_tables.md`, `descriptor_correlations.json`, `tables/*.csv`
- `fig1_cytometry.png` … `fig6_g9.png`.

**Amendments:** A0–A15 pre-data. A16–A19 post hoc (`docs/AMENDMENTS.md`).
