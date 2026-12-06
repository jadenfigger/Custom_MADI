# Connected-cell validation of Voronoi MADI cell volume — preregistered design

**Version:** DESIGN v1. Frozen 2026-12-06 by the lead (Opus 5.5) before any production simulation existed.

Every manifest embeds the sha256 of this file. Changes after freezing go only in `docs/AMENDMENTS.md`, dated, with a reason. They must be made before the production shards they affect are examined. A change made after examining production data is labelled *post hoc*, and its results are reported as exploratory.

---

## 1. Questions

**Q1. Whole-cell volume.**
- Setup: a soma joined to processes through open intracellular junctions, with κ = 0 (no membrane crossings).
- Question: does the fitted Voronoi-MADI V_app track the known whole-cell volume V_cell?
- Claim tested: MADI II p. 14 suggests MADI is "effectively integrating the volumes" of dendritic cells under a "well-mixed NMR condition". Q1 tests that claim directly.

**Q2. What V_app follows instead.**
- If V_app does not track V_cell, does it follow the soma volume V_soma, or a local confinement scale?
- Local scale candidates: process radius r_p, the union's V/A, and the volume within the diffusion length.
- Under which geometric conditions does each happen?

**Q3. Apparent exchange.**
- Can the fitted k_io rise above zero when no walker ever crosses a membrane?
- Soma–process exchange through junctions is tallied and reported separately. It is not membrane exchange.

**Q4. Timing agreement.**
- Do the CDMD (δ8, Δ19/49) and Connectome 2.0 (δ6, Δ13/30) protocols give the same V_app?
- The crossed-timing control separates the effect of δ from that of Δ.
- **Agreement is a separate endpoint from accuracy.** Two protocols can agree and both be wrong.

**Scope.** These are idealized simulations of fixed, impermeable cells, plus one permeable lattice control. Nothing here licenses statements about human metabolic activity, disease or glioma.

## 2. Ground truth and simulated system

### 2.1 Geometry

**Construction.** Cells are unions of primitives:
- spheres (soma), and
- capsules (processes; a capsule is the set of points within r of a segment).

**Junctions.** A junction is an open intracellular overlap. A junction cannot be crossed except along a straight step whose whole segment lies inside the union (reach-sweep test, `INTERFACES.md` §3). A step whose endpoint is in another primitive but whose segment leaves the union is rejected and counted as `tunnel_blocks`.

**Separation.** Primitives that do not overlap are separated by at least GAP_MIN = 0.5 µm. With σ = sqrt(2·D·ts) = 0.077 µm per axis at D = 3 and ts = 1 µs, the gap is about 6.5σ per axis.

**Volumes and areas.**
- Exact volumes and areas are used wherever a closed form exists: spheres, isolated capsules, radial cells with non-overlapping straight processes, and capped twins.
- Branched cells use an ownership Monte Carlo estimator, with relative SE < 1e-3 recorded in `meta`.
- The exact and MC estimators must agree within 4 SE on every radial cell. This is validation gate G5.

### 2.2 Morphology set

Each morphology is simulated at **D_i ∈ {3.0, 2.0} µm²/ms**. The volume anchor is the thick radial cell with ℓ = 40 µm, whose exact union volume is 1672.12 µm³ (1.672 pL); "matched" means matched to this volume. Matched parameters are solved from exact volumes in `manifest/build_manifest.py` and stored in the manifest.

| id | Builder | Purpose |
|---|---|---|
| `sph_R4`, `sph_R5`, `sph_R6`, `sph_R8` | sphere R | Compact recovery series; V = 0.268–2.14 pL |
| `sph_match` | sphere, R chosen so V equals the radial-thick ℓ40 union | Matched-volume compact reference |
| `rad_thick_l{10,20,40,80,160}` | soma R_s = 6, 6 octahedral processes, r = 1.0, length ℓ | **Primary ℓ-series:** soma fixed, process volume varied |
| `rad_thin` | R_s = 6, 12 icosahedral processes, r = 0.5, ℓ solved (≈ 81.07) so V_cell equals thick ℓ40 exactly | Same V_cell as thick ℓ40, thinner and longer |
| `branched` | R_s = 6, 4 tetrahedral primaries with two bifurcations each, r = 1.0 → 0.8 → 0.6, equal segment lengths λ solved (≈ 16.4) | Branched example; process volume matched to thick ℓ40 within 0.2% (ownership MC) |
| `small_soma` | R_s = 4, 6 processes, r = 1.0, ℓ chosen so V_cell equals thick ℓ40 | Same V_cell, different soma |
| `cap_thick_l40`, `cap_thin` | `capped_twin(...)`, gap 0.5 µm | Same primitives, junctions cut, total volume matched |
| `caps_iso` | isolated capsules, r = 1, ℓ = 40 | Process-only reference |

**Matched-volume set.** These five share V_cell (to < 1e-3 relative where exact):
- `sph_match`
- `rad_thick_l40`
- `rad_thin`
- `small_soma`
- `branched` (process volume matched)

### 2.3 What is held fixed and what changes

| Comparison | Held fixed | Changes |
|---|---|---|
| ℓ-series (thick) | Soma R_s = 6, r_p, n_p, D_i, voxel v_i (primary) | ℓ, V_cell, process fraction f_p = V_proc/V_cell (0.17 → 0.80), A/V, extent |
| Thick ℓ40 vs `rad_thin` | V_soma, V_proc, V_cell, v_i | r_p, n_p, ℓ, A/V |
| Thick ℓ40 vs small soma | V_cell, r_p, n_p, v_i | V_soma, ℓ, f_p |
| Connected vs capped twin | Every primitive's radius, V_cell (to 1e-6), v_i | Connectivity only (plus a 0.5-µm shift of the process chains) |
| `sph_match` vs connected cells | V_cell, v_i | Shape entirely |
| Fixed-density alternative | Cell number density n_c | v_i = n_c·V_cell grows with V_cell |

**Count-mean truth for capped twins.** A capped twin is not one cell. Its "cell volume" is the count mean of its compartments, V_cmp = V_cell / n_compartments. The soma volume is also reported.

### 2.4 Voxel signal (constructed after simulation)

**Independence at κ = 0.** The intracellular and extracellular signals are independent:

S(b) = v_i · S_cell(b) + (1 − v_i) · exp(−b·D_e)

**Extracellular space.** The ECS is an *effective* Gaussian compartment, added analytically in Stage 2. Its variables v_i and D_e therefore cost no simulation.

**Explicit ECS.** Explicit ECS appears only in the lattice positive control (§2.6). Explicit and effective ECS are never pooled.

**Matched extracellular treatment.** Every compared cell gets the identical (v_i, D_e).

- **Primary condition: D_i = D_e = 3.0 µm²/ms.**
  - This is the in-model diffusivity: the fitting banks were built with D0 = 3.0 (`build_metadata_json`).
  - A failure here therefore cannot be blamed on a diffusivity mismatch.
- **Secondary condition: D_i = D_e = 2.0.**
  - Fitted with the α-scaled bank (`pas.Lib`, α = 2/3) **and** with the unscaled bank (misspecified-D sensitivity).
- **v_i.**
  - Primary: 0.80.
  - Sensitivity: 0.65 and 0.90.
  - Fixed-density alternative: n_c chosen so that v_i = 0.80 for thick ℓ40.
- **D_e sensitivity:** {1.0, 2.0, 3.0}.

**Mixtures.** Mixtures of cells are built after simulation as S_i = Σ N_j V_j S_j / Σ N_j V_j. Their truth is the count-mean volume. Mixtures are secondary and exploratory.

### 2.5 Acquisition (idealized)

**Waveform.** Rectangular finite-pulse PGSE with no ramps:
- dM = Y(δ) + Y(Δ) − Y(Δ+δ)
- phase = K·(n·dM)
- K = sqrt(b / (δ²(Δ − δ/3)))

**Timing pairs and b values.** Eight timing pairs are each evaluated at 32 b columns (`units.py`). The 32 columns are the union of:
- the universal grid 0:500:12000, and
- the nine acquired shells: short Δ {1500, 2400, 3450, 4750, 6000}, long Δ {2300, 4250, 6750, 9850}.

| Protocol | Pairs (δ, Δ in ms) |
|---|---|
| CDMD (acquired) | (8, 19) and (8, 49) |
| C2 (acquired) | (6, 13) and (6, 30) |
| Crossed control | (8, 13), (8, 30), (6, 19), (6, 49) |
| Crossed common-b control | Every pair evaluated on identical b columns, so no interpolation is needed |

**Hardware feasibility** is reported separately and is never used to exclude a simulated condition. The required G[mT/m] = K/γ for every pair and b is tabulated in Stage 2 against the scanners' maxima. This report covers ramps, slew and TE.

**Powder averaging.**
- Primary: the exact continuous powder average ⟨sinc(K|dM|)⟩.
- Arithmetic direction means are also stored, over a 64-point Fibonacci set and its 32-point even-index subset.
- **Angular convergence check:** max over the nine shells of |arithmetic mean − exact| < σ_m/5. If the check fails, fits are repeated on the arithmetic means and both are reported.

### 2.6 Permeable positive control (optional, calibrated)

**Geometry.**
- Simple-cubic lattice of spheres: R = 5 µm, a = 10.5 µm, v_i = (4/3)πR³/a³ = 0.452, gap 0.5 µm.
- Explicit ECS; D_i = D_e = 3.
- k_true ∈ {0, 10, 30, 60} s⁻¹, with κ = k_true·R/3.

**Transmission probability.**
- Proposals crossing m membranes are accepted with probability p^m.
- p is calibrated so that the steady-state physical flux equals κ. The calibration uses the exact Gaussian-step exit integral (`ccv/theory.py`).

**Tallies.**
- Accepted and rejected crossings.
- Steps inside and outside.
- First-exit times.

**Rates reported side by side.**
- k_phys = (accepted in→out per ms) / (walkers inside). This is the physical rate.
- k_Eq5 = p · sqrt(D/(6·ts)) · ⟨A/V⟩. This is the MADI I Eq. 5 label for the same p.
- The ratio k_Eq5 / k_phys is reported as measured.
- **No universal correction factor, including 1.382, is assumed.**

**Role of this control.** It is not the primary question. It checks that the fitter can see exchange when exchange exists, under the same pipeline.

### 2.7 Locality control (coupled-path proof)

**Pairs.** Two geometries A and B differ only beyond a flagged region:
- *extent*: the probe process is capped, versus continuing and bifurcating.
- *connectivity*: the probe is joined to the soma, versus detached by 0.5 µm and capped.

**Coupling.**
- Walkers start uniformly in a 2-µm axial window of the probe process.
- d_enc ∈ {1, 3, 7.5, 15, 30, 60} µm is the axial distance from the window edge *nearest* the flagged region to the flagged region's axial boundary; D ∈ {3, 2}. For a capsule of radius r_p, the effective first-touch distance is ≈ d_enc + 2r_p (audit m1). The bound test uses the measured P_enc, so it is unaffected. Plots show both distances (AMENDMENTS A8).
- Each walker uses the same random increments in A and B.

**Per-walker quantities.**
- τ = the first step at which the walker touches a flagged primitive (current or proposed).
- Encounter = τ·ts ≤ δ + Δ for that timing pair, i.e. within the full waveform duration of the pair.

**Gates and tests.**
1. **Identity (hard gate):** every walker with τ = −1 has bitwise identical paths in A and B, i.e. `identity_violations` = 0.
2. **Bound:**
   - For each walker, |e^{iφ_A} − e^{iφ_B}| ≤ 2, and the difference is 0 when there is no encounter.
   - Therefore |ΔS(pair, b)| ≤ 2·P_enc(pair).
   - The test uses batch means: a violation is |ΔS| − 2·UCB95(P_enc) > 3·SE(ΔS), at any pair or b.
   - UCB95(P_enc) is Clopper–Pearson. With zero encounters it is 1 − 0.05^{1/n}.
3. **Measurable nearby change (power check):**
   - At d_enc = 1 µm, for at least one pair, |ΔS| > 5·SE at the nine acquired shells.
   - If no nearby change is detectable, the control is labelled *underpowered*, not passed.
4. **Report.**
   - P_enc, ΔS ± SE and |ΔS| ≤ 2P_enc for every d_enc, pair and b.
   - The distance at which ΔS falls below σ_m/5.
   - The τ histogram.

## 3. Numerical validation gates (must pass before endpoints are interpreted)

| Gate | Test | Pass criterion |
|---|---|---|
| G1 b = 0 | S at b = 0 for every run | exactly 1 |
| G2 free diffusion | Unbounded walk, all 8 pairs × 32 b | \|S − exp(−bD)\| ≤ 5·SE + 2e-4 |
| G3 compact restriction | Sphere M2 vs exact second moment (eigen-series, `theory.sphere_M2`) at production ts | R ≥ 6: M2 within 1.5% + 5·SE. Smaller R: the bias is reported (whole-step rejection, the MADI convention; lead check: +0.4–1.1% at R = 6, +2.6% at R = 2, ts = 1 µs) |
| G4 finite-pulse units | K·dM phase for straight-line drift (analytic Y) | relative error < 1e-12 |
| G5 volumes | Exact vs ownership MC volume and area | within 4 SE |
| G6 equilibrium | soma_occ fraction at t = 0 and all 13 snapshots | each within 4 binomial SE of V_soma/V_cell |
| G7 rotation | `rad_thick_l40` rotated by a fixed random rotation (pilot) | S_powder agrees within 5 combined SE |
| G8 continuity | `cell_violations` = `outside_violations` = 0; crafted tunnel geometry blocks transfer; capped twin has 0 soma↔process transfers | exact zeros |
| G9 step/mesh convergence at junctions | ts ∈ {1, 0.5, 0.25} µs on thick ℓ40 and `rad_thin` | at the nine shells, \|S(1) − S(0.25)\| < σ_m/5 and the soma→process transfer rate within 5%; Richardson-extrapolated bias reported |
| G10 locality | §2.7 gates 1 and 2 | zero identity violations, no bound violation |
| G11 CPU/GPU parity | Same seed, CPU vs GPU, Y arrays | bit-identical, or ≤ 1e-12 relative |
| G12 fitter self-check | (a) noise-free bank members; (b) 400 members drawn from the bank prior plus σ_shell noise; both banks | (a) the minimum-loss member is the member itself for 200/200; (b) ln V credible-interval coverage 68% ∈ [0.62, 0.74] and 95% ∈ [0.92, 0.98]. The noise-free shrinkage of the posterior median is reported (see AMENDMENTS A0) |

**Gate failures.** If a gate fails, the affected endpoints are reported as *invalid*. They are not reinterpreted, and the cause is documented.

## 4. Fitting (Stage 2)

**Banks.** Protocol-matched Voronoi banks are loaded through `pas.Lib`, which interpolates log S with PCHIP along b:
- CDMD: `lib_d8_D19-49_allb_rhoV2x.npz`
- C2: `lib_d6_D13-30_allb_rhoV2x.npz`
- Crossed protocols: columns of `madi_dense_universal_remediated.npz` at pairs 376, 393, 283 and 313 (b grid 0–12000). They are read with `member_memmap`, read-only.

**Data.** The fit uses the nine shells of each protocol: the powder signal divided by its b = 0 value.

**Noise model for the loss.**
- σ_m = 0.010934 per 64-direction shell, and σ_m·√2 for 32-direction shells. These are the physical quadrature weights, ∝ N_dir.
- Loss L = Σ_shells (S_obs − S_lib)² / σ_shell².

**Order of analyses.**
1. **Fixed amplitude (primary).** S0 = 1, with v_i free inside the bank range [0.4, 0.99].
   - Posterior ∝ prior weight · exp(−L/2).
   - V_app = posterior median of V.
   - Report: the 68% and 95% credible intervals, the minimum-loss member, and the profile of min L over ln V.
2. **Amplitude sensitivity.** S0 free in [0.9, 1.1] with a flat prior.
3. **Prior sensitivity.** A flat prior in (log ρ, log V, k) instead of the bank prior ∝ ρV.
4. **Bank-edge mass.** Posterior mass in the outer two V nodes, and at k = max.
   - If it exceeds 0.2, V_app is reported as a bound ("edge-limited") and excluded from slope fits.

**Error sources, kept separate.**
- **MC error:** the fit is repeated on 16 delete-one-batch jackknife signals, giving SE_MC(ln V_app).
- **Scanner noise:** 200 Gaussian σ_shell draws, seed 20261206, giving the spread of V_app under noise.
- **Model discrepancy:** RMS residual of the minimum-loss member in σ_m units, with noise-free input.
  - The fit is *acceptable* if the minimum loss is ≤ χ²₉ 95th percentile (16.9).
  - Otherwise the result is labelled a *model discrepancy*: V_app is still reported, but not called a measurement.

**Comparators.**
- *Stick model*: powder signal with fitted D_∥ and v_i.
- *Copy at matched b*: the null predictor of no timing dependence. It predicts one protocol from the other at equal b by PCHIP, with Δ ignored.
- *Neuropil surrogate*: the pilot's surrogate from `analysis/neuropil_waveform_pilot`, used read-only.
- **Prediction error:** fit on protocol X and predict protocol Y. Report RMS/σ_m for each comparator.

**Minimum shared-fit loss.** For each cell, the minimum over bank members of L_CDMD + L_C2 with **one** parameter set, compared with the sum of the separate minima. The difference ΔL_shared measures how incompatible the two timings are under the Voronoi model.

## 5. Endpoints and preregistered decision rules

**Notation.**
- r = ln(V_app / V_ref).
- Equivalence margin: **[0.8, 1.25]**, i.e. |r| ≤ ln 1.25 = 0.223.
- The numerical-error budget for a conclusive call is SE_num ≤ 0.045 (one fifth of the margin). SE_num combines SE_MC with the G9 convergence bias.
- If SE_num exceeds 0.045, the endpoint is *inconclusive (numerical)*, whatever the point estimate.
- Each endpoint is reported both noise-free (with SE_num) and with the scanner-noise spread.
- A call uses the 90% interval from SE_num: the two one-sided tests (TOST) at 5% each.

**Primary.** Condition: D = 3, v_i = 0.80, fixed amplitude, CDMD protocol. C2 is co-primary for Q4 only.

| Id | Quantity | Outcome categories |
|---|---|---|
| **E1 accuracy (Q1)** | r_cell = ln(V_app/V_cell) for each connected cell. The fitter's own noise-free shrinkage (≈ 0.08 in ln V, A0) is reported next to it, and E6 re-expresses r_cell relative to `sph_match` | *Accurate*: 90% CI inside ±0.223. *Inaccurate*: CI outside. *Inconclusive*: otherwise |
| **E2 ℓ-slope (Q1/Q2)** | β = slope of ln V_app on ln V_cell across thick ℓ = 10–160, by least squares with the SE_MC jackknife | *Tracks whole cell*: 90% CI ⊂ [0.8, 1.2]. *Insensitive to process volume*: CI ⊂ [−0.2, 0.2]. *Partial*: CI ⊂ (0.2, 0.8). *Inconclusive*: CI crosses a boundary. Secondary, **descriptive only**: the same slope over ℓ ≤ 40 (inside the diffusion length sqrt(6·D·57 ms) ≈ 32 µm). With 3 points its SE (≈ 0.15 at SE_num 0.045) cannot meet the margin (audit m6, AMENDMENTS A10) |
| **E3 connectivity (Q2)** | ln(V_app,connected / V_app,capped) for thick ℓ40 and `rad_thin` | *Connectivity-blind*: CI inside ±0.223, so V_app reflects local confinement. *Connectivity-sensitive*: CI excludes ±0.223 |
| **E4 shape at matched volume (Q2)** | max − min of ln V_app across the five matched-volume cells | *Volume-determined*: range + 2·SE_num ≤ 0.223. *Shape-dependent*: range − 2·SE_num > 0.223 |
| **E5 soma vs cell (Q2)** | ln(V_app / V_soma) and r_cell for `small_soma` vs `rad_thick_l40` | Reported with the same equivalence rule. A cell "reports its soma" if \|ln(V_app/V_soma)\| ≤ 0.223 and \|r_cell\| > 0.223 |
| **E6 compact recovery (precondition)** | r for the five spheres and `caps_iso` | Spheres must be *accurate* (E1 rule) at D = 3. Otherwise E1–E5 are labelled *conditional on fitter bias*, and they are re-expressed relative to `sph_match` |
| **E7 apparent exchange (Q3)** | Fitted k_io with the posterior median and 95% CrI; profile ΔL(k = 0) = L_min,k=0 − L_min; posterior mass at k = 0 | *Spurious exchange*: ΔL(k = 0) > 3.84 **and** the 95% CrI excludes 0. *Supported at zero*: ΔL ≤ 3.84. Junction transfer rates (soma↔process) are tabulated next to it, never as k_io |
| **E8 timing agreement (Q4)** | ln(V_app,CDMD / V_app,C2); the crossed pairs decompose it into δ and Δ effects | *Agree*: CI inside ±0.223. *Disagree*: CI excludes. Reported per cell. ΔL_shared is also reported |
| **E9 positive control** | k_fit vs k_phys and k_Eq5 at each k_true | Descriptive. The fitter must give k_fit(60) > k_fit(0) by more than 2 SE, or the exchange sensitivity is labelled *not demonstrated* |

**Mixed and null outcomes.** These are expected and are reported as they are.
- Example: E2 *partial* + E3 *connectivity-blind* + E8 *agree* means the protocols agree on a number that is neither the whole cell nor the soma.

**Multiplicity.** There are 9 endpoint families, each with a stated primary contrast. Secondary conditions and protocols are reported as robustness, not as extra chances to pass.

**Numerical error versus effect size.** Each endpoint table lists, side by side:
- SE_MC
- the G9 bias
- the effect size
- the margin

## 6. Monte Carlo design, seeds and stopping

**Size of a run.**
- A production run has 16 independent batches × 65,536 walkers.
- The time step is ts = 1 µs (57,000 steps). Convergence runs use 0.5 and 0.25 µs.
- Expected SE of S_powder is ≈ 5e-4 ≈ 0.05·σ_m.

**Uncertainty.** All uncertainties come from batch-to-batch spread (t with 15 df). Batches never share seeds.

**Seeds.**
- run_seed = int(sha256("ccv-v1:" + run_id)[:16], 16) & (2⁶³ − 1).
- The per-walker stream is xoshiro256**, seeded via splitmix64(run_seed, batch, walker).
- The A and B geometries of a locality pair share one run and one seed. That sharing is the coupling.
- Matched comparisons, such as connected vs capped, carry a `pair_id` for analysis. They use independent seeds.

**Stopping.**
- Production is a single fixed-size pass.
- The only permitted resize: after the pilot and **before** production, the walkers per batch may be scaled. The goal is batch SE ≤ σ_m/20 at the nine shells, estimated from the pilot's per-batch variance. The change is recorded in `AMENDMENTS.md` and in the manifest version.
- Production results are never used to decide on more sampling.
- Failed tasks are rerun with identical seeds. Rerun shards must be bitwise reproducible: the same seeds give the same arrays on the same device type.

## 7. Recorded geometric descriptors (per morphology, in shard `meta`)

**Volumes and areas:** V_cell, SE, V_soma, V_proc, f_p, A (excluding internal junction surfaces), A/V, V/A.

**Process and arbor geometry:** process radius r_p, ℓ_p, total process length, number of primaries, branch points, maximum extent from the origin, and radius of gyration (from the 65,536 uniform starting points of batch 0; `info.descriptors`).

**Diffusion-length ratios:** ℓ_p²/(6·D·t) for t = Δ+δ of each pair, and R_s²/(D·δ).

**Junctions and compartments:** count of overlapping primitive pairs, minimum gap, number of compartments (for twins), and per-compartment volumes. The junction cross-section is not stored; Stage 2 derives it from r_p, n_p and d0 (AMENDMENTS A11).

**Ownership hashes:** sha256 of `prims`.

## 8. Runs (manifest v1; built by `manifest/build_manifest.py`)

| Group | Runs | Notes |
|---|---|---|
| voxel | 16 morphologies × D ∈ {3, 2} | §2.2 |
| locality_pair | 2 variants × 6 d_enc × D ∈ {3, 2} | both geometries in one run |
| convergence | {thick ℓ40, `rad_thin`} × ts ∈ {0.5, 0.25} µs, D = 3 | the ts = 1 run is the voxel run |
| lattice | k_true ∈ {0, 10, 30, 60} s⁻¹, D = 3 | explicit ECS |
| preflight / pilot | separate manifests | never merged with production |

**Budget and sizing.** The sizing rule and the budget are in `sol/SOL_RUNBOOK.md` §Budget. The pilot measures steps/s for each kind of run, and production tasks are packed to ≤ 60 min each at the measured rate, with a ×2 safety factor.
