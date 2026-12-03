# Frozen specification of the published analysis (Step 0f)

What the ISMRM abstract "A second diffusion time narrows exchange, cell density, and volume posteriors…" actually
computed, recorded 2026-11-02 from the code and data in this repository. Every line is tagged **[code]** (read in the
code), **[data]** (checked against data or library files), **[computed]** (computed in `s0_spec.py`,
`outputs/s0_spec.json`) or **[assumed]**. Nothing here was taken from the blind report.

## Library

| Item | Value | Tag |
|---|---|---|
| Fitted library | `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz`: 74,664 cellular entries + 1 free-water atom (not used: no free water). 74,613 pass the candidate filter (51 interpolated entries fall outside 0.40–0.99 by realised v_i) | [data] |
| Parent | `madi_cdmd_d8_D19-49.npz` (18,819 cellular entries), itself extracted from `madi_dense_universal_remediated.npz` (15.2 GB, 1,245 (δ, Δ) pairs × 25 b) by `scripts/prepare_protocol_library.py` | [data] |
| Coordinates | ρ: 64 log-spaced nodes 1×10⁴–1×10⁷ cells/µL; V: 64 log-spaced nodes 0.01–200 pL; k_io: 0–30 s⁻¹ step 1, 35–130 step 5 (51 nodes). Fine library: 127 log nodes in each of ρ and V (k_io unchanged) | [data] |
| Support | 0.40 ≤ v_i ≤ 0.99 with v_i = 10⁻⁶·ρ[cells/µL]·V[pL], applied to the **realised** (measured-geometry) v_i of each entry. Realised ρ, V differ from nominal by −0.04% / +0.03% (median). The implicit V range is 0.04–99 pL; the 0.01 and 200 pL grid ends are never reached | [code], [data] |
| Units | `vis` = 10⁻⁶ρV to 4×10⁻¹⁶ relative; the 10⁻⁶ is applied once, in the stored array; the filter reads that array (`LibraryEntry.realised_vi`) | [code], [computed] |
| k_io label | MADI I Eq. 5: k_io = ⟨A/V⟩·P_W, P_W = p_p√(D₀/6t_s), ⟨A/V⟩ = untrimmed arithmetic ensemble mean from a 5×10⁶-cell geometry reference (`data/geometry_reference_si_kappa_0p9.npz`, κ = 0.9). The label is analytic, **not** a measured residence rate; the build metadata states residence times were deliberately not measured ("SI §S.IV states k_io ≠ 1/⟨τ_i⟩") | [data] |
| Geometry self-similarity | ⟨A/V⟩·V^(1/3) is a function of v_i alone to 0.14% (median within-bin CV, max 0.22%) and is 1.31–1.46× the sphere value | [computed] |
| Physics | Contracted shifted-Voronoi cells, D₀ = 3 µm²/ms inside and outside, finite-pulse phase (`finite_lobe`), T_max 128 ms, time step t_s = 1 µs, boundary mode `si_fatal_escape`, domain sizing SI Eq. S8 | [data] |
| Walkers | 40 ensembles × 50,000 walkers per entry = 2×10⁶ walkers, 6×10⁶ axis-walks (3 axes). Not 1.2×10⁷ | [data] |
| Seeds | build seed 20260803; geometry seed (20260803 + 97003·e) mod 2³¹, walk seed (20260803 + 104729·e) mod 2³¹ for ensemble e; common random numbers shared across (ρ, V, k_io) | [data] |
| Monte Carlo SE | √(between-ensemble variance/40): median 3.1×10⁻⁴ (0.028 σ_m) at every b and both Δ; 99th pct ≤ 6.9×10⁻⁴; max 1.06×10⁻³ (Δ49, b 1500) | [computed] |

## Waveforms and b-values

| Item | Value | Tag |
|---|---|---|
| Library waveform | Monopolar PGSE, rectangular lobes, b = (γGδ)²(Δ − δ/3), γ = 2.675222×10⁸ rad s⁻¹ T⁻¹ (`madi/signal.py`) | [code] |
| Protocol pairs | (δ, Δ) = (8, 19) ms = universal pair 382 and (8, 49) ms = pair 412: two separately simulated waveforms, no reuse across Δ | [data] |
| Acquisition | δ = 8 ms, Δ = 19 / 49 ms (BIDS JSON and per-volume `.delta`: 384 Δ19 volumes, 416 Δ49, 50 b0), TE 77 ms for both, TR 3.8 s, 3 T Connectom, G_max 300 mT/m | [data] |
| Acquired shells (b s/mm², directions) | Δ19: 50 (32), 350 (32), 800 (32), 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64). Δ49: 200 (32), 950 (32), 2300 (32), 4250 (64), 6750 (64), 9850 (64), 13 500 (64), 17 800 (64) | [data] |
| Fitted shells (nine) | Δ19: **1500, 2400, 3450, 4750, 6000**; Δ49: **2300, 4250, 6750, 9850**. Shells used by no three-shell protocol: 1500, 3450 (Δ19) and 9850 (Δ49) | [data] |
| Gradient amplitude (formula above) | Δ19: 142, 179, 215, 252, 283 mT/m; Δ49: 104, 142, 178, 216 mT/m (excluded 13 500 / 17 800: 252 / 290 mT/m) | [computed] |
| b-interpolation | Only b = 0, 1500, 6000 are simulated columns; 2300, 2400, 3450, 4250, 4750, 6750, 9850 are PCHIP in log S along b from the 500-spaced grid. LOO at a 1000 gap: p99 error 0.16 σ_m at b 2000 (Δ19), ≤ 0.06 σ_m for b ≥ 2500. 2300 and 2400 lie below the validated window | [data] |
| ρ/V interpolation (fine library) | Per-k_io Clough–Tocher C1 cubic of log S in (log V, log(1 − v_i)); thin-plate RBF for 1,173 entries outside the hull. LOO at **twice** the production spacing, GM box: median 0.068 σ_m, 95th 0.55, 99th 4.6, 2.9% > 1 σ_m. Not measured at the production spacing (expected ~4× smaller, not verified) | [data] |

## Prior, likelihood, posterior

| Item | Value | Tag |
|---|---|---|
| Prior measure | Per-entry midpoint quadrature weight ρ·V·Δlnρ·ΔlnV·Δk (endpoint cells half-width), i.e. uniform in physical (k_io, ρ, V) on the support; nodes are kept or dropped whole at the v_i band edge | [code] |
| Prior moments (implemented, fine library) | k_io mean 65.0, CV 57.80%; ρ mean 1.443×10⁶/µL, CV 156.96%; V mean 10.10 pL, CV 163.57%; v_i mean 0.695, CV 24.48%. Coarse library: 57.80 / 157.23 / 163.48 / 24.49% | [computed] |
| Continuous reference | Uniform on the same support: ρ 156.87%, V 163.36%, v_i 24.51%, mean 0.695 (V bound implicit, 0.04–99 pL). With an explicit V ≤ 92 pL bound: 156.80 / 162.90 / 24.50% (the blind report's numbers) | [computed] |
| Counting measure (for contrast) | k_io mean 41.5, CV 92%; v_i mean 0.65. The fit does **not** use it | [computed] |
| Code-path check | Production `bayes_fit` with σ_m = 10³ on 20 real voxels returns k_io 65.0 ± 37.6, ρ 1.443×10⁶ ± 2.27×10⁶, V 10.10 ± 16.5: the prior | [computed] |
| Likelihood | Gaussian, i.i.d. across shells, fixed σ_m = 0.010934 for every shell, protocol, region and subject; residual on linear normalised signal; S0 fixed to the mean of all 50 b0 volumes (TE identical across Δ, so one b0 normalises both) | [code] |
| σ_m origin | sub-001 part-real median tissue MAP residual of the nine-shell fit, √(RSS/6) (`cdmd_delta_comparison/outputs/sigma_m_decision.json`) | [data] |
| Posterior | Exact enumeration over all candidate entries, log-weights stabilised by row max; summaries are posterior mean and SD per voxel; derived v_i = posterior mean of ρV | [code] |
| Reproduction | Recomputed posterior means equal the stored abstract fits to ≤ 2×10⁻¹⁵ relative (sub-001, three protocols) | [computed] |
| Stored artefacts | `analysis/cdmd_cohort/finegrid/fits/*.npz`: per-voxel mean and SD of k_io, ρ, V, v_i and n_eff only. **Joint posterior weights were not stored**; they are recomputed exactly from library + data (above) | [data] |

## Data, protocols, masks

| Item | Value | Tag |
|---|---|---|
| Subjects | sub-001..014 ses-01 part-real (real channel after background-phase removal); rescans sub-001..007 ses-02 | [data] |
| Shell averaging | Arithmetic mean over directions per (Δ, b) (`scripts/prepare_cdmd_inputs.py`), divided by the all-b0 mean | [code] |
| Protocols | A1 Δ19 {2400, 4750, 6000}; A6 Δ19 all five; A2 Δ49 {2300, 4250, 6750}; A7 Δ49 all four; A3 mixed {Δ19 2400, 6000; Δ49 4250}; A4 mixed {Δ49 2300, 6750; Δ19 4750}; A8 all nine | [code] |
| Volumes per three-shell protocol | A1 192, A2 160 (2300 has 32 directions), A3 192, A4 160 — equal shell count is not equal volume count | [data] |
| Inclusion mask | brain mask ∧ b0 > 0 ∧ ADC(b 0–1500, Δ19) ≤ 1.5 µm²/ms; regions from FreeSurfer aparc+aseg in DWI space | [code] |
| Abstract aggregation | per subject × region median of voxel values, then median over 14 subjects; ranges are over the five GM regions | [code] |
| Gradient-nonlinearity fields | Not shipped in the CDMD release (no grad_dev or coefficient file in the figshare zips); images were nonlinearity-corrected by the authors, b-values are nominal | [data] |
