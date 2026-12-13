# Stage 2 — One-Shot Evolution and Out-of-Box Mutation (`Custom_MADI`)

## 1. Hybrid Synthesis

**Parents Combined:** Sloppy-manifold attractor mechanism and evidentiary chain from **Opus Thesis 3** (*"The Repeatability Trap"*, `opus_theses.md`) fused with the between-person rank-inversion framing and anomaly from **Astra Thesis 2** (*"When an acquisition reverses the order of people"*, `astra_theses.md`).

1. **Working Title & One-Sentence Core Claim**
   *Repeatable Rank Inversion: How Misspecified Projection onto Bounded Sloppy Manifolds Maximizes Precision While Reversing Human Ordering.*
   **Core Claim:** Projecting misspecified signals onto a prior-bounded, sloppy forward manifold pins estimates to deterministic ridge-boundary attractors—shrinking within-person retest variance below posterior uncertainty while inverting between-person physiological rankings across protocols.

2. **Field Assumption Challenged or Reframed**
   Overturns `Consensus #5` that low scan–rescan wCV, high ICC, and tight CRLBs guarantee valid subject ordering: uninformative prior shrinkage explains zero variance (`r ≈ 0`), whereas *oblique out-of-manifold projection* generates highly repeatable anti-truth (`r < 0`).

3. **Evidentiary Chain**
   Astra Thesis 2 spotted a stark clinical paradox—short-time `A1` has the lowest retest wCV in `36/36` cells (`p ≈ 0.0003`; `T-23`, `F-04`, `A-08`) yet *inverts* subject-level cortical efflux rankings against nine-shell `A8` (`r = -0.92`; `A-10`) and loses `93%` of GM–WM contrast (`T-24`)—but misblamed unidentifiable packing (`v_i`), which is actually stiff (`2.95°` from constant `v_i = ρV`; `T-13`, `F-02`). Opus Thesis 3 provides the true mechanism. At single `Δ`, `0/3,820` arms achieve finite debiased minimax CRLB (`T-11`, `T-12`, `F-01`, `A-27`), leaving `1.15–2.00`-decade `(ρ, V)` ridges (`T-16`, `F-03`, `A-28`) where smaller closed `V` forces stronger restriction recoil (`F-10`) and higher compensating `k_io` (`T-19`, `F-09`). Because every human arm is rejected at thermal noise (`χ²_min = 23.6`; `T-18`, `A-01`, `A-03`, `A-04`), each subject's out-of-manifold residual vector projects obliquely onto prior/grid boundaries—compressing retest-to-posterior variance ratios to `0.005–0.20` (`F-04`, `A-08`) while sliding `k_io` backward across individuals (`A-10`). Identical boundary pinning drives `φ_soma` `ICC = 0.924–0.957` with `-0.083` histology correlation (`T-31`, `T-32`, `F-24`, `A-39`), traps `79.9%` of glioma blow-ups on one node at `1/40`th CRLB width (`T-47`, `F-29`, `A-29`), and makes CRLB-halving waveforms (`104% → 49%`) worsen RMSE and coverage (`70.4%`; `T-38`, `F-22`, `A-38`). Conditioning on `(ρ, V)` halts the ridge slide, matching `k_io` within `0.5–2%` (`T-19`, `F-09`).

4. **Why Anyone Outside This Niche Cares**
   Provides a model-agnostic warning diagnostic (`Var_retest / Var_posterior ≪ 1` alongside global fit rejection) for QIBA imaging biomarkers, pharmacometrics, and simulation-based inference: under misspecification, optimizing repeatability or CRLBs selects for rank-inverting attractors.

5. **Single Weakest Link**
   `A-10` (`n = 14`) awaits re-audit on the refined `_rhoV2x` grid (`T-05`, `A-37`) with independent-seed Fisher replicates (`A-30`) and regional noise calibration (`A-02`); if independent geometry anchoring fails to restore positive subject rank correlation on held-out rescans, the mechanism fails.

---

## 2. Out-of-Box Mutation

**Hidden Shared Assumption:** Nearly all nine Stage 1 theses still assume **microscopic morphological recoverability**: that macroscopic gray-matter PGSE signals retain cell-topology information beyond a coarse-grained effective medium, so anomalies require better micro-geometries (arbors, throats, `T_2`-weighted compartments, local-time flux) or better conditioning to invert cellular primitives (`V`, `ρ`, `φ_soma`, `k_io`). **Inversion:** Discard inverse cytometry—diffusive mixing across neuropil physically *erases* 3D cellular topology into a low-dimensional dynamical universality class where adding anatomical realism hurts generalization.

1. **Working Title & One-Sentence Core Claim**
   *Morphological Erasure by Diffusive Coarse-Graining: Why Realistic 3D Cellular Libraries Lose Out-of-Sample to Effective Media and Signal Invariants.*
   **Core Claim:** Across `13–55 ms` diffusion times (`15–30 µm` mixing horizon), Brownian coarse-graining collapses distinct 3D neuropil topologies onto a ~3-mode effective manifold, causing realistic cellular banks to fail AIC parsimony, lose cross-scanner prediction to minimal stick dynamics and shell copying, and carry zero histological soma signal.

2. **Field Assumption Challenged or Reframed**
   Challenges `Consensus #1` and `#3` inversely to digital-twin studies: closed-cell models fail not from insufficient anatomical realism, but because macroscopic PGSE operates past a renormalization horizon where sub-voxel 3D morphology is non-identifiable in principle.

3. **Evidentiary Chain**
   First, *many-to-one collapse*: within the `15–30 µm` locality horizon (`T-46`), five incompatible architectures—soma-free sticks (`T-34`, `F-17`), `1,024` 3D neuropil phantoms (`T-35`, `F-18`), stick+ball (`F-19`), zero-exchange NEXI (`F-11`), and six-process neurons (`T-43`, `F-20`)—yield identical PGSE projections (`V_C2 / V_CDMD ≈ 0.53–0.58`; zero-permeability `k_io = 8–90 s⁻¹`), while `20` PCs span `18,820` Voronoi entries across `δ` (`T-10`, `F-28`). Second, *3D realism loses out-of-sample in vivo*: a `524,288`-candidate 3D neuropil bank (`T-40`) passes a `+4` AIC penalty in only `3.4%` of C2 voxels (`F-23`). From `CDMD → C2`, minimal effective models (`SMEX` out-of-sample `χ² = 5.6`, joint `3.3`; `1 cell + 12.5% stick` joint `5.6`) beat Voronoi (`50.4`; transfer excess `99.1` GM / `414.9` WM) and beat 3D neuropil on all `7` paired tests (`T-28`, `F-15`, `F-23`, `A-12`). Even zero-model shell copying (`2.60 / 2.60`) beats neuropil (`4.42 / 4.26`) and Voronoi (`45.97 / 22.29`; `T-41`, `F-16`) because matched short-`Δ` signals coincide (`0.905–1.005`; `A-17`). Third, *histological null*: cortical `φ_soma` correlates at `ρ = -0.083` with 9-ROI histology despite `ICC = 0.924–0.957`, while constant-`φ_soma` shared noise produces `r = 0.604` (`T-31`, `T-32`, `F-24`, `A-39`). Meanwhile, model-free coarse-grained invariants—`S49/S19 = 0.903` (GM) vs `0.994` (WM) and negative three-shell convexity (`14/14` scans, `7/7` rescans; `T-27`, `F-08`)—replicate cleanly.

4. **Why Anyone Outside This Niche Cares**
   Demonstrates information-geometric renormalization (`Quinn et al., 2023`) in inverse imaging: when diffusive mixing spans the microstructural correlation scale, 3D digital-twin libraries overfit noise, whereas renormalization-stiff cumulant invariants generalize across instruments.

5. **Single Weakest Link**
   Human transfer tests use PGSE-only data across unpaired CDMD/C2 subjects and TEs (`7` pairs, `93/379` cortical voxels; `T-28`, `T-41`, `A-05`, `A-18`); if `≥300 mT/m` spherical/free-waveform encodings break this equivalence class and predict human histology (`T-31`) out-of-sample, erasure is PGSE-limited.

---

## 3. Dead-End Log

*(Note: The third Stage 1 file on disk is `gemini_theses.md` [Carbon].)*

- **Gemini/Carbon Thesis 2 — Kill via (a) & (c):** Duplicates the `F-10`/`A-19` zero-flux recoil cluster while grafting on `1 µs` cleft bias (`T-07`), `t_s^{-1/2}` junction non-convergence (`A-32`), and the `1.382` flux prefactor (`A-23`)—a disguised simulator bug audit violating `taboo_list.md` (#1, #4).
- **Gemini/Carbon Thesis 3 — Kill via (c) & (a):** Direct duplicate of **Opus Thesis 3** (`F-04`, `A-08`, `A-10`, `F-24`, `A-38`), diluted by bundling uncalibrated grid/fitter defects (`A-36`, `A-37`).
- **Opus Thesis 1 — Kill via (b):** Its `k_app · V_app^{2/3} ≈ const · D_0` law fails ledger controls: fixed-amplitude, noise-corrected C2/CDMD `k_io` ratios drop to `0.93–1.20` against `1.59` predicted (`A-11`), WAND reverses `V` ratio to `~4` (`A-15`), and capping junctions shifts signals `9.7σ_m` while `V_app` moves only `3–6%` (`T-45`, `A-21`).
- **Opus Thesis 2 — Kill via (b):** Attributes the 2× CDMD–C2 `V` shift to `T_2` reweighting with zero multi-TE data (`Q1`) across unpaired subjects (`A-18`), ignoring that `T_2`-free stick and neuropil simulations *already* produce `0.53–0.58` `V` ratios purely from geometry and timing (`F-17`, `F-18`).
- **Astra Thesis 1 & Gemini/Carbon Thesis 1 — Kill via (b) & (c):** Duplicate arbor-elongation pitches (`T-43`, `F-20`) resting on `[Failed/Broken]` timestep convergence (`T-42`, `A-32`) and failed sphere positive controls (`A-22`, `A-31`). Gemini T1 further over-reaches onto unpaired human `V` shifts despite WAND's 4× reversal (`A-15`).
- **Astra Thesis 2 (standalone) — Kill via (b):** Its `r = -0.92` anomaly (`A-10`) is salvaged in Section 1, but blaming packing (`v_i`) contradicts `F-02`/`A-28`: `v_i = ρV` is stiff (`2.95°`), whereas `log ρ` binds.
- **Astra Thesis 3 — Kill via (b) & (c):** Redundant with the `F-10`/`A-19` recoil cluster, and no impermeable substrate matches the joint multi-shell human signal within uncertainty.
