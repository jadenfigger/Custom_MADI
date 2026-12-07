# Unified Master Synthesis, Evidence Audit, and Publication Plan

- **Date:** 2026-12-05 (UTC 2026-12-06)
- **Classification:** CURRENT (Authoritative Unified Synthesis — Integrates `docs/critical_review_and_synthesis_2026-12-05.md` and `docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md`, both retained unchanged per the `docs/INDEX.md` provenance rule)
- **Scope:** Full-repository scientific, mathematical, and statistical synthesis across `madi/`, `docs/fisher_phases/`, `analysis/cdmd_cohort/`, `analysis/two_delta_hypotheses/`, `analysis/post_abstract_strategy/`, `analysis/priority1_audits/`, and `analysis/neuropil_waveform_pilot/` (including `outputs/realdata/c2_and_joint18/` and Astra 6.2's independent recalculations).

---

## 1. The Unified Core Question & Four-Tier Epistemic Framework

### 1.1 Testing MADI II's Whole-Cell Integration Hypothesis
In [MADI I](https://doi.org/10.1002/nbm.4781) and [MADI II, pp. 14–15](https://doi.org/10.1002/nbm.4782), Springer and colleagues modeled brain parenchyma as a contracted 3D Poisson–Voronoi tessellation of compact permeable polyhedra ($D_0 = 3.0\,\mu\text{m}^2/\text{ms}$) parameterized by cell density $\rho$, mean cell volume $V$, and efflux rate constant $k_{io}$. Rather than overlooking dendrites, MADI II explicitly hypothesized that closed Voronoi cells may **effectively integrate soma and process volumes** into a whole-cell volume $V$ and whole-cell metabolic water efflux $k_{io}V$.

The physical challenge to that **whole-cell integration hypothesis** rests on a separation of length scales:
- A compact polyhedron couples volume $V$, surface-to-volume ratio $A/V \propto V^{-1/3}$, and interior exploration time $\tau_R \propto V^{2/3}/D_0$ into a single geometric scale.
- In a branched neuron or astrocyte, water inside a thin process ($r_n \approx 0.5\,\mu\text{m}$) hits the transverse membrane in $\sim 0.1\,\text{ms}$ while diffusing axially over $\sqrt{2 D_i t} \approx 11\,\mu\text{m}$ in $t = 30\,\text{ms}$ ($D_i \approx 2\,\mu\text{m}^2/\text{ms}$). Extending a long arbor doubles total cellular volume $V$ with almost zero change in local $A/V$ or local trajectories far from branch tips.

**Core Question for Paper 1:** *When multi-diffusion-time ($\Delta$) PGSE breaks the single-$\Delta$ degeneracy of a closed-cell Monte Carlo library, do the resulting precise $(\rho, V, k_{io})$ estimates measure acquisition-invariant whole-cell properties, or do unmodeled open processes force the fit onto acquisition-dependent effective scales and geometry-induced apparent exchange?*

### 1.2 Four Distinct Evidentiary Tests (Never Conflated)

| Tier | Test | Question Answered | What Passing Does *Not* Establish |
|---|---|---|---|
| **1** | **Within-model precision** | Do alternative $(\rho, V, k_{io})$ values in the assumed library fit nearly as well? | Global truth of the library or calibration under model discrepancy |
| **2** | **Test–retest repeatability** | Does a repeat scan through the same pipeline return similar numbers? | Likelihood identifiability (a flat likelihood + informative prior is highly repeatable) |
| **3** | **Cross-timing prediction** | Do frozen parameter/posterior estimates predict held-out $(\delta, \Delta)$ windows? | Unique recovery of true physical sizes (two windows can agree on a biased size, or average over broad posteriors) |
| **4** | **Accuracy & specificity** | Does an estimate track the intended physical property when competing tissue properties vary? | Clinical/in-vivo specificity beyond the physics included in the test substrate |

---

## 2. Verified Repository Evidence Ledger (Reconciled Across Both Audits)

### 2.1 Forward Engine, Priors & Amplitude Calibration (`madi/`)
- **Remediated v5 Voronoi Substrate (`madi/ensemble.py`, `madi/walker_gpu.py`, `madi/signal.py`, `docs/deviations_from_paper.md`):**
  - Contracted 3D Poisson–Voronoi polyhedra via SI Eq. S7a with per-cell planar cleft cap $\alpha_i = \min(\alpha^*, 0.45\,d_{\text{nn},i})$ ($\kappa = 0.90$); exact all-facet SI Eq. S2 classifier with bit-identical two-tier proof cache (`exact_cached`, $5.39\text{–}10.37\times$ A100 speedup); $1\,\mu\text{s}$ steps at $D_0 = 3.0\,\mu\text{m}^2/\text{ms}$; symmetric membrane crossing $p_{io} = p_{oi} = p_p$ calibrated via MADI I Eq. 5 and the untrimmed $5\times 10^6$-cell SI reference table (`data/geometry_reference_si_kappa_0p9.npz`); exact rectangular finite-pulse moments $dM(\delta,\Delta) = Y(\delta)+Y(\Delta)-Y(\Delta+\delta)$ over $6\times 10^6$ axis-walks/entry (`madi_dense_universal_remediated.npz`: $18,819$ cellular entries $+ 1$ free-water atom $\times 31,125$ columns).
  - **Numerical step-size boundary (`P1.3`, `verified_p1_metrics.json`):** At moderate cortical packing ($v_i = 0.92, V = 0.8\,\text{pL}$), $t_s = 1.0\,\mu\text{s}$ agrees with $0.25\,\mu\text{s}$ within $<1.0\,\sigma_m$; in extreme tight clefts ($v_i = 0.96, V = 0.4\,\text{pL}, k_{io} = 25\,\text{s}^{-1}$), $t_s = 1.0\,\mu\text{s}$ produces a $+0.0408$ ($3.73\,\sigma_m$, $7.39\,\sigma_{\text{th}}$) positive bias (cut $3\times$ at $0.5\,\mu\text{s}$). Posterior mass landing in $v_i \ge 0.95, V \le 0.4\,\text{pL}$ should be flagged in tight-packing C2 fits.
- **Grid & Quadrature Prior (`madi/library.py:120-180`):**
  - Both canonical ($64\times 64$) and `_rhoV2x` ($127\times 127$ Clough–Tocher/RBF $2\times$ log-grid refinement, $74,613$ entries in $0.40 \le v_i \le 0.99$; 50-point off-grid GPU MC median $|\Delta S| = 0.091\text{–}0.092\,\sigma_m$, `P1.3`) use midpoint weights `rho * V * dlogrho * dlogV * dkio` ($\propto \rho V$), implementing a **uniform prior in physical $(\rho, V, k_{io})$**.
- **Nuisance Amplitude & Noise (`madi/fitters.py`, `option1_bretthorst_posterior_feasibility.md`):**
  - Candidate-independent `s0_ref` normalization eliminates the legacy `fit_s0` $1/\hat{S}_{0,i}^2$ variance-inflation bug. Volume-weighted $b_0$-anchored Bretthorst Student-$t$ marginalization (`B2`, $L_i \propto (\tilde{\mathbf{s}}_i\cdot\tilde{\mathbf{s}}_i)^{-1/2}\tilde{Q}_i^{-(N-m)/2}$) achieves $0.88\text{–}0.93$ empirical 90% CI coverage on synthetic `A8` truths. Note: `B2` weights shells by direction count $\omega_c$, whereas archival transfer tables report unweighted residual sums divided by $\sigma_m^2$ ($\sigma_m = 0.010934 \approx 2.2\times$ shell-mean thermal noise), so $\chi^2_{\sigma_m}$ is a common yardstick rather than a calibrated $p$-value statistic.

### 2.2 Model-Free Human Diffusion-Time Contrast on CDMD ($N = 14$ Full Anatomical Regions)
- **Interpolated Long/Short Ratio (`MADI_paper_proposal_and_evidence_audit_2026-12-05.md` §2):** Across the 14 saved CDMD `ses-01` `part-real` full FreeSurfer anatomical region means (`P1.1` `sub-*_roi_a8_fullmeans.npz`), the median cortical GM ratio $S_{49}(4250)/S_{19}(4250)$ is **$0.888$** (log-linear interpolation of $S_{19}$) and **$0.903$** (log-PCHIP interpolation), with **14/14 participants $< 1.0$** (vs. cerebral WM medians **$0.984$** and **$0.994$**). Earlier single-curve figures (`0.866` CDMD, `0.806` C2 in `derived_timing_ratios.csv`) came from single illustrative selections rather than cohort medians.
- **Interpolation-Free Three-Shell Convexity Contrast:** For any time-independent positive mixture of Gaussian attenuations $\sum_j w_j e^{-b D_j}$ (including ideal non-exchanging straight sticks averaged over identical directions), convexity of $S(b)$ requires:
  $$C = S_{49}(4250) - 1.4\,S_{19}(4750) + 0.4\,S_{19}(6000) \ge 0$$
  - On CDMD full anatomical ROI means: cortical GM median $C = \mathbf{-0.00421}$ (**14/14 participants $< 0$**; caudate $-0.00719$, putamen $-0.00655$, hippocampus $-0.00756$, all **14/14 $< 0$**; thalamus $-0.00239$, **11/14 $< 0$**), whereas cerebral WM median $C = \mathbf{+0.00263}$ (only $3/14 < 0$), with $C(\text{cortex}) < C(\text{WM})$ in **14/14 paired comparisons**.
  - **Scope & Fragility:** $C < 0$ refutes a single time-independent convex decay under matched baseline/gradient/direction conditions without requiring interpolation or model fitting, though shifting $S_{49}(4250)$ by $+5.37\%$ (range $1.63\text{–}8.62\%$) brings $C$ to zero. Crucially, **$C < 0$ does not by itself falsify Voronoi MADI** (which also predicts $C < 0$ at high $k_{io}$) or separate membrane transport from intraneuronal geometry—it establishes the empirical time-dependent signal signature that any candidate model must explain across windows.

### 2.3 Tier 1 & Tier 2: Single- vs. Two-$\Delta$ Precision, Repeatability Paradox & Springer Reconciliation
- **Constant-$v_i$ Sloppy Ridge (`fisher_phase{2,3}.md`, `two_delta_hypotheses/FINDINGS.md`):**
  - After profiling out $k_{io}$ from the MC-debiased Fisher matrix, the sloppy $(\ln\rho, \ln V)$ eigenvector aligns within **$2.95^\circ$** of $(1,-1)/\sqrt{2}$ (constant $v_i = 10^{-6}\rho V$). Zero single-$\Delta$ protocols achieve $>50\%$ positive-definite Fisher nodes.
  - Adding a second $\Delta$ on CDMD (`19 + 49 ms`) shrinks conditional profile sets ($\Delta\chi^2 \le 3.84$ at $\sigma_m$, within $0.40 \le v_i \le 0.99$) along $\ln(\rho/V)$ from **$1.15\text{–}2.00$ decades** (single-$\Delta$) to **$0.26\text{–}0.59$ decades** (3-shell mixed) and **$0.12\text{–}2.23$ [$0.12\text{–}0.23$] decades** (9-shell `A8`), surviving nuisance amplitude/scale tiers (`1.55×` arm-average, `1.28×` worst-pair width reduction at `T2`) and strengthening to `6–9×` under per-shell thermal noise.
- **Repeatability Without Identifiability & `P1.4` Springer Reconciliation (`verified_p1_metrics.json`):**
  - Single-$\Delta$ `A2_D49` achieves test–retest $\text{wCV} = 1.0\%$ on cortical $\rho$ despite a $96.4\%$ posterior relSD because uninformative posteriors remain anchored near the prior mean (vs. 9-shell `_rhoV2x` $\text{wCV} = 4.6\%$ $\rho$, $5.1\%$ $k_{io}$).
  - Forward signals match MADI I Fig. 4a (`median |ΔS| = 0.00236`). On 4-shell low-$b$ single-$\Delta$ `L2s_D49` ($28,000$ cortical voxels across 14 subjects), unweighted MAP reproduces Springer's bimodal cortical volume distribution ($49.99\%$ at $V \ge 3\,\text{pL}$, upper KDE mode $5.89\text{–}5.95\,\text{pL}$, $14/14$ subjects with $k_{io}(\text{GM}) < k_{io}(\text{WM})$), which collapses to $15.16\%$ under quadrature Bayes and **$0.04\%$ MAP / $0.15\%$ Bayes ($0/14$ inverted)** on 9-shell two-$\Delta$ `A8`.
- **Single-$\Delta$ Glioma Fast-Water Pathology (`fisher_phase4.md`):** On `Mayo_Glioma sub-125` ($\delta=20,\Delta=50\,\text{ms}$), $V > 20\,\text{pL}$ blow-ups ($20.3\%$ Bayes, $24.0\%$ MAP) reflect out-of-model fast/free water (median noise-floor GoF ratio $16.57\times$ vs. $0.34\times$), motivating `--include-free-water` and `KappaGatedReport` ($\kappa_j < 10$).

### 2.4 Tier 3: Cross-Window Falsification of Closed-Cell Voronoi MADI & Library Restriction Crossing
- **Restriction Crossing Property (Retained) vs. Linear Flux Subtraction (Retired):**
  - Holding $b$ and $\delta$ fixed while increasing $\Delta$ lowers $G^2 \propto 1/(\Delta - \delta/3)$, raising the signal of an equilibrated closed cell ($-\ln S_i \propto b R^4 / [D_0\delta(\Delta-\delta/3)]$).
  - Across the three cortical Voronoi geometries ($V = 0.815, 0.754, 0.697\,\text{pL}$) at $b = 4250\,\text{s/mm}^2$, $S_{49}/S_{19}$ at $k_{io}=0$ is **$2.014, 1.936, 1.861$**; reaching a flat ratio of $1.0$ requires $k_{io} = \mathbf{50.10, 39.55, 35.45\,\text{s}^{-1}}$, and reaching $0.90$ requires **$61.90, 49.39, 44.33\,\text{s}^{-1}$**—a constant **$80.0\text{–}80.9\%$** ratio of crossing rates. We report both crossings directly without decomposing human cortical exchange into linear "spurious + true" $\text{s}^{-1}$ parts.
- **Harmonized Anatomical-Mask Cross-Dataset Shift (`P1.1`, `verified_p1_metrics.json`):**
  - Comparing 14-subject CDMD (`d8_D19-49`, $\text{TE}=77\,\text{ms}$: cortical GM `_rhoV2x` Bayes $V = 0.764\text{–}0.766\,\text{pL}$, $k_{io} = 67.8\text{–}68.9\,\text{s}^{-1}$; WM $V = 0.519\,\text{pL}$, $k_{io} = 22.3\,\text{s}^{-1}$) against harmonized `C2 sub-01` (`d6_D13-30`, $\text{TE}=53\,\text{ms}$, non-circular T1w-to-$b_0$ registration, 42,655 cortical GM and 22,302 deep WM voxels):
    - `C2` cortical GM Bayes $V = \mathbf{0.395\,\text{pL}}$ ($k_{io} = 72.7\,\text{s}^{-1}$) fixed $S_0$; **$0.378\,\text{pL}$** ($k_{io} = 78.2\,\text{s}^{-1}$) bounded free $S_0$ ($\sim 0.50\text{–}0.52\times$ CDMD).
    - `C2` deep WM Bayes $V = \mathbf{0.290\,\text{pL}}$ ($k_{io} = 41.3\,\text{s}^{-1}$) fixed $S_0$ ($\sim 0.56\times$ CDMD, $\sim 1.85\times$ $k_{io}$).
    - Frozen 14-shell `CDMD → C2` posterior-predictive transfer excess $\chi^2 = \mathbf{99.11\,\sigma_m^2}$ (GM) and **$\mathbf{414.85\,\sigma_m^2}$** (WM).
  - **Completed Confound Controls:** Within-CDMD fixed-TE ($\text{TE}=77\,\text{ms}$) scaling $V_{49}/V_{19} = (46.33/16.33)^\beta$ already shows $\hat{\beta} = -0.4$ ($[-1.0, -0.2]$) in WM across 14 subjects (`P1.2`); simulated $\text{TE}=53$ vs. $77\,\text{ms}$ compartment-$T_2$/CSF reweighting (`alternative_substrate_comparison/run_te_arm.py`) cannot generate the $0.5\times$ volume shift; and Fieremans detailed-balance $D_i < D_e$ (`P1.3`) worsens 13-shell `Test C` GM $\chi^2$ monotonically ($15.26 \to 119.76$). Nonetheless, because CDMD and C2 differ in participants, scanner, $\delta$, and TE, human cross-dataset comparisons constrain explanations while digital phantoms provide the controlled causal proof.

### 2.5 Tier 4: Known-Truth Digital Substrates — Negative Controls & Invariance vs. Accuracy
- **Zero-Permeability Negative Controls (`neuropil_phantom_validation/tables/archetypes_summary.csv`, `alternative_substrate_comparison/REPORT.md`):**
  - On soma-free straight impermeable neurites (`smex_stick`, $v_i = 0.70, \phi_{\text{soma}} = 0, \kappa_m = 0$, zero somas/whole-cell volume), Voronoi MADI returns tight, acquisition-dependent posterior cell volumes (**$0.342 \pm 0.033\,\text{pL}$** on CDMD vs. **$0.193 \pm 0.020\,\text{pL}$** on C2; ratio **$0.577$**), nonzero efflux (**$15 \to 23\,\text{s}^{-1}$**; median $29 \to 50\,\text{s}^{-1}$ across 18 non-exchanging analytic SMEX tissues), and frozen transfer excess $\Delta\chi^2_{\text{tr}} = 80.4$.
  - Adding realistic 3D impermeable cortical somas (`cortical_GM_kappa0`, $\phi_{\text{soma}}=0.25, R_s=6\,\mu\text{m}, \kappa_m=0$) still yields $V_{\text{ratio}} = 0.730 / 0.675$, nonzero $k_{io} = 8 \to 16\,\text{s}^{-1}$, and $\Delta\chi^2_{\text{tr}} = 54.0$ ($+3.34\,\sigma_m$ short-$\Delta$ residual). Across the cortical Sobol subset ($n=96$, $\phi_{\text{soma}} \in [0.15, 0.35], v_i \in [0.60, 0.80]$), median $V_{\text{C2}}/V_{\text{CDMD}} = \mathbf{0.577}$ (`a_fixed`), **$0.555$** (`B2_shared`), **$0.533$** (`a_profiled`). Explicit 3D obstacle-packed ECS (`x3d` vs. `twin`, $n=16$) shifts $V_{\text{ratio}}$ by $-0.023$ and $k_{io}$ by $+5.0\,\text{s}^{-1}$.
- **Separating Cross-Window *Agreement* from *Size Accuracy* Across the 1,024-Point Sobol Space:**
  - Across 5%-wide $\phi_{\text{soma}}$ bins from $0.55$ to $0.80$, fixed-amplitude window agreement ($V_{\text{C2}}/V_{\text{CDMD}} \in [0.80, 1.20]$) rises continuously ($44\%, 69\%, 57\%, 69\%, 78\%$), reaching **$142/205$ ($69.3\%$)** for $\phi_{\text{soma}} \ge 0.80$ (median ratio $1.082$, $\Delta\chi^2_{\text{tr}} = 2.1\text{–}2.4$) and **$105/136$ ($77.2\%$)** when intracellular equilibration also satisfies $R_s^2/(2D_i) \le 13\,\text{ms}$ ($R_s \le 6.84\,\mu\text{m}$ at $D_i=1.8$, $\le 8.06\,\mu\text{m}$ at $D_i=2.5$; empirical heuristic $\lesssim 8.5\,\mu\text{m}$).
  - **Crucial accuracy distinction:** Among those $105$ window-agreeing substrates in $\phi_{\text{soma}} \ge 0.80 \land R_s^2/(2D_i) \le 13\,\text{ms}$, only **$51/105$ ($48.6\%$)** also fall within $\pm 20\%$ of true sphere volume $V_{\text{sphere}} = \frac{4}{3}\pi R_s^3$ in both windows (**$54/105$ agree across windows yet miss true size**, e.g., pure spheres at $R_s=3\,\mu\text{m}, D_i=2.0$ return $0.083\,\text{pL}$ at both windows vs. $0.113\,\text{pL}$ truth; `glioma_core` hits $1.414$ vs. $1.437\,\text{pL}$ while biasing $v_i = 0.963$ vs. $0.850$). Physical cause: high $\phi_{\text{soma}}$ + short equilibration $R_s^2/(2D_i\Delta)$ restores **timing invariance**, whereas **absolute volume** remains biased whenever $D_i \ne D_0 = 3.0\,\mu\text{m}^2/\text{ms}$ or Voronoi polydispersity mismatches sphere packing.

### 2.6 Estimator-Matched Multi-Model Audit (`Voronoi_MADI`, `MADI+Stick`, `SMEX`, `SANDIX`, `Neuropil_5D`)
- **Dataset Composition Audit of the Two Human Testbeds:**
  1. *Signal-Selected Mixed-GM Class (`Human_7_comparators`, `window_test.py`):* Selects 379 voxels on `CDMD sub-002` (**93 cortical GM [24.5%], 79 caudate, 80 putamen, 76 hippocampus, 23 thalamus, 17 cerebellar cortex, 11 WM**) paired with 7 dependent `C2 sub-01/02/03` recon/debiasing variants. Useful sensitivity check, **not** 7 independent cortical replications; also uses two evaluated shells in selection and 2nd-moment RMS debiasing (which can exceed the arithmetic powder mean on anisotropic voxels).
  2. *Pure Anatomical Masks (`P1.1` & `c2_harmonized_voxelwise_params.csv`):* 14-subject CDMD FreeSurfer ROIs (`49k–67k` cortical GM voxels/subject on `sub-001..003`) vs. `C2 sub-01` T1w-segmented masks (`42,655` cortical GM, `22,302` deep WM voxels; zero $b>0$ DWI used in segmentation).
- **18-Shell Prediction Race After Strict Estimator Matching (Medians over the 7 Signal-Selected Pairs, $\sigma_m$ Units):**

| Mode | Voronoi Best / **PP** (`CDMD→C2`) | MADI+Stick Best (`CDMD→C2`) | SMEX Best (`CDMD→C2`) | Neuropil Best / **PP** (`CDMD→C2`) | Voronoi Best / **PP** (`C2→CDMD`) | SMEX Best (`C2→CDMD`) | Neuropil Best / **PP** (`C2→CDMD`) |
|---|---|---|---|---|---|---|---|
| `a_fixed` | 46.98 / **45.13** | 21.85 | **2.98** | 9.12 / **3.48** | 22.42 / **20.00** | 7.39 | **4.42** / **3.18** |
| `B2_shared` | 46.86 / **49.25** | 19.27 | **3.00** | 8.61 / **5.89** | 23.34 / **22.08** | **7.48** | 8.00 / **6.68** |
| `B2_4block` | 46.92 / **49.28** | 19.32 | **3.06** | 8.73 / **6.01** | 23.28 / **22.09** | **7.37** | 8.99 / **6.88** |
| `a_profiled` | 54.59 / **44.41** | 24.15 | **2.95** | 7.88 / **3.91** | 18.57 / **19.44** | **7.02** | 10.36 / **2.81** |

  - **Takeaways from Estimator Matching:**
    - Like-for-like posterior-predictive (`PP`) transfer confirms `Neuropil_5D` improves over `Voronoi_MADI` by **$7.4\text{–}13.0\times$ forward** and **$3.2\text{–}6.9\times$ reverse** (and on best-fit point estimates by **$5.1\text{–}6.9\times$ forward** and **$1.8\text{–}5.1\times$ reverse**).
    - Between `SMEX` and `Neuropil_5D` on matched point estimates, **`SMEX` has lower absolute 18-shell joint error in all 4 modes** (`1.86–2.94` vs. `3.01–3.83`) and lower forward transfer error in all 4 modes (`2.95–3.06` vs. `7.88–9.12`), while reverse transfer is mixed (`Neuropil_5D` lower in `a_fixed` `4.42 vs. 7.39`, `SMEX` lower in median `B2`/`a_profiled`). Thus 18 PGSE shells strongly establish **exchanging neurite-like motion** over closed cells, without proving by prediction error alone that an explicit 5th soma parameter beats 4-parameter `SMEX`.
- **Parameter Recovery & Physical Stability Across Competing Models:**
  - **`SANDIX` (Impermeable GPD Soma + SMEX, `sphere_exchange_comparison/README.md`):** Already tested across 14 CDMD subjects $\times$ 9 ROIs; collapses onto its $t_{\text{ex}} = 1.0\,\text{ms}$ lower bound in **8–13/14 sessions** ($r_{ie} \ge 373\,\text{s}^{-1}$ in cortex) with a dot-like soma ($f_s = 3\text{–}11\%$).
  - **`SMEX` (`X4_nexi_window_test.md`):** Excellent signal interpolator, but cortical parameter estimates are non-stationary across windows ($f: 0.29$ CDMD $\to 0.76$ C2; $D_i = 3.5\,\mu\text{m}^2/\text{ms}$ upper bound on CDMD; $t_{\text{ex}}: 46\text{–}67\,\text{ms} \to 1\text{–}12\,\text{ms}$ on C2).
  - **`Neuropil_5D` (`c2_harmonized_voxelwise_params.csv`, `REPORT.md`):** On pure FreeSurfer cortical masks (`49k–67k` CDMD voxels vs. `42,655` C2 voxels), `Neuropil_5D` yields stable $\phi_{\text{soma}}$ (**$0.232$** vs. **$0.225\text{–}0.229$**, posterior/prior SD ratio $\approx 0.25$), $v_i$ ($0.713$ vs. $0.680\text{–}0.683$), and $\kappa_m$ ($0.0375$ vs. $0.0330\text{–}0.0356\,\mu\text{m/ms}$, nominal $\tau_n = 2\kappa_m/r_n \implies 6.8$ vs. $7.1\text{–}8.0\,\text{ms}$ at fixed $r_n=0.5\,\mu\text{m}$). **However, cortical soma volume $V_{\text{soma}}$ is NOT estimator-invariantly pinned on 9 PGSE shells:** while posterior-mean ratios are $0.71\text{–}0.78$ voxelwise and $0.822\text{–}1.116$ on the 7 pairs, best-fit $V_{\text{soma}}$ ratios drop to $0.666$ (`B2_4block`) and $0.495$ (`a_profiled`), within-fit C2 posterior SD is $\pm 0.786\,\text{pL}$ on a $0.938\,\text{pL}$ mean, voxelwise 9-shell AIC ($+4$) favors `Neuropil_5D` in only $2.4\text{–}6.9\%$ of voxels, coherent deep WM inflates isotropic-cylinder $\phi_{\text{soma}}$ to $0.30\text{–}0.40 \pm 0.17$, and full-ribbon `P1.1_cortical_GM` requires `a_profiled` (`4.02` vs. `16.94` at `a_fixed`) due to ribbon/CSF amplitude mismatch (`a_C2 = 0.846` vs. `a_CDMD = 0.979`).

### 2.7 Clinical Multi-Waveform Pilot & Metabolic Specificity Chain
- **`Clinical80_Optimized` (`PILOT_DECISION_REPORT.md`, Verdict `CONDITIONAL`):** At $80\,\text{mT/m}$ (180 vols, $\text{SNR}_{b0}=50$), `4 b0 + 106 PGSE + 59 whitened STE + 11 filtered FEXI` cuts model-conditional $\phi_{\text{soma}}$ relCRLB from $87.3\% \to 37.3\%$ and $\kappa_m$ from $103.8\% \to 49.1\%$ ($30.7\%$ at SNR 80) with $0\%$ false detections in tested $\kappa_m=0$ archetypes, while exposing severe compartment-$T_2$ mismatch bias ($+44\text{ to }+71\,\text{s}^{-1}$ in deep-WM $k_{ne}$).
- **Four-Step Chain Required for Any Metabolic ($k_{io}V$ / NKA) Claim:**
  1. *Time-dependent environment change in dMRI signal* — **Supported in human GM** ($C < 0$ in 14/14).
  2. *Separation of transmembrane flux from intraneuronal geometric exchange (spines, branching, caliber variation; Şimşek 2026, Chakwizira 2026, Kiselev & Li 2026) and closed-cell restriction* — **Unresolved on PGSE; major confounder exposed**.
  3. *Separation of active NKA-coupled water cycling from passive AQP4/cotransport pathways (which dominate in viable ex vivo neonatal mouse spinal cord; [PMC13419834](https://pmc.ncbi.nlm.nih.gov/articles/PMC13419834/))* — **Untested here**.
  4. *Quantitative calibration to NKA turnover* — **Untested here**.

---

## 3. Disagreements Resolved Now vs. Open Questions Requiring More Data

### 3.1 Resolved in This Unified Synthesis (No New Data Required)
1. **Whole-cell integration framing:** Adopted from Astra 6.2—Paper 1 directly tests MADI II's whole-cell integration hypothesis rather than treating omitted neurites as an oversight.
2. **Estimator parity (`PP` vs. `Best-Fit`):** Resolved via Astra 6.2's `Voronoi_MADI` `PP` calculation; both point-estimate and posterior-predictive columns are reported side-by-side, and `SMEX`'s point-estimate lead is stated candidly alongside its cross-window parameter instability and `SANDIX`'s 1 ms boundary collapse.
3. **Cortical soma-volume invariance claim:** Narrowed—`Neuropil_5D` resolves cross-window *signal transfer* and stabilizes cortical $\phi_{\text{soma}}$ and $\tau_n$ on anatomical masks, whereas single-voxel/best-fit $V_{\text{soma}}$ remains broad on PGSE without tensor encoding.
4. **65–70% $\phi_{\text{soma}}$ boundary & 80% $k_{io}$ offset:** Reframed accurately—high $\phi_{\text{soma}}$ + short $R_s^2/(2D_i\Delta)$ yields a continuous trend toward **window agreement** ($77\%$), while **absolute size accuracy** ($49\%$ within $\pm 20\%$) additionally requires $D_i/D_0$ calibration; the 80% library crossing is kept without subtracting `62 - 50 = 12 s⁻¹`.

### 3.2 Genuinely Data-Limited Questions (Cannot Be Settled Without Further Runs or New Scans)
1. **In-Repo Computable Before Submission (No New Scans Needed):**
   - *Within-CDMD single-$\Delta$ credible-set transfer (`D19 ↔ D49` across 14 subjects + 7 rescans):* Does the *entire plausible set* of single-$\Delta$ Voronoi fits miss the held-out $\Delta$ at fixed TE $= 77\,\text{ms}$, or only point estimates?
   - *Pure-anatomy, Rician/observable-matched `CDMD ↔ C2` comparison:* Does CSF-eroded anatomical cortical masking + matched arithmetic powder-mean Rician debiasing close the `P1.1_cortical_GM` fixed/`B2` amplitude gap (`a_C2 = 0.846`) without ad hoc `a_profiled` scaling?
   - *Healthy-brain anatomical $\phi_{\text{soma}}$ transect:* Across existing FreeSurfer cytoarchitectonic regions (WM $\to$ thalamus $\to$ striatum/hippocampus $\to$ neocortex $\to$ cerebellar granule-cell cortex), does a reproducible $\phi_{\text{soma}}$ gradient predict Voronoi window sensitivity within partial-volume limits?
2. **Requires Prospective Same-Subject / Multi-Waveform / Pathology Scans (Paper 2+):**
   - Isolating human $\Delta$- and $\delta$-window shifts from between-subject, scanner ($300$ vs. $500\,\text{mT/m}$), and TE ($77$ vs. $53\,\text{ms}$) differences via **same-participant, fixed-TE, crossed $(\delta, \Delta)$** acquisitions.
   - Separating **transmembrane permeability ($\kappa_m$)** from **dendritic branching/spines** and **compartment-$T_2$ relaxation** in vivo via matched-TE PGSE + whitened STE + multi-$t_m$ DDE/FEXI + multi-TE controls.
   - Testing whether solid high-cellularity **glioma cores** ($\phi_{\text{soma}} \ge 0.70$) exhibit cross-window Voronoi volume invariance *and* histologically validated cell-size accuracy inside the same brain where normal cortex fails.

---

## 4. Unified Publication Plan

### Paper 1 — *Ready to Finalize Using Existing Repository Data*
- **Working Title:** *Testing whole-cell interpretation in closed-cell diffusion MRI: diffusion-time identifiability, cross-window prediction, and neurite confounding in human gray matter*
- **Quantitative, Disciplined Abstract Blueprint:**
  - *Question:* Test whether multi-$\Delta$ PGSE sampling that breaks single-$\Delta$ parameter degeneracy in Springer's closed-cell Voronoi MADI library yields protocol-invariant whole-cell volume and efflux estimates in gray matter.
  - *Human Model-Free & Within-Library Precision:* In 14 CDMD participants ($\delta=8\,\text{ms}, \Delta=19/49\,\text{ms}$), an interpolation-free three-shell convexity contrast is negative in 14/14 cortical gray-matter means ($p < 10^{-4}$ sign test; median $S_{49}/S_{19} = 0.888\text{–}0.903$ at $b=4250\,\text{s/mm}^2$ vs. $0.984\text{–}0.994$ in white matter), while two-$\Delta$ sampling narrows conditional $\ln(\rho/V)$ profile sets from $1.15\text{–}2.00$ to $0.12\text{–}0.23$ decades and resolves the single-$\Delta$ MAP $V \approx 6\,\text{pL}$ artifact ($49.99\% \to 0.04\%$ of voxels $\ge 3\,\text{pL}$).
  - *Known-Truth Substrates & Cross-Window Prediction:* In 1,120 paired 3D soma–neurite–ECS Monte Carlo substrates and 72 soma-free SMEX substrates, closed-cell fits on impermeable neurites return nonzero apparent efflux ($8\text{–}50\,\text{s}^{-1}$) and halve apparent cell volume ($V_{\text{ratio}} = 0.53\text{–}0.58$) between $\Delta=13/30\,\text{ms}$ and $\Delta=19/49\,\text{ms}$ windows, mirroring exploratory harmonized Connectome 2.0 vs. CDMD cortical shifts ($0.395$ vs. $0.766\,\text{pL}$; 14-shell frozen transfer excess $\chi^2 = 99.1$). Cross-window agreement rises to $77\%$ in soma-dominated substrates ($\phi_{\text{soma}} \ge 0.80, R_s^2/(2D_i) \le 13\,\text{ms}$), though absolute size accuracy remains coupled to intracellular diffusivity ($49\%$ within $\pm 20\%$).
  - *Multi-Compartment Comparison:* Including exchanging neurites (`SMEX` or 5-parameter `Neuropil_5D`) cuts like-for-like cross-window posterior-predictive error $7\text{–}13\times$ relative to closed Voronoi cells, while leaving single-PGSE soma volume broad and transmembrane vs. intraneuronal geometric exchange open for multi-waveform validation.
- **Four Main Figures:**
  1. **Empirical Human Time Dependence:** Interpolation-free cortical vs. WM 3-shell contrast $C$ across all 14 CDMD participants + illustrative decay curves (interpolated ratios and 7 rescans in Supplement).
  2. **Within-Model Identifiability vs. Cross-Timing Prediction:** Single- vs. two-$\Delta$ $(\ln\rho, \ln V)$ ridges ($2.95^\circ$ constant-$v_i$ alignment & repeatability paradox) paired with within-CDMD and exploratory `CDMD ↔ C2` held-out timing residuals on pure anatomical masks.
  3. **Known-Truth Digital Substrates:** Zero-permeability neurite negative control, restriction-crossing curves ($80\%$ flat-ratio crossing), and continuous Sobol error maps separating *window agreement* from *sphere-size accuracy* across $(\phi_{\text{soma}}, D_i\Delta/R_s^2)$.
  4. **Estimator-Matched Multi-Model Comparison:** Side-by-side best-fit and posterior-predictive held-out scores + parameter stability/uncertainty (`Voronoi_MADI`, `MADI+Stick`, `SMEX`, `SANDIX`, `Neuropil_5D`) on matched anatomical and signal-selected comparators.
- **Five Pre-Submission In-Repo Checks (Ordered):**
  1. Repeat the 3-shell contrast $C$ on the 7 CDMD `ses-02` rescans with spatial block-bootstrap CIs and $b_0$/gradient sensitivity checks.
  2. Run within-subject CDMD `D19 ↔ D49` credible-set prediction (testing whether the *entire* single-$\Delta$ plausible set misses the other $\Delta$, vs. `P1.2` $\beta$-profiles).
  3. Rebuild the anatomical `CDMD ↔ C2` cortical comparison with CSF-eroded masks, matched Rician/powder-mean observables, and posterior-predictive `SMEX` alongside `Voronoi_MADI` and `Neuropil_5D`.
  4. Audit posterior mass landing in the `P1.3` tight-cleft numerical-risk corner ($v_i \ge 0.95, V \le 0.4\,\text{pL}$) and test dimensionless predictors ($D_i\delta/R_s^2, D_i\Delta/R_s^2, \kappa_m R_s/D_i, q R_s$) on the Sobol table.
  5. Complete the healthy-brain anatomical $\phi_{\text{soma}}$ transect sensitivity check (`analysis/phisoma_transect_validation/`).

### Paper 2 — *Prospective Research-Siemens & Glioma Program*
- **Study 2A (Same-Participant Crossed $(\delta, \Delta)$ + Multi-Waveform Exchange in Healthy Brain):** Same-subject, strictly TE-locked crossed $(\delta, \Delta)$ PGSE + whitened STE + multi-$t_m$ DDE/FEXI + multi-TE relaxation controls on the research Siemens scanner—designed to maximize divergence between **permeable straight-process** and **impermeable branched/spiny-arbor** substrates while eliminating cross-scanner/TE/subject confounds.
- **Study 2B (Glioma Cellularity & Timing-Invariance Validation):** Fixed-TE multi-$\Delta$ (+ STE + `--include-free-water`) imaging in glioma patients testing the regional timing-invariance contrast between contralateral normal cortex ($\phi_{\text{soma}} \approx 0.23$) and solid cellular tumor core, paired with pathology/morphometry where available.

---

## Amendment Log
- **2026-12-05:** Created unified master synthesis combining `docs/critical_review_and_synthesis_2026-12-05.md` and `docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md` without deleting either companion record.
