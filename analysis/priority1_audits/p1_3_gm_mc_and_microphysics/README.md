# P1.3 Gray-Matter Monte Carlo & Microphysics Audit

Status: **complete** (consolidated machine-readable summary in `metrics.json`; all JSON/CSV outputs verified NaN/Inf-free).

Pilot verification (`pilot.py`, `pilot.json`): 10 independent ensembles × 10,000 3-D walkers ($N_{\text{eff}} = 300{,}000$ harvested axis walks), four $(\delta, \Delta)$ pairs, $T_{\max} = 64\text{ ms}$, exact cached classifier, seed 147; 146.33 s cold, 0 boundary escapes.

---

## Deliverable 1: 50 Off-Grid GM Interpolation Audit (CDMD & C2)

50 off-grid cortical-GM points (`sampling.json`: 10 clustered $(\rho, V)$ midpoint geometries spanning $v_i \in [0.860, 0.978]$, $V \in [0.471, 1.414]\text{ pL}$, × 5 exchange midpoints $k_{io} \in \{12.5, 32.5, 57.5, 82.5, 107.5\}\text{ s}^{-1}$, $300{,}000$ axis walks/point) compared against:
- **CDMD (`madi_cdmd_d8_D19-49_rhoV2x.npz`, log-PCHIP in $k_{io}$):** `acquired_shell_metrics.json`, `interpolation_acquired_shells.csv` (9 acquired shells, 450 rows; all simulated shells in `interpolation_partial.csv`).
- **C2 (`madi_dense_universal_remediated.npz`, log-PCHIP in $b$ + Clough-Tocher/RBF in $(\log V, \log(1-v_i))$ + log-PCHIP in $k_{io}$):** `c2_acquired_shell_metrics.json`, `interpolation_c2_acquired_shells.csv` (13 simulated matched shells: 450 fitted-shell rows + 200 held-out low-$b$ rows; $b=50$ not simulated; all simulated shells in `interpolation_c2.csv`).

| Protocol & Subset | Rows | Median $\|\Delta S\|/\sigma_m$ | p95 $\|\Delta S\|/\sigma_m$ | Max $\|\Delta S\|/\sigma_m$ | Median $\|\Delta S\|/\sigma_{\text{th}}$ | p95 $\|\Delta S\|/\sigma_{\text{th}}$ | Max $\|\Delta S\|/\sigma_{\text{th}}$ | Median $\text{MC SE}/\sigma_{\text{th}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CDMD acquired (9 shells) | 450 | 0.091 | 0.286 | 0.488 | 0.152 | 0.514 | 0.945 | 0.224 |
| C2 fitted (9 shells) | 450 | 0.092 | 0.220 | 0.506 | 0.231 | 0.588 | 1.374 | 0.300 |
| C2 held-out low-$b$ (4 shells) | 200 | — | — | — | 0.119 | 0.328 | 0.506 | — |

Raw errors: CDMD acquired median $|\Delta S| = 0.00100$ (max $0.00533$) vs. median MC SE $0.00138$ (max $0.00249$); C2 matched median $|\Delta S| = 0.00087$ (max $0.00553$) vs. median MC SE $0.00119$ (max $0.00224$).

**Verdict:** Off-grid interpolation error in both CDMD and C2 is sub-$\sigma_m$ everywhere ($\le 0.51\,\sigma_m$) and comparable to the Monte Carlo standard error floor (median $|\Delta S|$ is *smaller* than median MC SE).

---

## Deliverable 2: 20-PC $\delta = 8\text{ ms} \to \delta = 6\text{ ms}$ PCA Generalization

A 20-PC basis trained exclusively on $\delta = 8\text{ ms}$ library entries (aligned across $\Delta \in \{13, 19, 30, 49\}\text{ ms}$, $b = 0\text{--}12000\text{ s/mm}^2$ step 500, 100 columns) is evaluated on held-out $\delta = 8$ and $\delta = 6$ library nodes (`pca.json` entry-held-out; `pca_geometry_heldout.json` geometry-held-out across 11 train / 3 test nominal geometries):

| Split | Train / Test | $\delta=8$ Worst-Col Median / p95 / Max ($\sigma_m$) | $\delta=6$ Worst-Col Median / p95 / Max ($\sigma_m$) |
|---|---|---:|---:|
| Entry-held-out (`pca.json`) | 414 / 104 entries | 0.0029 / 0.0052 / 0.0067 | 0.0041 / 0.0089 / 0.0101 |
| Geometry-held-out (`pca_geometry_heldout.json`) | 11 / 3 geometries (407 / 111 entries) | 0.0033 / 0.0061 / 0.0078 | 0.0040 / 0.0080 / 0.0099 |

**Verdict:** Worst-column reconstruction error for $\delta = 6\text{ ms}$ projected onto the $\delta = 8\text{ ms}$ 20-PC basis is $\le 0.0101\,\sigma_m$ ($\le 1.1 \times 10^{-4}$ signal units).

---

## Deliverable 3: Tight-Packing Cleft Time-Step Convergence

Matched-geometry GPU walks (`cleft_vi{92,96}_v{4,8}_ts{1000,500,250}_k{25,70}.npz`, 24 files, 10 ensembles × 10,000 walkers) comparing $t_s \in \{1.0, 0.5\}\ \mu\text{s}$ against $t_s = 0.25\ \mu\text{s}$ across 8 tight-packing $(v_i, V, k_{io})$ cells and 4 $(\delta, \Delta)$ pairs (`cleft_comparison.csv`, `cleft_metrics.json`, 1,152 rows, 0 non-finite):

### Protocol & Time-Step Breakdown (`cleft_metrics.json`)

| Subset | $t_s = 1.0$ vs $0.25\ \mu\text{s}$ Max $|\Delta S|$ ($\sigma_m$ / $\sigma_{\text{th}}$) | $t_s = 0.5$ vs $0.25\ \mu\text{s}$ Max $|\Delta S|$ ($\sigma_m$ / $\sigma_{\text{th}}$) |
|---|---:|---:|
| All simulated shells (576 rows / $t_s$) | **0.04082** (3.733 $\sigma_m$, $z=19.55$, `d8_D49_b3450`) | **0.01333** (1.219 $\sigma_m$, $z=7.47$, `d8_D49_b3450`) |
| CDMD acquired (9 shells, 72 rows / $t_s$) | **0.04060** (3.713 $\sigma_m$ / **7.160** $\sigma_{\text{th}}$, `d8_D49_b4250`) | **0.01324** (1.211 $\sigma_m$ / **2.335** $\sigma_{\text{th}}$, `d8_D49_b4250`) |
| C2 acquired (13 shells, 104 rows / $t_s$) | **0.03668** (3.354 $\sigma_m$; max **7.391** $\sigma_{\text{th}}$ at `d6_D30_b4250`) | **0.01047** (0.958 $\sigma_m$; max **2.434** $\sigma_{\text{th}}$ at `d6_D30_b4250`) |

### By $(v_i, V, k_{io})$ Cell (All Simulated Shells; Acquired-Shell Max $|\Delta S|/\sigma_{\text{th}}$)

| Cell $(v_i, V\text{ [pL]}, k_{io}\text{ [s}^{-1}\text{]})$ | $t_s=1.0$ Max $|\Delta S|$ ($\sigma_m$ / $\sigma_{\text{th}}$) | Shell & Paired SE ($t_s=1.0$) | $t_s=0.5$ Max $|\Delta S|$ ($\sigma_m$ / $\sigma_{\text{th}}$) |
|---|---:|---|---:|
| (0.92, 0.8, 25) | 0.00957 (0.875 / 1.524) | `d8_D49_b1500`, SE 0.00147 | 0.00441 (0.403 / 0.713) |
| (0.92, 0.8, 70) | 0.01092 (0.999 / 1.910) | `d6_D30_b1000`, SE 0.00191 | 0.00674 (0.617 / 1.188) |
| (0.92, 0.4, 25) | 0.01647 (1.507 / 2.386) | `d8_D49_b2300`, SE 0.00178 | 0.00587 (0.537 / 1.138) |
| (0.92, 0.4, 70) | 0.01411 (1.290 / 2.259) | `d8_D49_b1500`, SE 0.00156 | 0.00487 (0.445 / 0.851) |
| (0.96, 0.8, 25) | 0.02474 (2.263 / 3.624) | `d8_D49_b2300`, SE 0.00222 | 0.00746 (0.682 / 1.406) |
| (0.96, 0.8, 70) | 0.02041 (1.867 / 3.364) | `d8_D49_b1500`, SE 0.00128 | 0.00828 (0.758 / 1.607) |
| (0.96, 0.4, 25) | **0.04082** (3.733 / **7.391**) | `d8_D49_b3450`, SE 0.00209 | **0.01333** (1.219 / **2.434**) |
| (0.96, 0.4, 70) | **0.04040** (3.695 / 6.893) | `d8_D49_b2300`, SE 0.00175 | **0.01315** (1.202 / 1.985) |

**Verdict:** All maximal differences are strictly positive ($S(t_s) > S(0.25\ \mu\text{s})$), indicating systematic step-size bias (under-attenuation in narrow extracellular clefts) at $t_s = 1.0\ \mu\text{s}$. While $v_i=0.92, V=0.8\text{ pL}$ stays $< 1.0\,\sigma_m$ at $t_s=1.0\ \mu\text{s}$, the tightest-packing corner ($v_i=0.96, V=0.4\text{ pL}$) reaches $3.73\,\sigma_m$ ($7.39\,\sigma_{\text{th}}$, $z \approx 20$). Halving to $t_s = 0.5\ \mu\text{s}$ reduces the bias $\sim 3\times$ (to $\le 1.22\,\sigma_m$ worst-case, $\le 0.76\,\sigma_m$ for $V=0.8\text{ pL}$).

---

## Deliverable 4: Detailed-Balance $D_i < D_e$ Prototype & Test C Comparison

Standalone CPU Numba prototype (`detailed_balance_walk.py`, full details in `db_README.md`, `db_metrics.json`, `db_equilibrium_gate.csv/.json`, `db_testc_comparison.csv`) implementing Fieremans et al. (2010) detailed balance $p_{i\to e}/p_{e\to i} = \sqrt{D_e/D_i}$ on exact SI Poisson–Voronoi ensembles at fixed geometry ($V = 0.75\text{ pL}, v_i = 0.88$, 10 ensembles × 8,000 walkers = $240{,}000$ axis walks/point):

- **Equilibrium gate (PASS):** All 4 unequal-$D$ detailed-balance pairs (`(1.5,3.0)`, `(2.0,2.2)`, `(1.5,2.2)`, `(2.0,3.0)`) and equal-$D$ `(3.0,3.0)` hold equilibrium occupancy within $\le 1.48\text{ SE}$ at $64\text{ ms}$ ($\le 0.55\text{ SE}$ time-averaged) with $i\to e / e\to i$ flux ratio in $[0.9998, 1.0001]$. Naive symmetric negative controls drift by $+27.94\text{ SE}$ at `(1.5,3.0)` and $+5.82\text{ SE}$ at `(2.0,2.2)`, matching analytical predictions.
- **Canonical validation:** Equal-$D$ `(3.0,3.0)` matches the interpolated canonical low-$b$ library across all 13 `L8_noB50` shells within max $|\Delta S| = 0.00236$ ($0.22\,\sigma_m$).
- **Test C `L8_noB50` (13 shells, 48,516 cortical GM voxels, $\sigma_m = 0.010934$):** Fixed-$S_0$ $\chi^2$ on the GM median signal worsens monotonically as diffusivities decrease: **15.26** at `(3.0,3.0)` $\to$ **17.31** at `(2.0,3.0)` $\to$ **40.22** at `(2.0,2.2)` $\to$ **50.73** at `(1.5,3.0)` $\to$ **119.76** at `(1.5,2.2)` (48.5k voxel median $\chi^2$: **94.11** $\to$ **206.77** vs. full-library canonical **22.02**). Every pair hits the $k_{io} = 70\text{ s}^{-1}$ grid ceiling.

**Verdict:** Hindered $D_i < D_e$ worsens the Test C low-$b$ misfit and pushes $k_{io}$ upward rather than resolving the Test C failure or the $k_{io}$ offset vs. Springer ($6.6\text{ s}^{-1}$).

---

## Caveats

1. **MC SE vs. interpolation truth:** Raw off-grid differences include both library MC noise and new off-grid MC noise; because median MC SE ($\sim 0.0012\text{--}0.0014$) is comparable to or larger than median $|\Delta S|$ ($\sim 0.0009\text{--}0.0010$), reported interpolation errors are upper bounds rather than noise-free interpolation truth.
2. **Approximate thermal scales:** $\sigma_m = 0.010934$ is a fit residual scale, not a thermal noise measurement. CDMD $\sigma_{\text{th}}$ is the 14-subject cortical-GM median from P1.1 $b=0$-propagated covariance (approximate); C2 $\sigma_{\text{th}}$ is the P1.1 cortical-GM voxelwise thermal proxy ($b=50$ not simulated).
3. **PCA scope:** Both `pca.py` and `pca_geometry.py` test library-node reconstruction only (not off-grid points), and geometry-held-out uses 3 test geometries (small sample).
4. **Non-coupled Brownian paths across $t_s$:** Cleft runs share exact geometries across $t_s \in \{1.0, 0.5, 0.25\}\ \mu\text{s}$, but independent random step streams at different time steps do not couple the same Brownian trajectories; paired ensemble SEs reflect geometry-paired variance only.
5. **Single fixed geometry & grid ceiling in Test C:** Deliverable 4 evaluates one fixed geometry ($V=0.75\text{ pL}, v_i=0.88$) and $k_{io} \in \{20,35,50,70\}\text{ s}^{-1}$, not a full 3-D $(v_i, V, k_{io})$ library refit; all pairs hit the $k_{io}=70\text{ s}^{-1}$ ceiling.

---

## Reproduction Commands

Run from repository root:
```bash
# Deliverable 1 & 3 (GPU walks + comparisons + summaries)
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pilot.py
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/queue.py
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/acquired_shell_summary.py
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/summarize_cleft.py

# Deliverable 2 (PCA delta=8 -> delta=6)
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca.py
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca_geometry.py

# Deliverable 4 (CPU-only detailed-balance D_i < D_e prototype)
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py gate --n-ensembles 10 --n-walkers 8000
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py grid --n-ensembles 10 --n-walkers 8000
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py compare
```
