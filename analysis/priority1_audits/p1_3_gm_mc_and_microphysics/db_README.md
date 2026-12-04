# Detailed-Balance $D_i < D_e$ Random-Walk Prototype vs. Test C Low-$b$ Misfit (P1.3 Deliverable 3)

## 1. Method & Physics

- **Script:** `detailed_balance_walk.py` (standalone CPU-only Numba `@njit(parallel=True)` prototype; does not modify `madi/` or `data/` and uses zero GPU/CUDA resources).
- **Geometry:** Exact SI-certified contracted Poisson–Voronoi tissue ensembles constructed via read-only import of `madi.ensemble.create_ensemble` at $V = 0.75\text{ pL}$, target $v_i = 0.88$ ($\rho = 1.1733 \times 10^6\text{ cells}/\mu\text{L}$), 10 independent ensembles ($\langle v_{i,\text{realised}}\rangle = 0.87978$, $\langle A/V\rangle = 0.7028\ \mu\text{m}^{-1}$, $L = 391.92\ \mu\text{m}$). The two-tier exact proof-cached SI Eq. S2 classifier was verified bit-for-bit identical (`max |dS| = 0.00`, identical crossing counts) to the uncached exact KD-tree classifier.
- **Step & Membrane Crossing Rules:**
  - Time step $t_s = 1\ \mu\text{s}$ ($10^{-3}\text{ ms}$), $T_{\max} = 64\text{ ms}$ ($64{,}000$ steps), $h = 1\text{ ms}$ trapezoidal $Y(t)$ accumulation.
  - Compartment-specific 3D Gaussian steps (matching `madi/walker_gpu.py`): $\sigma_i = \sqrt{2 D_i t_s}$ intracellularly, $\sigma_e = \sqrt{2 D_e t_s}$ extracellularly.
  - Intracellular-side MADI Eq. 5 permeability calibration:
    $$p_{i\to e} = \frac{k_{io}/1000}{\sqrt{D_i / (6 t_s)}\,\langle A/V\rangle}$$
  - Fieremans et al. (2010) detailed balance:
    $$\frac{p_{i\to e}}{p_{e\to i}} = \sqrt{\frac{D_e}{D_i}} \implies p_{e\to i} = p_{i\to e}\sqrt{\frac{D_i}{D_e}}$$
    (all $p_{i\to e}, p_{e\to i} \in [0.001, 0.0063] \ll 1$).
  - Two-membrane step in a single $1\ \mu\text{s}$ increment ($i \to e \to i$, `cur_cell != new_cell`, $m=2$): accepted with $p_2 = p_{i\to e}\,p_{e\to i}$ (side-appropriate, symmetric between cells, and reduces to $p_p^2$ when $D_i = D_e$). Rejected crossings revert to the previous position and compartment.
  - Exact common random numbers (CRN) across all $(D_i, D_e, k_{io})$ points via per-walker deterministic `xoshiro256++` streams.
- **Monte Carlo Allocation & Precision:** 10 ensembles $\times$ 8,000 walkers = 80,000 walkers ($240{,}000$ harvested axis-walks/point). Across all 20 grid points and 13 shells: median MC SE = $0.00117$, max MC SE = $0.00213$ ($0.195\,\sigma_m$), high-$b$ ($\Delta=49, b=9850$) max SE = $0.00213$, max $|\text{Im}(S)| = 0.00427$, 0 boundary escapes.

## 2. Equilibrium Gate & Realized Exchange Rate (`db_equilibrium_gate.csv/.json`)

Unpulsed ($b=0$), $64\text{ ms}$ walks starting uniformly in $\Omega_{\text{src}}$ ($N = 80{,}000$ walkers, geometric $v_i = 0.87978$, binomial SE $= \sqrt{v_i(1-v_i)/N} = 0.00115$, initial $v(0) = 0.88054$) at nominal $k_{io} = 70\text{ s}^{-1}$:

| Case | $D_i, D_e$ ($\mu\text{m}^2/\text{ms}$) | Rule | $v(64\text{ ms})$ | $\Delta v / \text{SE}$ ($t=64$) | $\bar{v}_{1\text{--}64}$ | $\Delta \bar{v}/\text{SE}$ | $N_{\text{acc}}(i\to e)/N_{\text{acc}}(e\to i)$ | Realized $k_{io}$ (0–5 ms, $\text{s}^{-1}$) | Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `db_Di1.5_De3.0_k70` | 1.5, 3.0 | Detailed balance | 0.88021 | +0.37 | 0.88042 | +0.55 | 1.0001 | 73.93 | PASS |
| `db_Di2.0_De2.2_k70` | 2.0, 2.2 | Detailed balance | 0.88134 | +1.35 | 0.88010 | +0.27 | 0.9998 | 73.46 | PASS |
| `db_Di1.5_De2.2_k70` | 1.5, 2.2 | Detailed balance | 0.88038 | +0.52 | 0.88029 | +0.44 | 1.0000 | 71.21 | PASS |
| `db_Di2.0_De3.0_k70` | 2.0, 3.0 | Detailed balance | 0.88149 | +1.48 | 0.88018 | +0.35 | 0.9998 | 71.24 | PASS |
| `ref_equalD_3.0_3.0_k70` | 3.0, 3.0 | Equal-$D$ ref | 0.88030 | +0.45 | 0.88033 | +0.48 | 1.0000 | 78.70 | PASS |
| `negctrl_sym_Di1.5_De3.0_k70` | 1.5, 3.0 | Naive $p_{ei}=p_{ie}$ | **0.91191** | **+27.94** | **0.91182** | **+27.87** | 0.9939 | 36.38 | Drift confirmed |
| `negctrl_sym_Di2.0_De2.2_k70` | 2.0, 2.2 | Naive $p_{ei}=p_{ie}$ | **0.88648** | **+5.82** | **0.88503** | **+4.56** | 0.9988 | 64.13 | Drift confirmed |

- **Detailed balance verified:** Every detailed-balance case stays within $1.48\text{ SE}$ at $64\text{ ms}$ and $0.55\text{ SE}$ time-averaged, with accepted $i\to e$ and $e\to i$ fluxes balanced to $\le 0.02\%$.
- **Negative controls match analytical drift:** Naive symmetric $p_{ei}=p_{ie}$ predicts equilibrium $v_{i,\text{eq}} = \frac{v_i\sqrt{D_e/D_i}}{v_i\sqrt{D_e/D_i}+(1-v_i)}$, giving $0.9120$ for $(1.5,3.0)$ (observed $0.91191$, $+27.94\text{ SE}$) and $0.8849$ for $(2.0,2.2)$ (observed $0.88503$, $+4.56\text{ SE}$).
- **Realized $k_{io}$:** Estimated from the intracellular-label relaxation $R(t)=(f_{ii}(t)-v_{\text{geom}})/(1-v_{\text{geom}})=\exp(-k_{io}t/(1-v_{\text{geom}}))$ over $0\text{--}5\text{ ms}$ (and $0\text{--}10\text{ ms}$, identical). All four $D_i < D_e$ pairs realize $71.2\text{--}73.9\text{ s}^{-1}$ vs. $78.7\text{ s}^{-1}$ for equal-$D$ $(3.0,3.0)$ at nominal $70\text{ s}^{-1}$ (consistent with Gaussian-step normal projection $\sqrt{6/\pi}\approx 1.38$ tempered by diffusion-limited boundary depletion, which is slightly stronger at lower $D_i$).

## 3. Prototype Validation Against Canonical MADI Library

Comparing the equal-$D$ $(3.0, 3.0)$ prototype against `analysis/cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb.npz` linearly interpolated in $(\log\rho, \log V)$ at exact $(\rho=1.1733\times 10^6, V=0.75\text{ pL})$ across all 13 `L8_noB50` shells:
- $k_{io}=20$: RMSE $= 0.00104$, max $|\Delta S| = 0.00236$ ($0.22\,\sigma_m$)
- $k_{io}=35$: RMSE $= 0.00121$, max $|\Delta S| = 0.00194$ ($0.18\,\sigma_m$)
- $k_{io}=50$: RMSE $= 0.00093$, max $|\Delta S| = 0.00153$ ($0.14\,\sigma_m$)
- $k_{io}=70$: RMSE $= 0.00093$, max $|\Delta S| = 0.00187$ ($0.17\,\sigma_m$)

Agreement is at the Monte Carlo noise floor ($\sim 0.1\,\sigma_m$).

## 4. Test C `L8_noB50` Comparison (`db_testc_comparison.csv`, `db_metrics.json`)

- **Protocol & Target:** CDMD `sub-001 ses-01` part-real `L8_noB50` (13 shells, $\delta=8\text{ ms}$; $\Delta=19\text{ ms}$ at $b=350,800,1500,2400,3450,4750,6000$; $\Delta=49\text{ ms}$ at $b=200,950,2300,4250,6750,9850\text{ s/mm}^2$), $\sigma_m = 0.010934$, fixed $S_0$ (plus profiled free amplitude $a$ and $a \le 1$ as in Test C).
- **Canonical full-library Test C reference:** Across all 48,516 cortical GM voxels, the full canonical library (18,819 entries) gives median best-fit $\chi^2 = 22.02$ (and $\chi^2 = 4.21$ on the cortical GM median signal vector at $k_{io}=65, \rho=1.245\times 10^6, V=0.697\text{ pL}, v_i=0.868$). The `L8_noB50` cortical GM posterior median is $k_{io} = 51.8\text{ s}^{-1}$ vs. Springer MADI II's $6.6\text{ s}^{-1}$ (the $\sim 50\text{ s}^{-1}$ offset).

### Summary at Fixed Geometry ($V = 0.75\text{ pL}, v_i = 0.88$), Minimized Over $k_{io} \in \{20, 35, 50, 70\}\text{ s}^{-1}$

| $(D_i, D_e)$ ($\mu\text{m}^2/\text{ms}$) | Best $k_{io}$ ($\text{s}^{-1}$) | $\chi^2_{\text{med}}$ (fixed $S_0$) | Low-$b$ $\chi^2$ ($b\le 2300$) | High-$b$ $\chi^2$ ($b>2300$) | $\chi^2_{\text{med}}$ (free $a$) | $a_{\text{free}}$ | 48.5k GM voxel med $\chi^2$ (fixed) | 48.5k GM voxel med $\chi^2$ (free) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **(1.5, 2.2)** | 70 | **119.76** | 113.45 | 6.31 | 25.83 | 0.928 | 206.77 | 68.12 |
| **(1.5, 3.0)** | 70 | **50.73** | 42.50 | 8.23 | 16.68 | 0.956 | 150.46 | 52.77 |
| **(2.0, 2.2)** | 70 | **40.22** | 36.03 | 4.19 | 10.87 | 0.959 | 143.48 | 50.95 |
| **(2.0, 3.0)** | 70 | **17.31** | 8.35 | 8.96 | 12.92 | 0.984 | 114.99 | 42.47 |
| **(3.0, 3.0)** ref | 70 | **15.26** | 8.77 | 6.49 | 13.10 | 1.012 | 94.11 | 35.54 |

### Per-Shell Signed Residuals (`measured_GM_median - S_model`, at best $k_{io}=70\text{ s}^{-1}$, fixed $S_0$)

| $(D_i, D_e)$ | $\Delta19\,b350$ | $b800$ | $b1500$ | $b2400$ | $b3450$ | $b4750$ | $b6000$ | $\Delta49\,b200$ | $b950$ | $b2300$ | $b4250$ | $b6750$ | $b9850$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (1.5, 2.2) | -0.047 | -0.053 | -0.036 | -0.012 | +0.002 | +0.010 | +0.014 | -0.038 | -0.068 | -0.034 | -0.010 | +0.005 | +0.013 |
| (1.5, 3.0) | -0.033 | -0.033 | -0.018 | -0.000 | +0.009 | +0.014 | +0.018 | -0.028 | -0.041 | -0.011 | +0.004 | +0.011 | +0.015 |
| (2.0, 2.2) | -0.029 | -0.028 | -0.014 | +0.000 | +0.006 | +0.009 | +0.011 | -0.027 | -0.040 | -0.011 | +0.000 | +0.008 | +0.014 |
| (2.0, 3.0) | -0.016 | -0.010 | +0.002 | +0.012 | +0.013 | +0.013 | +0.015 | -0.018 | -0.017 | +0.006 | +0.007 | +0.010 | +0.014 |
| (3.0, 3.0) | +0.003 | +0.013 | +0.017 | +0.015 | +0.008 | +0.005 | +0.006 | -0.006 | +0.009 | +0.022 | +0.011 | +0.011 | +0.014 |

## 5. Findings & Verdict

1. **Hindered $D_i < D_e < 3.0$ does NOT resolve the Test C low-$b$ failure — it makes it substantially worse.**
   - Lowering $D_i$ and/or $D_e$ below $3.0\ \mu\text{m}^2/\text{ms}$ slows signal decay at low $b$ ($b = 200\text{--}2300$), pushing the predicted $S/S_0$ *above* the measured cortical GM signal (large negative residuals of $-0.027$ to $-0.068$, i.e., $-2.5$ to $-6.2\,\sigma_m$ at $D_i=1.5\text{--}2.0, D_e=2.2$).
   - Fixed-$S_0$ $\chi^2$ on the GM median signal worsens monotonically as diffusivities decrease: $15.26$ at $(3.0,3.0) \to 17.31$ at $(2.0,3.0) \to 40.22$ at $(2.0,2.2) \to 50.73$ at $(1.5,3.0) \to 119.76$ at $(1.5,2.2)$, with $84\text{--}95\%$ of the excess $\chi^2$ coming from low $b \le 2300$.
   - Across all 48,516 cortical GM voxels, median $\chi^2$ worsens monotonically from $94.11$ at $(3.0,3.0)$ to $206.77$ at $(1.5,2.2)$ (all far above the full-library canonical $22.02$). Even with a free amplitude $a$ (which drops to $0.928\text{--}0.984$ to partially absorb the excess low-$b$ signal), only $(2.0,2.2)$ edges slightly below $(3.0,3.0)$ on the single median vector ($10.87$ vs. $13.10$), while across the 48.5k voxels every hindered pair remains worse ($42.47\text{--}68.12$ vs. $35.54$).
2. **The $k_{io} \approx 50\text{ s}^{-1}$ offset does NOT shrink — it persists or increases.**
   - Every $(D_i, D_e)$ pair strongly prefers the top of the $k_{io}$ grid ($70\text{ s}^{-1}$), because lowering $D_i, D_e$ slows diffusion attenuation and forces *higher* exchange $k_{io}$ to match the observed signal decay ($\chi^2$ at $k_{io}=20\text{ s}^{-1}$ is $1730\text{--}2101$ vs. $15\text{--}120$ at $k_{io}=70\text{ s}^{-1}$).

## 6. Caveats

- **Single fixed geometry:** This audit evaluates one geometry ($V = 0.75\text{ pL}, v_i = 0.88$), not a full 3D $(v_i, V, k_{io})$ library refit. Lowering $D_i, D_e$ would likely shift a full-library fit toward lower $v_i$ and/or larger $V$ (to recover low-$b$ attenuation), which could partially trade off with the fixed-geometry $\chi^2$ penalty shown here. However, lowering $D_i, D_e$ at fixed geometry moves low-$b$ predictions in the wrong direction and pushes $k_{io}$ upward rather than toward Springer's $6.6\text{ s}^{-1}$.
- **Grid ceiling:** All pairs hit $k_{io} = 70\text{ s}^{-1}$ (top of $\{20,35,50,70\}$), so true fixed-geometry optima lie at $k_{io} \ge 70\text{ s}^{-1}$.

## 7. Exact Commands to Reproduce

Run from repository root:
```bash
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py benchmark --n-walkers 2000
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py gate --n-ensembles 10 --n-walkers 8000
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py grid --n-ensembles 10 --n-walkers 8000
python analysis/priority1_audits/p1_3_gm_mc_and_microphysics/detailed_balance_walk.py compare
```
