# Direction A Mechanistic Cross-Validation: 3D Monte Carlo Neuropil Digital Phantom → Springer Voronoi MADI

**Directory:** `analysis/post_abstract_strategy/neuropil_phantom_validation/`  
**Scripts:** `run_neuropil_to_madi.py`, `make_figures.py`  
**Tables:** `tables/archetypes_summary.csv`, `tables/sobol_phase_diagram.csv`, `tables/x3d_vs_twin_pairs.csv`, `tables/human_b2_comparison.csv`, `tables/mc_noise_replicates.csv`, `tables/human_resemblance_top20.csv`  
**Figures:** `figures/fig1_archetype_transfer_and_residuals.png`, `figures/fig2_phisoma_invariance_phase_diagram.png`, `figures/fig3_x3d_vs_effective_ecs.png`

---

## Executive Verdict

1. **Direction A (Paper Mechanism — Confirmed):** Adding **realistic 3D finite somas** ($R_s = 5\text{–}8\,\mu\text{m}$, $\phi_{\text{soma}} = 0.15\text{–}0.35$) to neurites + ECS **does not rescue Springer's Voronoi MADI library**. In the cortical Sobol subset ($n = 96$, $0.15 \le \phi_{\text{soma}} \le 0.35$, $0.60 \le v_i \le 0.80$), all three failure signatures observed in human cortex persist across all likelihood modes (`a_fixed`, `B2_shared`, `B2_4block`, `a_profiled`):
   - Fitted cell volume halves across diffusion-time windows: median $V_{\text{C2}} / V_{\text{CDMD}} = 0.577$ (`a_fixed`), $0.555$ (`B2_shared`), $0.533$ (`a_profiled`) vs. human cortex $0.456\text{–}0.534$.
   - Apparent exchange is invented at zero permeability ($\kappa_m = 0$): `cortical_GM_kappa0` yields $k_{io} = 8\text{ s}^{-1}$ (CDMD) / $16\text{–}18\text{ s}^{-1}$ (C2); low-$\kappa_m$ ($\le 0.005\,\mu\text{m/ms}$) Sobol points yield median $k_{io} = 13\text{–}18.5\text{ s}^{-1}$ (CDMD) and $21\text{–}26\text{ s}^{-1}$ (C2).
   - Frozen-entry `CDMD → C2` transfer fails in the short-$\Delta$ block: median excess $\Delta\chi^2_{\text{tr}} = 30.7\text{–}31.6$ (short-$\Delta$ residual $+2.40\text{ to }+2.49\,\sigma_m$), matching human cortex ($\Delta\chi^2_{\text{tr}} = 42.1\text{–}60.0$, $+2.59\text{ to }+3.42\,\sigma_m$).
2. **Direction B (Experimental Go/No-Go — Validated with Large-Cell Caveat):** Cross-window invariance **is restored in soma-dominated / packed-cell tissues** above a sharp crossover at **$\phi_{\text{soma}} \approx 0.65\text{–}0.70$**. For $\phi_{\text{soma}} \ge 0.80$ ($n = 205$ Sobol points), median $V_{\text{C2}} / V_{\text{CDMD}} = 1.082$ (IQR $0.925\text{–}1.171$), $V_{\text{CDMD}} / V_{\text{sphere}} \approx 0.91$, transfer excess $\Delta\chi^2_{\text{tr}}$ collapses to $2.1\text{–}2.4$, and low-$\kappa_m$ apparent $k_{io}$ drops to $2.0\text{ s}^{-1}$ (`0.0 s^-1` on pure spheres $R_s = 3, 6\,\mu\text{m}$). On `glioma_core` ($\phi_{\text{soma}}=0.90, R_s=7\,\mu\text{m}$), $V_{\text{CDMD}} = V_{\text{C2}} = 1.414\text{ pL}$ vs. $V_{\text{sphere}} = 1.437\text{ pL}$ ($V_{\text{ratio}} = 1.000$, $\Delta\chi^2_{\text{tr}} = 0.87$). **Caveat:** for very large cells ($R_s > 8.5\,\mu\text{m}$), $V_{\text{ratio}}$ dips to $0.822$ (`0.675–0.730` at $R_s = 9\text{–}10\,\mu\text{m}$) because $R_s^2 / (2 D_i) > \Delta_{\text{C2,short}} = 13\text{ ms}$ combined with $D_i < D_0 = 3.0\,\mu\text{m}^2/\text{ms}$.
3. **Explicit-3D Packed ECS (`x3d`) vs. Effective-Medium ECS (`twin`):** Explicit 3D extracellular obstacle hindrance ($n = 16$ pairs, RMS signal difference $\approx 0.010 \approx 0.9\,\sigma_m$) **does not rescue MADI**; it mildly reinforces the neurite artifact (median $\Delta V_{\text{ratio}} = -0.023$, $\Delta k_{io,\text{CDMD}} = +5.0\text{ s}^{-1}$, $\Delta\chi^2_{\text{tr}} = +2.2$).
4. **Resolution of the Human Amplitude-Asymmetry Mystery (`REPORT.md` §4.4):**
   - Unlike soma-free SMEX (which gave median $a_{\text{C2}} - a_{\text{CDMD}} = +0.006$), **3D finite-soma cortical neuropil reproduces the exact sign and magnitude of the human `a_profiled` asymmetry** (e.g., #1 human-like Sobol substrate `sobol_0800`: $a_{\text{CDMD}} = 1.101$, $a_{\text{C2}} = 0.967$, diff $-0.133$ vs. human `sub-03` $-0.137$ and `sub-02` $-0.182$).
   - **Calibrated $b_0$-anchored Bretthorst (`B2_shared` and `B2_4block`) eliminates this amplitude drift completely** on both humans ($\hat{S}_{0,\text{CDMD}} = 0.999\text{–}1.000$, $\hat{S}_{0,\text{C2}} = 1.001\text{–}1.002$, $|\Delta \hat{S}_0| \le 0.004$) and synthetic phantoms, while leaving the human volume shift ($V_{\text{ratio}} = 0.456\text{–}0.533$) and transfer failure ($\Delta\chi^2_{\text{tr}} = 42.2\text{–}60.0$) intact. Thus the `a_profiled` asymmetry was an unanchored-$b_0$ slope-absorption artifact caused by finite-soma + neurite mismatch, not a physical $S_0$ or TE/CSF offset.

---

## 1. Experimental Setup & Verification Self-Checks

- **Paired 3D Monte Carlo Phantoms:** 1,120 paired substrates evaluated identically on CDMD ($\delta = 8\text{ ms}, \Delta = 19/49\text{ ms}$, cols `[3,4,5,6,7,11,14,17,18]`) and Connectome 2.0 ($\delta = 6\text{ ms}, \Delta = 13/30\text{ ms}$, cols `[1..9]`): 1,024 Sobol points + 64 structured benchmarks (`point_id 1024..1087`) + 16 explicit-3D packed ECS (`x3d`) + 16 boundary-hit effective-medium twins (`twin`). All signals are already normalized to $S(b=0) = 1.0$ (`col 0`).
- **Voronoi MADI Libraries:** `work/lib_d8_D19-49_allb_rhoV2x.npz` and `work/lib_d6_D13-30_allb_rhoV2x.npz`, admissible mask `~is_free_water & (0.40 <= v_i <= 0.99)` ($N = 74,613$ entries, bit-identical parameter grids and quadrature prior weights $q$).
- **Three Amplitude/Likelihood Modes:**
  1. `a_fixed`: $a = 1.0$, $\sigma_m = 0.010934$ (MAP min-$\chi^2$ and quadrature-weighted Bayes posterior).
  2. `B2_b0_anchored`: Analytical $(S_0, \sigma)$ marginalization with explicit $b_0 = 1.0$ anchor weighted by volume counts $\omega$ ($n_{\text{dir}} = [32,64,64,64,64,32,64,64,64]$; CDMD shared $\omega_0 = 50$; C2 evaluated both as `B2_shared` with $\omega_0 = 86$ and as `B2_4block` with $m = 4$ independent AP-run amplitudes and $\omega_{0} = [22, 20, 19, 25]$, $N - m = 9$ in all cases).
  3. `a_profiled`: $a \in [0.80, 1.25]$ clipped LS (MAP) / flat-prior marginalized (Bayes) at $\sigma_m = 0.010934$.
- **Self-Checks Passed:**
  - **Zero NaNs:** 0 NaNs across all $4,480$ fitted rows $\times$ 20 core fitted columns.
  - **Bit-Exact Human Reference:** All 4 rows $\times$ 25 columns of `alternative_substrate_comparison/tables/human_reference.csv` reproduced to `max |diff| = 9.095e-13`.
  - **MC Noise Stability (64 paired replicates):** Median $S_{\text{se}} = 0.00072$ ($< 0.07\,\sigma_m$); across 64 independent replicates, median $|\Delta V_{\text{ratio}}| = 0.0008$ (`a_fixed`) and $0.0000$ (`B2_shared`), median $|\Delta\text{post\_}V_{\text{ratio}}| = 0.0124$ (95th pct $0.058$), median $|\Delta k_{io}| = 0.0\text{ s}^{-1}$.

---

## 2. Core Quantitative Findings

### Q1. Finite Cortical Somas vs. Glioma Archetypes (`a_fixed` & `B2_shared`)

| Archetype | $\phi_{\text{soma}}$ | $R_s$ ($\mu$m) | $\kappa_m$ ($\mu$m/ms) | $V_{\text{sphere}}$ (pL) | $V_{\text{CDMD}}$ (`a_fixed`) | $V_{\text{C2}}$ (`a_fixed`) | $V_{\text{ratio}}$ (`a_fixed` / `B2` / `a_prof`) | $k_{io}$ CDMD $\to$ C2 (`a_fixed`) | $\Delta\chi^2_{\text{tr}}$ CDMD$\to$C2 | Short-$\Delta$ res ($\sigma_m$) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `cortical_GM_kappa0` | 0.25 | 6.0 | 0.000 | 0.905 | 0.470 | 0.343 | **0.730 / 0.675 / 0.676** | 8 $\to$ 16 | **54.0** | **+3.34** |
| `cortical_GM` | 0.25 | 6.0 | 0.020 | 0.905 | 0.697 | 0.435 | **0.624 / 0.624 / 0.577** | 35 $\to$ 60 | **36.6** | **+2.71** |
| `cortical_GM_Rplus2` | 0.25 | 8.0 | 0.020 | 2.145 | 0.955 | 0.402 | **0.421 / 0.389 / 0.333** | 55 $\to$ 95 | **53.0** | **+3.32** |
| `deep_WM_kappa0` | 0.03 | 4.0 | 0.000 | 0.268 | 0.317 | 0.198 | **0.624 / 0.577 / 0.577** | 14 $\to$ 21 | **95.7** | **+4.24** |
| `glioma_core_kappa0` | 0.90 | 7.0 | 0.000 | 1.437 | 1.307 | 1.209 | **0.924 / 0.855 / 1.000** | 1 $\to$ 8 | **7.0** (1.9 in B2) | +0.70 |
| `glioma_core` | 0.90 | 7.0 | 0.030 | 1.437 | 1.414 | 1.414 | **1.000 / 0.924 / 1.000** | 17 $\to$ 16 | **0.87** | +0.39 |
| `glioma_core_Rplus2` | 0.90 | 9.0 | 0.030 | 3.054 | 2.455 | 1.792 | **0.730 / 0.730 / 0.731** | 17 $\to$ 40 | 5.0 | +0.94 |
| `madi_soma` ($R_s=6, \kappa=0$) | 1.00 | 6.0 | 0.000 | 0.905 | 0.882 | 0.955 | **1.082** | **0 $\to$ 0** | 5.8 | — |
| Human Cortex (`CDMD mag` / `C2 sub-02`) | — | — | — | — | 0.754 | 0.402 | **0.533 / 0.533 / 0.456** | 45 $\to$ 70 | **46.5** | **+2.98** |

See `figures/fig1_archetype_transfer_and_residuals.png`: `cortical_GM_kappa0` and `cortical_GM` mirror the human cortex short-$\Delta$ residual profile shell-for-shell, whereas `glioma_core` and `glioma_core_kappa0` collapse the transfer residuals to near zero.

### Q2. Phase Diagram Across $(\phi_{\text{soma}}, \kappa_m)$ (1,024 Sobol Substrates)

Binned medians (`a_fixed`; `B2_shared` and `a_profiled` agree within $\le 0.04$ across all bins; see `figures/fig2_phisoma_invariance_phase_diagram.png`):

| $\phi_{\text{soma}}$ bin | $n$ | Median $V_{\text{ratio}}$ | Median $\text{post\_}V_{\text{ratio}}$ | Median $V_{\text{CDMD}}/V_{\text{sphere}}$ | Median $\Delta\chi^2_{\text{tr}}$ | Median short-$\Delta$ res ($\sigma_m$) | Frac $V_{\text{ratio}} < 0.65$ | Frac $V_{\text{ratio}} \in [0.85, 1.20]$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.1]` | 102 | 0.533 | 0.563 | 0.484 | 18.1 | +1.84 | 85.3% | 2.9% |
| `(0.1, 0.2]` | 103 | 0.533 | 0.546 | 0.678 | 26.8 | +2.21 | 89.3% | 0.0% |
| `(0.2, 0.3]` | 102 | 0.577 | 0.584 | 0.781 | 28.9 | +2.35 | 71.6% | 2.0% |
| `(0.3, 0.4]` | 103 | 0.674 | 0.649 | 0.844 | 22.6 | +2.11 | 49.5% | 7.8% |
| `(0.4, 0.5]` | 102 | 0.730 | 0.722 | 0.854 | 17.3 | +1.79 | 36.3% | 24.5% |
| `(0.5, 0.6]` | 103 | 0.790 | 0.784 | 0.858 | 10.6 | +1.42 | 29.1% | 42.7% |
| **`(0.6, 0.7]` (crossover)** | 102 | **0.924** | **0.876** | **0.886** | **4.9** | **+0.93** | 20.6% | **62.7%** |
| `(0.7, 0.8]` | 102 | 1.000 | 0.959 | 0.902 | 2.1 | +0.40 | 11.8% | 73.5% |
| `(0.8, 0.9]` | 102 | 1.000 | 1.014 | 0.911 | 2.1 | +0.06 | 6.9% | 69.6% |
| `(0.9, 1.0]` | 103 | 1.082 | 1.080 | 0.906 | 2.9 | -0.57 | 1.9% | 68.9% |

- **Spurious exchange at low permeability ($\kappa_m \le 0.005\,\mu\text{m/ms}$, `a_fixed`):** Median $k_{io}$ (CDMD / C2) falls monotonically with $\phi_{\text{soma}}$: `18.5 / 26.0` ($\phi \le 0.2$) $\to$ `13.0 / 21.0` ($0.2\text{–}0.4$) $\to$ `8.0 / 16.0` ($0.4\text{–}0.6$) $\to$ `4.0 / 7.0` ($0.6\text{–}0.8$) $\to$ **`2.0 / 2.0` s$^{-1}$** ($0.8\text{–}1.0$).
- **Large-cell boundary within $\phi_{\text{soma}} \ge 0.75$:** Median $V_{\text{ratio}}$ is $1.000$ ($R_s \in [3, 5]\,\mu\text{m}$), $1.170$ ($5\text{–}7\,\mu\text{m}$), $1.168$ ($7\text{–}8.5\,\mu\text{m}$), and drops to $0.822$ ($8.5\text{–}10\,\mu\text{m}$, $\text{post\_}V_{\text{ratio}} = 0.778$) as the intracellular diffusion time $R_s^2 / (2 D_i)$ exceeds $\Delta_{\text{C2,short}} = 13\text{ ms}$.

### Q3. Explicit-3D Packed ECS (`x3d`) vs. Effective-Medium Twins (`twin`)

Across the 16 paired substrates ($v_i \le 0.72$, $f_s \le 0.30$, including `cortical_GM` and `infiltrated_edema`; see `figures/fig3_x3d_vs_effective_ecs.png` Panels A–B):
- Signal RMS difference (`x3d - twin`): median `0.0097` (CDMD) and `0.0103` (C2).
- `V_ratio`: median `0.577` (`x3d`) vs. `0.624` (`twin`) in `a_fixed` (paired median $\Delta V_{\text{ratio}} = -0.023$, IQR $-0.058$ to $+0.033$; `B2_shared` $-0.024$; `a_profiled` $-0.035$).
- Apparent exchange & transfer: `x3d` raises median $k_{io,\text{CDMD}}$ by $+5.0\text{ s}^{-1}$ (`a_fixed`), $+4.5\text{ s}^{-1}$ (`B2_shared`), $+4.0\text{ s}^{-1}$ (`a_profiled`), and increases transfer excess $\Delta\chi^2_{\text{tr}}$ by $+2.2\text{ to }+3.9$.
- Amplitude $\hat{S}_0$ under `B2_shared` is unchanged ($|\Delta \hat{S}_0| \le 0.0003$).

### Q4. Human 18-Shell Resemblance & Bretthorst `B2` Amplitude-Asymmetry Resolution

- **Closest 3D Neuropil Matches to Human Cortex (`CDMD mag 2nd-moment` + `C2 sub-02`):**
  1. `sobol_0800`: $v_i = 0.826, \phi_{\text{soma}} = 0.168, R_s = 6.42\,\mu\text{m}, \kappa_m = 0.031\,\mu\text{m/ms}, D_i = 2.19\,\mu\text{m}^2/\text{ms}$ (18-shell $\chi^2 = 11.84$; MADI $V_{\text{ratio}} = 0.493$, `a_profiled` $a_{\text{CDMD}} = 1.101$, $a_{\text{C2}} = 0.967$, $\Delta a = -0.133$).
  2. `sobol_0628`: $v_i = 0.700, \phi_{\text{soma}} = 0.169, R_s = 7.23\,\mu\text{m}, \kappa_m = 0.015, D_i = 1.80$ ($\chi^2 = 13.17$; $V_{\text{ratio}} = 0.421$, $\Delta a = -0.114$).
  3. `cortical_GM` (a priori benchmark): $v_i = 0.700, \phi_{\text{soma}} = 0.250, R_s = 6.00\,\mu\text{m}, \kappa_m = 0.020, D_i = 2.00$ ($\chi^2 = 13.54$; $V_{\text{ratio}} = 0.624$, $\Delta a = -0.324$).
- **Human `B2` Comparison (`B2_shared` vs. `B2_4block` vs. `a_profiled`; see `figures/fig3_x3d_vs_effective_ecs.png` Panel C):**
  - Across all 7 human pairs (`CDMD mag/real` $\times$ `C2 sub-02`, `sub-03`, `sub-01pre`), `B2_shared` ($\omega_0 = 86$) and `B2_4block` ($m=4, \omega_0 = [22, 20, 19, 25]$) produce **nearly identical** estimates: $V_{\text{ratio}} = 0.456\text{–}0.533$, $\text{post\_}V_{\text{ratio}} = 0.476\text{–}0.509$, $k_{io} = 45 \to 70\text{–}95\text{ s}^{-1}$, $\Delta\chi^2_{\text{tr}} = 42.2\text{–}60.0$, implied per-direction noise $\hat{\sigma}_{\text{dir}} = 0.037\text{–}0.044$ (CDMD) and $0.021\text{–}0.024$ (C2), and $\hat{S}_0 = 0.999\text{–}1.002$ ($\Delta \hat{S}_0 = +0.001\text{ to }+0.004$).
  - Comparing `a_profiled` ($\Delta a = -0.108\text{ to }-0.182$) against `B2` ($\Delta \hat{S}_0 = +0.001\text{ to }+0.004$) proves that the §4.4 amplitude asymmetry disappears as soon as $b_0$ is anchored with its true scan count, while the cross-window volume collapse remains completely unchanged.

---

## 3. Implications for Direction A & Direction B

- **Direction A (Paper Mechanism):** The failure of Voronoi MADI in human cerebral cortex is **not** an artifact of omitting finite somas in analytical SMEX, nor of ignoring explicit 3D ECS tortuosity, nor of unanchored $S_0$ normalization. Even in realistic 3D finite-soma cortical neuropil ($\phi_{\text{soma}} \approx 0.15\text{–}0.35$), the dominant neurite fraction ($65\text{–}85\%$ of intracellular space) breaks the closed-cell Voronoi assumption and forces MADI to track diffusion time ($V_{\text{C2}} / V_{\text{CDMD}} \approx 0.55\text{–}0.58$) and invent exchange at $\kappa_m = 0$.
- **Direction B (Experimental Go/No-Go):** **GO** for soma-dominated cellular systems (packed cell pellets, spheroids, high-cellularity glioma cores with $\phi_{\text{soma}} \ge 0.70\text{–}0.80$ and cell radii $R_s \lesssim 8.5\,\mu\text{m}$), where Voronoi MADI recovers cross-window volume invariance ($V_{\text{ratio}} \approx 1.0$), eliminates spurious zero-permeability exchange, and passes frozen-entry cross-protocol transfer.
