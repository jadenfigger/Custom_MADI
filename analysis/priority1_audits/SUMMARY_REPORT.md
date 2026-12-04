# Priority 1 Decisive In-Repo Audits — Executive Summary Report

**Verification Sign-Off:** **PASS** across all five workstreams (`preflight`, `P1.1`, `P1.2`, `P1.3`, `P1.4`). Independent Phase 3 auditing ([verified_p1_metrics.json](verified_p1_metrics.json)) confirmed 36/36 exact internal consistency checks, zero `NaN`/`Inf` or unit defects, zero superseded-file references, and machine-precision reproducibility on all spot-checked CPU derivations. Two `task.txt` sub-bullets are honestly documented as **PARTIAL** (noted in §6 below); all other deliverables are **DONE**.

---

## 1. What Changed After Priority 0 Fixes (`P1.1`)

Priority 0 removed three major confounds from the Connectome 2.0 (`C2 sub-01`) comparison: switching DWI preprocessing to harmonized `mag none` (eliminating the `b = 50` second-moment artifact), replacing circular diffusion-derived masks with `T1w` anatomical FreeSurfer masks (42,655 cortical GM voxels; 22,302 deep WM voxels), and correcting `--fit-s0` bounded amplitude profiling.

With those confounds removed, **the cross-scanner `CDMD → C2` discrepancy persists and is decisively structural rather than a preprocessing artifact**:
- **Independent harmonized `C2` fits (`_rhoV2x`, full anatomical masks):** Cortical GM Bayes median volume is $V = 0.395\text{ pL}$ (IQR $0.346\text{–}0.456$, block-bootstrap 95% CI $[0.392, 0.398]$) with $k_{\text{io}} = 72.7\text{ s}^{-1}$ (IQR $56.2\text{–}89.1$, 95% CI $[71.6, 73.7]$) under fixed $S_0$. Enabling corrected `--fit-s0` shifts GM slightly to $V = 0.378\text{ pL}$, $k_{\text{io}} = 78.2\text{ s}^{-1}$, with median `MAP` amplitude $0.926$ (IQR $0.730\text{–}1.054$; 9.1% hitting the $0.5$ lower bound). Deep WM fixed-$S_0$ Bayes medians are $V = 0.290\text{ pL}$ and $k_{\text{io}} = 41.3\text{ s}^{-1}$.
- **Frozen `CDMD → C2` posterior-predictive transfer:** Projecting 14-subject CDMD cortical GM parameters onto `C2`'s 14 in-support shells (excluding $b = 13{,}500$ and $17{,}800\text{ s/mm}^2$ outside library support) yields excess $\chi^2 = 99.11$ (fixed $S_0$) / $100.21$ (free amplitude) in $\sigma_m$ units for GM, and $414.85$ / $416.33$ for WM.
- **14-subject CDMD LOSO nuisance tiers (`T0/T1/T2`, 6 ROIs):** Replacing homoscedastic $\sigma_m = 0.010934$ (`T0`) with the $b=0$-propagated diagonal thermal proxy (`T1`, median $\sigma = 0.007213$) narrows cortical GM 90% credible intervals to $0.39\times$ ($k_{\text{io}}$), $0.44\times$ ($\rho$), and $0.42\times$ ($V$). Adding LOSO-fitted structured discrepancy (`T2`, $\Sigma_{\text{thermal}} + \hat{\Sigma}_{\text{disc}}^{\text{LOSO}}$) leaves GM point estimates stable ($k_{\text{io}} = 67.08\text{ s}^{-1}$, $V = 0.754\text{ pL}$, $\rho = 1.152\times 10^6/\mu\text{L}$ canonical; $67.76\text{ s}^{-1}$, $0.766\text{ pL}$, $1.132\times 10^6/\mu\text{L}$ `_rhoV2x`) while inflating $k_{\text{io}}$ 90%-interval widths to $1.30\times$ (canonical) and $1.19\times$ (`_rhoV2x`) relative to `T0`.

---

## 2. Within-CDMD $\beta$-Profile & Numerical Timing Surface (`P1.2`)

Holding $\delta = 8\text{ ms}$ fixed across $\Delta = 19$ vs. $49\text{ ms}$ eliminates inter-scanner confounds:
- **Cortical GM vs. WM scaling separation:** Across all 14 real CDMD subjects (full-ROI means), cortical GM clusters tightly around $\beta = 0$ (median $\hat{\beta} = +0.1$, range $[-0.2, +0.2]$, median $\Delta\chi^2(0) = 0.275$, width $0.4$), whereas cerebral WM shifts systematically negative (median $\hat{\beta} = -0.4$, range $[-1.0, -0.2]$, median $\Delta\chi^2(0) = 1.548$, width $0.6$).
- **Synthetic 100-draw noisy controls:** Closed-cell MADI draws fall inside the human GM $\beta$-range $95\%$ of the time (WM range: $10\%$); impermeable sticks (`SMEX` $t_{\text{ex}} = \infty$) fall inside the human WM range $88\%$ of the time (GM range: $24\%$).
- **Exact numerical surface (`surface.csv`, 72 `SMEX` tissues × 805 stored $(\delta,\Delta)$ pairs):** Confirmed the localization crossover at `C2` high-$b$ short-$\Delta$ ($G = 460.1\text{ mT/m}$, $l_g = 2.90\,\mu\text{m} < l_\delta = 4.24\,\mu\text{m} < R = 5.80\,\mu\text{m}$), where matched `SMEX` effective volume drops to median $V_{\text{fit}} = 0.169\text{ pL}$ at $(\delta=6, \Delta=13\text{ ms})$.

---

## 3. GM GPU Monte Carlo & Microphysics Audits (`P1.3`)

- **50 off-grid GM GPU MC ground-truth points (300,000 axis-walks/point):** On the 9 acquired CDMD shells, `2×` `_rhoV2x` + log-PCHIP interpolation yields median $|\Delta S| = 0.091\,\sigma_m$ ($0.152\,\sigma_{\text{th}}$) and max $0.488\,\sigma_m$ ($0.945\,\sigma_{\text{th}}$). On `C2` (`Clough–Tocher`/RBF + log-PCHIP), the 9 fitted shells have median $0.092\,\sigma_m$ ($0.231\,\sigma_{\text{th}}$) and max $0.506\,\sigma_m$ ($1.374\,\sigma_{\text{th}}$); the 4 held-out low-$b$ shells have max $0.506\,\sigma_{\text{th}}$. Because median MC SE ($\sim 0.0012\text{–}0.0014$) exceeds median $|\Delta S|$ ($\sim 0.0010$), these are conservative upper bounds on true interpolation error.
- **Multi-$\delta$ 20-PC generalization:** A 20-PC basis trained solely at $\delta = 8\text{ ms}$ reconstructs $\delta = 6\text{ ms}$ library nodes to worst-column max $0.0101\,\sigma_m$ (entry-held-out) and $0.0099\,\sigma_m$ (geometry-held-out).
- **ECS cleft-tunneling step-size bias (`t_s = 1.0, 0.5, 0.25 µs`):** At moderate tight packing ($v_i = 0.92, V = 0.8\text{ pL}$), $t_s = 1.0\,\mu\text{s}$ stays within $1.00\,\sigma_m$ of $0.25\,\mu\text{s}$. However, in the tightest corner ($v_i = 0.96, V = 0.4\text{ pL}, k_{\text{io}} = 25\text{ s}^{-1}$), $t_s = 1.0\,\mu\text{s}$ exhibits a **statistically decisive positive bias** of $+0.0408$ ($3.733\,\sigma_m$, $7.16\,\sigma_{\text{th}}$ CDMD / $7.39\,\sigma_{\text{th}}$ C2, $z = 19.55$) — coarser steps under-attenuate narrow clefts. Halving to $t_s = 0.5\,\mu\text{s}$ cuts the worst-case bias $\sim 3\times$ to $0.0133$ ($1.219\,\sigma_m$, $2.43\,\sigma_{\text{th}}$).
- **Detailed-balance $D_i < D_e$ prototype vs. `Test C`:** Implementing Fieremans et al. (2010) detailed balance ($p_{i\to e}/p_{e\to i} = \sqrt{D_e/D_i}$) on exact MADI Voronoi geometry ($V = 0.75\text{ pL}, v_i = 0.88$) passed the unpulsed $b=0$ equilibrium gate ($|z(64\text{ ms})| \le 1.48$, flux ratio $0.9998\text{–}1.0001$, whereas naive symmetric $p_{e\to i}=p_{i\to e}$ drifted $+27.94\text{ SE}$ at $(1.5, 3.0)$) and matched the canonical library at equal $D = 3.0$ to $\le 0.00236$ ($0.22\,\sigma_m$). Against `Test C` 13-shell `L8_noB50`, **hindered $D_i < D_e < 3.0$ worsens the low-$b$ failure monotonically**: fixed-$S_0$ GM-median $\chi^2$ rises from $15.26$ at $(3.0,3.0)$ to $17.31$ at $(2.0,3.0)$, $40.22$ at $(2.0,2.2)$, $50.73$ at $(1.5,3.0)$, and $119.76$ at $(1.5,2.2)$ (voxel median $94.11 \to 206.77$ vs. canonical full-library $22.02$), with every pair pinned at the $k_{\text{io}} = 70\text{ s}^{-1}$ grid ceiling.

---

## 4. 14-Subject Springer Reconciliation & Provenance (`P1.4`)

- **Forward-library equivalence:** Our universal library matches MADI I Fig. 4a curves to median $|\Delta S| = 0.00236$ and reproduces MADI II Fig. 2a decays cleanly.
- **Full-cohort `L2s_D49` vs. `A8` (28,000 pooled cortical GM voxels across 14 subjects):** Single-$\Delta$ low/mid-$b$ (`L2s_D49`) unweighted `MAP` reproduces Springer's bimodal cortical $V$ histogram — $49.99\%$ ($13{,}997/28{,}000$) of voxels fall in $V \ge 3\text{ pL}$ — and forces $k_{\text{io}}(\text{GM}) < k_{\text{io}}(\text{WM})$ in **14/14 subjects**. Switching to `L2s` `Bayes` reduces $V \ge 3\text{ pL}$ to $15.16\%$ ($4{,}246/28{,}000$) and `0/14` inverted subjects; adding multi-$\Delta$ + high-$b$ (`A8`) virtually eliminates the high-$V$ branch ($0.04\%$ `MAP`, $0.15\%$ `Bayes`, `0/14` inverted).
- **Provenance lock:** All-9 scan-rescan `wCV` is locked at **$4.6\%$ ($\rho$) / $5.1\%$ ($k_{\text{io}}$)** for `_rhoV2x` vs. **$4.5\%$ / $5.2\%$** for the canonical library. Previously quoted amplitude $1.11 \pm 0.06$ and pre-refit prior-free sets remain flagged as unverified and must not be cited.

---

## 5. Locked Manuscript Numbers

| Domain | Metric | Locked Value | Source |
| :--- | :--- | :--- | :--- |
| **P1.1 CDMD GM** | Canonical `T0` / `T2` $k_{\text{io}}$; `T2/T0` 90%-width ratio | $69.39$ / $67.08\text{ s}^{-1}$; $1.30\times$ (`_rhoV2x`: $1.19\times$) | `p1_1/subject_tier_summary.csv` |
| **P1.1 C2 GM/WM** | Harmonized fixed-$S_0$ Bayes $V$, $k_{\text{io}}$ (GM / WM) | $0.395\text{ pL}$, $72.7\text{ s}^{-1}$ / $0.290\text{ pL}$, $41.3\text{ s}^{-1}$ | `p1_1/c2_full_fit_summary.csv` |
| **P1.1 Transfer** | Frozen `CDMD → C2` excess $\chi^2$ ($\sigma_m$, fixed $S_0$) | GM: $99.11$; WM: $414.85$ | `p1_1/c2_full_transfer_residuals.csv` |
| **P1.2 Scaling** | Within-CDMD $\hat{\beta}$ median [range] (GM / WM) | $+0.1\,[-0.2,0.2]$ / $-0.4\,[-1.0,-0.2]$ | `p1_2/metrics.json` |
| **P1.3 Interp / PCA** | Off-grid max $|\Delta S|/\sigma_m$ (CDMD / C2); 20-PC $\delta_8\to\delta_6$ | $0.488$ / $0.506$; $\le 0.0101\,\sigma_m$ | `p1_3/metrics.json` |
| **P1.3 Cleft $t_s$** | Max $|\Delta S|$ ($1.0$ / $0.5$ vs. $0.25\,\mu\text{s}$ at $v_i=0.96,V=0.4$) | $0.0408$ ($3.73\,\sigma_m$) / $0.0133$ ($1.22\,\sigma_m$) | `p1_3/cleft_metrics.json` |
| **P1.3 $D_i < D_e$** | `Test C` fixed-$S_0$ GM-med $\chi^2$: $(3.0,3.0) \to (1.5,2.2)$ | $15.26 \to 119.76$ (all hit $k_{\text{io}}=70\text{ s}^{-1}$) | `p1_3/db_testc_comparison.csv` |
| **P1.4 Springer** | Cortical $V \ge 3\text{ pL}$ (`L2s MAP` / `A8 MAP`); $k_{\text{io}}(\text{GM})<\text{WM}$ | $49.99\%$ / $0.04\%$; `14/14` vs. `0/14` | `p1_4/metrics.json` |
| **P1.4 wCV** | Reconciled all-9 `wCV` (`_rhoV2x` / canonical) | $4.6\%/5.1\%$ / $4.5\%/5.2\%$ | `p1_4/provenance_reconciliation.json` |

---

## 6. Documented Caveats & Partial Items

1. **P1.1 LOSO (`PARTIAL`):** Uses a $b=0$-propagated thermal proxy (median $\sigma = 0.007213$) on 100 sampled voxels/ROI/subject with a plug-in PSD-projected residual second moment rather than `ses-01`/`ses-02` rescan variance on all voxels.
2. **P1.2 Phase Kurtosis (`PARTIAL`):** Uses a finite-$b$ ensemble cumulant proxy $K(0\dots 1000/1500/2000)$ on $k_{\text{io}}=0$ row 12904 (which includes ECS walkers and is window-dependent) because raw walker phase moments are not stored in the library.
3. **P1.3 Boundaries:** Off-grid interpolation errors include MC noise floors (upper bounds); `C2` $b=50$ was not simulated; cleft runs share geometries but use independent Brownian paths across $t_s$; and the detailed-balance `Test C` check probes one fixed geometry ($V=0.75\text{ pL}, v_i=0.88, k_{\text{io}}\le 70\text{ s}^{-1}$) rather than a full 3-D library refit.
