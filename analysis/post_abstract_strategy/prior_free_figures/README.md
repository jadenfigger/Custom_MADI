# Prior-free posterior figures (FIG1): CDMD vs Connectome 2.0

Run from the repository root:

    PYTHONUTF8=1 python analysis/post_abstract_strategy/prior_free_figures/make_prior_free_figures.py

Outputs (this folder): `fig1_cortex.png/.pdf`, `fig2_deepgrey.png/.pdf` (300 dpi PNG), `prior_free_curves.csv` (every plotted curve), `prior_free_summary.csv` (medians, intervals, best entries).

## Definitions

- **Likelihood**: for each library entry e, chi2_e = sum over shells ((m - S_e)/SIGMA_M)^2, SIGMA_M = 0.010934 (a tolerance, not thermal noise). Amplitude fixed at 1. L_e = exp(-(chi2_e - min chi2)/2).
- **Equal-weight density (primary, filled/solid)**: weight of entry e = L_e x (k_io node width). This is the posterior for a prior uniform in (k_io, log10 rho, log10 V) on the library support (0.40 <= v_i <= 0.99). It replaces the library's physical weights q. Per-entry weights are equal across the 127 log rho and 127 log V nominal cells, so each cell has equal prior weight.
  - k_io: mass per node divided by node width (midpoint cells, closed at 0 and 125). Plotted per unit k_io.
  - rho, V: mass per log10 cell divided by the cell width (0.0238 and 0.0341 decades). Plotted per decade, so the area is 1.
  - Plotted as unsmoothed grid-cell step densities.
- **Profile likelihood (dotted/dash-dot)**: exp(-(min chi2 over entries in the grid value - global min chi2)/2). It uses no prior. The line is scaled to its own dataset's equal-weight peak height so the shape is visible; the absolute height carries no meaning.
- **Profile 95% interval**: grid values with delta chi2 <= 3.84 (min and max of those nodes). Grid-limited.
- **Equal-weight 95% interval**: 2.5% and 97.5% quantiles of the equal-weight posterior on realised entry values. Median is also equal-weight.
- **Prior (grey)**: the library prior q alone (the abstract's prior, for reference). Both libraries have identical q.
- **Abstract-style q posterior**: q x L. Computed for the check only, in `prior_free_curves.csv` (curve `abstract_q_posterior_check`), not plotted.

## Data sources

| Figure | Dataset | Signal | Source file (column / row label) |
|---|---|---|---|
| Cortex | CDMD sub-002 | anatomical cortex ROI, real-valued, 60,786 voxels, 9 shells | `cortical_decay_figures/shell_signals_and_residuals.csv`, column `observed` |
| Cortex | Connectome 2.0 sub-01 | cortex-like subset, preprocessed magnitude, 15,901 voxels, 9 shells | same file, rows `Connectome 2.0 sub-01`, column `observed` |
| Deep grey | CDMD sub-002 | magnitude 2nd-moment `[striatum-like tail]`, class median | `work/window_test_matched_signals.csv`, column `CDMD mag mag 2nd-moment [striatum-like tail]` |
| Deep grey | Connectome 2.0 sub-01 | preprocessed magnitude 2nd-moment `[striatum-like tail]`, class median | `work/preproc_test_signals.csv`, column `C2 sub-01pre mag 2nd-moment [striatum-like tail]` |

Libraries: `work/lib_d8_D19-49_allb_rhoV2x.npz` (CDMD: Delta 19/49 ms, delta 8 ms) and `work/lib_d6_D13-30_allb_rhoV2x.npz` (C2: Delta 13/30 ms, delta 6 ms), both 2x rho/V refined, 74,613 entries (51 k_io nodes x 1,463 rho/V pairs).

Protocols (abstract convention): short-Delta 2400, 4750, 6000; long-Delta 2300, 4250, 6750; mixed short 2400, 6000 + long 4250; all nine (short 1500, 2400, 3450, 4750, 6000; long 2300, 4250, 6750, 9850).

Colours follow the abstract script (short = A1 blue, long = A2 light blue, mixed = A3 vermillion, all nine = A8 dark grey). Datasets are separated by line style: CDMD solid/filled, C2 dashed.

## Caveats

- Single subjects (CDMD sub-002, C2 sub-01). Class medians, not voxels. No cohort or within-subject spread is represented.
- The amplitude is fixed at 1 and SIGMA_M is a tolerance. The intervals are conditional on these choices and the library support.
- Discrete grid: rho and V nodes are log-spaced (127 each), k_io is piecewise (1 unit to 30, then 5). Profile intervals are grid-limited, and the mapping from node to realised value shifts by up to ~0.005 decades.
- The k_io library is not k2x refined (only rho/V 2x). The abstract's k_io numbers used the k2x library in some versions, so k_io comparisons are approximate.
- Equal weight in k_io is applied per unit k_io (width-weighted nodes), which matches a continuous uniform prior. An alternative (equal weight per node index) would shift k_io mass toward the high-k nodes, which are wide.
- The CDMD cortex ROI is real-valued, while the CDMD deep-grey class is magnitude. The C2 cortex and deep-grey use different class rules. Signal processing differs between the two figures, so compare within a row, not across figures.
- The striatum-like tail class is not the abstract's putamen region average. The abstract's putamen panel used a different signal.
- Profile scaling is for shape only.
- The equal-weight prior is not the abstract's physical prior. Its effect is largest in the weakly constrained protocols (short-Delta or long-Delta only, k_io in particular). In the all-nine rows, the likelihood dominates and equal-weight and q medians agree within about 0.01 decades.
