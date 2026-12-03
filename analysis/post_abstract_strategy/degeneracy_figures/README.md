# FIG3: degeneracy figures

Script: `make_fig3_degeneracy.py` (run `PYTHONUTF8=1 python make_fig3_degeneracy.py`). Reads the CDMD and Connectome 2.0 libraries and the measured signals; writes only into this folder.

## What the parameters mean
- rho*V = v_i, the packing (intracellular) fraction. ln(rho*V) = ln v_i.
- rho/V = "size versus count". At fixed packing, few large cells and many small cells differ in ln(rho/V).
- In (ln rho, ln V) constant-v_i curves are straight lines of slope -1. Moving along such a line changes ln(rho/V) only. Moving across it changes ln(rho*V) only.

## Figure A (`FIG3A_posterior_heatmap_prior.*`, `FIG3A_posterior_heatmap_prior_free.*`)
Posterior weight per library node in (ln rho, ln V), summed over k_io, one panel per protocol (Delta19 only, Delta49 only, mixed, all nine). Shared log colour scale. Weight = exp(-chi2/2) times the library prior q (prior version), or equal per entry (prior-free version). Sigma = 0.010934 per shell, amplitude fixed at 1. White lines: support edges v_i = 0.40 and 0.99. Grey dashed: v_i = 0.5, 0.7, 0.9. Cyan star: posterior mean. Green x: nine-shell MAP. Panel titles give posterior SD along each axis.

## Figure A rotated (`FIG3A_rotated_heatmap.*`)
Same prior-weighted posterior, plotted with x = ln(rho/V) and y = ln(v_i), y limited to the support ln(0.40) to ln(0.99). Single-Delta data give a horizontal streak: packing is fixed, size is not. Mixed and nine-shell data give a spot.

## Figure B (`FIG3B_rotated_posterior.*`)
Same posterior in x = ln(rho/V) and y = ln(rho*V). Horizontal lines are constant v_i. Contours: 68% (solid) and 95% (dashed) HPD from a smoothed 2D histogram (bin 0.10, Gaussian 1.5 bins). Top and right marginals: protocol colours, prior in grey. Legend gives SD along each axis and the ratio to the prior SD.

## Figure C (`FIG3C_fisher_walk_and_chi2_profiles.*`, data in `FIG3C_fisher_walk_and_chi2_profiles.csv`)
- (a), (b): Fisher matrix in (ln rho, ln V) at 13 points along the constant-v_i line through the nine-shell MAP (k_io 90, ln v_i = -0.039). Local quadratic regression of ln S over the 25 nearest library nodes at the same k_io. Indicative only: the library is an irregular grid, and the result depends on the neighbour count.
- (c): profile over all k_io. Entries with |ln v_i - nine-shell ln v_i| <= half a grid step (0.027, grid step 0.054). Bins of width one grid step in x = ln(rho/V). Plotted: min delta chi2 per bin. Empty bins are gaps.
- (d): profile over all k_io. Entries with |x - nine-shell x| <= 0.108 (the tolerance was widened from half a grid step until at least 90% of the bins in y = ln v_i were populated). Bins of width one grid step in y. Plotted: min delta chi2 per bin.
- Both axes are log-scaled and clipped at 1e-2 and 1e3. The dotted line marks delta chi2 = 3.84.
- Reading: a flat-bottomed valley along x in (c) means degenerate size versus count at fixed packing. A steep wall along y in (d) means packing is identified.

## Figure D (`FIG3D_rotated_CDMD_vs_C2_nine_shell.*`, `FIG3D_summary.csv`)
Nine-shell rotated posterior for CDMD (delta 8 ms; Delta 19/49 ms) next to Connectome 2.0 (delta 6 ms; Delta 13/30 ms, same b-values). Both use the same rotated axes.
- Measured signals: CDMD column "CDMD mag mag 2nd-moment [cortex-like tail]" (window_test_matched_signals.csv). C2 column "C2 sub-01pre mag 2nd-moment [cortex-like tail]" (preproc_test_signals.csv). No "P-own" column exists in that file; the sub-01pre cortex-like column is the closest match.
- The two spots: CDMD at x = 0.58, y = -0.070. C2 at x = 1.66, y = -0.169. The C2 spot sits at a larger ln(rho/V) and a somewhat lower ln(v_i). The gap is about 1.1 in x and about 0.1 in y; the SD along y is 0.037 (CDMD) and 0.066 (C2), so the offset in y is roughly one to two SD.

## Numbers
Full numbers: `FIG3A_summary.csv`, node-level weights `FIG3A_node_weights.csv`.

Prior SD: ln(rho/V) 3.999, ln(rho*V) 0.256.

| Protocol | SD x=ln(rho/V) | ratio | SD y=ln(rho*V) | ratio | neff |
|---|---|---|---|---|---|
| Delta19 only | 1.119 | 0.280 | 0.152 | 0.593 | 699 |
| Delta49 only | 2.618 | 0.655 | 0.128 | 0.499 | 798 |
| Mixed | 0.634 | 0.158 | 0.121 | 0.471 | 208 |
| All nine | 0.395 | 0.099 | 0.037 | 0.146 | 27 |

Ratios are not directly comparable to the earlier quoted values (ln(rho/V) 0.31-0.61 single-Delta, 0.09-0.19 mixed, 0.04-0.08 nine shells). Those were medians over 8,400 voxels in 14 subjects using the coarse library. The numbers here come from one class-median signal on the refined library, with fixed amplitude. The nine-shell ratio here (0.10) sits above their 0.04-0.08 range. The prior-ratio numbers differ for these reasons, not because of a computing error.

Ratios also make x look tighter, because the x prior is about 16 times wider than the y prior. In absolute SD, y (packing) is the tightest direction for every protocol.

## Limitations and flags
- The library nodes are NOT a regular (ln rho, ln V) lattice: 1463 nodes, each with a unique V and rho = v_i/V. Neighbour finite differences are therefore undefined; Fisher uses local regression.
- Fisher angles depend on the neighbour count. At k=25 they are 2-12 degrees; at k=150 they are 6-15 degrees. Delta49-only weak SD is unstable (1.4 to 36 across k). Panels (a) and (b) are indicative only.
- Panel (c) profile curves have gaps where bins are empty, so they are not fully connected lines.
- Single-Delta chi2 minima are essentially zero (3 shells against 2 free parameters per entry), so the posterior width, not the MAP, carries the information.
- Colours are close matches to the abstract palette, not exact values.
