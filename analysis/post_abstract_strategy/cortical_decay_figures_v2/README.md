# Cortical decay figures, version 2

Regenerate with `PYTHONUTF8=1 python analysis/post_abstract_strategy/cortical_decay_figures_v2/make_figures_v2.py` from the repository root (about a minute). It reads only the original folder's CSVs (read-only) and the refined libraries `work/lib_d8_D19-49_allb_rhoV2x.npz` and `work/lib_d6_D13-30_allb_rhoV2x.npz`. No Monte Carlo, no 4D images, no SMEX refits. The script checks that the cell curves reproduce all 36 original predictions and that the fitted entries reproduce the original χ² (1.2522 and 1.0430).

Style used throughout: CDMD is blue and Connectome 2.0 is orange; models are solid (cell library) and dashed (SMEX); short and long Δ are circles and squares; residuals are in σₘ = 0.010934.

| Figure (PNG and PDF) | What it shows | Takeaway (title) | Data sources | Changed relative to original |
|---|---|---|---|---|
| `01_matched_decay_v2` | Observed shell medians at short and long Δ, plus Connectome 2.0 ÷ CDMD at matched b | At matched b, Connectome 2.0 ÷ CDMD is 0.91-1.01 at short Δ, 0.55 at b = 9850 | `shell_signals_and_residuals.csv` (observed) | Replaces `01_matched_decay`. Colour is now per dataset (the original used it per dataset too, but the other figures did not). Adds a ratio row. Caveat in subtitle: datasets differ in subject, timing, pulse, TE and ROI. |
| `02_separate_fits_v2` | Separate fits to nine shells per subject, cell curve, SMEX points, 95% cell intervals, residuals | Separate fits: residuals stay within 0.7 σₘ for both models | CSVs; cell curves from `work` libraries; checked against CSV | Replaces `02_separate_fits`. Colour now means dataset everywhere (original used it for Δ). Model style is fixed (solid = cell, dashed = SMEX). SMEX drawn through its nine shell predictions, not a dense curve, because the dense SMEX forward model was not imported. Residual scale is shared with figure 03. Parameter box moved out of the data. |
| `03_transfer_predictions_v2` | Each fit taken from the other subject and evaluated at the target's timings, with residuals | Transferred fits miss the other subject's shells by up to 3.2 σₘ | CSVs; cell curves from target-protocol libraries (checked against CSV) | Replaces `03_transfer_predictions`. Same style as 02. Residual scale identical to 02, so the two are directly comparable. Source note states which subject's entry is used. |
| `04_model_comparison_v2` | χ² per shell for separate, joint and both transfer directions, both voxel selections | SMEX transfers best on whole-brain classes; on the cortex ROI the gain is small | `model_scores.csv` | Replaces `04_model_comparison`. Original plotted raw χ² sums, which compared 18-shell and 9-shell totals on one axis. Now divided by shell count, with a reference line at 1 (one σₘ). Notes that M2 equals M1 when its stick fraction is 0, and that M3 has four continuous parameters, so raw χ² is not complexity-matched. |
| `05_signal_vs_diffusion_time` (new) | Predicted signal from each cell entry at both protocols (δ 8 ms CDMD timings, δ 6 ms Connectome timings), with observed points | CDMD-fitted cell: S(30)/S(13) = 1.19-1.31 at Connectome timings; data 0.81-0.91 | `work` libraries (prediction) and CSV (observed); interpolated observed ratio in `derived_timing_ratios.csv` | New. Shows finding (a) on one axis. Predictions at the other protocol's timings use that protocol's δ and library, with the entry matched by (k_io, ρ, V). |
| `06_cell_volume_profile` (new) | For each nominal V node (100 per dataset, full library range 0.04-100 pL), the lowest χ² over all (k_io, ρ) at that node, for each dataset's own data; dashed line at min χ² + 3.84 per dataset | Two wells: best V 0.815 pL (CDMD) and 0.402 pL (Connectome 2.0) | `work` libraries (`nominal_Vs`, same filter as `pas.Lib`) and CSV observed; table in `derived_v_profile.csv` | New. Grouped by nominal V node (not realised V, which gives many groups per node). Full V range shown; an earlier draft clipped the axis to 0.28-1.1 pL and hid the rest. Within min + 3.84: CDMD 0.596-0.955 pL (7 contiguous nodes); Connectome 2.0 0.271-0.551 pL (10 nodes). The two ranges do not overlap. The 3.84 line is an approximate one-parameter limit on a discrete grid with amplitude fixed at 1, not a full likelihood profile. |

## Derived numbers (computed here, not in the original)

- Matched-b ratio Connectome 2.0 ÷ CDMD: 0.905 to 1.005 at short Δ; 0.550 at b = 9850 s/mm².
- Long ÷ short Δ ratio at b = 2300 and 4250 s/mm² (`derived_timing_ratios.csv`):

| Timings | b (s/mm²) | Observed (interpolated short shells) | Own cell entry | Other subject's entry |
|---|---|---|---|---|
| CDMD (Δ 49 ÷ 19) | 2300 | 0.960 | 1.001 | 0.839 |
| CDMD (Δ 49 ÷ 19) | 4250 | 0.866 | 0.871 | 0.560 |
| Connectome 2.0 (Δ 30 ÷ 13) | 2300 | 0.913 | 0.922 | 1.191 |
| Connectome 2.0 (Δ 30 ÷ 13) | 4250 | 0.806 | 0.764 | 1.307 |

Reading: the own-entry predictions track the observed Δ ratio. The other subject's entry predicts a higher signal at the longer Δ (ratio above 1) at the Connectome timings where the data fall. This is one way to read finding (a). It is a computed result of this pass.

- Cell volume (nominal grid node): 0.8158 pL (χ² 1.2522) for CDMD and 0.4021 pL (χ² 1.0430) for Connectome 2.0, the global minima of the profile in figure 06. Realised-V fit values are 0.8153 and 0.4021 pL.
- Within min χ² + 3.84: CDMD 0.596-0.955 pL; Connectome 2.0 0.271-0.551 pL.
- Largest separate residual: 0.726 σₘ. Largest transfer residual: 3.219 σₘ.

## Not done, and why

- **Three new figures.** Only two new figures (05, 06) were made. The third idea (a small-multiples transfer figure) would largely repeat 03, which already uses the shared residual scale.
- **SMEX dense curves in 02 and 03.** Drawn through nine shell predictions only. A dense curve needs the SMEX forward model and the `make_ds` construction in `matched_models_preproc.py`; importing that is possible but was not done in this pass.
- **Profile uncertainty.** No Δχ² intervals on V. The library is discrete and the amplitude is fixed, so a likelihood-ratio interval would need a separate analysis.
- **Within-subject, same-b Δ dependence for all shells.** Only the two b values with both Δ present are used (2300 and 4250). Short-Δ values at those b were interpolated (PCHIP on log S).
- **Multi-subject, re-extraction and new MC.** Not run. A second CDMD subject would need re-extraction from the 4D NIfTI images (hours per subject, based on the existing extraction logs). A protocol-matched library at other δ would need new Monte Carlo (roughly the time of the existing 2× refinement runs, which took under an hour each).
