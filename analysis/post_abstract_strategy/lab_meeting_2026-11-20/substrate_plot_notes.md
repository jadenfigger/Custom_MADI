# Substrate plot audit

These are plots of saved results, with no new simulation or fitting. The primary estimator is the minimum-error library entry; posterior/Bayesian columns are not used.

## Main findings

- a_fixed: V ratio median 0.576967, range 0.493185-1.732954; 69/72 below 1; 62/72 below the declared 0.65 gate. k_io ratio median 1.428571, range 0.730769-2.037037; 39/72 above the declared 1.3 gate.
- a_profiled: V ratio median 0.576884, range 0.532962-0.674851; 72/72 below 1; 71/72 below the declared 0.65 gate. k_io ratio median 1.428571, range 0.916667-1.750000; 45/72 above the declared 1.3 gate.

The generator has neurite sticks and freely diffusing extra-neurite water, with no closed somas. The generating tissue and signal fractions are identical at both timings. Thus a good timing-specific closed-cell fit does not establish recovered soma volume or membrane transport. This is a sufficiency/control demonstration, not a conclusion about human tissue.

## Ratios, rows and audit

Numerator: shorter window delta=6 ms, Delta=13/30 ms. Denominator: longer window delta=8 ms, Delta=19/49 ms. Dataset names C2 and CDMD are used only to locate source records. Each heatmap figure consists of two adjacent 18-row by four-column tables sharing f, Di and De labels. Columns are generating exchange times tex=10, 30, 70 and 10^6 ms; 72 tissues per amplitude panel. Di and De are in um^2/ms. tex=10^6 ms is practically, not exactly, non-exchanging.

Both ratios are recomputed by joining primary_fits.csv on tissue_id and amp_mode, dividing the C2 best-entry V or kio by its CDMD counterpart, and cross-checked against primary_pairs.csv (relative and absolute tolerance 1e-12). All 288 source fits are present, unique, and paired. All kio denominators meet the declared stability cutoff (10 s^-1); no ratio is undefined. Fixed amplitude=1 and profiled amplitude in [0.80,1.25] are separate panels. Values shown to two decimals are archived at full precision in substrate_values.csv. Ratio=1 is white with a dark reference line on each compact colorbar. Every displayed ratio is finite and falls within its displayed color scale; these are asserted before plotting.

The figures contain no explanatory captions, numerical summary tables, gate outlines, gate counts or footnotes. The declared pattern gates (volume ratio <0.65; exchange ratio >1.3) remain in the findings above and in the fails_gate audit field, but are not encoded on the heatmaps. These are pattern criteria, not numerical optimization failures. No failures, boundaries or outliers are masked. The scalar minimum-error entry is discrete and quantized; ratios should not be interpreted as continuously resolved estimates.

## Boundary criteria

Saved flags are independently recomputed from source fit values and library_checks.json using asc.py criteria. Tiny superscript-position letters indicate a boundary flag at either timing: K = kio at its admissible maximum, 130 s^-1; P = fitted packing vi >= vi_max-0.01 = 0.98; A = profiled amplitude at the upper endpoint 1.25 (absolute tolerance 1e-9). K and A are exact bounds; P is a near-boundary criterion. No low-bound or volume-bound flags occur in this table. Multiple letters are retained. Per-timing full flags accompany every heatmap value in substrate_values.csv.

- `-`: 269 source fit rows.
- `kio@hi`: 10 source fit rows.
- `a@hi`: 6 source fit rows.
- `kio@hi;vi@hi`: 2 source fit rows.
- `vi@hi`: 1 source fit rows.

## Representative example

Tissue 15, fixed amplitude=1, is an existing selected example, not a new search. Generating f=0.30, Di=2.0, De=1.0 and tex=10^6 ms give outward neurite rate 1000(1-f)/tex=0.0007 s^-1. This neurite rate differs in definition from MADI kio; they are not equated. The two target blocks both use the shorter-window acquisition: Delta=13 ms and Delta=30 ms (delta=6 ms for both). They are not different tissues or protocols.

| Quantity | Longer-window fit | Shorter-window fit |
|---|---:|---:|
| Volume (pL) | 0.696763 | 0.401846 |
| k_io (s^-1) | 30 | 50 |
| Own-fit score | 6.287830 | 6.228025 |

Volume ratio = 0.576732; exchange ratio = 1.666667.

Legend: Target = synthetic shorter-window signal; Shorter fit = independently fitted shorter-window minimum-error entry; Frozen longer fit = longer-window entry and amplitude transferred unchanged to the shorter-window acquisition.

Frozen longer-to-shorter prediction score is 50.130919, excess 43.902894. Entry index and amplitude stay fixed; source and target libraries use corresponding entries. No example boundary flags occur in fixed-amplitude mode. Profiled tissue 15's longer-window fit reaches amplitude 1.25; that bound is shown in both heatmaps, but the example uses fixed amplitude.

Signal curves are reconstructed exactly as prediction = saved synthetic signal - sigma_m x saved residual, using primary_fits.csv and transfer_residuals.csv. Scores are independently reconstructed from squared per-shell residuals and checked against the saved summary. Lines connect sampled shells; they are not new continuous forward-model curves. Frozen transfer uses the source entry and amplitude with no target fit. The score is a tolerance-scaled squared-residual sum with sigma_m=0.010934, not a calibrated chi-square statistic.

b (s/mm^2): Delta=13 ms block 1500, 2400, 3450, 4750, 6000; Delta=30 ms block 2300, 4250, 6750, 9850.

## Source provenance

Source interpretation was checked against REPORT.md; config.json; asc.py; analysis/cdmd_cohort/nexi_comparison/nexi_model.py. The plotting script reads config.json, tables/primary_fits.csv, primary_pairs.csv, synthetic_signals.csv, transfer_residuals.csv and library_checks.json. The generating model uses rectangular finite PGSE pulses with an exact constant-q gap and a fourth-order Magnus pulse integrator. No model code was imported or changed by the plotting script.
