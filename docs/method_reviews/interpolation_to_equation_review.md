# Could MADI's library interpolation become an analytical equation?

Short review, 2026-10-27. Mostly reading, plus one quick probe script
(`analysis/interp_to_equation_probe.py`, fixed seed, CPU, about 2 min). Every number below is either quoted from an
existing result file (named) or printed by that script (`analysis/outputs/interp_to_equation/probe_output.txt` and
`probe_results.json`). No library was built, no existing code was changed.

**Units.** Errors are in σ_m = 0.010934 (the CDMD fit noise used in `analysis/cdmd_cohort/finegrid/`). Measurement
noise at SNR 50 is SD 0.02 = 1.83 σ_m. "9 columns" means the stored grid columns closest to the nine CDMD fit shells:
δ = 8 ms, (Δ, b) = (19 ms; 1500, 2500, 3500, 4500, 6000) and (49 ms; 2500, 4000, 7000, 10000 s/mm²). The worst of the
9 columns is taken per entry, then percentiles over entries.

## 0. The library

`data/libraries/madi_dense_universal_remediated.npz` (15.2 GB, schema `madi-library-v5`, all members stored
uncompressed, so the probe memory-maps only the columns it needs).

| Item | Value |
|---|---|
| Entries | 18,820 = 18,819 cellular + 1 free-water atom |
| k_io grid (nominal) | 51 values: 0–30 s⁻¹ in steps of 1, 35–130 s⁻¹ in steps of 5 |
| ρ grid (nominal) | 64 log-spaced values, 10⁴–10⁷ cells/µL |
| V grid (nominal) | 64 log-spaced values, 0.01–200 pL; 50 of them occur after the v_i mask |
| v_i mask | 0.40 ≤ ρ·V ≤ 0.99 (nominal v_i of the kept entries: 0.400–0.987) |
| Realised vs nominal ρ, V | within about 1 % (`library_summary` prints 369 distinct *realised* V values for this reason) |
| Columns | 31,125 = 1,245 (δ, Δ) pairs × 25 b; δ 1–30 ms (30 values), Δ 1–80 ms (56 values), b 0–12,000 s/mm² in steps of 500 |
| Monte Carlo | 40 ensembles × 50,000 walkers per entry; `signal_variance` is the between-ensemble variance, so SE = √(var/40). Common random numbers are shared across ρ, V and k_io, so MC errors are correlated between neighbouring entries |
| MC SE, 9 columns | median 3.1·10⁻⁴ (0.029 σ_m), p99 4.9·10⁻⁴ (0.045 σ_m), max 8.9·10⁻⁴ (0.082 σ_m) |
| MC SE, whole δ = 8 block, b ≥ 500 | median 3.05·10⁻⁴, p99 5.0·10⁻⁴, max 1.4·10⁻³ |

So the library's own noise is about 1/60 of the SNR-50 measurement SD. Any emulator that stays below ~0.1 σ_m is
indistinguishable from the library for fitting purposes.

## 1. Existing interpolation code

The fitter itself never interpolates: `madi/library.py` matches the nearest stored (δ, Δ, b) column and evaluates
the posterior only on stored entries. All interpolation happens offline, in these scripts.

**Correction to the brief:** the 2× ρ/V refinement is *not* PCHIP. It is a Clough–Tocher C1 piecewise cubic
(scattered 2-D). PCHIP is used along k_io (the `_k2x` library) and along b (`prepare_protocol_library.py`).

| # | Method | Code | Interpolates | Along | v_i mask handling | Reported accuracy (source) |
|---|---|---|---|---|---|---|
| A | Clough–Tocher C1 cubic, thin-plate RBF outside the convex hull | `analysis/cdmd_cohort/finegrid/build_interp_library.py` → `_rhoV2x.npz` | log S (floor 10⁻⁶), plus log(realised/nominal ρ, V), p_p, k_io eq. 5 | 2-D in (log V, log(1 − v_i)), separately per k_io | Coordinates chosen so that the v_i band is close to a rectangle. New nodes outside the hull of the trainers (the band edges) use the RBF. `LogGridDefinition` re-applies 0.40–0.99 on the new grid. 51 new entries fall outside the band by *realised* v_i and are kept | Leave-one-out at 2× the refined spacing (`finegrid/validation.txt`), all nodes: median 0.061, p95 0.67, p99 2.67 σ_m, 2.7 % > 1 σ_m. Inside the hull: median 0.059, p99 1.83. Hull edge (RBF): median 0.385, p99 6.44, 13 % > 1 σ_m. GM box: median 0.068, p95 0.55, p99 4.58 |
| A′ | Same method, split by node type | `finegrid/interp_error_comparison.py` → `.csv` | as A | as A | as A | All nodes, p99: ρ midpoints 1.83, V midpoints 4.97, cell centres 2.17 σ_m (medians 0.056–0.068) |
| B | PCHIP (also linear and natural cubic spline for comparison) | `finegrid/build_kio_refine.py` → `_rhoV2x_k2x.npz`; tested in `interp_error_comparison.py` | log S and the same side quantities | k_io only, 30–130 s⁻¹, per (ρ, V) node | The mask does not depend on k_io, so every (ρ, V) node has a complete k_io series (asserted) | 2× spacing (35, 45, … rebuilt from 30, 40, …), all nodes: PCHIP median 0.019, p95 0.036, p99 0.046 σ_m; linear p99 0.078; cubic spline p99 0.056 |
| C | PCHIP on log S (falls back to PCHIP on S when S ≤ 10⁻⁶), no extrapolation | `scripts/prepare_protocol_library.py` (uncommitted) → `madi_cdmd_d8_D19-49.npz` | log S | b only, per entry and per (δ, Δ) pair | Not needed: every entry is processed | Leave-one-out with a 1000 s/mm² gap, pair (8, 19), all 18,820 entries, p99 abs error: b = 1000: 0.0198; 1500: 0.0057; 2000: 0.0018; 2500: 0.00065; ≥ 3000: < 0.0005 (`madi_cdmd_d8_D19-49.json`). Accepted for b ≥ 2500. Its "error_over_mc_sd" divides by √signal_variance, the *between-ensemble SD*, not the SE of the 40-ensemble mean |
| D | Not-a-knot cubic spline on log S from nodes b ≤ 2000 | `analysis/cdmd_cohort/springer_discrepancy/build_lowb_library.py` | log S | b (low b only) | Gate evaluated over fit candidates (v_i 0.40–0.99) | Leave-one-out at b = 500 and 1000, worst p99 0.0055 (gate 0.0066 = 0.6 σ_m) (`lowb_library_cspline_log.log`) |
| E | Nearest neighbour vs linear RBF vs thin-plate RBF (smoothing 10⁻⁴), leave-one-out | `analysis/analyze_library.py` | S (raw), all columns | 3-D in *linear* (k_io, ρ, V) scaled to [0, 1] | None: scattered points | No stored result for this library (the script loads the whole library and fits a global RBF per test point, which does not fit in memory or time here). Quick re-run below |
| — | Not library interpolation | `nexi_comparison/delta_ratio.py`, `pi_update/make_delta_ratio_interp.py` (PCHIP of *measured* log S along b); `madi/ensemble.py` (`np.interp` of the geometry reference vs v_i); `analysis/delta_b_analysis.py` (`np.interp` along b) | | | | |

**Quick re-run of E on this library** (probe section 6; 200 random cellular entries, RMSE over the 9 columns,
`RBFInterpolator(neighbors=64)` instead of a global RBF):

| Method | median RMSE | median RMSE / σ_m | mean RMSE | failed solves |
|---|---|---|---|---|
| Nearest neighbour | 0.00556 | 0.51 | 0.0153 | 0/200 |
| Linear RBF | 0.00070 | 0.064 | 0.0057 | 0/200 |
| Thin-plate RBF, smoothing 10⁻⁴ | 0.00088 | 0.081 | 0.0044 | 37/200 singular (excluded, as in the original script) |

These are RMSEs over the 9 columns, not worst-column errors, so they are not directly comparable with the other tables.
The means are 5–8× the medians because errors have heavy tails. Linear (k_io, ρ, V) coordinates make neighbourhoods
degenerate at small ρ and V: the 37 singular thin-plate solves are the symptom.

**Re-run of A on this library** (probe section 5, same hold-out as `validation.txt`: odd ρ/V nodes rebuilt from even
ones, 9 grid columns instead of the nine off-grid CDMD shells): median 0.061, p95 0.67, p99 2.65, max 17.8 σ_m
(n = 14,076). This reproduces `validation.txt` (0.061 / 0.67 / 2.67).

## 2. Could each method be written as an analytical equation?

### 2a. Is it already a formula?

| Method | Closed form? | What its coefficients are |
|---|---|---|
| A Clough–Tocher | Yes: on each Delaunay triangle (split into 3 sub-triangles), a cubic polynomial in (log V, log(1 − v_i)), C1 across edges | Node values plus gradients estimated from the nodes, separately for each k_io and each column. The triangulation itself comes from the data. It is a lookup table with a smooth reading rule |
| B, C PCHIP | Yes: a cubic Hermite polynomial on each interval | Node values plus Fritsch–Carlson slopes from neighbours. 4 numbers per interval per column per (ρ, V) node. A lookup table |
| D spline | Yes: piecewise cubic | Same as PCHIP but with globally coupled slopes |
| E RBF | Yes: Σᵢ wᵢ φ(‖x − xᵢ‖) + linear term | One weight per library entry per column. As many numbers as the library |
| Nearest neighbour | Step function | The library |

All of these are "equations" only in the trivial sense. Their parameter count scales with the number of library
entries, and none of their coefficients has a physical meaning. They make the library continuous; they do not
summarise it.

### 2b. What would a compact equation need to capture?

**Smoothness along each axis** (probe section 2: |second difference| of S on the native grid, worst of 9 columns, in
σ_m; linear-midpoint interpolation error is about half of it):

| Axis | median | p95 | p99 | max |
|---|---|---|---|---|
| k_io, 1 s⁻¹ steps (0–30) | 0.035 | 0.12 | 0.18 | 0.38 |
| k_io, 5 s⁻¹ steps (30–130) | 0.055 | 0.27 | 0.43 | 0.64 |
| log ρ (fixed V, k_io) | 0.31 | 3.2 | 11.6 | 25.7 |
| log V (fixed ρ, k_io) | 0.24 | 4.5 | 14.5 | 27.8 |

k_io is very smooth: a few low-order terms would do. Along ρ or V *separately* the signal has sharp curvature (tails
above 10 σ_m). Method A shows this is mostly a coordinate problem: in (log V, log(1 − v_i)) the same nodes
interpolate with a median error of 0.06 σ_m. Near v_i → 1 the signal follows the extracellular fraction 1 − v_i, so a
compact form must use V (cell size, i.e. restriction) and 1 − v_i (free-water-like fraction) as its variables, not ρ.

**Number of principal components** (probe section 3, δ = 8 block, 49 Δ × 24 b ≥ 500 = 1,176 columns; reconstruction
error after back-transform, in σ_m):

| K | PCA of S: cum. variance | 9 cols: median / p99 / max | all 1,176 cols: median / p99 / max | PCA of log S, 9 cols: median / p99 |
|---|---|---|---|---|
| 1 | 0.9119 | 3.65 / 15.0 / 23.9 | 8.36 / 25.1 / 35.8 | 2.83 / 38.9 |
| 2 | 0.9664 | 2.14 / 8.97 / 14.3 | 4.34 / 17.1 / 28.0 | 2.09 / 22.5 |
| 3 | 0.9938 | 1.26 / 4.36 / 6.81 | 3.20 / 10.8 / 17.4 | 1.99 / 20.4 |
| 4 | 0.9968 | 0.77 / 3.19 / 5.33 | 2.13 / 7.03 / 9.63 | 1.90 / 15.3 |
| 6 | 0.99948 | 0.30 / 0.97 / 1.53 | 1.04 / 4.28 / 6.86 | 1.87 / 12.8 |
| 8 | 0.99988 | 0.165 / 0.56 / 0.99 | 0.54 / 1.76 / 2.71 | 1.85 / 12.8 |
| 10 | 0.999965 | 0.103 / 0.35 / 0.58 | 0.29 / 1.27 / 2.60 | 1.81 / 12.4 |
| 15 | 0.999997 | 0.034 / 0.080 / 0.123 | 0.095 / 0.32 / 0.77 | 1.35 / 9.04 |
| 20 | 0.999998 | 0.024 / 0.049 / 0.073 | 0.057 / 0.124 / 0.30 | 1.11 / 6.81 |
| 30 | 0.999999 | 0.016 / 0.035 / 0.062 | 0.041 / 0.073 / 0.20 | 0.83 / 4.94 |
| 40 | 1.000000 | 0.013 / 0.027 / 0.039 | 0.032 / 0.058 / 0.14 | 0.64 / 4.70 |

- PCA of **S** compresses well. K = 8 keeps every entry below 1 σ_m on the 9 columns. K = 15 gives p99 0.08 σ_m, and
  K = 20–40 reaches the Monte Carlo SE level (median SE 0.029 σ_m).
- PCA of **log S** does not compress (K = 40 still has a median of 2.5 σ_m over all columns). 13.1 % of the block
  values are below 10⁻³ (large cells at high b), where log S is Monte Carlo noise and dominates the variance. Method A
  works in log S anyway, because it interpolates each column locally and its errors are measured in S.

**Does (Δ, b) separate from (k_io, ρ, V)?** Not as a product. One component (S ≈ mean + c(θ)·φ(Δ, b)) explains 91 %
of the variance but leaves a median error of 3.7 σ_m (9 columns). The library behaves as a sum of about 8–20
separable terms, Σₖ cₖ(k_io, ρ, V) φₖ(Δ, b). The φₖ are numerical basis vectors over 1,176 columns. They could be fitted
as smooth functions of (Δ, b), but that was not tested.

### 2c. Which route is plausible?

**Physics form: two-compartment Kärger exchange** (probe section 4; 600 random entries, 38 columns: Δ 19/49 ms,
b 1000–10,000; finite δ handled via t_d = Δ − δ/3, q² = b/t_d; closed form checked once against `scipy.linalg.expm`):

| Variant | Free per entry | max \|residual\| / σ_m: median | p95 | p99 | max |
|---|---|---|---|---|---|
| K2: f = v_i, k = k_io fixed | D_i, D_e | 2.74 | 10.3 | 13.1 | 16.9 |
| K4: all free | D_i, D_e, f, k | 1.02 | 6.84 | 10.3 | 14.3 |

K4 fitted k against library k_io: Spearman 0.63; median k_fit/k_io = 0.0025 (IQR 0.0005–0.41, entries with k_io > 0).

- With the MADI parameters plugged in (f = v_i, k = k_io) and only constant D_i, D_e free, Kärger misfits the library
  by a median 2.7 σ_m (p95 10 σ_m): larger than the measurement noise.
- With all four parameters free it fits to a median of 1.0 σ_m (p95 6.8 σ_m), but the fitted k is not k_io. For half
  the entries it is below 0.25 % of k_io, so the fit prefers almost no exchange and lets D_i, D_e and f absorb the
  signal. The rank correlation with k_io is only 0.63. The MADI SI already states k_io ≠ 1/⟨τ_i⟩. Constant D_i ignores restriction (D_i should fall with Δ and
  depend on V), so Kärger needs at least a restricted-diffusion term D_i(Δ, V). Even then its k would be an effective
  rate to be mapped onto k_io.
- Verdict: plausible only as a **backbone plus correction**, not as a replacement. Not tested further here.

**Fitted low-order expansion** (probe section 5): PCA of S on the training entries, then a total-degree Legendre
polynomial of degree d in three coordinates for each of the first K scores, fitted by least squares. Compared with
method A on the same hold-outs.

Two hold-outs: **random 20 %** of cellular entries (interpolation at about the native spacing; 3,787 test entries);
**2× spacing** = odd ρ/V nodes predicted from the even-even nodes (method A's own validation; 14,076 test entries,
training on about a quarter of the library). "Inside hull" excludes the 969 nodes that A fills with the RBF. Stored
numbers = polynomial coefficients + K × 1,176 basis values + 1,176 mean values.

| Method | Poly coef. | Stored numbers | Random 20 %: median / p99 / max | 2× spacing: median / p99 / max | 2× spacing, inside hull: median / p99 |
|---|---|---|---|---|---|
| **A: Clough–Tocher per k_io** | — | library | **0.058 / 2.01 / 42.9** | **0.061 / 2.65 / 17.8** | **0.060 / 1.78** |
| *Coordinates (k_io, log V, log(1 − v_i))* | | | | | |
| d = 4, K = 10 | 350 | 13,286 | 1.14 / 5.86 / 9.36 | 1.15 / 7.01 / 30.6 | 1.13 / 5.35 |
| d = 8, K = 10 | 1,650 | 14,586 | 0.163 / 0.61 / 1.21 | 0.167 / 57.4 / 256 | 0.164 / 13.9 |
| d = 8, K = 20 | 3,300 | 27,996 | 0.113 / 0.57 / 1.03 | 0.113 / 70.3 / 310 | 0.111 / 16.2 |
| **d = 12, K = 20** | 9,100 | 33,796 | **0.042 / 0.094 / 0.197** | 0.66 / 4.9·10⁶ / 8.3·10⁶ | 0.58 / 7.0·10⁵ |
| d = 12, K = 40 | 18,200 | 66,416 | 0.039 / 0.093 / 0.169 | 0.84 / 5.8·10⁶ / 8.1·10⁶ | 0.69 / 1.0·10⁶ |
| *Coordinates (k_io, log ρ, log V)* | | | | | |
| d = 4, K = 10 | 350 | 13,286 | 1.19 / 6.31 / 18.0 | 1.28 / 6.25 / 10.4 | 1.27 / 5.92 |
| d = 8, K = 10 | 1,650 | 14,586 | 0.238 / 2.01 / 3.87 | 0.259 / 3.55 / 10.6 | 0.249 / 2.19 |
| d = 8, K = 20 | 3,300 | 27,996 | 0.206 / 1.96 / 3.76 | 0.223 / 3.50 / 10.6 | 0.214 / 2.08 |
| d = 12, K = 20 | 9,100 | 33,796 | 0.091 / 1.12 / 2.09 | 10.2 / 2.5·10⁴ / 2.5·10⁴ | 10.1 / 1.1·10³ |
| d = 12, K = 40 | 18,200 | 66,416 | 0.089 / 1.13 / 2.12 | 9.8 / 2.4·10⁴ / 2.4·10⁴ | 9.8 / 1.1·10³ |
| *PCA truncation floor (random 20 %), 9 cols* | | | K = 10: 0.103 / 0.34; K = 20: 0.024 / 0.048; K = 40: 0.012 / 0.027 | | |

What this shows:

- **Trained on the full-density library, a global polynomial is a good compressor.** In (k_io, log V, log(1 − v_i)),
  d = 12 on 20 scores beats method A at every percentile on random held-out entries: median 0.042 vs 0.058, p99 0.094
  vs 2.0, max 0.20 vs 43 σ_m. Its band-edge entries are as good as its interior (median 0.043). It stores 33,796
  numbers, 0.15 % of the 22.1 M values in the block it emulates. Its error is within about 1.5× the Monte Carlo SE
  (0.029 σ_m) and twice the PCA floor (0.024 σ_m).
- **Trained on a quarter-density lattice, it is unstable.** At 2× spacing, degree 12 gives errors up to 10⁶ σ_m, even
  at nodes inside the hull. Degree 8 in (k_io, log ρ, log V) is the most stable variant (p99 3.5, close to A's 2.65),
  but its median is 3–4× worse than A's. No regularisation was tried.
- So the polynomial can summarise a dense library, but it cannot replace simulations: it needs the dense library to
  exist first.
- The (log V, log(1 − v_i)) coordinates that A uses also suit the polynomial best when training is dense.

**Symbolic regression:** not tried. Its targets would be the 10–20 PC score functions above. k_io dependence is
smooth enough to give compact terms; the (V, 1 − v_i) dependence and the edge behaviour are where it would struggle,
for the same reasons as the polynomials.

### 2d. Does an equation make sense here?

| Criterion | Library + Clough–Tocher/PCHIP (current) | Polynomial-on-PCs emulator (tested) | Kärger-type physics form |
|---|---|---|---|
| Accuracy vs MC noise (0.03 σ_m) and measurement noise (1.83 σ_m) | Median 0.06 σ_m. p99 2.0–2.7 σ_m, max 18–43 σ_m, worst at the v_i-band edges (RBF) and V midpoints | Dense training: d = 12, K = 20 gives median 0.042, p99 0.094, max 0.20 σ_m (random hold-out), better tails than A. Sparse training: unstable | Median 1.0–2.7 σ_m, p95 7–10 σ_m: at or above measurement noise |
| Numbers stored | 18,820 × 31,125 ≈ 586 M (δ = 8, b ≥ 500 block alone: 22.1 M) | 33,796 for the δ = 8, b ≥ 500 block (d = 12, K = 20). Covering all 31,125 columns needs a basis of K × 31,125 plus probably more components (not tested) | 4 per entry if fitted per entry (still a table); a few dozen if D_i, D_e became functions of (k_io, ρ, V) (not achieved) |
| Interpretability | None beyond the simulation itself | None: Legendre coefficients of PC scores | High in form, but its k is not k_io, so it would mislead if read literally |
| Extrapolation | Undefined outside the grid. The RBF at the hull edge is A's weakest part (median 0.39, p99 6.4 σ_m) | Dangerous: degree 12 reached 10³–10⁶ σ_m when the training lattice was halved | Physically bounded in form; not validated |
| Speed | Grid posterior: one matrix product over the stored entries. Densifying needs an offline rebuild | Generating any grid is a 455 × K and a K × 1,176 matrix product. Same fitter cost per evaluated entry | Same |

## 3. Overall opinion

**Is it a sensible goal?** Replacing the library with a *physical* equation: no, not at the accuracy MADI needs. The
library exists because no closed form describes restricted diffusion in packed cells with exchange well enough. The
simplest candidate, Kärger with MADI's own v_i and k_io, misses the simulated signal by a median 2.7 σ_m, more than the
SNR-50 noise. When its parameters are freed it fits better, but its exchange rate no longer tracks k_io. An equation
accurate to within the noise has to be a *fitted* emulator, and its coefficients mean nothing physically. In that
sense it is a compressed lookup table, just like the Clough–Tocher and PCHIP interpolants already are: they are
formulas too, but their coefficients are the library.

**What the results say.**
- The library is simpler than its size suggests. In linear S, 8 principal components reproduce the δ = 8 block to
  below 1 σ_m everywhere on the CDMD-like columns, and about 20 components reach the Monte Carlo noise.
- k_io dependence is very smooth.
- ρ and V are rough only in the wrong coordinates. In (log V, log(1 − v_i)) they are smooth.
- Trained on the full library, a degree-12 polynomial on 20 PC scores (about 34,000 numbers) reproduced held-out
  entries more accurately than the current Clough–Tocher refinement, especially in the tails.
- But the same polynomial became wildly unstable when trained on a lattice twice as coarse. So it summarises a dense
  library; it does not remove the need for one.
- Nothing here says the current interpolation is a problem. Its median error is 0.06 σ_m, and the 2× refinement moved
  posterior means by only 1–2 %.

**What I would do next.**
- Keep the library plus Clough–Tocher/PCHIP as the production path. It is validated and the posteriors are already
  insensitive to it.
- Build a continuous emulator only for a concrete need: analytic derivatives for Fisher/CRLB, gradient-based fits, or
  generating denser grids on demand. If so, use PCA in S plus a smooth regression in (k_io, log V, log(1 − v_i)), such
  as a tensor-product spline or a ridge-regularised polynomial with cross-validated degree, restricted to the sampled
  hull. Accept it only if:
  - held-out error stays below about 0.1 σ_m at p99, including the band edges;
  - CDMD posterior means and widths match the library fits.
- If interpretability is the goal, try a physics backbone with a learned correction: Kärger with a restricted D_i(Δ, V),
  e.g. a Gaussian-phase sphere, plus a PC-space correction. Worth doing only if the correction turns out smaller and
  smoother than the raw signal; that is untested.

**Main risks.**
1. Global polynomials oscillate and extrapolate catastrophically; here the errors reached orders of magnitude when
   training was sparser.
2. False interpretability: a Kärger-type k looks like k_io but is not.
3. Tails matter more than medians for posteriors, and the tails sit at the high-v_i band edge and between V nodes for
   every method tested.
4. Only the δ = 8 block was examined. Other δ, and the full 31,125 columns, need their own check.
5. At about 20 components the emulator approaches the Monte Carlo SE. Below that it would start fitting
   (common-random-number-correlated) MC noise, with no benefit.

## Reproduce

All from the repo root; Windows Git Bash; CPU.

```bash
PYTHONUTF8=1 python analysis/interp_to_equation_probe.py
```

Prints sections 1–6 and writes `analysis/outputs/interp_to_equation/probe_results.json`. About 2 minutes. Reads only
the δ = 8 block of `vectors` and `signal_variance` (about 280 MB) from `madi_dense_universal_remediated.npz` through
`prepare_protocol_library.member_memmap`. Seed 20261027 (Kärger subsample, random hold-out, RBF test points).

Quoted, not recomputed:

```bash
cat analysis/cdmd_cohort/finegrid/validation.txt
```

```bash
cat analysis/cdmd_cohort/finegrid/interp_error_comparison.csv
```

```bash
python -c "import json; print(json.dumps(json.load(open('data/libraries/madi_cdmd_d8_D19-49.json'))['validation']['leave_one_out'][:12], indent=1))"
```

```bash
tail -20 analysis/cdmd_cohort/springer_discrepancy/lowb_library_cspline_log.log
```

Library metadata (section 0):

```bash
PYTHONUTF8=1 python -c "from madi.library import load_library_meta as m; import numpy as np; p='data/libraries/madi_dense_universal_remediated.npz'; d=np.load(p); c=~d['is_free_water']; print(m(p)['format'], c.size, c.sum(), [np.unique(d[k][c]).size for k in ('nominal_kios','nominal_rhos','nominal_Vs')], d['pair_deltas'].size, d['b_values'])"
```

(`library_summary(load_library(p), meta)` works too, but `load_library` reads the 15 GB file including the 5 GB
`entry_metadata_json`.)

## Caveats

- Only the δ = 8 ms block (49 Δ, b ≥ 500) was analysed. Other δ were not checked.
- The polynomial emulator was fitted once per configuration without regularisation, edge handling or tuning. Its edge
  failures might shrink with ridge regularisation, coordinate warping or clipping to the hull. That was not tested.
- The random 20 % hold-out tests interpolation at roughly the native spacing; the odd-node hold-out tests twice the
  native spacing. Method A's published accuracy uses the latter.
- Errors were not propagated to posterior means or widths. The finegrid README reports that the 2× ρ/V refinement moved
  posterior means by about 1–2 %.
