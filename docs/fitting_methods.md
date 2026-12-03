# MADI fitting methods

`scripts/fit_data.py --fit` estimates the three MADI parameters per voxel by
comparing the measured multi-Δ, multi-b signal against a precomputed library
of simulated signals. The parameters are:

- **k_io** — intracellular exchange / membrane permeability rate [s⁻¹]
- **ρ** — cell density [cells/µL]
- **V** — mean cell volume [pL]

There are now three ways to turn the measured signal into parameter maps,
selected with `--method`:

| method  | flag           | output style                          |
|---------|----------------|---------------------------------------|
| `map`   | `--method map`   | single best library entry (default)   |
| `bayes` | `--method bayes` | posterior mean ± std over the library |
| `amico` | `--method amico` | elastic-net NNLS mixture, mean ± std  |

All three share the same candidate filtering (`--vi-min`, `--vi-max`,
`--rho-max`), the same `(Δ, b)` subsetting, the same optional `--log_space`
transform (except AMICO, see below), and the same free-S₀ option (`--fit-s0`).

**`--log_space` applies only to fixed-S₀ MAP and Bayes.** It transforms both
the measured signal and the library curves to `log(clip(S/S₀, 1e-3, 1.0))`
before the residual is computed, rebalancing the least-squares metric so the
low-signal high-b tail (where the tissue-discriminating information lives) is
not drowned out by the high-signal low-b points. It is silently inapplicable
to three cases: (1) **AMICO** — the regression `||Dx − m||²` is linear in the
signal, so a log transform is meaningless (`log` of a mixture ≠ mixture of
`log`s); this is warned and ignored. (2) **MAP with `--fit-s0`** — the free-S₀
matcher (`match_voxels_batch_fits0`) has no `log_space` parameter, because its
analytic `S₀* = (m·sᵢ)/(sᵢ·sᵢ)` projection assumes a linear signal model that
the log transform breaks. (3) **Bayes with `--fit-s0`** — `bayes_fit` applies
the log transform only in its fixed-S₀ branch; the free-S₀ branch operates on
raw signal and ignores `--log_space`.

---

## Method 1 — MAP (`--method map`, default)

For each voxel with measured signal **m** and library entries with signals
**sᵢ**, pick the entry with the smallest residual:

```
i* = argmin_i ||m − sᵢ||²          (fixed S₀)
```

and report its (k_io, ρ, V). With `--fit-s0`, S₀ is a free per-voxel scalar
solved analytically per entry (`S0* = (m·sᵢ)/(sᵢ·sᵢ)`), and the residual is
`||m||² − (m·sᵢ)²/(sᵢ·sᵢ)`.

**Intuition.** This is a maximum-a-posteriori estimate under a flat prior: the
answer is whichever simulated tissue best reproduces the data. It is fast,
deterministic, and gives no uncertainty — a single grid point, so the maps
inherit the discreteness of the library grid and are sensitive to noise near
decision boundaries. This is the original, unchanged behaviour.

**Outputs:** `kio_map.nii.gz`, `rho_map.nii.gz`, `V_map.nii.gz`,
`residual_map.nii.gz` (+ `s0_fit_map.nii.gz`, `s0_fit_over_measured.nii.gz`
with `--fit-s0`).

---

## Method 2 — Bayesian posterior mean (`--method bayes`)

Instead of choosing one entry, treat every library entry as a hypothesis and
weight it by a Gaussian likelihood:

```
wᵢ ∝ exp( −||m − sᵢ||² / (2 σ_m²) ),     Σ wᵢ = 1
```

then report, for each parameter θ ∈ {k_io, ρ, V},

```
⟨θ⟩  = Σ wᵢ θᵢ
σ_θ  = sqrt( Σ wᵢ θᵢ² − ⟨θ⟩² )
```

Weights are computed in log-space with a per-voxel `max(log w)` subtraction
before exponentiating, for numerical stability.

### Free-S₀ Bayesian posterior (`--fit-s0`)

With `--fit-s0`, the raw signal **M** is normalized once per voxel by a
strictly **candidate-independent** reference scale `s0_ref` (measured `b = 0`
intensity where available, else a robust positive voxel scale), giving
`m = M / s0_ref`. For each candidate `i` with library curve **sᵢ** and norm
`rᵢ = sᵢ·sᵢ`, the unconstrained relative amplitude is `aᵢ_unc = (m·sᵢ)/rᵢ`.
Candidates with `aᵢ_unc <= 0` are excluded (`log wᵢ = -∞`); otherwise `aᵢ` is
clamped to `[a_min, a_max]` (default `[0.0, 2.0]` via `--s0-a-min` /
`--s0-a-max`), giving the exact profile residual on the fixed `s0_ref` scale:

```
Qᵢ = ||m − aᵢ sᵢ||² = ||m||² − 2 aᵢ (m·sᵢ) + aᵢ² (sᵢ·sᵢ)
S0ᵢ = aᵢ · s0_ref,    resid_raw,ᵢ = Qᵢ · s0_ref²
```

**Why noise scale must never be divided by `S0ᵢ²`:** an earlier version divided
the raw residual by each candidate's own `S0ᵢ²`, i.e. `Qᵢ / aᵢ²`. Because `aᵢ`
varies across candidates, that gave each candidate an `aᵢ²`-inflated effective
noise variance `(aᵢ σ_m)²`. Tiny-signal / large-cell candidates that required
`aᵢ = 13–33` to match high-b data gained an artificial `170–1000×` variance
bonus, collapsing 90% credible coverage to ~50% and blowing posterior `V` up to
33–39 pL. Anchoring `m = M / s0_ref` keeps `σ_m` strictly candidate-independent
across the entire library, and bounding `a_max` prevents runaway amplitude
inflation when `b = 0` is omitted from the fitted shells.

Two `--s0-posterior` modes are supported on both CPU and GPU:

- **`--s0-posterior fixed_sigma` (default):** bounded-amplitude Gaussian
  profile likelihood on the fixed `s0_ref` scale:
  ```
  log wᵢ = log πᵢ − Qᵢ / (2 σ_m²)
  ```
- **`--s0-posterior bretthorst`:** Student-t marginalization over unknown `σ`
  under a Jeffreys prior (B2 in
  [option1_bretthorst_posterior_feasibility.md](method_reviews/option1_bretthorst_posterior_feasibility.md)),
  with a thermal variance floor `σ̂ᵢ² = max(Qᵢ / (N − 1), σ_floor²)`
  (`--bretthorst-sigma-floor`, default `1e-3`) so small-`N` shells cannot
  collapse onto a single atom (`n_eff = 1`):
  ```
  log wᵢ = log πᵢ − ½ log(sᵢ·sᵢ) − ((N − 1) / 2) log(σ̂ᵢ²)
  ```

**σ_m** (residual noise std on the *normalized* signal, **regardless of
whether `--fit-s0` is set**) is chosen as:

1. `--target-n-eff FLOAT` if given — see **σ_m calibration** below (source
   logged as `target-n-eff`; overrides `--sigma-m` with a warning if both are
   given);
2. else `--sigma-m FLOAT` if given (source logged as `user`);
3. else, if `--rician-correct` is on, auto-estimated by propagating the Rician
   σ through shell averaging and S₀ normalization,
   `σ_m ≈ σ_rician / (S0_median · sqrt(mean_n_dir_per_shell))` (logged as
   `auto-rician`);
4. else a placeholder `0.02` (2 % of the normalized signal) with a warning.

**Intuition.** σ_m sets how sharply the posterior concentrates. As σ_m → 0 the
weight collapses onto the single best entry and the posterior mean reproduces
the MAP estimate; as σ_m grows, more entries contribute and the estimate
becomes a smooth, noise-averaged blend that can fall *between* grid points.
The posterior **std** is a genuine uncertainty map: it is small where one
tissue clearly explains the data (e.g. white matter) and large where many
tissues fit comparably well (e.g. CSF / partial-volume voxels).

`n_eff = 1 / Σ wᵢ²` (same "effective number of atoms" definition AMICO uses,
see Method 3) is the diagnostic for how sharply concentrated a given σ_m made
the posterior: `n_eff → 1` means one entry dominates (MAP-equivalent,
possibly overconfident); `n_eff → n_lib` (the vi-filtered candidate count)
means the weights are nearly uniform and the posterior mean is dominated by
the *candidate library's* distribution rather than the data. A useful target
is a small fraction of `n_lib` — enough to smooth over per-entry MC/grid
noise without washing out the fit; `fit_metadata.json` records `n_lib` so
this can be judged after the fact.

### Derived maps are posterior means (CPU and GPU)

*Amended 2026-10-16; unified to GPU 2026-12-03.*

`vi_map`, `kioV_map`, `kioVrho_map` and `water_efflux_nmol_s_cell_map` are
derived per library entry, so a posterior fit reports their posterior means,

```
⟨v_i⟩ = Σ wᵢ ρᵢ Vᵢ · 1e-6        ⟨k_io V⟩ = Σ wᵢ k_io,ᵢ Vᵢ        ⟨k_io V ρ⟩ = Σ wᵢ k_io,ᵢ Vᵢ ρᵢ
```

and water efflux is `0.042 · ⟨k_io V⟩`. These are *not* `⟨ρ⟩·⟨V⟩·1e-6` and so on:
a product of posterior means ignores the posterior covariance between the
parameters (ρ and V are strongly anti-correlated at fixed v_i), so it is biased
wherever the posterior is wide. The filenames are unchanged, so a `vi_map.nii.gz`
written before 2026-10-16 by `--method bayes` is a product of means and is not
comparable to a current one. Both CPU and GPU Bayes fitters return the matching
standard deviations (`vi_std`, `kioV_std`, `kioVrho_std`); they are not written
as maps. The run sidecar records `results_summary.derived_map_estimator`:
`voxelwise_from_fitted_triplet` (MAP), `posterior_mean_of_per_atom_product`
(Bayes on both CPU and GPU) or `product_of_posterior_marginal_means` (AMICO on
either device — which only produces marginal means, and prints a warning).

**Free water.** `--include-free-water` applies to Bayes on both CPU and GPU as
well as MAP. The free-water atom (ρ = V = 0, k_io undefined) takes part in the
posterior with its quadrature weight. ρ, V and v_i moments include it, so a
partly-free-water voxel is pulled toward zero. The k_io-dependent moments
(`kio_*`, `kioV`, `kioVrho`) are taken *conditional on the cellular atoms* (the
weights are renormalised without the free-water atom) and are NaN only when the
voxel has no cellular mass at all. `free_water_mass.nii.gz` is the atom's
posterior weight; mask on it before reading k_io in voxels where it is large.

### σ_m calibration (`--target-n-eff`)

**The same σ_m does not give comparable posterior sharpness in the fixed-S₀
and free-S₀ (`--fit-s0`) branches**, because their residuals are on
genuinely different scales, not just different units. With `--fit-s0`, each
candidate `i` gets its own least-squares-optimal `S0ᵢ*`, which absorbs the
single largest source of mismatch (overall amplitude) before the shape
residual is ever compared to σ_m — an extra fitted parameter can only shrink
a residual, never grow it, the same way adjusted-R² never exceeds R². Because
many entries in a dense library differ from their neighbors mostly in level
rather than shape, this systematically fattens the weight given to
*off-optimal* candidates once S₀ is free, flattening the posterior — for the
same σ_m, `--fit-s0` runs typically land at a much higher `n_eff` (weaker
discrimination) than the fixed-S₀ branch. This isn't a bug in either branch's
math; it just means σ_m's "how much do I trust this candidate" meaning isn't
portable between them. It also isn't fixable by a closed-form noise
correction — the gap is dominated by how residuals fall off across *nearby*
candidates in a specific library, i.e. local library geometry, not by the
measurement noise level that σ_m formulas above are derived from.

`--target-n-eff FLOAT` sidesteps this by calibrating σ_m directly against
`n_eff` instead of against noise: `n_eff(σ_m)` is monotonically increasing
for either S₀ convention (larger σ_m always flattens the posterior further),
so `calibrate_sigma_m()` (`madi/fitters.py`) bisects σ_m — on a random
subsample of the voxels being fit (`sample_size`, default 1500), not the
whole volume — until the sample's *median* `n_eff` matches the target, then
runs the full fit with that σ_m. This works identically for both S₀
conventions since it never assumes a noise model, only monotonicity.

Typical workflow: run the fixed-S₀ `bayes` fit first (with `--sigma-m` or
auto-Rician as usual), note its printed/`fit_metadata.json` `n_eff`, then
rerun with `--fit-s0 --target-n-eff <that n_eff>` so the free-S₀ run matches
the same discriminative power instead of guessing at a new `--sigma-m`.
Calibration progress (`σ_m → median n_eff` per bisection step) is printed;
the final calibrated σ_m is logged the same way a user-supplied one would be
(`method_meta['sigma_m']`, `method_meta['sigma_m_source'] = "target-n-eff"`).

**Outputs:** `kio_mean.nii.gz`, `rho_mean.nii.gz`, `V_mean.nii.gz`,
`kio_std.nii.gz`, `rho_std.nii.gz`, `V_std.nii.gz`, `residual.nii.gz`
(posterior-weighted mean residual) (+ `s0_fit_map.nii.gz` with `--fit-s0`),
plus `fit_metadata.json`.

---

## Method 3 — AMICO elastic-net NNLS (`--method amico`)

Treat the library as a dictionary **D** (columns = entry signals) and solve a
non-negative, regularized regression per voxel:

```
x* = argmin_{x ≥ 0}  ||D x − m||²  +  λ₁ ||x||₁  +  λ₂ ||x||₂²
```

Then normalize `w = x / Σx` and report the same weighted means/stds as Bayes,
plus an **effective number of atoms** `n_eff = 1 / Σ wᵢ²` (1 = one entry
explains the voxel; larger = a broad mixture).

Solver:

- `λ₁ = 0`: augmented `scipy.optimize.nnls` (ridge folded in as `sqrt(λ₂)·I`).
- `λ₁ > 0`, `λ₂ > 0`: NNLS with the L1 term folded in by completing the square.
- `λ₁ > 0`, `λ₂ = 0`: `sklearn.linear_model.ElasticNet(positive=True)`.

Defaults are `--lambda1 0.0 --lambda2 0.01` (pure light ridge). With
`--fit-s0` the un-normalized signal is used as **m**; because **x** is
unconstrained in magnitude it absorbs the amplitude, so `Σx` is the fitted S₀
(`S₀ as a free linear parameter`, same semantics as the MAP free-S₀ matcher).
`--log_space` is ignored here — the regression is linear in the signal.

**Intuition.** Rather than committing to one entry (MAP) or a
likelihood-weighted average (Bayes), AMICO reconstructs the voxel as a *sparse
non-negative combination* of library signals. λ₁ pushes toward using few
entries (sparsity); λ₂ shrinks and stabilizes the weights (ridge), which
regularizes ill-conditioned fits and yields smoother maps. `n_eff` is a handy
diagnostic for how many library atoms a voxel actually needed.

**Cost note.** AMICO solves an NNLS per voxel over the whole candidate set, so
it is much slower than MAP/Bayes and scales with the number of candidates.
Tighten `--vi-min` / `--rho-max` to shrink the dictionary on large volumes.

**Outputs:** `kio_mean.nii.gz`, `rho_mean.nii.gz`, `V_mean.nii.gz`,
`kio_std.nii.gz`, `rho_std.nii.gz`, `V_std.nii.gz`, `residual.nii.gz`
(`||D x − m||²`), `n_eff.nii.gz` (+ `s0_fit_map.nii.gz` with `--fit-s0`),
plus `fit_metadata.json`.

---

## GPU acceleration (`--device`)

All three methods can run on GPU via `numba.cuda` (no extra dependency —
`numba` is already required, same as the random-walk simulator in
`madi/walker_gpu.py`):

```
--device auto   # default: use CUDA if available, else CPU
--device gpu    # force GPU; errors out if CUDA isn't available
--device cpu    # force CPU
```

**MAP and Bayes GPU kernels are exact reorderings of the CPU math** — one
CUDA thread per voxel streams over the library instead of NumPy building the
full `(n_voxels, n_library_entries)` matrix, but the arithmetic is identical
and output matches the CPU path to float64 precision.

**AMICO's GPU path is an approximation, not a reimplementation.** The CPU
solves each voxel's `argmin_{x≥0} ||Dx-m||² + λ₁||x||₁ + λ₂||x||²` exactly
via `scipy.optimize.nnls` (active-set). On GPU, every voxel has to be solved
in parallel, so exact active-set NNLS isn't an option — instead each voxel
runs a fixed/adaptive-iteration **FISTA** (accelerated projected-gradient)
solve of the same objective, with positivity enforced by clamping to zero
each step. In practice this lands within a percent or so of the exact
optimum (see `analysis/verify_gpu_fitters.py`), but AMICO-GPU and AMICO-CPU
maps will be *close, not bit-identical* — unlike MAP/Bayes. Three flags tune
the AMICO GPU solver (ignored otherwise):

- `--gpu-chunk-voxels` (default 20000) — voxels processed per GPU launch.
  Only AMICO needs this (its per-voxel workspace is `O(n_library)`); MAP/Bayes
  process the whole volume in one launch since their device-memory use
  scales with `n_voxels + n_library`, not the product.
- `--amico-gpu-iters` (default 2000) — max FISTA iterations per voxel.
- `--amico-gpu-tol` (default 1e-8) — early-exit once the per-voxel
  elastic-net objective's relative change has stayed below this for 20
  consecutive iterations.

**Convergence depends strongly on `--lambda2`.** The ridge term isn't just
a regularizer for AMICO-GPU — it's what conditions the problem for a
first-order (FISTA) solver, and MADI library entries are highly correlated
(similar decay-curve shapes), so the unregularized problem is genuinely
ill-conditioned. At the library's own default (`--lambda2 0.01`) a couple
thousand iterations converge to match CPU almost exactly. As `--lambda2`
drops toward `0`, convergence gets much slower — `n_eff` can look stuck
high (a diffuse, non-sparse solution) well past the default iteration
budget, and *this is a real slow-convergence effect, not a stuck/broken
solver* — raising `--amico-gpu-iters` into the tens of thousands recovers
CPU-like sparsity, though exact agreement at `--lambda2 0` isn't
guaranteed even then. If you need exact low-`lambda2` AMICO behavior, use
`--device cpu`.

The resolved device (`gpu`/`cpu`) is printed at the start of the run and
recorded in `fit_metadata.json` as `"device"`.

---

## CPU memory and voxel chunking (`--voxel-chunk`)

*Added 2026-10-16; see the amendment log.*

On the CPU, MAP and Bayes form `(voxels × n_library)` float64 matrices: one for
fixed-S₀ MAP, about three for free-S₀ MAP and Bayes, and up to six for free-S₀
Bayes. For a 50,000-voxel volume against an 18,820-entry library each matrix is
7.5 GB. `--voxel-chunk N` (default 2000; `0` = all voxels in one block, the
previous behaviour) evaluates N voxels at a time. Voxels are independent given
σ_m and the library, so the block size changes the memory, never the maps: the
chunked and unchunked outputs agree to float64 rounding. The block loop lives
inside `match_voxels_batch`, `match_voxels_batch_fits0` and `bayes_fit`, after
the candidate matrix is built, so each call builds that matrix once. The GPU
kernels and AMICO ignore the flag.

`--target-n-eff` bisects σ_m on a random subsample of the *whole* volume and
takes one median n_eff over it, which is a global quantity and is not chunked.
The candidate matrix does not depend on σ_m, so `fit_data.py` builds it once
(`madi.fitters.prepare_bayes_candidates`) and hands it to the roughly 27
`bayes_fit` calls of the calibration and to the final fit.

Measured on a laptop CPU (50,000 synthetic voxels, 18,820 entries × 20
columns, peak working set): at the default chunk MAP used 1.0 GB, free-S₀ MAP
1.3 GB, Bayes 1.6 GB and free-S₀ Bayes 2.1 GB. Unchunked at 6,000 voxels the
same four took 2.7, 3.6, 4.4 and 6.0 GB, which extrapolates to roughly 21, 29,
35 and 49 GB at 50,000 voxels.

---

## Which method should I use?

- **`map`** — fast default, reproducible, no uncertainty. Use for quick looks
  and when you need the original behaviour exactly.
- **`bayes`** — when you want uncertainty maps and noise-averaged, off-grid
  estimates. Tune `σ_m` to your noise level (auto with `--rician-correct`),
  or set `--target-n-eff` directly if you want to reason in terms of
  discrimination strength instead of a noise value — the latter is
  necessary, not just convenient, when comparing a `--fit-s0` run against a
  fixed-S₀ one (see **σ_m calibration** above).
- **`amico`** — when you want a sparse mixture interpretation, regularized /
  smoother maps, and the `n_eff` diagnostic, and can afford the per-voxel
  solve. Start from the ridge default and raise `--lambda2` for more smoothing
  or `--lambda1` for more sparsity. (No `--target-n-eff` equivalent yet —
  AMICO's `n_eff` is governed by `--lambda2`, not a `σ_m`-style noise
  parameter, so it would need its own calibration knob; not implemented.)

Every non-`map` run writes `fit_metadata.json` in the output directory
recording the method, all parameters used (including the resolved σ_m and its
source — `user` / `auto-rician` / `target-n-eff` / `default-placeholder` —
plus `n_lib`, the vi/rho_max-filtered candidate-library size, for judging
`n_eff` against), the inputs, and a timestamp, so experiments are
self-documenting.

---

## Fit-time trust floor (`--trust-floor`)

*Added 2026-09-10 for Fisher/CRLB Phase 4, hypothesis H3; see the amendment log below.*

The pre-registered `S/S0` trust floor (`trust_floor` in
`madi/fisher_crlb_preregistration.json`, 0.015) says library signal that low is
Monte-Carlo noise rather than tissue contrast. It is an analysis-time and fit-time
mask, never a builder property, and it is **off by default**. `--trust-floor`
switches it on as an experimental condition. A bare `--trust-floor` uses the
pre-registered value, and `--trust-floor 0.02` overrides it. It applies to every
method and both S₀ conventions, because it acts on the columns and candidates
before any matcher runs.

| mode | flag | what is removed | what it costs |
|---|---|---|---|
| `column` (default) | `--trust-floor-mode column` | any acquisition column at which **any** candidate falls below the floor | trustworthy high-b measurements, discarded because some other tissue decays below the floor there |
| `candidate` | `--trust-floor-mode candidate` | any candidate **entry** below the floor at any used column | nothing measured; the untrustworthy library entries simply cannot win |

A per-`(entry, column)` residual mask is deliberately **not** offered. A fit is a
comparison between candidates, and masking cells gives each candidate a different
number of residual terms. That makes residuals incomparable, and it favours the
very entries the floor indicts, since an entry that drops its own worst-fitting
high-b columns is scored on an easier problem. The candidate filter is
`madi.library.candidate_selection_mask`, the same filter every matcher applies,
and the mask is `madi.fisher_crlb.fit_trust_floor_masks`. The run sidecar records
the floor, its source, the mode, the cell counts, and every dropped column, under
`fit_configuration.trust_floor_mask`.

With `column` mode on a five-shell acquisition, the fit can drop to three columns
for three parameters. The fitter prints the retained feature vector; read it.

---

## Amendment log

This reference is amended in place, per the convention in `INDEX.md`.

### 2026-09-10-trust-floor — the fit-time trust floor is documented

- **Previously:** this reference described no trust-floor option, because the
  fitter had none; the floor existed only as an analysis-time Fisher mask.
- **Now:** the section above documents `--trust-floor` and `--trust-floor-mode`.
- **Why:** Fisher/CRLB Phase 4 tests hypothesis H3 — that high-b library values
  below the floor drive the unrealistic-volume artifact — by switching the floor on
  in a fit. See `fisher_crlb_analysis_plan.md` §7 and its amendment
  `2026-09-10-phase4-trust-floor-fit-forms`. Nothing else in this document changed.

### 2026-10-16-cpu-chunking-input-paths-bayes-derived — chunked CPU fits, drive-letter inputs, posterior-mean derived maps

- **Previously:**
  - The CPU matchers processed every voxel in one call and rebuilt the candidate
    matrix in each `bayes_fit` call (about 27 times inside `calibrate_sigma_m`).
    Peak memory grew with the voxel count into tens of GB.
  - `--input` was split on every `:`, so a Windows path such as `C:\data\dwi.nii.gz`
    failed with "Too many ':'-separated fields".
  - `--method bayes` wrote `vi_map`, `kioV_map`, `kioVrho_map` and the water-efflux
    map as products of the kio, rho and V posterior means (the defect noted in
    `fisher_phase4.md`). `--include-free-water` reached MAP but not Bayes.
- **Now:**
  - `--voxel-chunk` (default 2000) blocks the CPU MAP, free-S₀ MAP and Bayes loops,
    and the candidate matrix is built once per fit and reused by the calibration.
    Results are unchanged (see **CPU memory and voxel chunking**).
  - A drive-letter prefix (`^[A-Za-z]:[\/]`) inside a path field of `--input` is part
    of the path; `Δ:dwi[:bvals[:bvecs]]` and `δ,Δ:...` are unchanged. The script also
    switches stdout and stderr to UTF-8 so the δ, Δ and ⚠ status lines print on a
    Windows console.
  - CPU Bayes writes the derived maps as posterior means of the per-entry products
    under the same filenames, so `vi_map` is now a posterior mean. The sidecar records
    `results_summary.derived_map_estimator`. Bayes on GPU and AMICO still write products
    of means and print a warning. `--include-free-water` is passed to CPU Bayes (the
    GPU kernel refuses it) and adds `free_water_mass.nii.gz`.
- **Why:** a 100k-voxel CPU fit needed tens of GB; the Windows path failure blocked
  the end-to-end contract test; and the product-of-means maps misreport the derived
  endpoints whenever the posterior is wide. Maps from `--method bayes` written before
  this date have product-of-means derived maps and should not be mixed with new ones.
  The fitted `kio`, `rho` and `V` posterior means and stds are unchanged.
