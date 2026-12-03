# Option 1: a Bretthorst-style posterior over the MADI library — feasibility

2026-10-27. This answers a question; no existing file was changed. The numbers come from
`analysis/option1_bretthorst_check.py` (seed 20261027):

```
PYTHONUTF8=1 python analysis/option1_bretthorst_check.py
```

Output: `analysis/outputs/option1_bretthorst/results.json`. The b0 noise read from the raw DWI is cached in the same
folder.

**Bayesian_MR is not on this computer.** No `bayesmr` folder was found on C:, D: or E:, so the statements about it rest
on the brief.

**Set-up.**
- Data: sub-001 ses-01 part-real, 600 random voxels from the 5 GM regions.
- Arms: A8_all (9 shells over Δ 19/49) and A2_D49 (3 shells).
- Library: `madi_cdmd_d8_D19-49_rhoV2x.npz`, 74,613 candidates with v_i 0.40–0.99, no free water, quadrature prior.

| tag | posterior |
|---|---|
| M0 | production: S0 fixed (data/b0), Gaussian, σ_m = 0.010934 |
| M0free | `bayes_fit(fit_s0=True)`, same σ_m (the script's copy matches `bayes_fit` to 1e-13 in k_io mean) |
| B1 | option 1 as briefed: b>0 shell means, one free S0, Jeffreys σ, unweighted |
| B2 | option 1 for these data: B1 plus the b0 mean as a data value, every value weighted by its volume count (32/64 directions, 50 b0) |
| G2 | B2 with σ known (b0 temporal SD/S0 = 0.0438 per volume, measured here) instead of integrated out |

**Formula correction.** With one amplitude (uniform prior) and σ integrated out under a Jeffreys prior, the exact result
is:

  L_i ∝ (s_i·s_i)^(−1/2) · Q_i^(−(N−1)/2)

This is Bretthorst's (N−m)/2 with m = 1, together with the det(g)^(−1/2) factor. The brief's (Q_i/2)^(−N/2) is the
known-S0 case. With weights, replace m and s by √ω·m and √ω·s.

## 1. Relation to MADI's current fit

The computation is the same. Q_i is exactly the free-S0 residual in `bayes_fit`: same matrix product, same candidate
filter, same quadrature weights `weights`, same S0 > 0 mask. Only the map from residual to log-weight changes:

| fit | log-weight |
|---|---|
| M0 | −SSE_i/(2σ_m²) |
| M0free | −Q_i/(2σ_m² Ŝ0_i²) |
| B | −½ log(s_i·s_i) − ((N−1)/2) log Q_i |

Near the best entry, ((N−1)/2) log Q ≈ ΔQ/(2σ̂²) with σ̂² = Q_min/(N−1). So option 1 is a Gaussian fit whose σ is
re-estimated in every voxel from its own best residual.

**What changes in practice:**

**(a) No σ_m calibration, but no less tempering.** σ_m = 0.010934 is already the median tissue MAP residual (README,
"σ_m decision"), so on average B2 lands where production does:
- σ̂ (per direction): median 0.061; 5–95% range 0.030–0.142.
- σ_m expressed per direction: 0.062 (32 directions) and 0.088 (64 directions).
- Thermal noise: 0.044.
- A8 n_eff: median 33 (B2) vs 27 (M0).
- A8 median SD: k_io 14.7 vs 14.5 s⁻¹; v_i 0.058 vs 0.044.
- Posterior means close to M0: median |Δk_io| = 2.6 s⁻¹, |Δv_i| = 0.014.

So the N/2 power does **not** make the posterior uniformly sharper. It redistributes width: voxels that fit well get
narrower posteriors, voxels that fit poorly get wider ones, across a factor of about 4.7 in σ̂.

**(b) Known noise is what sharpens.** G2 uses the true thermal σ. It gives median n_eff 6, puts more than half the
mass on one entry in 18% of voxels, and halves the k_io SD (6.2 s⁻¹). The data do not support that: the residuals are
about 1.4× thermal.

**(c) b0 has to be data.** B1 drops it, which leaves S0 free with nothing to fix it. v_i SD rises to 0.111 and the
v_i mean shifts by 0.10.

**(d) MADI's existing free-S0 Bayes weight is not a likelihood.** Dividing Q_i by Ŝ0_i² tilts the posterior toward
entries that need a large S0:
- Real data: n_eff 9,164 (flat); v_i mean 0.68 against 0.84 for M0.
- Synthetic data: 90% coverage of log ρ and log V only 0.50 and 0.52.

B2 replaces this branch properly. This finding stands even if option 1 goes no further.

**Other points:**
- **`--log_space`** makes the noise heteroscedastic (σ/s grows with b), which violates the equal-variance assumption
  even more. It has no place in option 1.
- **Free water.** As an atom, free water is simply one more entry with the same single amplitude, so nothing changes.
  As a second amplitude (A₁s_i + A₂e^(−bD)) the posterior is still closed form (a 2×2 g per entry), but f ≥ 0 needs
  a truncated integral. Comparing evidence across different m also needs proper amplitude ranges, so the Occam factor
  depends on S0_max.

**Synthetic check: is the posterior calibrated?**
- Truths: 400 off-grid entries from `_rhoV2x_k2x` whose k_io is not a node of `_rhoV2x`, with v_i 0.5–0.9 and
  k_io 2–60.
- Noise: thermal, no model misfit.

Coverage of the nominal 90% interval (k_io / log ρ / log V / v_i):

| fit | A8_all | A2_D49 |
|---|---|---|
| B2 | 0.88 / 0.91 / 0.93 / 0.91 | 0.95 / 0.92 / 0.93 / 0.96 |
| G2 | 0.85 / 0.89 / 0.92 / 0.91 | 0.98 / 0.95 / 0.96 / 0.97 |
| M0 (σ_m = 0.010934) | 0.98 / 0.98 / 0.99 / 0.99 (too wide; true shell SD 0.006) | 0.99 / 0.96 / 0.97 / 1.00 |
| M0 (true σ) | 0.83 / 0.84 / 0.87 / 0.88 | — |

So integrating σ out costs almost nothing against knowing it, and it stays calibrated when σ is unknown.

**Low degrees of freedom.** With 3 shells (A2: N = 4, 3 degrees of freedom):
- σ̂ is very noisy (5–95%: 0.003–0.079).
- It is biased low, because the minimum over 74k entries overfits.

These posteriors are heavy-tailed and still prior-dominated (n_eff 205), so they are fine for comparison but are not a
noise estimate. B1 and M0free returned NaN moments for some synthetic A2 voxels; this was not investigated.

## 2. Soundness for MADI's data (Student-t assumes i.i.d. equal-variance Gaussian noise)

| issue | matters? | fix |
|---|---|---|
| Shells average 32/64 directions, b0 averages 50 | yes; variances differ by 2× | per-value weights ω = n_dir (done in B2; σ stays a single integrated scale) |
| S0 normalisation | yes; dividing by a noisy b0 correlates all values | fit raw values with S0 as an amplitude and b0 as data (B2). For CDMD, both Δ share the same 50 b0 volumes (one series, one TE), so m = 1. Separate series per Δ (likely for the rat data) give one amplitude per Δ, m = n_Δ |
| Rician floor at high b | not for part-real CDMD (Gaussian); yes for magnitude data, where the shell-averaged bias is a systematic shift, not noise | real-valued reconstruction, or Rician/noncentral-χ correction before fitting. A floor in the forward model needs σ, which breaks the analytic σ integral (then use G2 with σ from the background) |
| Library MC noise | no | median MC SE 3.1e-4 against shell noise 0.0077 (b1500) and 0.0055 (b6000) at Δ19: ratio 0.04–0.06, i.e. at most about 0.3% of the variance. CRN makes it mostly a shared offset anyway. Interpolation error in `_rhoV2x` is a separate question (`finegrid/interp_error_comparison.py`) |
| Model misfit | yes, the main one | the Student-t absorbs misfit into σ̂, which is honest on average, but misfit is not white across b. It is still better than one global σ_m |

## 3. Cost

- **CPU.** Same as the current CPU path plus one `log` per (voxel, entry). On 600 voxels × 74,613 entries, numpy:
  M0 2.02 s, B2 2.31 s. Extrapolated linearly to the 187,195-voxel brain mask: about 630 s against 720 s on one
  process.
- **Memory.** Unchanged: chunk × n_lib × 8 B per work matrix (60 MB per 100 voxels; a few such matrices are live).
- **GPU.** The free-S0 kernel already makes two passes (best residual, then weighted sums). The Bretthorst weight is
  a change to the second pass only. It was not run here (no CUDA).
- **Grid resolution.** B2 is only slightly sharper than production (n_eff 33 vs 27; voxels with w_max > 0.5: 2.7% vs
  0.7%), so the grid limits it about as much as it limits M0 today. The k_io-marginal dips stay, and get worse in the
  well-fitting tail (5% of voxels have σ̂ below half the median, i.e. about 4× the curvature). With known σ (G2,
  18% one-entry voxels) the grid would be the bottleneck.
- **Evidence.** Σπ_iL_i works:
  - Original vs 2× ρ/V library: log BF median 0.00 (5–95% −0.39…+0.53 in A8), so the quadrature weights make the
    evidence grid-independent, as they should.
  - Prior v_i ≤ 0.80 vs ≤ 0.99: A8 median −0.70 (−5.4…+0.39), a mild preference for the full range; A2 about 0.

## 4. Integration

**(a) `--method bretthorst` inside MADI** — about 1–2 days, including tests.
- **Steps:**
  1. A new branch next to `fit_s0` in `bayes_fit` / `_bayes_posterior`: log-weights from Q, weights ω, b0 as a
     column.
  2. `fit_data.py` returns per-column n_dir (it computes `n_dir`, then keeps only the mean) and b0 as data.
  3. Report the evidence and σ̂ maps.
  4. Add a GPU kernel variant.
- **Gains:** reuses the candidate builder, (δ, Δ, b) snapping, free-water handling, run records and the CDMD pipeline.
  It fixes the free-S0 weight bug at the same time.
- **Risks:** little. The sharpness is close to current fits, and old outputs can be reproduced side by side.

**(b) MADI as a "library model" in Bayesian_MR** — about 1–2 weeks. This is a guess: the code could not be inspected.
- **Bayesian_MR would need:**
  - Abscissae of several columns per value: (δ, Δ, b), plus n_dir for the weights.
  - Multi-Δ input as a volume table, or several 4D NIfTIs with sidecars, instead of one 4D file with .bval/.bvec.
  - A **discrete-parameter method**: an exhaustive sum over entries next to McMC / search / µGUIDE. McMC on a lookup
    table is the wrong tool.
  - Quadrature weights as the prior.
  - Free water as a second amplitude with f ≥ 0, and proper amplitude ranges for the evidence.
  - Reading the 5–15 GB library lazily, with column selection and snapping tolerances.
  - Chunked, vectorised voxel loops. A per-voxel Python loop would be far slower than §3 (not measured).
- **Gains:** the Bretthorst framework, evidence and model-comparison tooling, µGUIDE measures, and a shared lab
  toolbox.
- **Risks:** (δ, Δ, b) snapping, prior and S0 conventions duplicated in two code bases and drifting apart; slow
  whole-brain runs; harder to reproduce the ISMRM numbers.

## 5. Recommendation

I recommend a **hybrid, not (b) alone.**
- Put the posterior core in MADI as a pure function: (m, ω, L, π, amplitude blocks) → log L, weights, moments, log Z.
  It is (a) minus the CLI, roughly a day.
- Bayesian_MR then gets a thin "library model" adapter that calls it and adds what it does well: evidence-based model
  comparison across library variants, µGUIDE-style summaries, and a single interface for the lab.

**Why I don't go all the way to (b):**
- The value lies in the library conventions: snapping, quadrature prior, candidate filter, free-water atom. These
  already live, tested, in MADI.
- Bayesian_MR's abstractions (continuous models, one b abscissa, one 4D image) need four extensions to host it.

**Agreeing with the earlier view, with corrections:**
- On these data option 1 is the same family as MADI's fit. Its gains are: no σ_m, a proper S0, per-voxel width, and
  evidence.
- It is *not* much sharper than production, because production's σ_m was already set from the residuals.
- It exposes a real flaw in MADI's free-S0 Bayes weighting.

**When (a) alone would be better:** if the evidence/µGUIDE tooling is not actually needed soon, or if Bayesian_MR
cannot take multi-column abscissae without a redesign. Check that with Isaac before committing to (b).
