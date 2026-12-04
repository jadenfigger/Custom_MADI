## lead (physics review / integration)
- **T_max 320 -> 340 ms (N_STRIDES 680, 35 occupancy samples).** Required FEXI blocks under the 80 mT/m limit at b=2000
  need (delta,Delta)=(16,24.5) ms (the brief's (13,19) needs 106 mT/m and its fallback (15,22) needs 85.5 mT/m); with
  them the t_m=250 ms columns end at 333 ms. Extending the simulated window keeps all four mixing times (+6% compute).
- **Membrane calibration:** p = kappa*(A/V)*ts / I with I the exact non-central-chi-square exit integral (SPEC 2.1),
  not MADI Eq. 5 (kappa*sqrt(6 ts/D_i)); with Gaussian steps Eq. 5 would realise a rate sqrt(6/pi)=1.382x the nominal
  kappa*A/V. Realised k_se/k_ne verified against nominal in tests.
- **Re-entry placement:** walkers entering a soma/neurite are placed by exact exit-propensity rejection sampling
  instead of on the shell |u| = R - eps; this makes uniform intracellular density exactly stationary (equilibrium gate).
- **Neurite walls:** rejected transverse steps still apply the axial displacement (axial diffusion is unrestricted;
  rejecting it would bias axial D by ~12% at r_n=0.5 um, ts=1 us).
- **SMEX gate run with axis_mode='memory'** (walker re-enters a neurite with its own axis, SMEX's assumption); the
  production 'fresh' mode (new random axis on each re-entry, as specified) is reported against SMEX, not gated.
- **FEXI signal** = <cos(phi_filter) cos(phi_readout)> (one stored quadrature of the stimulated echo; the factor 1/2
  stimulated-echo loss is applied in the Stage-2 noise model, not in the signal).
- **Equilibrium gate** in the merger is evaluated against the theta-implied fractions, as a diagnostic (max|z| > 4
  flagged), because 105 correlated z values per point make a hard 2.5-SE cut fail by multiplicity alone.


## waveforms.py
- Min-TE solver returns None for PGSE pairs with Delta < delta+8 ms+ramp (lobes cannot straddle the +-4 ms refocusing gap): e.g. C2 (6,13). TE_min is metadata-only for connectome; columns are kept (G check only, per SPEC).
- A8 shells 2300/4250 added only for Delta=49 (A8); C2 uses the base 9-value b list.
- (Superseded by lead, see below) FEXI t_m=250 columns originally exceeded 320 ms (333 ms). Total length counts gradient end only (no EPI tail).
- b_f=0 readout-only columns are deduplicated across t_m and par/orth (4 columns); readout block starts at 1.0 ms (shares the filter shape).
- STE: optimised by SLSQP on cell values (analytic Jacobians) with moment/isotropy equalities, then exact moment projection + exact whitening + amplitude scaling (1-1e-9 margin). Per-axis unit shapes carry their own G. Sim clock shift places first window start at 1.0 ms (gap between windows preserved). LTE/STE spectral centroid = centroid of sum_axes |q(f)|^2 incl. DC, from FFT of q at cell boundaries (approximate, <=1 kHz).
- b=0 column references shape 0 with G=0.

## explicit_3d
- `a` is iterated downward (fixed point on f_n) but floored at 2.2 um; f_n above ~0.37-0.49 (clipped) is not reachable (e.g. x3d 0 target f_n 0.525 realises ~0.375). Realised fractions are recorded in `geometry` metadata; `theta_realised` uses the exact analytic fractions (sphere volume, rod length minus excluded intervals); MC volume sampling (2e6 pts) is stored alongside and agrees.
- Sphere count N_s = round(f_s*L^3/V) with no minimum (can be 0 when f_s is tiny, e.g. x3d 2); L may hit the 64 um cap for large R_s / small f_s.
- Rod with both wall and cap violation in one step: exit tried independently with p_n and p_cap (exit if either fires); otherwise only the non-violating components move. Entry p_ei uses p_cap when the start point already lies within the rod's transverse radius, else p_n.
- Initial position r0 is uniform in the box; W/ΔY use the displacement from r0 (geometry uses r0 + r).
- Equilibrium test uses ts = 2 us (test speed); production default stays 1 us. The explicit-3D kernel is ~2e7 walker-steps/s on the RTX 2060 (FP64-bound).

## amendment 2026-12-04 (surrogate-training outputs)
- **Seed design unchanged:** the brief's "independent stream per point, hashed from the point index" was already the
  implementation (splitmix64-hashed `SEED·10⁶ + pid`); no CRN across θ.
- **Noise floor:** per-ensemble means (15 dof at every point) are the primary noise estimate; the 64 replicate pairs
  (1 dof each) cross-check that the ensemble SE is honest and that no component is shared between seeds.
- **Score function:** covariance form Cov(cos φ, score) per ensemble (O(1/N) bias, removes the E[score] = 0 noise);
  snapshot at each column's last gradient stride. Stored as mean/SE only (not per ensemble) to keep the merged
  archive under 30 MB.
- **Re-run required:** v1 shards lacked S_ens and the score, so the full array is re-run into `data/shards_v2/`; v1
  shards (same seeds) are a bit-for-bit regression reference for S_mean.
- **Structural NaN k_real:** k_se/k_ne are undefined for benchmark points with an empty compartment; run_shard no
  longer exits 3 for them and the merger accepts them (counted as `k_real_structural_nan`).

## Stage 2 analysis choices (2026-12-04)

- **PCA rank: 35, not the brief's 20–25.** The amendment's noise criterion (signal variance ≥ replicate/ensemble noise variance per PC) selects 35. Truncation residual at 35 is 0.006 σ_vol median.
- **Design points for protocol (d): the first 256 Sobol points.** A stride-4 subsequence is not a balanced net and biased the CRLB medians. The other 768 points are held out and reported (`median_relCRLB_pct_heldout`).
- **Posterior sampler: per-realisation adaptive importance sampling.**
  - Setup: prior bank, then two t₅ stages combined by deterministic mixture.
  - It replaced single-stage prior-bank IS (n_eff 2–50) and shared-box iterated IS (n_eff ~12 at κ = 0).
  - Kish n_eff is now 41–839 (median per cell).
- **T2-mismatch stress test.** The perturbation comes from an exact no-exchange compartment model (stage2/compartments.py) and is added to the MC truth. It is exact at κ = 0 and an upper bound for κ > 0.
- **Go/No-Go encoding.**
  - C1 = max(median relCRLB κ_m, φ_soma) at SNR 50 ≤ 30 %, with Clinical80_PGSE ≥ 60 %.
  - C2 = median over the 4 archetypes of the posterior-mean-κ suppression ratio vs Clinical80_PGSE ≥ 3×, clean and under T2 mismatch.
  - GO requires one protocol to pass both; CONDITIONAL means one passes.
