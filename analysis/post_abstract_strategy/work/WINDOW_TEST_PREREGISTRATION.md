# Window-tracking test: decision rule written before the Connectome 2.0 / WAND data were fitted

Written 2026-11-12 ~13:50 local, after the null simulations (`window_null_sims.log`) and before any fit of ds007739 or WAND.

**Comparison.** Connectome 2.0 ds007739 (delta 6 ms, Delta 13/30 ms; t = 11/28 ms) versus CDMD (delta 8 ms, Delta 19/49 ms;
t = 16.3/46.3 ms). Identical b-values. Nine shells (Delta-short b 1500-6000; Delta-long b 2300-9850), grey-matter-like voxel
class defined by the same rule in both datasets. Primary statistic: ratio of class-median fitted V and k_io (C2 / CDMD),
amplitude fixed (a = 1) and amplitude free reported side by side.

**Predictions.**
- Tissue property (H_cell): V ratio = 1, k_io ratio = 1.
- Pure window tracking (H_track): V ratio = (17.5/27.5)^1.5 = 0.51, k_io ratio = 1.57.
- Null band from simulation (fixed cells plus stick 10-20%, dot 2%, amplitude error, D0 error, size mix), grey-matter-like
  truths: V ratio 0.73-1.17, k_io ratio 0.75-1.18.

**Decision rule.**
- V ratio < 0.65 AND k_io ratio > 1.3: tracking beyond what the simulated contaminants produce.
- V ratio >= 0.85 AND k_io ratio <= 1.2: behaves like a tissue property.
- Anything else: ambiguous (compatible with fixed cells plus an unmodelled non-exchanging compartment).
- Uninterpretable if: the two C2 subjects disagree by more than the gap between predictions; or the result flips between
  the two noise-floor corrections; or CDMD magnitude data processed through the same pipeline do not reproduce the CDMD
  real-valued fit within 20% in V.

**Known confounds not removed.** Different subjects and scanner; TE 53 vs 77 ms; raw (no eddy/distortion correction) and
magnitude data for C2 versus preprocessed real-valued data for CDMD; nominal b-values in both.

**WAND.** The null simulations show the long pair (Delta 42+55, three measurements) is unstable (V ratio 0.36-1.27 across
contaminants), so WAND short-versus-long pair fits are NOT a valid window test. WAND is used for (i) a model-free time
dependence at four diffusion times and (ii) an all-seven-shell fit as a replication of the CDMD fit at a similar window.
