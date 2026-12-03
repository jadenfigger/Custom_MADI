# State of evidence (12 Nov 2026) - addendum to BRIEF.md for round-2 agents

Read BRIEF.md first. This file adds facts recovered since. Tags: [project] = observed in the project's own data/code;
[lit] = published; [unverified] = reported by an assistant but not checked.

## What the model is and what the fits return
- Library: Monte Carlo walkers in contracted Poisson-Voronoi cells (isotropic, closed, uniformly permeable membranes), ONE
  intrinsic diffusivity D0 = 3 um^2/ms everywhere, rectangular monopolar PGSE only. Universal library covers delta 1-30 ms,
  Delta 1-80 ms, b 0-12,000 s/mm^2 (25 b-values), ~18.8k entries over (k_io 0-130 s^-1, rho, V) with v_i = rho*V in 0.40-0.99.
  No T2, no sticks/neurites, no two diffusivities, no OGSE/double-diffusion-encoding, residence times not recorded. [project]
- The library obeys an exact scaling law (verified to Monte Carlo error): the normalised signal depends only on
  v_i, b*D0, D0*t/V^(2/3), k_io*t, delta/t. [project]
- Human grey matter (CDMD, delta 8, Delta 19/49 ms, nine shells b 1500-9850): cortex k_io ~69 s^-1, rho ~1.1e6 cells/uL,
  V ~0.76 pL, v_i ~0.9; putamen 45 / 1.17e6 / 0.69; hippocampus 44 / 0.96e6 / 0.76. [project]
- Rat brain, in-house FSE-DWI at 9.4 T (delta 5, Delta 15/40 ms, b 1000-6000, single slice, 6 directions): k_io ~57-75 s^-1,
  V ~0.4-0.7 pL; two-Delta fit narrows rho/V posteriors (relative SD ~0.46-0.98 single Delta -> ~0.12 both), but the
  sequence has a known artefact at b >= 4000 and the posterior sits on few library entries. [project]
- Real cytometry: cortex has ~1e5 cells/mm^3 (= per uL) in total and neuronal somas of several pL, with ~20% extracellular
  space; so the fitted "rho" is ~10x too high and "V" several-fold too small to be literal cells. [lit, order-of-magnitude]
- Springer's original MADI (single diffusion time) reported cortex k_io 6.6 s^-1, rho 0.11e6, V 6 pL. The project's nine-shell
  human data reject that point decisively (delta chi2 ~390); cause of the disagreement unresolved. [project]

## What is known about the two-diffusion-time result
- Genuine information: prior-free identified sets for rho shrink from 1.2-2.0 decades (one Delta) to 0.26-0.59 (three shells
  over two Delta) to 0.12-0.23 (nine shells). The gain is entirely along ln(rho/V) (size versus count). [project]
- A single-Delta multi-b decay carries only 2-3 independent numbers; nine shells over two Delta carry ~4. [project]
- Each single Delta leaves a 1-D ridge in (V, k_io); the two ridges intersect. [project]
- The model is rejected at the measured thermal noise (chi2 18-37 on 9 shells). Residual pattern (data minus model): positive
  at the lowest b (Delta19 b1500), negative at mid b, positive at the highest b (Delta49 b9850). A non-exchanging stick
  compartment helps deep grey matter and cerebellar cortex, not cortex. [project]
- New (12 Nov): a free signal amplitude a (S -> a*S) cuts cortical chi2 from 23.6 to 13.8 with a ~1.13 (GREATER than 1, so
  it is not CSF partial volume); stick + amplitude gives 11.3. Nine-shell rho, V move < 10%. [project]

## Why the exchange rate is suspect
- At the fitted grey-matter geometry and k_io = 0, the library predicts S(Delta49)/S(Delta19) = 2.0 at b = 4250 (restriction
  makes signal RISE with diffusion time). The data show 0.90. The model needs k_io ~50 s^-1 just to cancel its own restriction
  and ~12 more to produce the observed 10% drop. So ~80% of fitted k_io offsets modelled restriction. [project]
- On the same voxels NEXI (sticks + Karger exchange, no restriction) gives t_ex ~67 ms, i.e. neurite efflux ~10 s^-1;
  MADI k_io is 3-8x larger but rank-correlates across regions (Spearman 0.87). Sphere+exchange gives ~39 s^-1 in cortex.
  SANDIX (soma + sticks + exchange) is unidentifiable (t_ex runs to its 1 ms bound). [project]
- Published grey-matter exchange times range from ~3-10 ms (rodent, short diffusion times, strong gradients) to 40-100+ ms
  (human, longer diffusion times); relaxometric/contrast-agent methods give hundreds of ms. [lit, to be verified]
- Active (Na+/K+-ATPase-coupled) versus passive water exchange is disputed: Springer's group argues active; Williamson,
  Basser et al. (bioRxiv 2024.12.12.628254, still a preprint) argue steady-state exchange in neural tissue is primarily
  passive. [lit]

## Striking coincidence found today (hypothesis, not established)
- Human fits (Delta 19/49) and rat fits (Delta 15/40) give the SAME dimensionless groups: D0*t/V^(2/3) ~0.5-0.7 at the short
  diffusion time and k_io*t ~0.6-1.0. Fitted V scales roughly as (diffusion time)^(3/2) between the two datasets. One reading:
  tissue has no single characteristic size within the window (scale-free/disordered neuropil), so a single-size model
  returns a "cell size" set by the diffusion-time window rather than by the tissue. The other reading: rat and human cortex
  really are similar at the micron scale. Not yet tested within one dataset.

## Prior art facts
- Monte-Carlo-trained estimators of permeability with MULTIPLE diffusion times already exist: Nedjati-Gilani et al. 2017 and
  Hill et al. 2021 (NeuroImage; random forests trained on simulations of permeable cylinders; delta 5 ms, five Delta
  10.8-20 ms). So "simulation-library methods used one diffusion time" is true only of published MADI work. [lit]
- CRLB/feature-elimination design of (b, Delta) protocols for grey-matter exchange exists (Uhl et al. 2026, Imaging
  Neuroscience); Bayesian expected-information-gain design for cell-size imaging exists (Dai et al., MRM, in press). No
  design for discriminating rival grey-matter models, and no design over a Monte Carlo library, was found. [lit, limited search]
- No published use of profile likelihood / prior-free identified sets for a microstructure model was found; no explicit
  statement that "high test-retest repeatability can be produced by the prior" was found. [lit, limited search]
- Public multi-diffusion-time data: WAND (170 humans, Connectom; delta 7, Delta 18/30/42/55 ms, two b per Delta); Connectome 2.0
  OpenNeuro ds007739 (2 humans; delta 6, Delta 13/30 ms, 8 b per Delta); an ex vivo rat set with delta 2.5, Delta 7/15/20/30/40 ms,
  b 1000-3000 (access unverified). [lit/unverified]

## Resources and constraints
- One graduate student + AI assistants; a PI who likes the Bayesian framing and wants Fisher-information protocol optimisation
  next; a 9.4 T preclinical scanner with an in-house FSE-DWI sequence still being debugged; a university HPC cluster (the
  universal library took a large build); a 16 GB laptop for analysis. Human scanning with strong gradients is NOT available;
  public data are.
