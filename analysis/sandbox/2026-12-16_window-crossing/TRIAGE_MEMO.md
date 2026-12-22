# TRIAGE MEMO · window-crossing (E-WIN) · 2026-12-16 · Track 0, Class 2 only

Scope: saved sphere-lattice runs `lat_k{0,10,30,60}_D3` (R 5 µm, a 10.5 µm, v_i 0.452, D 3 µm²/ms), pure
components and noncommunicating mixtures, δ 8 ms, Δ 19/49 ms. Simulation precision only. No measurement noise,
no T2 weighting, one geometry. Nothing here bears on neuronal exchange or cortical inversion. Every number
comes from LAB_NOTES entries, cited by time.

**Where the order changes (P30 vs k10/k60 mixtures, by k60 share at which the mixture overtakes P30; 16:52 P4):**
flux 0.40 → r(0–19) 0.52 → Δ19 shells/fits 0.52–0.55 → Δ49 shells 0.58–0.67, Δ49 fits 0.62–0.66 →
cumulative 0–49 0.69 → r(19–49) 0.78. All 26 physics checks and all signal/estimator checks passed (16:48 P1, 16:50 P2).

## Kill
- **Flux as the physical ordering for these pairs** (16:48, 16:50). At matched flux (P30 vs 0.6 k10 + 0.4 k60: Δflux −0.05,
  z −0.8) escape differs in both windows (+5.0, +13.7 s⁻¹). For P30 vs 0.55/0.45 the flux order reverses (z −43) but escape does not.
  Every shell and posterior-mean fit at both Δ follows escape, not flux.
- **Best-node free-geometry fit as a comparator** (16:50). Identical P30 halves differ by −5 to −16 s⁻¹ (sign frequency up to
  1.00). Best node within the proxy is stable and matches the proxy posterior mean.
- **Nearest-of-4 lattice reference** (16:50). It labels every k10/k60 mixture 30. Superseded by the interpolated reference (16:51).
- **Bootstrap sign frequency as a resolution test** (16:50). Identical specimens reach 1.00 with 4-batch halves. Use the
  identical-pair magnitude (signals ≤ 2.3e-3, fits ≤ 0.46 s⁻¹) as the floor.

## Park
- **Inference as the locus of order change.** The interpolated lattice reference, free V0 and proxy V0 cross within ≈0.03 share
  of each other (16:52), even though label scales differ by up to 4× (P30: free 48 vs proxy 12 at Δ19; 16:50). Revive if another geometry
  gives a Voronoi crossing that diverges from its own physical-family reference. This is the E-COH/E-DIR geometry route, which a
  fixed-geometry lattice cannot test.
- **0 + 60 heterogeneity (Mc50).** It is resolved and order-consistent everywhere (16:50, 16:51). There is nothing to chase unless noise is added.
- **Measurement noise.** It is untested. The missing input is shell noise at CDMD SNR and direction counts (32/64/64), which is needed
  to judge whether 1–2 s⁻¹ Δ49 gaps survive.

## Candidates for graduation
**C1 · Arm-level fitted-rate reversal from kinetic heterogeneity at fixed geometry.** P30 vs 0.4 k10 + 0.6 k60 (Mb40) at
Δ19: all shells and fits say the mixture is faster (lattice ref −4.4, free −2.85, proxy −3.41), as r(0–19) does (−4.0). At Δ49 the fits
say P30 is faster (lattice +1.2, free +1.9 to +2.2, proxy +1.4 to +1.7), as r(19–49) (+8.3) and 0–49 escape do. This holds on A1/A2, on
common shells and on bank-native shells (16:50, 16:51). The band where the two arms disagree is k60 share ≈ 0.52–0.62 (16:52).
*Vulnerability:* one lattice, one D, equal-diffusivity noncommunicating mixtures, no noise or T2. The Δ49 gaps (1–2 s⁻¹) are only a few
times the identical-pair floor. Five of six A1/A2 bank columns are b-interpolated (16:47).
*Smallest clean test:* fresh-seed lattice runs at two radii (e.g. R 4 and 6 µm) with intermediate pure components (k 20, 45),
plus shell noise at CDMD SNR. Check whether the arm-disagreement band persists and is predicted by r(0–19) vs cumulative
escape. Rough cost: about 8 short lattice runs (a few GPU-hours). This needs a PI ruling, because it is new MC.

**C2 · Δ49 PGSE contrast lags cumulative escape, so a third observation is needed.** For 0.35 k10 + 0.65 k60 (Mx), physical escape
says P30 is faster on 0–49 (29.47 vs 28.06) and on 19–49 (+6.5, z +52). Yet the physically matched lattice reference at Δ49 says Mx is faster
(−0.7 to −2.3; 16:51). Δ49 shells split sign: b1500 +13.7e-3, b4750 tie, b6000 −2.9e-3 (16:50). No δ 8 / Δ ≤ 49 quantity tracks
the 19–49 crossing at 0.78 (16:52). The contrast is lost in PGSE, not in inference.
*Vulnerability:* PGSE samples finite trajectories with finite-pulse weighting, so it is not a first-exit counter. The band
0.65–0.69 is narrow (≈ 4 sweep steps) and comes from point estimates.
*Smallest clean test and falsifier (independent physical truth):* new lattice runs of the same mixtures with Δ up to about 80–100 ms
and first-exit histograms to that horizon. C2 is falsified if the long-Δ fit crossing share stays ≤ the 0–Δ cumulative crossing and
never approaches the late-window share. Rough cost: similar to C1 (one GPU-session). This needs a PI ruling.

Sandbox only: Class 2. There is no RDR impact, and no promotion without a new PI ruling and a clean rerun.
