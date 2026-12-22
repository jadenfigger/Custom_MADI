# TRIAGE MEMO · residual-rank (E-RES) · 2026-12-16 · Class 2 only (synthetic, in-bank, V0 on original library)

**Question.** Can two repeatable, agreeing V0 fits both report a false exchange gap with no observable warning? Short answer: **yes**, routinely. The data almost never require the gaps V0 reports, true or false. Sources: LAB_NOTES timestamps below; numbers in `out/*.json`.

**What happened**
- The infrastructure matches the audit core exactly (|ΔK| ≤ 5e-13) and reproduces the RDR §2 table [16:33].
- At constant k = 60 with packing matched (v_i 0.69–0.71), size alone moves K_A1 from 39 to 81 (trough 58.8 at 2.87 pL), while K_A2 rises monotonically. The 2.9 vs 57 pL gap is concordant (A1 +22.5, A2 +13.5), ≥ 7× the clean 10 s⁻¹ step [16:36].
- Regionally, 2 pL vs 6 pL groups with identical k give repeatable agreeing false gaps: A1 +7.0, A2 +5.9 on both visits, and +6.9/+6.3 at σ 0.03. These exceed a matched true +10 step (+0.9/+1.9) [16:41, 16:47].
- The direct refit explains it: the six-shell profile is below 1 χ² over k ∈ [21, 130] at 57 pL and [2, 115] at 2.9 pL. K follows posterior mass, not the signal [16:46].

**Kill**
- *Absolute misfit as a ranking warning.* It misses 1084–1112 of 1146 concordant false gaps and alarms on 16–27 of 504 undamaged pairs, i.e. at the null rate. Regional group means differ between clean groups (3.3–4.2) by as much as under most nuisances [16:36, 16:45].
- *Per-arm rival-ordering cost (D_opp, three shells).* It cannot separate false gaps from true steps (AUC 0.50–0.54 at σ 0.06 and 0.03). About 32 % of correctly ordered true steps already have D_opp = 0, so a threshold calibrated on true steps never fires [16:36, 16:47].
- *Unused-shell prediction as a general voxel warning.* Voxel AUC is 0.49–0.55, and it stays in the clean range for free water, baseline and offsets [16:36, 16:45].

**Park**
- *Unused-shell prediction / timing compatibility for mixtures.* Group mean prediction error moves 4.55 → 5.22 at 10 % and 6.4 at 25 % same-k mixtures, ahead of misfit. Revive if a mixture-specific nuisance study is wanted. One seed only [16:45].
- *Known-constituent mixture model.* With both geometries and the fraction fixed, k is pinned (L < 1 only at 60); with a free single geometry it spans [55, 70] and V0 K_U6 reads 78.9. This is a single noiseless case. Revive only if constituents could be supplied independently [16:46].
- *Rate step vs packing at ≥ 2.9 pL.* The rate step is nearly anti-parallel to a lower-packing step (cos −0.93/−0.98), and the unused shells do not separate them (0.05–0.19 noise units). The bank cannot hold V fixed while changing ρ [16:36].

**Candidate 1: shared-k profiled ("ambiguity-aware") regional inference**
- *Class 2 result.* A pooled six-shell profile (geometry free per voxel, one k per group) returned gap 0 on constant-k nulls and +10 on true steps in 11/12 group fits at σ 0.06. Null D_eq was 0–1.4; true-step D_eq was 2.6–783 [16:41]. Voxel-level U6 D_opp AUC was 0.71–0.80 [16:36, 16:47].
- *Vulnerability.* It is fragile to model mismatch with no warning. The first sampled level erased or flipped steps for 2 % free water, 2 % baseline error and 0.005 offsets. 10 % mixtures created a *required* false gap (D_eq 6.2). It also failed on about 8 pL groups at σ 0.03 (flat ridge) [16:45, 16:47]. This is an inverse crime: every voxel sits on a bank node.
- *Smallest clean test.* A fresh-seed, preregistered synthetic study. Use geometries held out from the bank (or the rhoV2x refined library as generator with the original as fit), free-water and mixture families at fixed levels, ≥ 5 seeds and a pre-stated null calibration of pooled D_eq. Roughly 1–2 h CPU, no new MC.

**Candidate 2: "required-gap" reporting alongside V0**
- *Class 2 result.* Equal rates are nearly free even for clean true 10 s⁻¹ steps: noiseless D_eq median 0.005 (A1), 0.006 (A2), 0.07 (six shells) [16:36].
- *Vulnerability.* Grid-, σ- and covariance-dependent. The 2300–9850 columns are pchip-interpolated in b, and shared simulation noise between neighbouring nodes is not modelled.
- *Smallest clean test.* Compute D_eq/D_opp for the RDR §2 steps on both libraries with the simulation ensemble variance included in the covariance. About 30 min CPU.

**Not settled.** Thinned throughout: one seed for P4, three levels per family, no dense sweep, σ values are synthetic choices and not calibrations. Nothing here identifies the cause of the human inversion, and nothing here is protocol advice.
