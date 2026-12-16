# LAB_NOTES · window-crossing (append-only)

Sprint start 2026-12-16 16:44 (local). Cap 60 min wall time incl. closeout → hard stop ~17:44.
Branch `sandbox/window-crossing-2026-12` created from `273a4c6` (no prior branch/folder on this topic;
other sandbox folders present are other topics). Local prompt edits and untracked campaign files preserved
unstaged.

## 2026-12-16 16:47 · P0 input inventory (no computation)
- **Hypothesis:** the saved lattice runs link crossings, first exits and signals per batch, so physical
  escape and PGSE signals can be compared on the same walkers.
- **Quick test:** read `ccv/schema.py` (lines 52–58), `ccv/simulate.py` (lattice branch, lines 169–215),
  `ccv/engine.py` (lattice tally block, lines 322–354), `ccv/units.py`; list keys of `ccv_v1_merged.npz`.
- **Result:** runs `lat_k{0,10,30,60}_D3`, each 16 batches × 65 536 walkers, D = 3 µm²/ms, ts = 1 µs,
  R = 5 µm, a = 10.5 µm (v_i = 0.452), uniform starts over the unit cell. Per batch: `lattice_tallies`
  (proposals, cross_out_accepted, cross_in_accepted, double_cross_accepted, rejections, steps_inside,
  steps_outside, n_start_inside), `first_exit_hist` (58 bins: 1-ms bins [j, j+1) ms for j = 0..56, last bin
  = never exited by 57 ms; only intracellular starts; first exit = first accepted single-membrane
  inside→outside step), `S_powder` (8 timing pairs × 32 b columns, mean over all walkers),
  `S_powder_in0` / `S_powder_out0` (means over intracellular / extracellular starts). Pair 0 = (δ 8, Δ 19),
  pair 1 = (δ 8, Δ 49); b columns include 0, 1500, 2300, 2400, 4250, 4750, 6000, 6750 (native in the
  lattice, no interpolation). b stored in s/mm² (units.py: b[ms/µm²] = b/1000). Tallies are over the whole
  57 ms run; cross_out counts every accepted outward single crossing incl. recrossings. Double crossings
  (two membranes in one step) are counted separately and never as a first exit.
  Voronoi bank (original): D0 = 3.0 µm²/ms (same as lattice), pairs (8,19),(8,49), b = 0,1500,2300,2400,
  3450,4250,4750,6000,6750,9850; `vectors` pair-major; **interpolated** b columns (pchip in log signal):
  2300, 2400, 3450, 4250, 4750, 6750, 9850; native: 0, 1500, 6000. So every A1/A2 arm column except
  A1 b6000 is b-interpolated in the bank.
- **Sanity check:** shapes match schema (nb=16, 8×32 signals, 58 hist bins) — PASS
- **Verdict:** keep — linked fields exist; no substitution of label-based survival needed.

## 2026-12-16 16:48 · Proxy choice (fixed before any fit)
- Lattice cell: sphere V = 0.5236 pL, v_i = 0.452 → ρ = v_i/(1e-6·V) = 8.63e5. Nearest Voronoi grid node
  in (log ρ, log V): ρ = 896 150.5, V = 0.50905 pL → v_i = 0.456. This (ρ, V) node is the fixed proxy for
  all fixed-proxy fits. Imperfect: the lattice (spheres + explicit ECS) is outside the Voronoi family.
- Batch split fixed before signals viewed: template = batches 0–7, evaluation = batches 8–15 of every
  component, same split at every timing, shell list and use.

## 2026-12-16 16:48 · P1 physical escape: flux, survival, disjoint windows
- **Hypothesis:** at matched full-run outward flux, a heterogeneous mixture (60% k10 + 40% k60 by initial
  sample contribution) and pure k30 differ in first-exit survival; neighbouring weights can reverse the
  flux order against the escape order.
- **Quick test:** `python p1_physics.py` (eval batches 8–15; batch bootstrap 2000 reps, seed 20261216,
  one shared resample per component per replicate; ~3 s; 4 components × 8 batches × 65 536 walkers).
  Flux = cross_out_accepted / (steps_inside·1 µs) (recrossings counted; double crossings reported
  separately and are 0 to 3 decimals). Survival among intracellular starts, never-exited kept in
  denominator, mixtures combined before logs; windows `[log P(a) − log P(b)]/(b−a)` with a, b on 1-ms bin
  edges (exits in bins j < t counted before t).
- **Result:** (`out/p1_stdout.txt`) pure flux 0.000 / 10.006 / 29.987 / 60.017 s⁻¹ (all 16 batches,
  SE 0.02–0.05; lines 3–6). Pure windows nearly constant: k30 r(0–19) 29.43, r(19–49) 29.50; k60 58.16 /
  57.74 (line 6) — pure first exit ≈ single exponential at these rates. Exposure per walker 25.77 ms vs
  v_i·57 = 25.76 for all components, intracellular start fraction 0.451–0.452 → survival (initial
  intracellular water), flux (exposure) and signal (b0) weights agree to <0.3% here.
  Matched-flux bracket from tallies alone: k10 share 0.601 (k0/k60: 0.500) (line 29); nominal 0.6/0.4
  mismatch −0.05 s⁻¹ (z −0.8 vs batch SD; line 19).
  P30 vs Ma60: flux tie (−0.05, z −0.8) but P30 escapes faster in both windows: r(0–19) +4.99 (z +51),
  r(19–49) +13.7 (z +117) (line 19). Mixture windows decline (24.4 → 15.8). P30 vs Mc50 (0.5 k0 + 0.5
  k60): flux tie (z −0.1), windows +8.0 / +21.9 (line 22).
  **Resolved flux-vs-escape reversal:** P30 vs Ma55: flux says Ma55 > P30 (−2.55, z −43) while both
  escape windows say P30 > Ma55 (+2.88 z +28; +12.6 z +107) (line 20). No escape-window crossing between
  0–19 and 19–49 in any tested pair (signs agree in both windows). Identical-specimen control (P30 eval
  halves): Δflux +0.22, Δr(0–19) +0.15, Δr(19–49) +0.37 s⁻¹ (line 27) — within ~2–3 bootstrap SD.
- **Sanity check:** hist totals = intracellular starts; S = (n_in·S_in0 + n_out·S_out0)/n to 2e-16;
  b0 = 1; survival monotone; k0 zero crossings and unit survival; pure flux within 5% of k_true;
  template/eval disjoint; unique batch seeds — PASS (26/26)
- **Verdict:** keep — flux and first-exit escape rank matched-flux heterogeneous pairs differently; the
  escape order is the same in both windows, so the "window crossing" must be sought downstream.

## 2026-12-16 16:50 · P2 shell signals, nearest-template lattice reference, Voronoi V0 fits per pair
- **Hypothesis:** a physical window crossing (P30 vs a k60-heavy k10/k60 mixture) is carried into the
  δ 8 / Δ 19 and Δ 49 shell signals and fits; matched-flux pairs are ordered by escape, not flux.
- **Quick test:** `python p2_signals_fits.py` (~57 s; eval batches; batch bootstrap 1000 reps, seed
  20261216; identical pair = P30 eval batches 8–11 vs 12–15, bootstrap within halves). Crossing specimen
  fixed from tallies before signals: band where r(0–19) says mixture faster but r(19–49) says P30 faster =
  k60 share [0.515, 0.778) → Mx = 0.35 k10 + 0.65 k60 (out/p2_stdout.txt lines 1–3); Mb40 (0.60 k60) is
  also inside the band. Conditions: same shells at both Δ (1500/4750/6000), actual A1/A2, crossed lists,
  bank-native only (1500/6000). V0 = `core.fit` (original library, σ_m 0.010934, v_i 0.40–0.99, no free
  water, no trust floor, stored q); fixed proxy = posterior mean within the nearest realized node
  (ρ 896 238, V 0.5087 pL, v_i 0.456; line 107); best-node = min SSE free / within proxy; lattice
  reference = nearest of 4 pure template means (template batches 0–7).
- **Result:** pure lattice signal strictly decreasing in k at every shell, all conditions (lines 5, 17, …)
  → signs oriented (lower signal = faster). Label scales differ widely: pure P30 → free 48.1 / proxy 12.0
  at Δ19 common, 27.3 / 23.0 at Δ49 (lines 7, 19) — kept distinct, only signs compared.
  P30–Mb40: Δ19 all shells and both fits say Mb40 faster (dS +6.4…+16.1e-3, z ≥ 15; free −2.85, proxy
  −3.41, sign stable 1.00; line 10) = r(0–19) order; Δ49 signals mixed sign (b1500 +4.0e-3 z +5.6;
  b4750 −11.1e-3, b6000 −12.6e-3) and fits say P30 faster (free +1.89, proxy +1.40; line 22) = r(19–49)
  and cumulative order. A2 arm (line 46) and native-only Δ49 (line 94) same signs. **Arm-level order
  reversal from kinetic heterogeneity at fixed geometry, tracking the physical window crossing.**
  P30–Mx at Δ49: b1500 +13.7e-3 (z +19), b4750 −0.8e-3 (z −1.6, unresolved), b6000 −2.9e-3 (z −6.6);
  free +0.15 (T49 common, line 23), +0.04 [0.66/0.34] (A2, line 47), −0.19 (native, line 95) → tie /
  shell-list dependent; proxy −0.85 / −0.51 / −1.49 → Mx faster, opposite to r(19–49) (+6.46 z +52).
  Matched flux P30–Ma60 and flux-reversed P30–Ma55: every shell and every posterior-mean fit at both Δ
  follows escape (P30 faster), not flux (lines 8–9, 20–21, 32–33, 44–45).
  Nearest-of-4 lattice reference labels every k10/k60 mixture 30 (ties everywhere; only Mc50 at Δ49 → 10;
  line 24) — too coarse. Best-node free-geometry fit is unstable: identical P30 halves differ by −5 to −16
  with 57–100% sign frequency (lines 27, 39, 75); best-node within proxy agrees with proxy posterior mean.
  Identical-pair floor: signal ≤ 2.3e-3, posterior-mean fits ≤ 0.46 s⁻¹, yet bootstrap sign frequency
  reaches 1.00 (4-batch halves; bootstrap SD biased low) → sign stability alone is not a resolution test;
  use the identical-pair magnitude as a floor.
- **Sanity check:** candidate count = v_i-window non-free-water entries; candidate columns = library
  vectors (pair-major); library b0 = 1; q sums = stored weights; direct numpy V0 (free and within-proxy)
  = `core.fit`/`mu_g` to 1e-8; nearest template recovers all 4 pure eval components; template/eval
  disjoint — PASS (all, line 175)
- **Verdict:** tweak — fits track the window crossing, but the nearest-of-4 reference cannot resolve
  mixtures (pivot P3); best-node free fit killed as a comparator (unstable on identical specimens).

## 2026-12-16 16:51 · P3 pivot: interpolated lattice reference (beside P2's nearest-of-4)
- **Hypothesis:** a lattice reference with continuous apparent k (piecewise-linear interpolation of the
  4 pure template signals, 0.1 s⁻¹ grid, same SSE loss) resolves the mixture orderings P2 tied.
- **Quick test:** `python p3_lattice_interp.py` (~7 s; 1000 batch bootstraps, seed 20261216).
- **Result:** (`out/p3_stdout.txt`) pure eval recovered within 0.4 s⁻¹ in all 6 conditions. Δ19 (A1):
  P30–Mb40 −4.4, P30–Mx −7.6 (line 29–30); Δ49 (A2): P30–Mb40 +1.2, **P30–Mx −0.7** (sign 1.00, SD 0.11;
  lines 40–41); T49 common −1.4, native −2.3 (lines 19, 63). Cumulative escape to 49 ms: Mx 28.06 vs
  P30 29.47 (line 1) → P30 faster physically on 0–49 and 19–49, but the physically matched lattice
  reference at Δ49 orders Mx faster. Identical-pair floor 0.2–0.3 s⁻¹ (lines 12, 45).
- **Sanity check:** pure eval components recovered within 1 s⁻¹ in every condition — PASS
- **Verdict:** keep — with the right physics family the Δ49 order already departs from the 19–49 and
  0–49 escape order for Mx, so that loss happens in the PGSE contrast, not in Voronoi inference.

## 2026-12-16 16:52 · P4 crossing sweep over k60 share (0.40–0.90, step 0.01), eval point estimates
- **Hypothesis:** each stage (flux → windows → shells → fits) flips its P30-vs-mixture order at a
  distinct k60 share; the gap between stages locates where order changes.
- **Quick test:** `python p4_crossing_sweep.py` (~8 s; no bootstrap; step 0.01 ≈ identical-pair floor).
  First run crashed on a non-ASCII print after all results (cp1252); fixed the string, reran.
- **Result:** (`out/p4_stdout.txt`) first share where mixture > P30: flux 0.40 (line 3); r(0–19) 0.52
  (line 4); A1 Δ19 shells 0.52–0.55, lattice ref 0.54, free 0.55, proxy 0.53 (lines 7–12); Δ49 shells
  0.58 (b1500) → 0.61 (b2300) → 0.65–0.67 (b4250–b6750); Δ49 fits: lattice ref 0.63–0.65, free 0.65–0.66,
  proxy 0.62–0.64 (lines 13–29); cumulative 0–49 0.69 (line 6); r(19–49) 0.78 (line 5). So in the band
  0.52–0.62 A1 and A2 order the pair oppositely, matching the early/late physical split; between 0.65
  and 0.69 every Δ49 fit disagrees with both 0–49 and 19–49 escape; nothing at δ 8 / Δ ≤ 49 tracks the
  19–49 window crossing at 0.78. Lattice-reference and Voronoi crossings agree within ≈0.03 share.
- **Sanity check:** P30 flux ≈ 30 and mixture flux strictly increasing with share — PASS
- **Verdict:** keep — Δ19 tracks the early window; Δ49 sits between early and cumulative escape, and
  inference is not where order changes (lattice ref ≈ V0 free ≈ V0 proxy).

## 2026-12-16 16:54 · Closeout
- TRIAGE_MEMO.md written from entries 16:47–16:52; STATUS → complete. Outputs in `out/` are small text/CSV
  (<100 KB); no binaries written. Wall time used ≈ 10 min of 60.
