# Lab meeting 11 Dec 2026: talk outline and where the project goes next

Figures: `figures/` (regenerate with `PYTHONUTF8=1 python -B analysis/lab_meeting_2026-12-11/make_figures.py`).
Numbers quoted below are in `numbers.json` and `connected_cells_neuropil_fit.csv`.

---

## 1. The one-sentence story

**MADI has only two ways to explain how gray-matter signal changes with diffusion time: cell size (restriction) and
efflux (k_io). Its fitted V and k_io are therefore whatever size and rate best reproduce the Δ-dependence inside the
acquired timing window. They are not cell size and membrane flux.**

A second Δ does narrow the fit, as the abstract showed. What it narrows onto, though, is a protocol-dependent
description of the tissue.

## 2. Suggested talk order (about 7 figures)

| # | Figure | One line to say |
|---|---|---|
| 1 | `02_cortex_posteriors` (or `01_maps`) | Recap of the abstract: two Δs pin the fit down. On a second scanner it pins down a *different* V (0.8 vs 0.4 pL). |
| 2 | `10_timing_ratio_ladder` | The observable behind everything: cortex signal *falls* with Δ. Closed cells, connected or not, make it *rise*. Only exchange-like processes make it fall. |
| 3 | `09_restriction_offset` | MADI's only way to make the signal fall is k_io: about 61 s⁻¹ just to cancel its own restriction. |
| 4 | `03_sticks_to_madi` | Straight, impermeable sticks have no cells and no exchange, yet MADI fits human-like V and 25–70 s⁻¹ efflux. |
| 5 | `04_sticks_exchange_and_window` | The same sticks reproduce the human C2/CDMD volume shift (about 0.56). True exchange barely changes it. |
| 6 | `06_process_length_madi` (+ `07`/`08` if time) | Known cells: a bigger cell gives a smaller V and positive k_io at zero permeability. A soma + neurite model tracks the soma (radius about 5–6 µm, truth 6). |
| 7 | `11_rank_inversion` | Practical consequence: short-Δ k_io is very repeatable (r = +0.93) yet ranks people in reverse of the full fit (r = −0.92). |

Optional extras: `05_soma_fraction_sweep` (where invariance returns), `01_maps`.

## 3. How the ideas connect

```
 Observation (model-free)                      What MADI can do with it
 ─────────────────────────                     ────────────────────────
 Cortex: S(Δ49)/S(Δ19) = 0.87–0.95  ──────►  closed cells predict ~2.0 (rise)
 (14/14 subjects; convexity C < 0)               └─ only lever to make it fall = k_io
                                                    → restriction offset: ~50 s⁻¹ to reach 1.0,
                                                      ~61 s⁻¹ to reach 0.90            [fig 09]
                                                    → so k_io ≈ "how much the signal falls with Δ",
                                                      not membrane flux                 [figs 03, 04, 06]

 Single Δ: many-small ≈ few-large  ──────►  packing-vs-size ridge (the abstract's PDFs)
 (a ridge at ~constant packing)                  └─ 2nd Δ breaks the ridge because restriction's
                                                    Δ-dependence is size-specific     [fig 02]
                                                 └─ but the chosen size is the one whose restricted
                                                    curve (+ k_io correction) matches *this window*
                                                    → change the window, change the size:
                                                      CDMD 0.8 pL vs C2 0.4 pL          [figs 01, 02]
                                                    → impermeable sticks reproduce that ratio [fig 04]
                                                    → more process water → smaller V, more k_io [fig 06]
                                                    → invariance returns only when somas dominate
                                                      (soma share ≳ 0.7)                 [fig 05]

 SMEX (sticks + exchange, no closed cells) ───►  transfers across windows better than MADI,
                                                 and gives exactly the falling-with-Δ behaviour
                                                 the human data show               [figs 04, 10]
                                                 ⇒ human cortex behaves like neurite + exchange-like
                                                   signal, which MADI can only express as V + k_io

 Single-Δ fits sit on the ridge  ──────────►  where along the ridge is set by nuisance
                                                 → repeatable but rank-reversed k_io  [fig 11]
```

**How to say the link in the talk:** restriction offset → packing/size PDF → window volume ratio → process length →
SMEX. These are one mechanism viewed five ways. The Δ-dependence of the signal is the only information MADI
receives about size and exchange. MADI splits that information between V and k_io in a way set by the timing window
and by how much non-somatic water is present.

## 4. Caveats to say out loud (each takes one sentence)

- Cross-scanner: n = 2 C2 subjects. Scanner, TE (53 vs 77 ms), cohort and processing all change together. The sticks
  and phantoms change *only* timing, which is why they are the control.
- CDMD is real-valued, phase-corrected data and C2 is magnitude data. CDMD *magnitude* reaches the noise floor at
  high b (the corrected median at b = 9850 is 0, with about 53% of voxels clipped). So the "magnitude-matched"
  versions from Nov 20 are weaker evidence than the real-valued CDMD figures used here.
- Connected cells: the fine-timestep gate (G9) and the compact-sphere recovery check both failed, so the trends are
  exploratory. The neuropil fits use a bank whose D_i upper bound (3.0) equals the truth, so D_i is omitted.
- Neuropil soma fraction is weakly identified: 95% intervals span about 0.2–0.95, and posterior means overestimate
  truth for process-rich cells. Soma *radius* is the robust neuropil readout. In the human data, the neuropil volume
  ratio depends on the size prior (1.00 / 1.12 / 1.41).
- The true "outward rate" of a stick (SMEX (1−f)/τ) and MADI's k_io are defined differently. Compare trends, not
  values.
- Rank inversion: A8 is itself a fit, and there is no biological ground truth for the ordering yet.

## 5. Where this goes: is it one methods paper or more?

The `_board` tournament (`_board/4_final/final_report.md` §§4–5) and `_board/4_lit_synthesis/` lay out the options.
My read of them together with today's figures follows.

### Paper M, the methods paper you already have (highest readiness)
*"What a second diffusion time buys in simulation-library GM models"*
- The abstract result: mixed timing narrows ρ/V (profile widths 1.15–2.00 decades → 0.12–0.23).
- Model-free convexity contrast C < 0 (14/14 subjects, 7/7 repeats).
- Rank inversion (fig 11) as a reporting warning, plus the regional-aggregation table (5.8× vs 1.4× from mean vs
  median) as a reporting standard.
- The analytic stick control (fig 03/04) as the bridge to interpretation.
- **Remaining cheap work:** board check 5, a synthetic cohort with known truth, to decide whether rank inversion is
  ridge projection or genuine anti-ordering. Also board check 4, crossing aggregation with estimator.

### Paper 2, the bigger paper ("is there more?" — yes)
*"What does a closed-cell diffusion model measure in gray matter?"*. This is a known-truth measurement paper built
from figs 03–10:
- Sticks with no cells give human-like V, k_io and the window shift (fig 03/04).
- Soma fraction sets whether V is window-invariant (fig 05).
- Connected cells: V falls as true V grows, k_io > 0 at zero permeability, and capping processes changes the signal
  much more than V (figs 06–08).
- One unifying observable: the Δ-ratio ladder plus the restriction offset (figs 09/10).
- A constructive half: a soma + neurite model recovers soma radius in the same cells where MADI's V fails (fig 07/08).
  That turns the paper from "MADI is wrong" into "here is what is identifiable".
- **Literature position** (`opus_madi_connected.md`): impermeable geometry creating apparent exchange is already shown
  for spines and FEXI (Şimşek, Chakwizira, Kiselev & Li 2026). What remains open is **connected soma–arbor cells
  under standard PGSE, scored against human signals**. Lead with that, and with the V-measures-local-confinement
  claim (H3), which contradicts Springer part 2's reading of 6 pL.
- **Blockers before submission:** fix or bound G9 at L10/L160, make the sphere-recovery control pass, and add a
  matched-composition test (redistribute process volume at fixed soma share) so the V slope is not just a
  water-fraction effect.

### Possible third pieces (only if 1 and 2 go well)
- **k_min, a physical lower bound on membrane flux.** Does any impermeable geometry in a named family reproduce the
  human Δ-ratio? Every saved impermeable signal still rises (ladder, ≥ 1.03). Spines are the obvious missing geometry.
  It is publishable as a bound, never as "pump activity" (Williamson 2025).
- **A prospective experiment:** same people, fixed TE, varied δ and Δ with a held-out timing. This is the causal test
  that neither existing dataset can provide. The rat scanner (multi-Δ PGSE, ISMRM rat abstract) could serve as the
  pilot, once the FSE echo-phase QC is resolved.
- **Drop or demote:** cross-scanner human prediction as a headline (Chan 2025's paired design beats ours), TE/T₂ as a
  mechanism paper, rat FSE as a finding (keep it as QC), and "neuropil restores invariance" as a headline (it depends
  on the prior).

## 6. Questions to put to the lab

1. Paper M first and Paper 2 second, or merge them into one longer paper?
2. Is anyone positioned to provide histology or a phantom with known geometry (the open/capped neck idea from the
   Astra "Paper C")?
3. Is there scanner time for a fixed-TE multi-δ/Δ protocol, human or rat?
