# Catch-up, 13 Nov 2026: the preprocessed-data test and the start of the paper

For Jaden. This picks up where `docs/post_abstract_explainer_2026-11-12.md` left off; read that first if you have
not. The full record is section 12.9 of `docs/post_abstract_strategy_2026-11-12.md`.

## The one-line version

The biggest objection to yesterday's main finding was that the Connectome 2.0 images were raw. It has now been
tested on a subject the acquiring group preprocessed themselves, and the finding held: the library's fitted cell
volume is still about half the CDMD value, and preprocessing changed it by at most one grid step.

## Why this test mattered

Yesterday's result: fit the same library, with the same b-values and the same pipeline, to CDMD (diffusion times
19/49 ms) and to Connectome 2.0 (13/30 ms), and the fitted cell volume drops from about 0.75 pL to about 0.4 pL. If
that is real, V is not a tissue property in grey matter. But the two Connectome 2.0 subjects were raw images, with no
correction for eddy currents, distortion or motion, while the CDMD data had been preprocessed by the group that
released them. That difference alone could
have produced the drop.

## What was done

- **New data.** A third Connectome 2.0 subject (OpenNeuro `ds006181`, public, CC0) ships both raw runs and the
  group's own preprocessed version. Their pipeline does Gibbs-ringing removal, distortion correction (topup),
  eddy-current and motion correction (eddy) and gradient-nonlinearity unwarping; which optional steps were applied to
  the shipped file is not stated. Same protocol as before. Whether this is a different person from the first two is
  undetermined (an image comparison was inconclusive).
- **Rule first.** Before any image was opened, a pass/fail rule was written down. If the volume ratio against CDMD
  was 0.65 or below in all six analysis variants, the result survives; if 0.85 or above in all six, it was a raw-data
  artefact; anything else is ambiguous.
- **The key control.** The same person was put through the pipeline twice, from the raw runs and from the
  preprocessed file. Any difference between those two is the effect of preprocessing alone, with no subject or
  scanner differences.
- **Checks along the way.** The preprocessing did not strongly denoise the data (scatter fell only 7%) and the noise
  floor is still there, so all three noise-floor treatments were kept as primary variants. CSF diffusivity came out
  at 2.97–3.12 µm²/ms, consistent with correct b-values, but only on a CSF voxel set chosen after the fits; the set
  specified beforehand had just 1–6 voxels and gave 2.5–2.8 (see below).

## What came out

| | CDMD (Δ 19/49) | Connectome 2.0, 3 subjects (Δ 13/30) | Same subject, raw | Same subject, preprocessed |
|---|---|---|---|---|
| Fitted cell volume (pL) | 0.75–0.88 | 0.37–0.40 | 0.37–0.40 | 0.37 |
| Ratio to CDMD | 1 | 0.42–0.53 | 0.42–0.53 | **0.42–0.49** |

- **Verdict: survives.** All six preprocessed variants give 0.42–0.49, well under the 0.65 threshold.
- **Preprocessing barely matters.** Raw and preprocessed versions of the same person agree to within one step of the
  library grid (V ratio 0.92–1.00).
- **It is not fragile.** The ratio stays at 0.39–0.53 when the highest-b shells are dropped, when the voxel selection
  is narrowed or widened, in each half of the brain, and with the noise level scaled up or down by 30%. The one
  exception points the same way: using only the four shells at b ≤ 2400 with a free amplitude, the volume drops
  further (ratio about 0.33–0.36), because size is weakly determined at low b.
- **The fit really separates the two protocols.** Volumes of 0.37 and 0.40 pL are not distinguishable from each
  other, but forcing the Connectome 2.0 fit up towards the CDMD volume (V ≥ 0.64 pL with the amplitude fixed, ≥ 0.75
  pL with it free) makes the misfit much worse (χ² 18–24 instead of under 1, in the abstract's σ_m units).
- **The model race repeats.** A cell fitted to CDMD predicts this subject with χ² 38–46; the stick-plus-exchange
  model (SMEX) predicts it with 4.4–5.4, about 8–9 times better. In the other direction the advantage is 3–4 times.
  Across all three subjects it is about 3–14 times.
- **Exchange is still unsettled.** The k_io ratio wanders between about 0.9 and 2, and SMEX's own exchange time for
  this one person ranges from 6.5 to 16 ms in separate fits (and 3 to 22 ms in joint fits) depending on the noise
  treatment and on raw versus preprocessed data. Neither model gives an exchange rate you
  could put a biological label on.

## How sure to be

The volume result has moved from "probable" to **"likely"**. Raw images are no longer a live explanation. What still
separates the two sides is that they are (presumably) different people, on different scanners, at different echo times (53 versus
77 ms), with nominal b-values and a signal-based (not anatomical) grey-matter selection. The CDMD side of the
comparison is still one subject analysed over the whole brain. A few procedural points were flagged and are written
up in the memo: the CSF check specified beforehand failed (too few voxels) and was replaced after the fits by a
post-hoc voxel set; the rule's wording left two small gaps (no explicit branch for one noise-floor outcome, and an
ambiguous noise-ratio definition); and the red team's independent rebuild of the maps did not finish. None of them
changes the verdict, because all six variants agree.

The only thing that would settle it is the same people scanned with both sets of diffusion times. Chan et al. 2025
(*Imaging Neuroscience*, doi 10.1162/imag_a_00544) scanned the same subjects with both, and their data are
available on request (not yet checked). It needs an email from you or Scott.

## The paper

A draft has been started in `analysis/post_abstract_strategy/paper/`. Each draft has a companion `SOURCES_*.md` file
tying its numbers to the files they came from (merging them into one `SOURCES.md` is still to do), and nothing has
been rerun for the paper.

- **Working title:** "What a second diffusion time identifies, and what it does not, in simulation-library diffusion
  models of human grey matter".
- **Argument:** (1) one diffusion time cannot separate "few large cells" from "many small cells"; a second one can,
  without relying on the prior (with the nuisance parameters free this holds firmly for size, while cell count needs
  about five shells or a trusted b = 0 image); (2) in grey matter the size it identifies
  depends on the diffusion times used, and a stick-exchange model predicts across diffusion times much better;
  (3) so a second diffusion time is necessary for these models but not sufficient to read ρ and V as cell density and
  volume in grey matter.
- **Written so far:** outline, figure and table plan, list of missing analyses, reference list (53 references, each
  marked with how thoroughly it was read), and first drafts of Methods, both halves of Results, and the Introduction
  and Discussion. They still need the lead editing pass and a full consistency check against the logs.
- **Before submission it still needs** (`paper/TODO_ANALYSES.md`): the nuisance analysis on all 14 CDMD subjects;
  whole-brain CDMD fits for more than one subject; a re-audit of the abstract's numbers from the refined library; the
  same-subject data above; an anatomical grey-matter mask for Connectome 2.0; uncertainties on the fitted volumes
  instead of misfit in σ_m units; a finer volume grid near 0.3–0.5 pL; several figures. Two of those are cohort runs
  and wait for your go-ahead.

## What needs you

1. **The email to the Chan et al. authors** for same-subject, two-protocol data.
2. **A go-ahead for the 14-subject runs** the paper needs (the nuisance analysis and whole-brain CDMD fits).
3. **Whether to commit.** Nothing from 12–13 Nov is committed, and the new documents are not in `docs/INDEX.md`.
4. **A read of the paper outline** before the drafts are polished, since it sets the argument.
