# What has been tested since the abstract, and what it means

Written 12 Nov 2026 for Jaden; updated 13 Nov with the preprocessed-data test (run overnight, 12-13 Nov). This is the short, readable version. The full record, with sources and caveats, is
`docs/post_abstract_strategy_2026-11-12.md` (the "memo"); section numbers below point into it.

## The short version

Your abstract said two things: a second diffusion time is what pins down cell density and volume in a
simulation-library fit, and more b-values at one diffusion time do not. Everything tested since says the first claim
is **true as a statement about the fit**, and it has held up against every objection tested so far.

The harder news is about what the fit means. In grey matter the "cell volume" the second diffusion time pins down
appears not to be a fixed property of the tissue: it comes out near 0.75 pL with the CDMD diffusion times (19/49 ms) and near 0.4 pL
with shorter ones (13/30 ms). On 12-13 Nov that was checked on a third subject whose images come both raw and
preprocessed by the group that acquired them, under a rule written beforehand: the answer did not move. And a standard analytical model predicts
unseen diffusion times far better than the library does. So the abstract's protocol advice survives, while reading ρ and V as cell density and cell volume in
grey matter does not.

That speaks to the question you raised on 23 Oct, whether this approach has any value over analytical models: in
grey matter, not yet shown. The library's value is more likely in tissue that really is packed cells, and as an
exact simulator for testing other models.

## Where you were at submission

- **Claim:** one diffusion time leaves ρ and V poorly constrained; three shells split over two diffusion times cut
  their uncertainty two- to four-fold.
- **Plan:** a paper on the benefit of multiple diffusion times, then Fisher-based protocol optimisation, plus rat
  scans with your FSE sequence.
- **Doubts you voiced:** the fitted values disagree with Springer's and with NEXI; k_io has no clear meaning; the
  virtual cells do not look like real tissue.

## What was tested, in order

The first four rows are the 2 Nov audit (all 14 subjects). Most of the rest was done on 12 Nov and is exploratory: one
CDMD subject, plus three subjects from two public Connectome 2.0 datasets that use the same b-values at shorter
diffusion times (the third subject was added on the evening of 12 Nov). (The k_io row builds on your October NEXI comparison; the rat
row is from 4 Nov.)

| Question | Answer | How sure |
|---|---|---|
| Is the two-diffusion-time narrowing real, or produced by the prior, the noise setting or unequal scan cost? | Real. With no prior at all, the range of ρ the data allow shrinks from 1.2–2.0 decades (one Δ) to 0.26–0.59 (mixed, three shells) to 0.12–0.23 (nine shells). A fair cost comparison, as far as the released data allow one, does not remove it. | Solid |
| What exactly does the second Δ pin down? | The split between "few large cells" and "many small cells". The packing fraction does not improve. Single-Δ fits were never truly "prior-dominated"; they were stuck along that one trade-off. | Solid |
| Does the library actually fit the data? | No. The fixed noise level in the abstract (0.011) is about twice the real noise because it hides misfit. At the real noise level the fit is rejected in every region. | Solid |
| Why did Δ19 alone give a high k_io? | A bias of averaging over a poorly constrained posterior. It is not evidence that exchange depends on diffusion time. | Solid |
| Does the result depend on trusting the b = 0 normalisation and on fixing D₀ = 3? | It survives both. Letting the signal amplitude and the diffusivity float weakens the three-shell advantage (ρ from 2.4× to 1.6×, V from 3.4× to 2.4×) but never removes it. | One subject |
| Is D₀ = 3 the wrong value? | Cannot be told from these data. No single diffusivity fixes the fit, but V and packing fraction do change with whatever value is assumed. | One subject |
| What is k_io measuring? | Mostly a correction to the model. Closed cells predict the signal should double from Δ19 to Δ49 at high b; the data show a 10% drop. A k_io of about 50 s⁻¹ is needed just to cancel that predicted rise. That is a large part of why MADI's k_io is 3–8 times NEXI's equivalent rate on the same voxels. | Solid arithmetic; the reading is mine |
| Is the fitted V a property of the tissue? | Very likely not. The same fit on shorter diffusion times returns about half the volume (0.37–0.40 pL against 0.75–0.88 for the main grey-matter class), in all three Connectome 2.0 subjects; the ratio is 0.42–0.58 in every analysis variant. k_io did not shift consistently. | Likely; three subjects against one; still different people and scanners |
| Was that because the Connectome 2.0 images were raw? | No. The third subject is public both raw and after the scanner group's own preprocessing. Rule written first: a ratio at or below 0.65 means the result survives, 0.85 or more means it was an artefact. Result: 0.42–0.49 in all six variants. Raw and preprocessed images of the same person give the same volume to within one grid step. | Solid for that subject |
| Does the library beat an analytical model in grey matter? | No. Fit on one dataset and predict the other: the library misses badly (misfit about 40–50 one way, 18–24 the other), while a stick-plus-exchange model (SMEX, the same family as NEXI) is close (about 2–6). Adding neurite-like sticks to the library does not rescue it. The same holds on the preprocessed subject. | Likely; same caveats |
| Are the "real-valued" CDMD data free of a noise floor? | Not entirely. In CSF they sit above zero at high b, which biases the weakest signals. Separately, noise in deep grey matter is more than twice that in cortex, so one noise level for all regions is wrong. | One subject |
| Do your rat scans agree? | In direction, yes: two diffusion times narrow ρ and V. They are not yet a clean replication because of the residual artefact at b ≥ 4000. | Preliminary |

## The brainstorming, briefly

Three rounds of ideas were generated and attacked: the 18 ideas of the 1 Nov report, five independent idea sets on
12 Nov (physics, experiment, statistics, hostile review, other fields), and four red-team passes on the leading ones.

- **Ideas that paid off:** report what the data allow without any prior; describe the result as size-versus-count;
  use the library's own scaling law to free D₀ without new simulations; test whether V depends on the diffusion-time
  pair; race the library against an analytical model on data it has not seen.
- **Ideas that were tested and dropped:** cost or noise explaining more than a small part of the headline; a spread
  of cell sizes faking the exchange (it does not); a non-exchanging stick fraction rescuing the library (it helps a
  little, not enough); a single lower D₀ explaining the misfit (it does not).
- **Ideas still open:** phantoms with known answers (free water, then a restricted non-exchanging phantom, then a cell
  pellet); the same diffusion-time test in tissue made of packed cells, such as a tumour model.
- **Ideas I would shelve:** a white-matter library, an emulator, hierarchical pooling, a two-diffusivity walker, and
  an "alive then dead" brain experiment read through this model.

## What this means for your plans

- **The abstract and the May talk.** The recommendation to sample two diffusion times stands. Drop "prior-dominated",
  add the no-prior numbers, and say plainly that the volume it identifies in grey matter depends on the diffusion
  times chosen.
- **The paper.** It is a better paper with two parts: a second diffusion time is what makes the library's size
  parameter identifiable; in grey matter that parameter is protocol-dependent, and an analytical model predicts across
  diffusion times much better. All of it uses public data.
- **Fisher optimisation.** Optimising precision for (k_io, ρ, V) in grey matter would sharpen numbers that are not
  tissue properties. Better targets: choosing measurements that tell models apart, or a tissue where the parameters
  prove stable.
- **Rat scans.** The useful information is at b ≥ 3500 and at short diffusion times. That reverses my earlier advice:
  the FSE sequence needs to work at b ≈ 4000–6000 for this question, or use a vendor diffusion sequence. Run the
  free-water Δ15-versus-Δ40 check first; it gates every Δ comparison from that sequence.
- **MADI's biological claims.** No model tested here gives a trustworthy exchange rate in grey matter, so a metabolic
  reading of k_io is premature.

## What is still weak

The diffusion-time result rests on one CDMD subject compared with three Connectome 2.0 subjects, across different
people, scanners and echo times. The raw-image worry is gone (tested 12-13 Nov), but nobody here was scanned with both sets of
diffusion times, and that is the gap that matters now. The first rule (12 Nov) asked for both a volume shift and an
exchange shift: the volume half held under every analysis choice, the exchange half only under some. The second rule
(written the evening of 12 Nov, volume only) was met, with one blemish: a calibration check on CSF passed only after I replaced a
voxel mask that had come out with one voxel in it, and I made that replacement after seeing the fits. The misfit
numbers in the model comparison are relative, not tests against true noise. The grey-matter voxels are still picked
by their signal, not by anatomy (a quick attempt with the T1 image did not work). Treat "V depends on the diffusion
times" as likely, not established.

## Next steps

1. ~~Repeat the comparison on the preprocessed Connectome 2.0 subject.~~ Done 12-13 Nov: the result survives (memo §12.9).
2. Ask the authors of Chan et al. 2025 (Imaging Neuroscience, doi 10.1162/imag_a_00544) for their data: the same
   people scanned with both sets of diffusion times. This is now the most useful single thing, and it needs an email
   from you or Scott.
3. Write the two-part paper; a first draft is being started in `analysis/post_abstract_strategy/paper/`. The nuisance
   analysis on all 14 subjects is needed for it and waits for your go-ahead.
4. Next scanner session: the free-water check, then a restricted phantom with no exchange.

Details: memo §0 (summary box), §3 (the 1 Nov ideas and the audit), §12 (everything done on 12 Nov, with caveats),
§12.9 (the preprocessed-data test of 13 Nov).
