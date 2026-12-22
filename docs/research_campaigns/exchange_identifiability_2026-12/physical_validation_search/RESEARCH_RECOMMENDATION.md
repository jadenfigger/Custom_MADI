# Recommendation: physical validation for exchange identifiability

**16 December 2026 · For the PI · Research advice only**

The accepted Hold stands. This document authorizes nothing. It proposes no human acquisition and does not touch the decision record. Every study below would need its own PI ruling.

The evidence is in [LITERATURE_ASSESSMENT.md](LITERATURE_ASSESSMENT.md) and [DATASET_INVENTORY.md](DATASET_INVENTORY.md). The search's limits are in [SEARCH_LOG.md](SEARCH_LOG.md).

## Short answers

**Does an existing dataset supply the independent physical connection the project lacks?**
**No.** No public dataset found pairs MRI exchange signals with an independently measured transport quantity on the same specimen.

- **Obata 2018 is the one existing independent comparison.** It sets diffusion MRI against CARS in CHO cells with and without AQP4. It agrees only in rank, and the convention-matched times differ by 1.4–1.7×.
- **Its data are thin and not public.** There is one pellet per genotype, the MRI and CARS samples were prepared differently, and the data are available only on request.
- **This is partly a limit of the search.** The search budget ran out, and four decision-relevant papers are unread: Thelwall, Ibata, Yao and the Papaioannou phantoms.
- **It is also probably partly a real absence.** Four of the six agents reached it independently, and several of the field's own papers say there is no ground truth.

**Could a meaningful validation be done entirely computationally with existing measurements?**
**Partly.** A **falsification test** can be done now with public data. A **forward-prediction test** against an independent reference needs one author request. A true **validation** of permeability while geometry also varies cannot be done with anything that exists.

**Which datasets first?**

1. The Williamson/Ravin spinal-cord perturbation series: public, about 7 MB.
2. Request Obata's signal tables and CARS curves. The PI would make that contact; agents may not.
3. Upload the four unread papers.

**What is already answered, and what is not?** See Q6 of the assessment.

- **Answered:**
  - impermeable geometry creates apparent exchange;
  - packing, tonicity and temperature shift AXR in real specimens;
  - MRI tracks the direction of a genetic permeability switch at fixed geometry.
- **Unanswered:**
  - quantitative recovery of transport when geometry also changes, against an independent reference;
  - any non-MRI one-way residence time in intact brain.

## Which physical target

**Prioritize a relative transport contrast under an independently verified perturbation, together with a geometry-only null.** For example: the AQP4/noAQ ratio at measured cell size, and the AXR or ADC response to a tonicity step at constant membrane composition.

**Do not prioritize an absolute scalar k_io in tissue.** Three findings support this:

- The independent brain references disagree by orders of magnitude (0.55–0.75 s by relaxation versus tens of ms by diffusion).
- Diffusion methods disagree 1.5–3× on the same specimen.
- Exchange in neural tissue mixes transmembrane, intracellular geometric and tonicity-weighted pathways.

**Use independently checkable structural quantities as companion targets.** Surface-to-volume ratio, extracellular fraction (TMA) and the long-time D(t) class each have physical references of their own.

## MADI and the current proposals

- **Keep the Monte Carlo simulator as a forward-prediction engine.** It can turn independently measured geometry and permeability into predicted signals with no fitting. That is what an external test needs.
- **Stop internal-only estimator and identifiability tournaments for now.** The literature already documents the qualitative conclusions the project reached internally: geometry mimics exchange, and repeatable is not the same as correct. More same-family simulation cannot supply the missing external anchor.
- **Candidly, I would not commission either rerun design deferred in the campaign synthesis** (the estimator study across the size turn, and the transport study of shell versus escape order), **nor a clean rerun of the E-WIN or E-RES sandboxes, until Study 1 or 2 below has a result.** Each tests transportability within the model family, not physical truth. The estimator study might be worth keeping as a short numerical regression check if V0 is a deliverable.
- **A physical validation platform remains the most valuable long-term investment.** The field lacks one. Its design should be a crossed **permeability × geometry × sham** cell system. Candidates are CHO ±AQP4 or Pichia ±hAQP1, at two packings or two tonicities. It needs a non-diffusion transport reference (CARS or flow-relaxation τ_i) and microscopy or counting for geometry.
- **Treat Study 1 as the feasibility test for that platform.** Its first step is collaboration and feasibility, not construction.

## At most three dataset-based studies, ranked by information per effort

### 1. Forward-predict Obata's MRI signals from the independent CARS reference

Highest information. Needs author data.

- **Hypothesis.** A Monte Carlo forward model can predict the AQP4 and noAQ PGSE signals at all three Δ, before any fitting. Its inputs are measured cell radius (6–7 µm), CARS-derived one-way times converted to permeability with measured S/V, and a packing-matched pellet substrate. If the residual misses exceed repeat variability, the misses identify which assumption fails: T2 contrast, packing, or restriction form.
- **Why it beats fitting.** Fitting a model and comparing τ only reproduces the paper's own rank agreement. Prediction from the independent reference tests the forward physics.
- **Data.** Request the 14 b × 3 Δ ROI signals (5 repeats per genotype), cell-size distributions and per-cell CARS traces. Today only the fitted parameters in Table 1 are public.
- **Cost.** Two genotypes × about 4 packing/permeability brackets × 3 Δ is roughly 1–3 GPU-hours. Allow 2–4 researcher-weeks including the substrate and an uncertainty budget. A pellet substrate of spheres is simpler than Voronoi tissue. Data access is one author correspondence, of uncertain outcome.
- **Abandon or revise if** the prediction misses both genotypes by more than about 2× repeat SD and no measured nuisance accounts for it. Then the forward model is inadequate even for isolated cells, and no tissue exchange claim should proceed until it is fixed. If the ratio is predicted but the absolutes are not, adopt ratio targets formally.

### 2. Test a geometry-only explanation of the public spinal-cord tonicity data

Public. Immediate.

- **The qualitative version is already done.** Williamson et al. 2025 (*Magn Reson Lett*, record `williamson_2025_multisite_passive_exchange`) showed it with a three-site model at fixed k_t = 300 s⁻¹ and k_g = 30 s⁻¹. Changing only the extracellular fraction (0.32 → 0.02) moves AXR from 140 to 40 s⁻¹. This is **calibrated, not fitted to data**. The authors list three misses:
  - the osmolyte response at −48 mV;
  - independent ADC and AXR changes during OGD;
  - sigmoidal ADC–AXR correlations.

  Their model's own one-way efflux f_o·k_t also falls about 16× even though k_t is fixed.
- **Hypothesis, the increment over that paper.** Fit a fixed-permeability, volume-only model **quantitatively** to the public perturbation data, with the extracellular fraction constrained independently by Ravin's optical volume signal or by TMA ranges rather than left free. Test whether the three admitted misses persist. If they do, pathway weighting or real permeability change is needed. If they vanish under the independent volume constraint, AXR shifts cannot be read as transport without volume data.
- **Data.**
  - GitHub repo, 5.1 MB, MIT: AXR and D under ouabain and OGD, plus live versus fixed.
  - Mendeley rv3jmhb7wz, CC BY 4.0. File contents are unverified.
  - Ravin's optical intrinsic signal as an independent volume proxy, if its data are located.
- **Cost.**
  - Under 10 MB download.
  - A static-gradient DEXSY encoding added to the simulator or an analytical multisite model: 1–2 weeks.
  - Fits on CPU only.
  - 3–5 researcher-weeks in all.
  - Zero new production Monte Carlo if the analytical model is used.
- **Caveats.** Neonatal mouse spinal cord at 25 °C, a 15.3 T/m static gradient and sub-millisecond encoding. Results speak to mechanism, not to PGSE cortex.
- **Abandon or revise if** a geometry-only model cannot fit the osmolyte-rescue pattern while the multisite model can. The authors' activation-energy argument suggests this outcome. That would mean pathway weighting, not volume alone, drives AXR, which strengthens the case against scalar exchange targets. Revise the forward model to include multiple pathways before any further tissue inference.

### 3. Decompose the AQP4-knockout effect into permeability and extracellular volume

Low cost, weaker.

- **Hypothesis.** Urushihata's knockout-versus-wild-type multi-Δ ADC pattern can be reproduced by the published extracellular-volume increase (TMA α about 0.18 → 0.23, pending Yao full text) at **equal** permeability. If so, the reported 2.5× exchange-time change is not attributable to AQP4 permeability.
- **Data.** Request the signals, or work from published figures and parameters (weaker). Use the published TMA values.
- **Cost.** 1–2 researcher-weeks. Small simulation.
- **Limitation.** The ischemia, the 2-hour time point and the different laboratories confound everything.

## What would change this recommendation

- **Thelwall 2002, if confirmed** to vary density, size and permeability independently with a reference. It would become Tier A or B and could replace Study 1 as the first target. Upload and read it first.
- **Obata or Urushihata data refused or lost.** Study 2 becomes first, and platform feasibility moves forward.
- **A Papaioannou/NYU phantom with calibrated permeability** turning up through correspondence. It would be the cleanest physical test of permeability-versus-structure separation, though in one dimension.
