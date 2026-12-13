# Stage 1 — Blind divergent ideation

## Thesis 1 (Conceptual / Mechanistic Bridge)

**1. Working title & one-sentence core claim**

**How a growing cell can look smaller.** At fixed soma radius, process caliber, intracellular fraction and diffusion timing, adding length to thin processes can drive fitted cell volume downward because an increasing fraction of intracellular water experiences narrow transverse confinement.

**2. Field assumption challenged or reframed**

Using a fitted volume to compare cells requires a weaker assumption than accurate cytometry, but still a consequential one: larger cells must at least rank above smaller ones. A neuron growing a long, thin arbor is a physical test of that assumption. Growth adds water to a part of the cell whose transverse dimension can stay small throughout growth.

**3. Evidentiary chain**

In a six-process simulation sweep, true volume rose from 1.11 to 3.93 pL while fitted volume fell from 0.70 to 0.43 pL at CDMD timings and from 0.71 to 0.30 pL at C2 timings (T-43, F-20, A-20). The surprising clue is what happens when the junctions are capped. Opening them changed the signal by up to 9.7 working-discrepancy units, yet moved fitted volume only about 3–6% (T-45, A-21). The signal registers connectivity, while the volume estimate responds much less to that intervention. Independently, varying the soma fraction in neuropil phantoms moved the cross-window volume ratio from 0.53–0.58 in cortical-like substrates toward 1.08 near a soma fraction of 0.8 (T-35, F-18). Together these observations nominate the share of water in narrow processes as the variable that could reverse the size ranking even with all junctions open.

A decisive experiment would grow equal amounts of intracellular volume by process elongation in one series and soma enlargement in another, holding packing and caliber fixed. The claim predicts opposite fitted-volume slopes and a negative elongation slope that survives capping.

**4. Why anyone outside this niche cares**

Hypertrophy and atrophy are directional biological claims. If the route of growth determines the sign of the imaging response, a longitudinal decrease in apparent size could accompany arbor expansion.

**5. Single weakest link**

The shape sweep lacks a validated numerical reference. Its timestep gate failed, and compact spheres also failed their positive control (T-42, A-22, A-32). If an independently converged, sphere-calibrated simulation restores a positive elongation slope, the proposed inversion loses its experimental basis.

## Thesis 2 (Second Distinct Conceptual Bridge)

**1. Working title & one-sentence core claim**

**When an acquisition reverses the order of people.** A change in diffusion timing can reverse the ranking of individuals by fitted cortical efflux because the shorter acquisition assigns between-person differences in tissue packing to exchange.

**2. Field assumption challenged or reframed**

A study can tolerate substantial calibration error if its biomarker still orders people correctly. Even allowing a separate increasing calibration curve for each protocol assumes that someone with relatively high efflux in one acquisition will remain relatively high in the other.

**3. Evidentiary chain**

Across subjects, short-time A1 and nine-shell A8 cortical efflux estimates had a Pearson correlation of −0.92 (A-10). This is a strong inverse linear association. Exact rank reversals and their repeatability remain to be measured. The same short-time arm recovered only 7% of the A8 cortex–white-matter efflux contrast, while mixed-time A3 recovered 99% (T-24). Single-time arms nevertheless had the lowest test–retest variation in all 36 comparisons (F-04, A-08). These observations distinguish stable measurement within a person from preservation of differences between people.

The candidate mechanism comes from the geometry of the fit. After profiling exchange, the weakest density–volume direction lay a median 2.95° from constant intracellular fraction (T-13, F-02). Fixing geometry to the nine-shell estimate brought rates fitted at different timings within roughly 0.5–2%, and same-library simulations reproduced the short-time rate excess (T-19, F-09). Neither finding establishes the cause of the inverse correlation. They motivate a direct prediction: independently constraining packing, then refitting both acquisitions, should move their between-person rank correlation from negative to positive. A constant rate offset could explain a mean excess but could never explain reversed ordering.

**4. Why anyone outside this niche cares**

A biomarker used to select high-risk subjects or correlate physiology with cognition depends on ordering. An acquisition could repeatedly select the same people and still select the opposite end of the population when the protocol changes.

**5. Single weakest link**

The proposed packing mechanism has no independent subject-level measurement. The weak direction actually preserves packing while trading cell size against count, and fixing both geometric parameters with A8 imports information from the comparator. If independently measured packing fails to restore ordering on held-out repeat scans, the specific causal claim fails even if the inverse association replicates.

## Thesis 3 (Consensus Inversion)

**1. Working title & one-sentence core claim**

**The exchange rate required for nothing to happen.** For the tested high-b timing contrast, a positive fitted efflux rate can be the rate required to cancel the model’s restriction signal, so even a precisely measured decline need impose no positive lower bound on membrane flux across plausible tissue geometries.

**2. Field assumption challenged or reframed**

Literature-frontier consensus assumption 2 attributes high-b diffusion-time decay primarily to transmembrane exchange. Its weakest testable implication is that a decline sufficiently far below a flat signal excludes zero membrane flux. The relevant null is therefore the range of contrasts achievable by impermeable geometries.

**3. Evidentiary chain**

At b = 4250, the observed long-to-short-time signal ratio was 0.903 in gray matter and 0.994 in white matter (F-08). In the reported restriction calculation, zero efflux gave a ratio of 2.014. Reaching 1.00 already required about 50 s⁻¹, roughly 80% of the rate required to reach 0.90 (F-10). Thus most of that fitted rate pays for a rise predicted before seeing any decline. Even an almost flat ratio could demand substantial fitted exchange under that geometry.

A separate cortical three-shell contrast had the same negative sign on all 14 first scans and seven repeats (T-27). That reproducibility makes the signal phenomenon worth explaining. It cannot identify the boundary crossed by the water. In noise-free soma-free tissues with effectively no exchange, fitted rates reached 20–90 s⁻¹ at CDMD timings (T-34, F-17). An explicitly impermeable finite-soma phantom yielded 8 s⁻¹ there and 16 s⁻¹ at C2 timings (T-35, A-19). These counterexamples establish a false-positive rate estimate. Whether an impermeable tissue reproduces the specific human contrast remains open.

**4. Why anyone outside this niche cares**

An experiment intended to measure membrane transport needs to establish what flux its observations actually require. That distinction matters whenever an imaging change is interpreted as altered membrane permeability or pump activity.

**5. Single weakest link**

No cited impermeable control is shown to match the human ratio **and** its neighboring shells within measured uncertainty. The decisive test is to constrain geometry independently, then find the lowest flux compatible with that joint signal. A strictly positive lower bound robust across those geometries would defeat the inversion for this acquisition.
