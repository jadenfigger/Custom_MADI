# Stage 2 — Custom_MADI

## 1. Hybrid synthesis

**Parents.** Astra 3, *The exchange rate required for nothing to happen*, supplies the quantitative null. Opus 1, *Exchange Without Membranes: Diffusion-MRI "Water Exchange" in Gray Matter Is an Escape Rate From Connected Restriction*, supplies the candidate escape route.

1. **Working title and claim.** *Can opening a neck pay the exchange cost of a flat signal?* At fixed membrane permeability of zero, opening a soma–process junction could suppress the high-b signal rise predicted for a closed cavity enough to mimic the effect of increasing membrane flux.
2. **Field assumption challenged.** Even a flat timing contrast can look like evidence for fast membrane transport if the assumed impermeable cell predicts a steep rise. The physical question is how much of that rise survives when water can leave the soma through an intracellular neck.
3. **Evidentiary chain.** At b = 4250 s/mm², the measured long/short-time ratio was 0.903 in gray matter and 0.994 in white matter (F-08). In the reported closed-cell calculation it was 2.014 at zero efflux. Reaching 1.00 already took about 50 s⁻¹, roughly 80% of the rate required to reach 0.90 (F-10). Separately, opening junctions in simulated cells changed some signals by up to 9.7 discrepancy units while moving fitted volume only 3–6% (T-45, A-21). That establishes sensitivity to the junction within the simulation. The direction at the particular timing contrast is unresolved. Compare impermeable open and capped twins with identical soma, processes and water fractions. Predict the open twin has a lower long/short ratio at b = 4250 and that its neighboring-shell changes follow the direction produced by increasing permeability in the capped twin.
4. **Why it matters.** Measuring how much signal an intracellular route can account for would narrow the physiological claim one can make from an apparent membrane rate.
5. **Single weakest link.** The connected-cell signal failed timestep convergence (T-42, A-32). A converged twin experiment in which opening the neck leaves the ratio unchanged or raises it would defeat this mechanism for the specified contrast, even if other shells detect connectivity.

## 2. Out-of-box mutation

**Shared assumption.** Most pitches start after reconstruction. They take a regional signal difference as given and ask which tissue property or fitting constraint produced its interpretation. Discard that starting point and ask whether the apparent anatomy itself can be generated when echoes combine.

1. **Working title and claim.** *An anatomical gradient written by echo phase.* In the rat fast spin-echo acquisition, spatially varying phase cancellation could generate most of the dorsal–ventral diffusion attenuation contrast over b = 1000–2500 s/mm².
2. **Field assumption challenged.** A smooth regional pattern in a magnitude image looks anatomically plausible. Echoes with similar magnitudes can nevertheless sum to different magnitudes on opposite sides of a slice if their relative phases differ.
3. **Evidentiary chain.** Reconstructing the same rat slice with per-volume echo-phase correction reduced the dorsal–ventral RMS log ratio from 0.525 to 0.097. The all-shell fitted efflux difference also changed sign, from +46 to −6.9 s⁻¹ (T-49, F-30). The first result is decisive for choosing the experiment because it precedes any tissue fit. A high-b residual survives (A-40), so the prediction is specific to the moderate-b band. In repeat complex acquisitions, hold individual echo magnitudes fixed and exchange the measured relative phase patterns between matched dorsal and ventral regions. If phase carries most of the asymmetry, the **signed** regional contrast should follow the donor phases. The reported RMS statistic alone cannot test that prediction.
4. **Why it matters.** In animal studies comparing anatomically defined regions, coherent echo cancellation could create a spatial pattern that would otherwise invite an explanation in terms of regional physiology.
5. **Single weakest link.** The evidence is one slice reconstructed two ways. Correction can attenuate genuine contrast. If phase transplantation leaves the signed contrast tied to the original region across repeats, the proposed origin loses support.

## 3. Dead-end log

- **Kill Gemini 1 as a standalone thesis (duplicate, overreach).** Astra 1 already isolates the arbor-growth sign reversal. The unpaired scanner comparison and reversed WAND result cannot turn that observation into a universal surface-to-volume law (A-15, A-18).
- **Kill Gemini 2 (overreach).** A closed-cell baseline, an intracellular escape route and a timestep error have no measured joint contribution to human efflux. Adding three possible biases does not establish predominance.
- **Kill Opus 1 as a scaling law (overreach).** Its headline predicts a rate ratio near 1.59. The fixed-amplitude, noise-corrected comparison gives 0.93–1.20 (A-11). Keep the neck intervention in the hybrid.
- **Kill Opus 2 as a causal attribution (overreach).** TE, scanner, subjects and diffusion encoding change together. The amplitude asymmetry motivates a fixed-encoding TE experiment but cannot assign most of the volume shift to relaxation.
- **Kill Gemini 3 (duplicate) and Opus 3 as written (overreach).** Both use the same 36 repeatability comparisons. Boundary pinning can explain stable estimates in some settings. Those comparisons do not establish that improved precision generally diagnoses lost information, or that pinning caused the waveform result.
- **Retain Astra 1 and 3 as falsifiable components. Retain only Astra 2’s ordering question.** Pearson r = −0.92 warrants testing subject ranks on repeat scans. It cannot identify packing as their cause (A-10).
