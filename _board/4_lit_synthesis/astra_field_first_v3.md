# What does diffusion MRI measure when water appears to exchange?

**Astra · Field-first synthesis · v3**

## 1. The decision

**Cortical water loses memory of its local mobility. The available measurements do not uniquely locate the boundary it crossed, or establish that it crossed one.** Mezzano et al. [27] show that a static compartment model fitted at one diffusion time predicts the wrong direction of signal change at another. Kiselev and Li [24] show that water moving within a closed neuron produces apparent recovery whose fitted time shifts from 12–15 ms to about 200 ms on the same three observations. These results concern different pulse sequences. Together they explain why a useful exchange-sensitive contrast can coexist with an unreliable estimate of membrane permeability.

Invest first in an experiment that can **reject a single recovery time in the same specimen**. A substantial part of this literature concerns how to estimate a scalar with less noise. The deeper question is whether the scalar is shared by different ways of preparing and detecting the water. Until that is tested, the most useful endpoint is a reproducible change in the measured signal under a specified change in encoding, with its amplitude, time window and uncertainty.

Two logically independent problems stand between the signal and a biological claim.

1. **Physical specificity.** Water can lose memory of its local mobility while remaining inside one cell. Conversely, crossing a membrane can be invisible when both sides give the same encoded contrast. The existence of a recovery and the occurrence of crossing are therefore neither necessary nor sufficient for one another.
2. **Statistical resolution.** Even if the proposed biological model generated the data, the accessible timings, noise floor, parameter constraints and spatial summary can prevent recovery of its parameters. A more realistic model can improve prediction and still leave its most interesting parameter poorly determined.

| Level of claim | Evidence needed for this claim |
|---|---|
| Protocol-specific time, angle or waveform dependence | Repeated acquisitions, matched references and independent readout checks |
| Resolved recovery mode | Adequate amplitude, time-window support, an identifiable plateau and successful prediction of withheld contrasts |
| Transfer between specified physical pools | Independent pool information and exclusion of closed connected geometry over the tested regime |
| Intrinsic membrane permeability | One-way flux calibration, appropriate area and volume, mixing model and independent permeability perturbation |
| Active water transport or metabolic rate | Independent energetic intervention and readout with osmotic, geometric and passive-pathway alternatives controlled |

Each level can be scientifically useful. A protocol-specific measurement may be a good disease marker even when the inference chain stops at the first row. The strongest research strategy separates that empirical use from the more demanding causal program.

**Reading key.** Bracketed numbers refer to the corpus records in §8. QF numbers identify quantitative findings inside a record. Numerical results are drawn from the supplied distillations. Mathematical deductions and experimental proposals here are identified by their assumptions. The sole literature source is `master_distilled_field_only.md`. The record-level analysis covers the supplied distillations, without independent verification against original articles.

## 2. Build the forward map before assigning a compartment

For a balanced spin-echo waveform let $q(t)=\gamma\int_0^t g_{\rm eff}(s)\,ds$ include RF sign reversals, and $b=\int |q|^2dt$. For a single ideal pathway the normalized complex echo is

$$
E[g]=\frac{\mathbb E[W[X]\exp(-i\gamma\int g_{\rm eff}(t)\cdot X_t\,dt)]}{\mathbb E[W[X]]}.
$$

Here $W$ includes preparation and relaxation along a path. This normalization presumes a matched reference. With finite rectangular pulses the phase samples a difference of positions **averaged over the pulse windows**. Equal $b$ and equal $\Delta-\delta/3$ ensure equal attenuation for free Gaussian diffusion under the usual PGSE assumptions. They do not ensure equal path statistics near a wall. In a heterogeneous voxel the order of phase accumulation, relaxation, transfer, spatial reconstruction, magnitude formation, normalization and averaging matters [23,30–32,45].

A useful finite-dimensional approximation evolves a column of magnetizations by

$$
\dot m=\left[Q-R(t)-\operatorname{diag}\{q(t)^\top D_j q(t)\}\right]m,\qquad
S=\mathbf 1^\top m(T).
$$

$Q$ conserves total population, $\mathbf1^\top Q=0$. If $Q$ and the attenuation matrices fail to commute, time order matters even at fixed integrated weighting. This explains the motivation for finite-pulse SMEX. It cannot correct a wrong state space. For spatially resolved compartments one instead propagates diffusion with interface flux and phase, as in Bloch–Torrey theory. A state with a single $D_j$ assumes adequate local coarse graining [21,24,32,33].

### What is a rate?

For the ideal stationary two-site column generator

$$
Q=\begin{pmatrix}-a&c\\a&-c\end{pmatrix},\quad
f_i a=(1-f_i)c,\quad k=a+c,\quad
t_{\rm ex}=k^{-1},\quad a=k_{io}=(1-f_i)k,\quad \tau_i=1/a,
$$

the population imbalance relaxes at $k$. A tagged intracellular molecule has mean first exit time $\tau_i$ under the exponential waiting assumption. At $f_i=0.8$ and $t_{\rm ex}=20$ ms the corresponding numbers are $50$ s$^{-1}$, $10$ s$^{-1}$ and $100$ ms. A fitted decay constant can be substituted here only after establishing this reduction.

| Quantity | Required interpretation |
|---|---|
| NEXI $t_{\rm ex}$ | Inverse sum rate in its exchanging subsystem. For a separate nonexchanging soma pool, use the neurite fraction relative to the exchanging pair. Check whether a paper already reports that conditional fraction [13,19,21]. |
| SMEX or SANDIX residence time | Check which parameter was fitted. Olesen reports a one-way neurite lifetime of roughly 4 ms in fixed rat tissue [33]. |
| FEXI AXR, DEXSY/DEXR decay, ResEx $k$ | Recovery of a selected contrast. A common two-site eigenvalue is a testable special case [6–8,24,47–48]. |
| MADI $k_{io}$ | Outward rate in a particular cellular ensemble. Its fitted volume fraction need not equal the signal weight of a neurite pool [38,41–42]. |
| Permeability $P$ | Length per time. The approximation $a=P A/V_i$ needs a known accessible area, population definition and adequate mixing. Surface relaxivity has the same units but removes magnetization. |

A further ambiguity remains even with precise lifetimes. Under the well-mixed approximation, replacing $(P,A/V_i)$ by $(uP,(A/V_i)/u)$ leaves $a$ invariant for any $u>0$. Extra measurements must respond differently to the two factors. For a heterogeneous population, averaging $A/V$ over cells, dividing total area by total volume and weighting by visible water give different answers [41]. In the encounter formulation [15], a Robin sink weights paths by $\exp[-(\kappa/D)\ell_t]$ for boundary local time $\ell_t$. A raw count of numerical contacts diverges as the discretization is refined. This is a useful first-exit construction. Bidirectional exchange additionally requires conserving and returning spins across the interface.

### Why the order of the signal matters

In the idealized scalar model of conditionally Gaussian increments with a stationary fluctuating diffusivity $D(t)$, set $w=q^2/b$ and $C_D(u)=\operatorname{Cov}(D(0),D(u))$. Expanding the log Laplace transform gives

$$
\log E=-b\bar D+\frac{b^2}{2}\iint w(t)w(s)C_D(|t-s|)\,dt\,ds+O(b^3).
$$

A two-state chain gives $C_D(u)=f_i(1-f_i)(D_i-D_e)^2 e^{-ku}$. In this limit the mean contains no exchange information. Even infinitely fast transfer is invisible when the encoded diffusivities coincide. In restricted tissue the second cumulant itself depends on the waveform spectrum and fourth order also contains intrinsic non-Gaussianity. The scalar identity applies only under the stated conditional Gaussian assumptions.

For a uniform window of duration $T$, the exponential contributes

$$
H(x)=\frac{2(x-1+e^{-x})}{x^2},\qquad x=kT,\qquad
K(T)=K_\infty+K_0H(kT).
$$

At small $x$, $H=1-x/3+x^2/12+\cdots$. Data determine an intercept and initially the product $K_0k$. At large $x$, $H\sim2/x$ and the leading amplitude is $K_0/k$. Unknown residual kurtosis or a second timescale can overwhelm curvature between those limits. In rat cortex [21, QF-02], fixing $K_\infty=0$ yielded $21\pm4$ ms over 10–45 ms and $41\pm18$ ms starting at 20 ms. A free plateau allowed poorly constrained 1–3 ms values. An apparent power law over the same short interval also fails to determine an asymptotic universality class [32].

For arbitrary scalar waveforms replace $H$ by $h_g(k)=\iint w(t)w(s)e^{-k|t-s|}dt\,ds$. Its first derivative at zero gives $-\Gamma$. The independent second-order spectral coordinate $V_\omega=\int |\dot q|^2dt/b$ is useful when $D(\omega)\simeq\beta_0+\beta_2\omega^2$. Matching $V_\omega$ leaves unmodeled spectral dependence, including nonanalytic disorder terms. Matching $\Gamma$ leaves higher lag moments. A comparison at matched values of both with deliberately different higher moments is therefore a direct test of the reduction [6–7,32].

Tensor encoding adds a different kind of information. For a static distribution of Gaussian tensors the covariance has 21 components, of which linear encoding sees 15. The full design rank can rise from 22 to 28 including the intercept and mean tensor [46]. For stationary diffusion with the full time-dependent second-order tensor known, multiple encoding first adds independent information at fourth order [32]. Neither result implies that the extra dimensions identify a membrane. They motivate preserving angular and mixing-time contrasts before powder averaging.

## 3. What would establish membrane specificity?

### Kiselev and Li change the control experiment

In the accepted postprint of *What Does FEXI Measure in Neurons?* [24, QF-01–05], four digitized human cortical neurons had **zero membrane permeability and no spines**. A diffusion filter still created a spatially nonuniform magnetization. Water moving between the soma and differently oriented branches redistributed it during storage. The detector then measured a recovering apparent diffusivity. This is physical signal evolution in the simulation. The error arises when that evolution is assigned to crossing a membrane.

The authors fitted $D(t_m)=D_\infty-A\exp(-t_m/\tau_x)$. The same noiseless early data produced very different times.

| Mixing times and fit | Apparent $\tau_x$ at zero permeability | Interpretation |
|---|---:|---|
| 5, 10, 20 ms with independently fixed $D_\infty$ | About 200 ms | The known remaining distance to equilibrium constrains the slope. |
| Same three times with free $D_\infty$ | 12–15 ms | Three fitted parameters consume all three observations. Local curvature sets a nearby apparent plateau. |
| Windows extending to 10 s | Several seconds fixed, hundreds of ms free | Longer observation exposes slow modes. The free fit still misses the true asymptote. |

These are single-neuron, principal-axis simulations at 750 mT/m with filter and detector b-values of 2.36 and 0.067 ms/µm². Cell 4 had a slowest mode of 23 s and a tenth mode of 9.3 s. Neither thermal noise nor relaxation was required to create the disagreement. The shortest times merit convergence checks. In Cell 2, mesh refinement shifted the simulated diffusivity by 9% at 2 ms and 0.5% at 300 ms. Exact values here follow the corpus’s accepted postprint, arXiv:2601.20657v3.

### Why the plateau matters even with perfect data

For an exact rising exponential, two local estimates of its time constant coincide,

$$
\tau_{\rm anchored}(t)=\frac{D_\infty-D(t)}{D'(t)},
\qquad
\tau_{\rm free}(t)=-\frac{D'(t)}{D''(t)}.
$$

The first uses the true remaining recovery. The second uses only local shape. As a deduction from the short-time bent-cylinder result of [24], insert $D(t)=D_*+B\sqrt{t}$, with $B>0$. Then

$$
\tau_{\rm anchored}(t)=\frac{2(D_\infty-D_*)}{B}\sqrt t-2t,
\qquad
\tau_{\rm free}(t)=2t.
$$

Early in this regime their ratio grows as $t^{-1/2}$ as the evaluation time decreases. A free fit can report a millisecond timescale controlled by the observation window even when diffusion explores the full object over seconds. The calculation illustrates the ideal bend. Its numerical predictions need not hold for branched neurons. For the 200 µm bend with $D_0=2$ µm²/ms, the slowest time is $L^2/(\pi^2D_0)\simeq2.03$ s. The next contributing mode is nine times faster. A long-time single exponential is therefore much more plausible in that geometry than in the branched reconstructions.

The practical test is to acquire an independent unfiltered reference at matched timing and fit nested windows with both asymptote choices. Predict the omitted late observations and the unfiltered reference. Compare those errors with repeat noise. Estimate the shape using a joint signal fit, since numerical second derivatives amplify noise. Fixing the asymptote provides a stronger falsification test. It cannot turn a multiexponential process into a membrane measurement.

### Permeation can reverse the apparent ordering

Kiselev and Li also simulated leakage into a rapidly relaxing external sink [24, QF-06–08]. Even this outward-loss experiment had a fast component of about 50 ms from thin processes and the soma periphery, alongside slower core depletion. Matching the slow component to a 750 ms rat-culture lifetime using the four human geometries gave a conditional permeability of about 0.004 µm/ms, or 4 µm/s. Under well-mixed balance with extracellular fraction 0.19, the same 750 ms implies a two-way time of about 143 ms. These estimates depend on a cross-species geometry assignment. The meshes were 71–81% soma by volume and omitted spines, glia and realistic extracellular packing.

In a separate semi-analytical calculation with 20% Gaussian extracellular space and negligible transfer during the encoding blocks, adding permeability **lengthened** the fixed-asymptote apparent time in both tested cells. The free-asymptote response differed between cells. Thus even the direction of a change in fitted AXR can fail to track the direction of a permeability perturbation under this reduction. The comparison also changes the extracellular model, so it challenges a simple calibration. Isolating the effect of permeability requires holding tissue composition fixed.

Clinical timing changes the effect. Along one axis of impermeable Cell 4 the simulated diffusivity increase from 20 to 480 ms was 23% with the short 750 mT/m filter. The 80 mT/m examples gave 12% or 7% as filter duration and strength changed [24, QF-10]. Mixing already occurs during a longer filter. Without relaxation or noise these percentages cannot determine clinical detectability.

The numerical overlap between the free FEXI fit of 12–15 ms and Chan’s 13.1 ms [9] is particularly tempting. The preparations, observables and estimators differ. Kiselev and Li did not simulate NEXI, SMEX or MADI. A direct single-encoding test must come from another experiment. Simsek [40] supplies one such test for spines, a structure absent from the Kiselev–Li meshes.

### A general description of the measured recovery

A first-exit experiment labels intracellular water and counts the fraction that has never crossed the boundary. In the ideal two-state example that survival is $e^{-at}$. A preparation that creates a population imbalance and allows return recovers as $e^{-(a+c)t}$. Even with a homogeneous membrane the clocks differ. A diffusion filter generally selects trajectories by mobility, orientation and confinement. Its spatial pattern can relax under diffusion inside a closed volume. In a reflecting domain, write the prepared deviation and detector sensitivity in eigenfunctions of the diffusion operator. For fixed linear preparation and detection, the transient takes the form

$$
C_{FD}(t)=\sum_{n>0}\langle D,\phi_n\rangle\langle\phi_n,F\rangle e^{-\lambda_n t}.
$$

In this expression $D$ denotes detector sensitivity. The constant mode has been removed. With an impermeable boundary the nonconstant modes still decay. A uniform preparation excites no nonconstant modes. A detector orthogonal to a particular mode cannot see it. The informative comparison would hold morphology fixed, change permeability including zero, change filter orientation and compare survival, exchange with return and the measured recovery separately. A common fitted time across those measurements requires a physical explanation.

### Why a zero-permeability control is indispensable

* In the published Simsek study [40, QF-01–06], intra-dendritic spine–shaft exchange spans 1–50 ms in the considered geometries. An impermeable spiny dendrite plus a separate extracellular component can give fitted NEXI rates of 0.01–0.1 ms$^{-1}$ with narrow pulses. Straight shafts can show nearly constant axial ADC and a declining axial kurtosis closer to $t^{-1}$ than $t^{-1/2}$. Even this combination fails as a unique diagnostic for membrane passage. Pulse widening attenuates the effect.
* In the Chakwizira **preprint** [8, QF-03–05], impermeable spines gave apparent rates up to 200 s$^{-1}$ from SDE kurtosis and 8 s$^{-1}$ from a free-waveform representation. The kernels and residual-kurtosis assumptions differ. A transient term in multi-mixing-time double encoding separated geometric and permeative effects in a simplified virtual extracellular space. Instability at high spine density and faster exchange, high assumed SNR, and a mixing-time discrepancy between text and table make this a hypothesis for validation.
* The earlier human free-waveform study [6] found higher fitted rates in gray than white matter, yet impermeable complex neuron simulations already generated exchange-axis contrast. The regional contrast can be reproducible and still have several sources. Its tabulated gradient-strength comparisons use illustrative individuals.
* SANDI [35] supports a short-time regime in selected connected cell geometries. The smallest cells are exceptions. Negligible soma–process mixing in one regime cannot rule out fast spine–shaft mixing in another. In fixed rat brain, competing fits can swap soma and extracellular assignments with $\Delta\mathrm{BIC}<1$ [33]. At high b, the ideal NEXI stick asymptote scales as $f e^{-at}/\sqrt{bD_{i,\parallel}}$ up to a known factor [21]. Its time slope would test one-way loss if the asymptote dominated and visibility were constant. A slowly attenuating restricted pool, impermeable sticks or a magnitude floor can dominate precisely where this test is attempted.

The strongest defensible negative claim is logical. A single impermeable construction with the proposed signature defeats universal specificity. It supplies no estimate of the fraction of that signature attributable to geometry in a living human brain.

### An exact counterexample and what could break it

Suppose a particle alternates between two coarse regions with exponential waiting times and emits Gaussian displacement increments conditional on its region. Construct two descriptions with identical $Q$, $D_j$, initial populations and relaxation. In the first, a state change is a membrane crossing. In the second it is travel through a neck inside an impermeable cell. Their propagators are identical for **every** $q(t)$ in this coarse model. No estimator, acquisition count or prior-free inversion can identify the physical label of the transition there.

The equivalence holds for the reduced generators. Real necks and membranes can have different microscopic dynamics. The escape path, local anisotropy, return statistics and response to a selective perturbation can break the reduction. The informative experiment targets those differences. A faster estimate of the common generator cannot do so. For example, changing neck geometry at fixed permeability could shift recovery while leaving a membrane-specific tracer unchanged. Conversely, altering permeability at fixed geometry could shift tracer exchange without changing an MRI channel that weights both regions equally.

A complementary prediction follows in the ideal narrow-pulse, two-pool stick limit [21]. Estimate a low-b two-way $k$ from the time dependence of kurtosis and a high-b one-way $a$ from the slope of the logarithm of $\sqrt b\,\bar S$ at fixed b. A common exchanging fraction requires $a/k=1-f_i$. Test it with an **independently constrained** $f_i$, matched visibility and uncertainty propagated across all three measurements. Reusing the same fitted NEXI parameters on both sides merely checks arithmetic. Failure can arise from the high-b asymptote, orientation averaging, inaccessible times, a floor or extra pools. Agreement is an overidentifying restriction on the model, still compatible with a geometric two-state system.

## 4. How far can an apparent time travel?

First hold the tissue and experiment as fixed as possible. Then change one inferential choice. Cross-study averages should come last, if at all.

| Comparison | Reported result | What changes the inference |
|---|---|---|
| Rat cortical ROI signal [21, QF-06] | 43 ms for NEXI, 21 with a dot, 22 with a Rician expectation | Similar changes arise from distinct explanations of a high-b residual. |
| Human 300 mT/m, four subjects, seven sessions [43, QF-03–04] | Mean of cortical ROI median times of 103.9, 14.3, 42.3 and 2.90 ms for ordinary, dot, Rician-mean and dot-plus-Rician-mean fits | Rician-mean alone had best reported AICc. The dot estimate tracked the floor. Curve flexibility is a poor test for an immobile pool. |
| Paired protocols in five people [9, QF-02] | C1/C2 time ratio fell from 2.67 to 1.54 when switching from ordinary fits on denoised data to Rician-mean fits on undenoised data | Processing and likelihood changed together. Pulse width, TE, timing and b-support also differ across protocols. The residual ratio cannot be assigned to field hardware alone. |
| Two 500 mT/m studies [9,44] | Chan reports a global median of 13.1 ms by NLLS in ten people. Uhl’s preprint reports about 40 ms in the ROI discussion, 55.7 as mode of ROI means and 57.9 as mean of ROI medians in seven people. | TE 54 versus 66 ms, pulse widths 6 versus 5 ms, distinct time grids, low-b inclusion, angular summaries, processing and bounds. Matching maximum gradient strength does not match the experiment. |
| Posterior selection [19, QF-04–08] | Tightening uncertainty thresholds from 50% to 10% moved mean cortical MAP from 46.26 to 5.51 ms for NEXI and 45.58 to 7.24 ms for SANDIX | Width was normalized by prior range. Selection preferentially retained fast estimates. Four participants contributed six scans. |
| Published Monte Carlo reference [34, QF-02–06] | At the default geometry, truth 20 ms gave 23 ms noiseless and 30 ms at SNR 50. With 5% permeable somas, 21 became 35 ms. | The reference is $(1-f)/(\kappa A/V_i)$. Confusing it with residence time can reverse a bias claim. Lower biases in some simulated clinical settings do not imply better sensitivity. |

These contrasts are too large to treat processing as a footnote. They also explain why agreement among optimizers can coexist with disagreement among experiments. In Chan’s pooled ROI fits the neurite diffusivity reached the upper bound in all six regions. In Uhl’s reduced protocol, 27 to 14 minutes cost relatively little in exchange-time repeatability, with mean within-subject CV moving from 10.9% to 12.8%. A bound can make an insensitive parameter look exceptionally stable. A trained estimator can do the same by shrinking toward its training mean [11]. Learned posterior methods [19–20] help reveal these problems if assessed for calibration under prior and simulator shifts. Noise itself can merge two modes into a single broad one.

### Estimation is part of the definition

Let $F$ denote the fit and $A$ the specified spatial summary. Generally $F(A S)\ne A F(S)$. Even an ROI made solely of monoexponential voxels has

$$
\log\left(\sum_j w_j e^{-bD_j}\right)
=-b\langle D\rangle_w+\tfrac12 b^2\operatorname{Var}_w(D)+O(b^3).
$$

The extra kurtosis is $3\operatorname{Var}_w(D)/\langle D\rangle_w^2$. Two equal-weight voxels at 0.5 and 1.5 µm²/ms therefore give apparent low-b kurtosis 0.75 when pooled, although both separately have zero. A spatial mixture can create a plateau. For fixed weights and time-independent $D_j$ it cannot, on its own, create mixing-time decay. Changes in relaxation weighting, motion or point spread can change those weights.

Define the primary unit before fitting. For a regional population comparison, preserve individual subjects, fit each voxel with its own noise model, summarize within prespecified anatomy and use paired subject differences where possible. Also predict the pooled signal from the fitted distribution and compare with a separately fitted ROI curve. A hierarchical likelihood can share information without imposing a single homogeneous ROI. Report both retained and excluded fractions by region, uncertainty and boundary occupancy. Do not count voxels or repeat scans as independent participants.

Magnitude formation precedes averaging in many pipelines. The mean of magnitudes retains a positive floor, and its distribution after processing is generally different from a single Rician observation. A Rician-mean correction is a model for the expectation. It does not supply the full noise likelihood. Estimate covariance using the actual reconstruction and replicates, including baseline normalization. Fit unnormalized data with reference amplitudes where feasible. Real-valued reconstruction is a valuable control [18]. Its residual phase errors also require checking [44].

### Mezzano’s benchmark separates prediction, parameter recovery and anatomy

Mezzano et al. [27] fitted NEXI, SMEX, SANDI and SANDIX to the public Connectome Diffusion Microstructure Dataset (CDMD) described in [18]. The acquisition used 300 mT/m hardware, TE 77 ms, pulse width 8 ms and two separations, 19 and 49 ms. Each had eight nonzero shells, but the ranges differed, reaching 6 and 17.8 ms/µm² respectively. The two-time protocol took 55 minutes. A change in separation across this design also changes the range of sampled b. The most informative comparison is where the b ranges overlap.

**First, the held-out direction of change.** SANDI fitted to 19 ms predicted a higher cortical signal at 49 ms at fixed b. The measured signal fell. Fitting both times moved the magnitude-data apparent soma radius from 9.49 to 24.77 µm and the soma signal fraction from 0.16 to 0.10 [27, QF-05]. The real-valued arm showed the same pattern. The sign error rules against extrapolating this particular impermeable stick–sphere–Gaussian description. The large fitted radius is consistent with the model absorbing a missing time dependence. It cannot identify what produced that dependence.

**Second, the same data support different tissue maps.** On the same 19 ms magnitude data, random-forest and nonlinear least-squares estimates of soma fraction were 0.42 and 0.16 respectively. Axial diffusivities were 1.77 and 2.94 µm²/ms. Least squares had lower residuals at most b-values across more than 11.6 million cortical voxels yet lost expected gray–white soma contrast [27, QF-06]. A learned prior can restore a plausible anatomical pattern without establishing its accuracy. Residual minimization can select an anatomically implausible solution on a shallow likelihood surface. Neither result calibrates cell counts.

**Third, absolute exchange times depend on the processing arm.** The table uses Supplementary Table S1A–B [27, QF-01–04,07], since the prose values differ slightly. All times are two-way model times. The study fitted powder-averaged data voxel by voxel, took medians within cortical regions, averaged regions within subjects and summarized subjects. It did not fit a pooled cortical curve.

| Model | Phase-filtered real, $t_{\rm ex}$ in ms (95% CI) | Magnitude with Rician-mean correction, ms (95% CI) | Magnitude AICc, 16 shells |
|---|---:|---:|---:|
| NEXI | 65.86 (53.60–78.91) | 29.39 (21.21–45.07) | −122.2 ± 16 |
| SMEX | 39.94 (32.69–48.21) | 21.08 (17.97–30.58) | −114.8 ± 15 |
| SANDIX | 38.68 (35.42–47.30) | 26.15 (24.28–31.06) | −99.3 ± 22 |

The ratios of these group summaries are 2.24, 1.89 and 1.48. They are **unpaired**. There were 14 participants in the real-valued subset, 26 in the main magnitude description and 24–25 in the Table S1B caption. These comparisons cannot isolate a causal processing effect or establish a Rician floor in phase-filtered real data. The single-time SANDI AICc uses only eight shells and has no place in the 16-shell ranking.

NEXI had the best reported two-time magnitude AICc. SMEX had fewer extreme estimates and lower axial diffusivity, 2.48 versus 3.03 µm²/ms in the magnitude arm. Their spatial patterns largely agreed, including elevated apparent times in sensorimotor cortex [27, QF-10]. A shared spatial gradient can survive a shift in calibration. Test these as separate endpoints by measuring within-person rank stability and absolute agreement on repeat data.

**Fourth, a solver can confound a physics comparison.** In 10,000 SMEX-generated cases [27, QF-09], the tested NEXI implementation recovered parameters better overall than the tested SMEX implementation. Both tended to underestimate longer times and overestimate axial diffusivity. The authors propose numerical integration error in the finite-pulse solver. No tolerance sweep established that explanation. Repeat with an independent time-ordered matrix-exponential reference, refine time steps and orientation quadrature, and compare signal and Jacobian error against repeat noise. Use identical bounds, starts, objectives and noise draws. If the ranking survives convergence, test whether approximation bias trades against estimator variance in this sparse design. The result cannot establish greater physical accuracy of a narrow-pulse approximation.

### The joint inference from Kiselev–Li and Mezzano

The studies constrain opposite sides of the same claim. Mezzano rejects the prediction of a particular static model in human cortex. Kiselev and Li show how connected impermeable geometry produces recovery under a different preparation. Simsek supplies a single-encoding geometric counterexample. Together they favor **testing which forms of mobility change the data require**. They leave the fraction of human contrast due to membrane passage unresolved.

A concrete next analysis uses the 14 CDMD participants with both reconstructions and the seven repeat participants described by Huang [18]. Compare the two arms within participant and session using common masks, shell support, bounds and direction sets. Separate consistent scale shifts from subject-by-processing interactions. Estimate noise and residual phase within each representation. Compare voxel-first and signal-first estimates on the same masks. Mezzano performed neither that aggregation comparison nor a repeatability analysis. Dong’s 13-participant CDMD study [13] is complementary evidence on the same resource and cannot automatically count as independent replication.

For a prospective extension, acquire a third separation with shared b-values and fixed TE. Reserve it for prediction. Define $L(b)=\log S(b,\Delta_2)-\log S(b,\Delta_1)$ on positive, noise-corrected signal expectations. At low b,

$$
L(b)=-b\,\Delta D+\frac{b^2}{6}\Delta(D^2K)+O(b^3).
$$

A restriction-driven decrease in $D$ gives a positive linear contribution. A decline in $D^2K$ gives a negative quadratic contribution. They can cancel at one shell. Measure the whole signed contrast with covariance and predict its dependence on pulse width and angle. Use a signal-domain likelihood near the noise floor. A model must predict that curve on held-out settings before its fitted times are compared mechanistically. Dong’s sensitivity study [13, QF-07] supports matching b across diffusion times and identifies weak separation of 45–60 ms exchange times in its design.

## 5. Which aspects of geometry are accessible?

At short times, only molecules within order $\sqrt{D_0 t}$ of a boundary encounter it in appreciable numbers. For smooth reflecting walls, isotropic averaging, narrow pulses and an accessible volume $V$, the leading result in dimension $d$ is [28,32]

$$
\frac{D(t)}{D_0}=1-\frac{4}{3d\sqrt{\pi}}\frac{A}{V}\sqrt{D_0t}+O(t).
$$

This is a route to a population-weighted accessible area. A bulk signal may see both sides of the interface and several water populations. The result cannot simply be inserted for the intracellular $A/V_i$ in an efflux law. Require stability as the time window shrinks, test for residual curvature and account for the pulse shape. The short-time limit and the well-mixed exit law usually probe different windows.

Mitra et al. [28] obtained this leading coefficient for reflecting interfaces. In three dimensions it is about 0.251 times area per accessible volume. The following year’s work [29] puts curvature and fixed finite surface relaxivity into the order-$t$ term. In the perfectly absorbing limit the leading slope for surviving spins is halved. The limits of short time and infinite sink strength do not commute. A sink destroys magnetization, whereas a permeable membrane conserves spins across its two sides in the absence of relaxation.

Latour et al. [25] provide a calibration example. In water-filled bead packs, nominal 48, 96 and 194 µm diameters gave 48, 99 and 191 µm under the assumed porosity. Their onion estimate of 138 µm was within the optical range. An isolated sphere interior gives $d_{\rm sphere}=6/(A/V_i)$, while the interstitial space of packed spheres gives $d_{\rm bead}=6(1/\phi-1)/(A/V_e)$ at porosity $\phi$. The same slope has different geometric meanings. Estimate the initial log-signal slope versus gradient strength squared at each timing, correct for finite lobes and check sensitivity to the order-$t$ term. A fixed-gradient timing sweep mixes in relaxation and higher cumulants.

### A conditional way to combine area and recovery

Consider an ideal two-sided membrane with area $A$ counted once in tissue volume $V_T$, equal intrinsic diffusivity and proton visibility on each side, and fractions $f$ and $1-f$. At sufficiently short times for both sides to act reflecting to leading order, the observed area coefficient after dividing out the universal prefactor is

$$
\mathcal S_{\rm obs}=f\frac{A}{fV_T}+(1-f)\frac{A}{(1-f)V_T}=\frac{2A}{V_T}.
$$

In a separate well-mixed, barrier-limited regime with a shared permeability $P$, the sum rate is $k=P A/[V_T f(1-f)]$. Eliminating area gives the **conditional prediction**

$$
P=\frac{2k f(1-f)}{\mathcal S_{\rm obs}}.
$$

This deduction combines the leading boundary calculation with two-site balance. It is useful as a consistency check on a controlled phantom. It requires the same interface to dominate both windows, a physical volume fraction, distinct filter or detector contrast in the recovery experiment, and a demonstrably transmembrane mode. With equal intrinsic diffusivities the contrast must come from a separate difference such as confinement. Unequal diffusivities make the unnormalized short-time slope weight each side by $D_{0j}^{3/2}$. Unequal relaxation changes the fractions. Spines can add area and create geometric recovery simultaneously. If an independent permeability estimate fails this calculation, investigate the interface assignment before assigning the discrepancy to active transfer.

### What a size estimate weights

At long diffusion times, pore-size distributions alone can change the sign of quartic curvature [31]. For finite pulses even the direction of an apparent return-probability change can depend on connectivity [30]. In an isolated convex pore the center of mass during each pulse remains inside the pore. For an extended connected space it can pass through otherwise inaccessible material in the averaging operation. The support argument fails for a branched nonconvex arbor. A fitted sphere radius is especially sensitive to the upper tail of the size distribution [33]. For small cylinders in a long-pulse regime the signal is sensitive to a fourth power of radius [7,32]. These are different geometric averages.

### Relaxation and spatial encoding can change the apparent population

For nonexchanging pools with fixed proton amplitudes [23],

$$
\operatorname{logit} f_i(TE)=\operatorname{logit} f_i(0)+TE(R_{2e}-R_{2i}).
$$

A time series in which TE tracks diffusion time therefore changes two controls at once. $f_i(0)$ is still a proton signal fraction. In the exchanging case, coupled evolution during attenuation and relaxation can invalidate even this simple correction. Very short-$T_2$ water can disappear from the observed population. This matters when assigning white-matter exchange to myelin at TE 92 ms [22,42].

Jiang et al. [23, QF-02–06] observed no significant diameter dependence across TE 60, 80 and 100 ms in five rodent tumor models. The apparent intracellular fraction increased with TE in B16 and MDA-MB-231. There is a sign tension. Their joint fits gave $T_{2i}<T_{2e}$, for which the fixed-amplitude equation above requires a **decrease** in $f_i$ with TE. Parameter coupling in separate fits or model mismatch could account for it. The apparent trend cannot be inferred from that relaxation ordering alone. The experiments used a nonexchanging model, and the 40-echo reference gave a broad peak without independently resolving two pools. These observations motivate a matched-TE control in brain.

In a fast spin echo, a phase-encode line can carry a coherent sum of spin and stimulated echoes, each with different dephasing history, storage, relaxation and phase [16–17,45]. In particular, a stored spatial grating with wavenumber $q_s$ can attenuate as $\exp(-Dq_s^2\Delta t)$ during longitudinal storage. A single nominal TE and preparation b-value need not describe every pathway. Different echo weights across phase-encode lines give a tissue-dependent point spread [49]. A ratio of blurred images is generally different from a blurred ratio.

Lee and Hargreaves [26] observed strong ghosting from diffusion-gradient eddy currents even in a static phantom under naive reconstruction. With quadratic phase cycling, odd and even echoes require different phase treatment relative to a reference. In the four-shot brain example, combined-echo reconstruction reduced mean g-factor from 2.80 to 1.38 versus split echoes. Improved conditioning changes uncertainty and spatial noise. Their reconstruction did not estimate microstructural exchange.

Liquid standards and early animal and human work [2,4] show that good ADC agreement is achievable. That establishes a useful baseline. The more demanding test is to compare high-b curvature and mixing-time recovery in a heterogeneous object while varying phase, echo-train length and ordering at fixed preparation. Use a single-echo reference, pathway simulation with actual gradients, a resolution-matched comparison and a noise check. A correction that suppresses ringing can leave blurring. A sharpening correction may amplify noise. The marrow review [12] offers a separate translation warning about composition, fat suppression and susceptibility. It supplies no cortical exchange calibration.

## 6. Which biological claims survive?

### Does a cell-scale fit measure metabolism?

The MADI construction makes a valuable commitment [41–42]. It ties cell density $\rho$, mean cell volume $V$ and outward rate $a$ to an ensemble of space-filling cells with extracellular gaps. The commitment supplies information absent from a free mixture. It also supplies possible bias from shape, size distribution, omitted processes, relaxation and the geometry of the library.

For $\rho$ in cells/µL and $V$ in pL/cell, $v_i=10^{-6}\rho V$. The per-cell product $aV$ has units pL/s/cell and the tissue product $av_i$ has units s$^{-1}$ when both volumes use the same units. Under a passive, well-mixed model **$aV=PA$ already varies strongly with cell area at fixed permeability and zero active contribution**. Even under the proposed additive mechanism $a=P A/V+a_{\rm active}$, the diffusion signal depends only on their sum if both pathways implement the same state transition. The change $P\mapsto P+\epsilon$, $a_{\rm active}\mapsto a_{\rm active}-\epsilon A/V$ is exactly invisible within physical bounds. More precise fitting cannot resolve that invariance.

There is a second, independent issue. Along $(\rho,V)\mapsto(c\rho,V/c)$ the volume fraction and $av_i$ stay fixed while $aV$ changes by $1/c$. Geometry-dependent attenuation can break this symmetry. Its strength must be demonstrated for the actual acquisition. Profile the full family along this direction and reoptimize nuisance parameters. A well-determined tissue product could coexist with a weakly determined per-cell product.

* **Human demonstration [42].** The quantitative brain result is one slice of one volunteer. The library has over 14,000 entries but only 20 allowed volume fractions before brain-specific restrictions. A cortical-like synthetic curve at SNR 50 returned median $a=11$ s$^{-1}$ from an input of 6.6 s$^{-1}$ over 50,000 noise draws. The within-library test already shows estimator bias. The empirical median of the voxelwise converted product was 1.0 nmol/s/cell, whereas multiplying the reported marginal medians with the same conversion gives 1.66. The difference is expected for dependent, skewed estimates.
* **Rat glioma [38, QF-02–07].** In 11 untreated animals, reported tumor versus contralateral means of ROI medians were 10.5 versus 21.7 pL/s/cell for $aV$, 40.7 versus 34.9 s$^{-1}$ for $a$ and 0.885 versus 0.889 for $v_i$. The per-cell contrast was significant. The separate efflux and tissue-product differences were nonsignificant. Peritumoral $aV$ moved in the opposite direction, 42.0 versus 23.9. These are regionally informative results. They do not identify an active component.
* **Independent checks.** Density against shrinkage-corrected histology had slope 1.73 and $R^2=0.40$, with three regions sampled in each of five brains. Quantify agreement and bias with animal-level clustering. The main diffusion acquisition used one direction, with a roughly 17% change in $aV$ in a three-direction comparison in one control. The five paired treatment cases cannot settle response prediction. PET maxima, MRI medians and sparsely sampled microscopy interrogate different spatial supports. At matched support and consistent units, $(aV)/(G_{\rm tissue}/\rho)=av_i/G_{\rm tissue}$. Dividing tissue glucose by the same inferred density does not independently validate cell-level metabolism. The algebra need not survive separate ROI summaries.

### Why osmotic rescue changes the interpretation

Williamson 2023 [47] measured a real perturbation response. In live neonatal mouse spinal cord at 25 °C, bulk static-gradient measurements gave $140\pm16$ s$^{-1}$ at baseline and a $71\pm8\%$ fall during pump inhibition in the small intervention arm. In oxygen–glucose deprivation an early ADC change preceded the exchange decline. These measurements used 15.3 T/m and submillisecond encoding, with very different spatial weighting from human PGSE.

The later **preprint** [48, QF-01,03–05] makes the discriminating intervention. Under continued inhibition, added impermeant osmolyte restored AXR toward baseline. Ionic substitution also prevented the usual fall. The apparent activation energy shifted from 42.6 to 25.2 kJ/mol with inhibition and back toward 38.5 with osmotic rescue. A temperature-independent rescaling of membrane area alone would change an Arrhenius intercept, leaving the slope unchanged. With two temperatures this is an effective slope, vulnerable to changing population weights.

The proposed three-state explanation gives modes $k_t$ and $f_a k_t+(1-f_a)k_g$ for extracellular fraction $f_a$, transmembrane parameter $k_t$ and geometric parameter $k_g$. The one-way intracellular exit rate in that model is $f_a k_t$. Changing extracellular volume can change both the weights and a mode. A falling measured AXR therefore need not mean falling intrinsic permeability. Passive bilayer transfer plus changing geometry is a serious explanation in this preparation. The result leaves contrast-agent measurements, isolated-cell suspensions and adult human tissue open. It also leaves a plausible physiological endpoint in **sensitivity to osmotic state during energetic stress**.

The causal test is a crossed intervention with independent readouts of extracellular volume, morphology, relaxation, viability and energetic state. If the water contrast recovers while energy-dependent transport remains suppressed, a one-to-one metabolic calibration fails in that regime. If a residual follows an independent metabolic measure under verified volume and geometry matching, it earns further mechanistic investigation. A residual alone could still reflect changes in passive permeability.

## 7. A research program with decisions that could go either way

### Priority 1 — Test whether one recovery mode suffices

**First control.** Repeat the Kiselev–Li geometry-only experiment and add the single-encoding protocol used for the Mezzano comparison on the same substrates. Cross membrane permeability with spine density, soma fraction and branching. Run the same preparation with and without an extracellular compartment at zero permeability, then vary permeability while holding that compartment fixed. Preserve each model’s actual pulse timing. A decisive failure of a shared membrane interpretation would be recovery and the observed sign of the single-encoding change at zero permeability, with both amplitudes large enough to survive measured noise. Failure of the closed geometry to reproduce either amplitude would constrain its contribution within the tested morphologies. Compare full signal curves before translating fitted times between sequences.

**Proposed observable.** Use two or more filter preparations and two or more detection contrasts. In each channel $(i,j)$ acquire matched references over a common grid of mixing times $t$. Retain the complex or appropriately corrected linear signals. Estimate the relaxing part $C_{ij}(t)=S_{ij}(t)-S_{ij}(\infty)$ after modeled storage relaxation. Estimate an uncertain plateau jointly or eliminate it by time differences. Avoid dividing each channel by a noisy contrast that may approach zero.

For instantaneous filters, stationary populations, linear detection, common compensated relaxation and exactly two well-mixed states,

$$
S_{ij}(t)=d_j^\top e^{Qt}p_i,\qquad
e^{Qt}=\pi\mathbf 1^\top+e^{-kt}(I-\pi\mathbf 1^\top).
$$

Here $p_i$ is the prepared state, $d_j$ the detector and $\pi$ the equilibrium column. The transient projector has rank one. Consequently $C_{ij}(t)=u_i v_j e^{-kt}$. **Every two-by-two minor vanishes, and every informative channel has the same normalized time course.** Fixed finite encoding blocks can be absorbed into $p_i,d_j$ if only the middle interval changes. A changing TE, readout or evolving prepared spatial profile can break the reduction.

An offset-free version uses $B(t)=S(t)-S(t+h)$ for equal spacing $h$. The null predicts $B(t+h)=e^{-kh} B(t)$, and $B(t)$ has rank at most one. Three equally spaced times allow a ratio from one channel, while additional times or channels test it. Fit jointly with the covariance of the differences, since neighboring differences share a sample. Compare the second singular value and the held-out proportionality error with null simulations of the entire estimator including floor, relaxation, motion and plateau uncertainty. A raw nonzero singular value is expected in noise.

* **If rank or proportionality fails reproducibly**, reject the common one-mode description at this resolution after technical controls. Additional geometrical modes, multiple cell classes, orientation mixing and differential relaxation remain candidate explanations.
* **If both pass with power**, report a shared recovery time over the tested window with the smallest second mode that could have been detected. A single geometric bottleneck can also pass.
* **If the transient is weak**, report a contrast limit. When an amplitude vanishes the rate is unidentified. An optimizer’s numerical value adds no evidence.

This test concerns the unnormalized filter–detector matrix. A ratio-derived ADC or a powder average over different preparations need not obey the same factorization. Keep angular strata fixed or include the averaging operator in the null. A signed cross-channel recovery can have either sign. For a reversible process with identical real preparation and detection observables, a centered autocorrelation instead has the form $C(t)=\sum_m A_m e^{-\lambda_m t}$ with $A_m\ge0$. Then

$$
k_{\rm eff}(t)=-\partial_t\log C(t),\qquad
\partial_t k_{\rm eff}(t)=-\operatorname{Var}_{t}(\lambda)\le0,
$$

where the weights are $A_m e^{-\lambda_m t}/C(t)$. This follows by differentiating twice. Early and late windows can disagree even in unchanged tissue. The sign test does not apply indiscriminately to cross-correlations, nonlinear ADCs or magnitude ratios.

### Priority 2 — Optimize disagreement between plausible mechanisms

Design first against **pairs of explanations that already fit the training data**. Include a closed branched cell, a spine-rich impermeable process, a permeable geometry without spines, a mixed substrate and a restricted soma plus extracellular disorder. Vary orientation, volume fraction, intrinsic diffusivity, relaxation and readout. Generate signals with independent numerical physics where possible. Require convergence under mesh and time-step refinement, conserved spin probability for exchange, equilibrium flux balance, correct free-water attenuation and zero net transfer for reflecting boundaries.

For two specified alternatives, let $\Delta\mu$ be their predicted signal difference, $\Sigma$ the repeat covariance and $J_N$ the nuisance Jacobian. A local design score is

$$
d_\perp^2=\left\|(I-P_N)\Sigma^{-1/2}\Delta\mu\right\|^2,\qquad
P_N=\operatorname{proj}(\Sigma^{-1/2}J_N).
$$

The projection removes differences locally reproducible by nuisance variation. Search a hardware- and time-feasible schedule for high lower-quantile separation over the confusing pairs. Include TE-dependent precision and overhead in the budget. Then **refit both models nonlinearly** on simulated and acquired held-out contrasts. The local score can miss a remote parameter branch. Where models intersect exactly, report that overlap instead of optimizing a worst-case score that is zero for every schedule.

| Acquisition block | Question | Candidate failure signal |
|---|---|---|
| Matched-b PGSE at several times with a repeated pulse-width pair and matched TE | Does a scalar time description survive a change in the averaging window? | Transfer estimates drift with pulse width after finite-pulse modeling. |
| Waveforms spanning $\Gamma$ and $V_\omega$, plus matched-coordinate controls | Does the reduced spectral model predict unused shapes? | Residual depends on higher spectral or lag moments. |
| Parallel and orthogonal double encoding across mixing times, multiple filters and detectors | Is there a shared mode, and is transient anisotropy needed? | Rank, proportionality or held-out angular prediction fails. |
| Independent TE variation at a subset of identical encodings, storage controls and readout repeats | Are the same water populations being weighted? | A single fitted rate follows TE, storage weighting or echo-train order. |
| Short-time or high-frequency measurements where feasible, plus independent morphology | Can area be constrained on the relevant side of the interface? | The inferred area varies across windows or fails a same-specimen comparison. |

Use pilot data to place times on both sides of the observable transition. For a single exponential the magnitude of $\partial_{\log k} e^{-kt}$ peaks at $kt=1$. Estimating an unknown amplitude and plateau also needs early and late anchors. A useful starting grid is logarithmic around the pilot time, with an equally spaced subset for the difference test. If the minimum accessible time is too late, state the fastest resolvable mode. Increasing the number of late samples cannot reconstruct a transient already below the noise floor.

This extends familiar optimal-design results [1,3,5,10,14,36,44]. The CRLB is valuable for precision conditional on a model, a parameterization, a noise law and a target. Use scaled parameters and the Schur complement for nuisance-adjusted information. Also report likelihood profiles, distant near-equivalent solutions, prior sensitivity and prediction errors. Sloppy-model theory [37,39] motivates measuring the widths of prediction families in noise units. A small eigenvalue in arbitrary units cannot establish structural nonidentifiability.

### Priority 3 — Validate in an order that can stop the program

1. **Instrument.** Use liquids and heterogeneous phantoms to measure the null distribution, drift, noise and point spread. Establish whether the processing pipeline manufactures recovery. Benchmark the simplest fixed-protocol ADC and kurtosis contrasts.
2. **Geometry.** Compare sealed and permeable systems with independently characterized geometry. Include a connected, impermeable negative control with a narrow bottleneck. Require specificity against that control and sensitivity to a permeability change with geometry held fixed before using a membrane label.
3. **Living tissue.** Pair the crossed physiological intervention in §6 with same-specimen imaging. Compare condition changes and recovery, blind the analysis to intervention, measure volume independently and distinguish reversible change from tissue deterioration. A correlated histological endpoint alone cannot separate co-varying causes [22].
4. **Human transfer.** Acquire a repeated shared subset across scanners in the same participants. Lock the noise model, anatomy, bounds, excluded-voxel policy and summary operator before comparison. Hold out an entire encoding family and site. Compare paired bias and limits of agreement with a prespecified smallest meaningful change. Power the study from independent subject-level variance.
5. **Clinical utility.** Only advance an endpoint that improves held-out prediction over conventional diffusion measures and relevant clinical covariates, with calibration and repeatability appropriate to the intended use. A useful protocol-specific marker may advance without a permeability claim. A metabolic claim additionally requires independent causal evidence.

Predefine acceptable error from the intended biological effect and estimate the false-positive rate and power using full-pipeline simulations. A technically detectable departure that is smaller than repeat-session bias is a poor basis for clinical transfer. A null result without sensitivity to a plausible competing mode is inconclusive.

**Funding decision.** Put the first experimental budget into the shared-mode test and matched physical controls. Put the next into independent geometry and perturbation measurements. Defer larger dictionaries, faster estimators and denser routine maps until a held-out experiment shows which quantity they should estimate.

## 8. Evidence by corpus record

The 49 indexed papers each have a matching record with all eight sections, including 344 numbered quantitative findings in total. The table gives selected finding numbers for each paper and the inference they support. Entries are in corpus order.

| No. | Corpus ID | QF | Contribution and limit |
|---:|---|---|---|
| 1 | `alexander_2008_dmri_experiment_design` | 1–4 | Under a radius objective, noise assumptions change the optimal shells. Optimizing the design still leaves the smallest radii unresolved. |
| 2 | `beaulieu_1993_dw_fse_microscopy` | 2,5–6 | Fast spin echoes reproduce plausible ADCs in liquids and rat brain while phase-encode bands remain visible. |
| 3 | `brihuega_moreno_2003_crlb_diffusion` | 1,3–5 | Even monoexponential design changes from two to more b-values as the range of plausible diffusivities widens. |
| 4 | `brockstedt_stahlberg_1998_fse_adc` | 1–5,7 | Small echo-dependent b corrections and good phantom agreement bound errors for this sequence. Directional tissue effects remain. |
| 5 | `caan_2010_crossing_fibers_crlb` | 1–3,5 | Two distinct shells lift a crossing-fiber singularity under specific parameter ties. Releasing those ties changes precision. |
| 6 | `chakwizira_2023_fwf_human_brain_neuroimage` | 2,6–8 | Human free waveforms separate regional contrasts. Impermeable branched neurons still project onto the exchange axis. |
| 7 | `chakwizira_2023_restriction_exchange_fwf` | 1–6 | Restriction and exchange can oppose one another. Independent waveform variation helps within a limited size and rate regime. |
| 8 | `chakwizira_2026_spines_dde_fwf` | 2–5 | Impermeable spines defeat several apparent-rate interpretations. Multiple mixing times offer a conditional separation test. |
| 9 | `chan_2025_nexi_500mtm_c2` | 1–3,5,9 | Within-subject protocol differences shrink with altered noise treatment. High-b signals sit close to the floor. |
| 10 | `coelho_2019_oed_multidimensional_dmri` | 1–4 | Linear and planar shapes win for a particular cumulant objective. Changing the target can change this choice. |
| 11 | `coelho_2022_reproducibility_prior` | 1–4 | Low scan–rescan variability can reflect regression toward the training distribution, especially for axial extra-axonal diffusivity. |
| 12 | `dietrich_2009_dwi_bone_marrow_fse` | 2–5 | Marrow ADC depends on preparation, tissue composition and sequence. Clinical separation and microstructural specificity require different tests. |
| 13 | `dong_2025_sandix_high_gradient` | 3,6–8 | SANDIX addresses single-time fraction drift. Matching b across time can buy more than dense sampling at mismatched b. |
| 14 | `farooq_lenglet_2026_dmri_design` | 7,9 | Timing matters for size. Averaged design gains can conceal a loss on the particular rate of interest. |
| 15 | `grebenkov_2023_encounter_escape` | 1–4,6 | Boundary encounters, finite reaction probability and escape have different statistics. A raw encounter count depends on discretization. |
| 16 | `hennig_1991_echoes_part1` | 2,4,6 | Coherent echo trains retain several pathways. Echo amplitude depends on pulse phase and flip history. |
| 17 | `hennig_1991_echoes_part2` | 1–3,6 | Rewinding, periodicity and spoiling govern which pathways interfere. Verify the actual gradient moments. |
| 18 | `huang_2022_cdmd_dataset` | 1–4 | Real and magnitude CDMD reconstructions expose a high-b floor. Repeated baseline images also document motion. |
| 19 | `jallais_2026_bayesian_exchange_restriction` | 1–2,4–8 | A broad posterior can conceal modes. Tight uncertainty screening changes the population summarized. |
| 20 | `jallais_palombo_2024_uguide` | 1–6 | Learned posterior inference makes ambiguity mapping practical under a specified simulator and prior. |
| 21 | `jelescu_2022_nexi` | 1–6 | Rat multi-time data expose failure of static fits. Plateau assumptions and floor treatment move exchange estimates. |
| 22 | `jelescu_budde_2017_wm_model_validation` | 2–4,7–10 | Branch choice, fixation and differing water visibility limit direct comparison with histology. |
| 23 | `jiang_2024_multite_impulsed` | 1–6 | Apparent fractions varied with TE in two rodent tumor types. No significant diameter shift was detected across the five models. |
| 24 | `kiselev_li_2026_fexi_neurons` | 1–8,10 | Closed neuronal arbors recover under FEXI. Fits depend on the plateau and time window. A permeable example even reverses the expected ordering. |
| 25 | `latour_1993_time_dependent_diffusion_sv` | 1–6 | Known bead sizes test area recovery. The porosity factor and pulse correction depend on the sampled domain. |
| 26 | `lee_hargreaves_2022_dw_fse_phase` | 1–6,8 | Eddy currents can disturb static samples. Quadratic phase cycling and joint reconstruction address a specified acquisition problem. |
| 27 | `mezzano_2026_cdmd_gm_benchmark` | 1–7,9–10 | Held-out timing challenges SANDI. Exchange estimates depend on reconstruction and fitting. The solver explanation remains untested. |
| 28 | `mitra_1992_prl_diffusion_propagator` | 1–3,6 | The short-time coefficient concerns accessible pore volume. Boundary relaxation and transmission have different conservation laws. |
| 29 | `mitra_1993_prb_short_time_diffusion` | 1–7 | Curvature and finite relaxivity enter beyond the leading term. Perfect absorption changes even the leading slope. |
| 30 | `mitra_halperin_1995_finite_pulse_com` | 1–5 | Finite pulses average trajectories. Return-probability changes depend on convexity and connectivity. |
| 31 | `mitra_sen_1992_prb_pore_surface_relaxation` | 2–3,5–6 | Relaxing walls alter surviving-path statistics. Size dispersion can reverse quartic curvature even without exchange. |
| 32 | `novikov_2019_microstructure_theory` | 3–5,8–12 | Short- and long-time limits, branch degeneracy and fourth-order tensor information define distinct experiments. |
| 33 | `olesen_2022_smex` | 1–4,7 | Finite-pulse fits on fixed rat tissue permit competing soma and extracellular assignments. MR radius weights the distribution. |
| 34 | `oliveira_2026_nexi_mc_validation` | 2–6 | The published simulation uses balanced two-way ground truth. Permeable somas and noise bias the recovered time. |
| 35 | `palombo_2020_sandi` | 1–5 | Short-time soma sensitivity is credible in specified cell domains. The smallest connected cells challenge the approximation. |
| 36 | `poot_2009_optimal_design_dki` | 1–5,7 | A design optimized for mean kurtosis need not minimize radial-kurtosis uncertainty. Validate on held-out tissues. |
| 37 | `quinn_2023_sloppy_information_geometry` | 1–5 | Smooth prediction families can have very thin directions. Check distinguishability in signal space. |
| 38 | `schlegel_2026_madi_rat_glioma` | 2–7 | Rat glioma yields regional contrasts. Density calibration, direction dependence and aggregation constrain interpretation. |
| 39 | `sethna_2024_sloppy_models_info_geometry` | 2–5 | A fit may extend continuously toward a simpler boundary model. Check predictions there before interpreting parameters. |
| 40 | `simsek_2026_spines_sde` | 1–6,8 | Spine–shaft motion supplies a physical alternative to membrane transfer and also changes membrane area. |
| 41 | `springer_2023_madi_part1` | 1–5 | A stochastic cell ensemble links geometry to hopping. A visually matching decay supplies limited inverse evidence. |
| 42 | `springer_2023_madi_part2` | 1,3,6–9 | Discrete support and noisy rematching shift recovered medians. Regional medians cannot be multiplied as voxel values. |
| 43 | `uhl_2024_nexi_300mtm` | 1–6 | An apparent dot fraction tracks the noise floor. Noise calibration substantially changes cortical exchange time. |
| 44 | `uhl_2025_reduced_nexi_c2` | 1–8 | A reduced protocol preserves much of a longer protocol’s behavior. Different summary operators still give different times. |
| 45 | `weigel_2015_extended_phase_graphs` | 2,6–7 | Stored longitudinal gratings can retain diffusion weighting. Interference depends on initial phase. |
| 46 | `westin_nilsson_2016_qti` | 1–5 | Tensor-valued encoding restores covariance rank within the Gaussian-domain model. Several mechanisms can yield similar group effects. |
| 47 | `williamson_2023_active_water_exchange` | 1,4–8 | Inhibition, energetic stress and tonicity change a bulk spinal-cord exchange contrast on different time courses. |
| 48 | `williamson_2025_passive_bilayer_exchange` | 1,3–5,8 | Osmotic rescue during sustained inhibition and temperature dependence challenge a direct active-flux explanation. |
| 49 | `zhou_1993_fse_ringing_blurring` | 1–3,5 | Removing phase-encode ringing, restoring resolution and preserving noise performance are separate goals. |
