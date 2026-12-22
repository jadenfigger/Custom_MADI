# How much membrane crossing does an echo require?

**Custom_MADI · Scientific briefing for the PI · 17 December 2026**

## 1. The decision

**I would make the next scientific target a defensible lower bound on water crossing a specified membrane.** A useful experiment would say how much transfer is necessary even after allowing water to move between very different environments on the same side. The present human data do not supply that bound.

Three ideal diffusion echoes give a sharp test for excluding a sealed system if we know how well the filter distinguishes inside from outside. A second approach uses a finite relaxation readout to bound turnover even while water crosses during the readout. Both results are conditional mathematical deductions.

**I recommend a feasibility calculation for one red-cell preparation before scanner or simulation work.** The deciding quantity is how much relaxation can change along paths that never cross. If we cannot bound that independently, stop the membrane claim there. The existing Hold stands.

## 2. What the project has already separated

### A result about people that stands on its own

The MGH Connectome Diffusion Microstructure Dataset (CDMD) lets us apply two versions of the same analysis to the same people. In each voxel the fitter compares direction-averaged signals with a library of simulated cells. It averages the library’s outward-rate labels using the likelihood and prior. Each person’s score is the cortical median. The short and long arms each use three diffusion weightings, at pulse separations of 19 and 49 ms respectively. Both the weightings and the numbers of directions differ.

Of the 91 pairs among 14 first visits, **76 changed order between arms**. In the seven people scanned twice, just **one of 21** pairs changed order across visits within each arm. Comparing opposite arms across visits reversed **20 of 21** in either direction. Those pairs share people. This is a descriptive failure of interchangeability in this cohort. Neither arm establishes whose membranes passed more water.

Adding 0.001 of baseline to the highest-weighted shell raised the short-arm score and lowered the long-arm score in all 14 first visits. Much of the response came from redistributing weight across geometries. Yet the count stayed at 76. When the audit forced shared weights across packing ranges, the remaining reversals ranged from 0 to 79 under the prespecified choices. **The audit retained the local geometry-mediated response and retracted the claim that shifts in weight between packing ranges robustly explain the inversion.** Geometry remains a plausible contributor. No eligible processing change passed the combined controls. The magnitude-data variant had invalid outputs and remains exploratory.

Why not optimize the estimator until the arms agree? In an exploratory artificial cohort with a constant rate label and varying cell size, giving the estimator the true geometry moved the correlation between rankings from −0.61 to +0.92. The spread of the spurious scores grew in both arms. In a separate exploratory size test, prediction errors on unused shells rarely flagged false gaps when both arms agreed. These are examples inside the simulation library, with no claim about the cause in people.

### A limit even before tissue enters the problem

An internal, non-confirmatory simulation screen used the same library to generate and fit signals. The task was to distinguish a 60 to 70 s⁻¹ label change from the reverse, with at most 5% false calls in each unchanged-rate group. Groups separated unchanged, increased and decreased packing. The score was the worst group’s correct fraction on real steps, counting refusals as misses.

At equal numbers of images, six shells missed the required gain over strong three-shell alternatives. Each shell samples one combination of weighting and timing. A later calculation even allowed the rule to know the simulated case distributions. With thermal noise reduced as if averaging 64 independent samples, the largest simultaneous upper limit across 37 original design labels was **0.659**, short of 0.80. That undercuts optimism about recovering the shortfall with a better estimator. The limit applies only to those distributions. The later benchmark and repeat checked costs and numerics.

### A physical ambiguity that would survive perfect estimation

Let $p$ be the fraction of water inside a specified boundary and $k$ the gross outward passages per second spent inside. At stationarity mean inward and outward counts balance. With uniform water concentration and diffusional permeability $P$, $k=P\,\mathcal A/V_i$ for area $\mathcal A$ and internal water volume $V_i$. The library label uses a cell average of area-to-volume ratios, which differs from dividing total area by total water volume. Even in a uniform sphere control the nominal formula and counted turnover differed, so weighting is only one issue.

Counting every exit also differs from tracking molecules that have never left. In an exploratory lattice example, a pure sample and a mixture both had about 30 exits per intracellular second. Among molecules still awaiting their first exit at 19 ms, the subsequent average escape rates to 49 ms were about **29.5 and 15.8 s⁻¹**. The faster component had already lost many of its molecules. A diffusion echo also includes returns and molecules that started outside.

Mobility can change inside a sealed cell. The connected-cell simulations suggest that a fit can badly miss even total volume, although junction results failed a time-step check. A cleaner test used reflecting bent tubes. Filters emphasized different segments. Testing all filter pairs together rejected a single separable exponential response in **73.9%** of noise draws on average, versus **1.7%** for the separate-curve procedure. The tests had different false-alarm rates and used ideal instantaneous filters. Zero membrane transport is compatible with rich recovery.

That leaves a precise question. **How much must we know about the contrast between inside and outside before a change in an echo requires any crossing at all?**

## 3. A sharp test for an imperfect label

*Original derivation.* A filter leaves a real pattern $F$ on the water. Use its matched readout, remove the mean and scale to unit variance. Assume stationary reversible Markov motion with uniform relaxation corrected. The operator $T_t$ averages over subsequent motion for time $t$ given the current state. Reversibility makes it self-adjoint in the equilibrium water average $\langle\cdot,\cdot\rangle$. The normalized echo is $C(t)=\langle F,T_tF\rangle$.

Let $B$ be one inside and zero outside, $q=1-p$, and $U=(B-p)/\sqrt{pq}$. The missing calibration is

$$
\eta^2=\langle F,U\rangle^2
=pq\big(E[F\mid B=1]-E[F\mid B=0]\big)^2 .
$$

This is the fraction of filter variance explained by which side the water occupies. It concerns the pattern **after** preparation. A known packing fraction alone cannot give it.

Measure $C(0)=1$, $r=C(t)$ and $s=C(2t)$. Under the assumptions, $r^2\le s\le r\le1$. If the boundary is sealed, $T_tU=U$. Reversibility gives $\|T_tF\|^2=s$. Thus $U$ is perpendicular to $F-T_tF$, the part that changed. In particular $\langle F,F-T_tF\rangle=1-r$ and $\|F-T_tF\|^2=1-2r+s$. Projecting $F$ off that one direction leaves at most

$$
\boxed{\quad\eta^2\ \le\ w_* = 1-\frac{(1-r)^2}{1-2r+s}
=\frac{s-r^2}{1-2r+s}\quad} \qquad (r<1).
$$

**If a trustworthy lower limit on $\eta^2$ exceeds $w_*$, sealed motion cannot explain the echoes.** Here $T_t=T_{t/2}^2$ is a positive contraction, which gives the moment inequalities above. A flat response gives no test. A near-flat one requires joint uncertainty limits because the denominator is small.

The threshold is sharp for these moments with unrestricted real filters ($r^2\le s<r<1$). Set $z=(r-s)/(1-r)$. Give a sealed sample a fixed inside/outside contrast of weight $w_*$ and an independent internal fluctuation of weight $1-w_*$ whose correlation at $t$ is $z$. A symmetric binary fluctuation switching at one-way rate $-\log z/(2t)$ does this. The resulting correlations are $w_*+(1-w_*)z$ and $w_*+(1-w_*)z^2$, exactly $r,s$. The zero-$z$ endpoint is a fast limit. Smaller overlaps can put the remaining static weight into other conserved differences. This construction proves compatibility in a broad stochastic class, without claiming every pattern is attainable by a gradient waveform.

**A worked example.** Take $r=0.60$, $s=0.40$, $t=20$ ms and $p=1/2$. Then $w_*=0.20$ and $z=0.50$. Imagine two independent signs, one fixed and one switching, weighted in $F$ by $\sqrt{0.2}$ and $\sqrt{0.8}$. If the fixed sign labels the membrane side, turnover is zero. If the switching sign labels it, turnover is 17.3 s⁻¹. **Every observation of this filter’s history is identical.** The boundary assignment changes. With independent evidence that more than 20% of variance distinguishes sides, the first explanation fails.

Even a perfect label need not give an upper limit. In this example, mix symmetric two-state systems with perfect side labels and equal inside and outside fractions. Use correlation factors $x$ and $y=r+(s-r^2)/(r-x)$ at $t$, giving the fast one weight $(y-r)/(y-x)$. As $x$ tends to zero, that weight tends to 0.10 while its outward rate $-\log(x)/(2t)$ diverges. Both observed moments stay exact. An upper limit would need more physics, such as a bound on the fastest admissible process.

**A quantitative corollary.** With an independent lower limit $\eta_0$ on $|\langle F,U\rangle|$, orient the sign of $F$ toward $U$. The residual $T_tF-rF$ is perpendicular to $F$ and has length $\sqrt{s-r^2}$. Hence

$$
\langle U,(I-T_t)F\rangle\ge b
=\eta_0(1-r)-\sqrt{(1-\eta_0^2)(s-r^2)} .
$$

Writing $I$ for the identity, Cauchy–Schwarz for the positive operator $I-T_t$ gives $1-\langle U,T_tU\rangle\ge [b]_+^2/(1-r)$, where $[b]_+=\max(b,0)$. The left side times $pq$ equals $p-E[B(0)B(t)]$, the probability of starting inside and ending outside. This probability cannot exceed the expected outward count $pkt$. Thus $k\ge q[b]_+^2/(t(1-r))$. At $\eta_0=0.8$ the example requires at least 2.5 s⁻¹. That still leaves a wide range of possible rates.

Finite preparation is allowed if the detector implements the adjoint, meaning it reads the same pattern in the equilibrium inner product. For an earliest delay $a>0$, use $a,a+t,a+2t$ and normalize by the centered echo at $a$. The effective pattern is then $T_{a/2}F$ before rescaling. Its overlap needs its own justification. Magnitude signals, unmatched blocks and spatially variable relaxation can invalidate the calculation.

## 4. A detector that can put a number on the minimum crossing rate

The obstacle in §3 is obtaining the side contrast without assuming the answer. There is a second route. **Allow the first filter to respond to anything. Require the final detector to have a bounded response to motion that stays on one side.** This changes the experiment worth designing.

Consider a signed echo with a fixed preparation, variable storage gap and fixed transverse relaxation readout. The preparation gives each trajectory a real weight $A$ in a range of width $W$. For a cosine of accumulated phase, $W=2$ is safe. Regional means cannot set that range. During the final block of length $u$, let $R$ be the local transverse relaxation rate, between $R_{\min}$ and $R_{\max}$, and $\Delta R=R_{\max}-R_{\min}>0$. Times in the equations are in seconds.

$$
\underbrace{A}_{\text{fixed preparation}}\quad
\underbrace{\longrightarrow}_{\text{gap }s}\quad
Z_s=\exp\!\left(-\int_s^{s+u}R_v\,dv\right),
\qquad Y(s)=E[A Z_s].
$$

Use the same absolute signal normalization at both gaps. This model assumes stationary water paths, passive encoding, a selected linear signal pathway, and storage with no residual weighting that changes with the gap. A known common longitudinal decay may be removed. Differential longitudinal relaxation, recovered magnetization, pulse imperfections and residual phase need independent error bounds. The exponential readout assumes local additive relaxation along a trajectory. An apparent multi-exponential fit to a bulk sample does not establish this law.

### Slide the readout along the same water path

Compare gaps $a$ and $a+h$. Sliding the window removes relaxation at its front and adds it at the back. At almost every start time,

$$
Z'_s=Z_s(R_s-R_{s+u}).
$$

Stationarity gives $E[Z'_s]=0$. Subtract the midpoint of the range of $A$ in $Y'(s)=E[A Z'_s]$. The absolute slope is at most $(W/2)e^{-uR_{\min}}E|R_s-R_{s+u}|$.

Split the paths by whether the window contains a crossing. Write $N$ for the number of passages in either direction and define

$$
H(u)=E\!\left[|R_s-R_{s+u}|\,\mathbf 1_{\{N=0\}}\right].
$$

This is the mean absolute endpoint difference contributed by paths that stay on one side during the window, in s⁻¹. On other paths the difference is at most $\Delta R$. The probability of any crossing is at most the expected count $2pku$, since each direction contributes $pk$ per second of total water time. Count actual transfers under a finite crossing convention, excluding wall contacts. Integrating over the gap change gives

$$
|Y(a+h)-Y(a)|\le
\frac{Wh}{2}e^{-uR_{\min}}\big[H(u)+2pku\,\Delta R\big].
$$

Let $D$ be the measured absolute echo difference and $\epsilon$ a bound on the error of that **difference**, including technical effects. With $H\le H_{\max}$ and $[x]_+=\max(x,0)$,

$$
\boxed{\displaystyle
 k \ge
 \frac{\left[\,2 e^{uR_{\min}}[D-\epsilon]_+/(Wh)-H_{\max}\,\right]_+}
 {2p u\,\Delta R}.}
$$

The numerator has units s⁻¹ and the denominator is dimensionless. Minimize over the joint uncertainty in all inputs. A positive result requires transfer under the stated assumptions. A zero result leaves transfer unresolved. Comparing two lower bounds cannot rank two samples.

**Why the bound is useful.** No exponential residence law, well-mixed cell interior, reversibility or short readout was used. Crossings during readout are included. A sealed dendrite can redistribute a diffusion label as much as it likes. If relaxation is constant on each side, the final block cannot see that redistribution. Conversely, put two relaxation environments inside a sealed cell and the exact same mobility signal can acquire a delay dependence. Dropping $H$ would turn that into a false membrane claim.

There is a way to constrain $H$ without tracking paths. Assign a constant reference rate $R_c$ to each region that cannot be left without crossing. On a noncrossing path both endpoints have the same reference. By the triangle inequality and stationarity,

$$
H(u)\le 2E_{\rm water}|R-R_c|.
$$

Different cells may have different means. Variation *within* a connected region, including the exterior, consumes the error allowance. A whole-sample relaxation time cannot certify that variation.

## 5. Does diffusion add anything here?

A serious competitor is to use relaxation for both blocks. In the project’s slit-versus-wall simulation, most of the gain from adding two waveforms was already available by repeating the first. The sealed controls left specificity unresolved. That experience makes a strong simple comparator essential here. If relaxation alone works better at equal cost, drop diffusion from this particular test. The advantage of diffusion could be that a strong first filter amplifies a weak readout. Its disadvantage is the larger possible range $W$ charged by the bound.

Thelwall and colleagues studied resealed red-cell membranes called ghosts. At nominal 33% packing, channel blockade lengthened the inferred residence time from 20.5 to 44.9 ms by tracking the slow signal fraction and from 10 to 25 ms by fitting a two-compartment model. The paper omitted the blocked time course, the independent comparison used other samples, and echo time changed with diffusion time. In Latour’s packed cells, the authors flagged a permeability overestimate when extracellular volume was assumed zero. Neither study supplies the within-region calibration.

### A calculation at the scale of the published relaxation times

Thelwall estimated an intracellular transverse relaxation time of about 220 ms and measured 790 ms in cell-free buffer. **For illustration only**, treat those as two spatially constant values in a suspension. Assume equal water fractions, symmetric switching at $k=20$ s⁻¹, gaps of zero and 20 ms, and a 10 ms final block. Use either a first diffusion filter with conditional means 0.8 and 0.2 and $W=2$, or an identical relaxation block with $W=|e^{-uR_i}-e^{-uR_e}|$. These are hypothetical signals. Neither preparation nor the precision is established for this apparatus.

| Assumed interior and exterior rates, s⁻¹ | First block | Echo change, fraction of baseline | Minimum $k$ with exact echoes | Minimum $k$ allowing 0.001 error |
|---|---|---:|---:|---:|
| 4.55 and 1.27 | Relaxation | 0.000095 | 9.20 | 0 |
| 4.55 and 1.27 | Diffusion | 0.002169 | 3.35 | 1.80 |
| 10 and 30 | Relaxation | 0.002516 | 8.48 | 5.11 |
| 10 and 30 | Diffusion | 0.011166 | 3.09 | 2.81 |

The last two columns are approximate lower bounds in s⁻¹. The stronger contrast is hypothetical. All rows assume $H=0$. The error allowance is illustrative.

Relaxation gives the tighter limit in both exact calculations. With an error allowance, diffusion wins at weak contrast and relaxation wins at stronger contrast. In the weak-contrast example even choosing the duration that maximizes the two-relaxation echo difference only gets it to **0.000546** at about 68 ms. The diffusion preparation has a genuine opportunity here. But with the 10 ms readout and the stated error, a lower bound of even **1 s⁻¹** needs $H$ below about **0.0264 s⁻¹**. The simple static sufficient condition would demand mean absolute within-region variation below about 0.0132 s⁻¹. Failure of that sufficient condition still allows a tighter bound based on how little of the variation a walker samples.

**I would defer sequence development.** A 0.5% uncorrected drift on an echo of 0.48 of baseline shifts it by 0.0024, exceeding the weak-contrast diffusion effect.

### Calculation details

In the symmetric example the two conditional mean readout weights are the entries of

$$
v=\exp\!\left[u\left(\begin{pmatrix}-k&k\\ k&-k\end{pmatrix}
-\operatorname{diag}(R_i,R_e)\right)\right]\mathbf 1 .
$$

Write $m=k+(R_i+R_e)/2$ and $\omega=\sqrt{k^2+(R_i-R_e)^2/4}$. The difference $d=|v_i-v_e|=|R_i-R_e|e^{-mu}\sinh(\omega u)/\omega$ includes exchange during readout. Time reversal gives the same conditional means for a preceding identical block. The echo change is $d\,d_{\rm first}(1-e^{-2kh})/4$, with $d_{\rm first}=d$ or 0.6. Maximizing $d$ gives $u=\operatorname{atanh}(\omega/m)/\omega$. The table uses the full path range for $W$ and the unrounded rates. A nonzero first gap multiplies each change by $e^{-2ka}$ in this example.

### Can retiming alone rescue a quantitative claim?

For the diffusion example, **no choice of either duration can make this bound reach half the true rate**. Since $d\le W_Z=|e^{-uR_i}-e^{-uR_e}|\le u\Delta R e^{-uR_{\min}}$ and $1-e^{-2kh}\le2kh$, even with zero error the certified fraction is at most $d_{\rm first}/W=0.30$. A higher-contrast preparation or a justified tighter range would change that conclusion. This limit belongs to this bound and example.

Two relaxation blocks escape that ceiling. But they need very high precision. Put $L=u\Delta R e^{-uR_{\min}}$ and $x=2kh$. To certify half the true rate requires

$$
\epsilon\le d^2(1-e^{-x})/4-W_Z Lx/8 .
$$

The right side peaks over gaps at $x=\max(0,\log(2d^2/(W_Z L)))$. One-dimensional numerical maximization over $u$ gives allowances of about **0.0000064** and **0.000139** at readout durations of 8.34 and 6.55 ms respectively, even before within-region variation. This favors testing for any required crossing first.

## 6. What I would do next

**First, try to break the bound on paper in a suspension of red-cell ghosts.** The searches found valuable interventions but no ready same-preparation calibration. In one comparison with optical microscopy, both methods found faster exchange in cells expressing a water channel, with different absolute times. Combining diffusion and relaxation is established. Our proposed contribution is to quantify how much transport is necessary when relaxation only partly distinguishes sides.

I recommend a short calculation with two outputs.

1. **An independent error budget for one specified signal pathway.** Start with longitudinal storage, subtraction of recovered magnetization and a refocused transverse readout. Derive which terms survive subtraction in $Y$. Work out bounds on $\epsilon$, $W$, $p$, the relaxation range and $H$ that could be established without using the delay difference under test. Include an exterior with spatially variable relaxation, and a sealed interior with two environments. Show that neither yields a positive lower bound when its true nuisance range is admitted. If differential storage relaxation or the readout violates the product model, derive the correction or stop.
2. **A comparison at equal measurement time.** Charge reference echoes and repeat precision to both preparations. For each, solve for the largest admissible technical error and within-region variation that still exclude zero. As a proposed minimum for further quantitative work, require a bound of at least 1 s⁻¹ in the 20 s⁻¹ example after independent allowances and a zero bound on the sealed controls. This deliberately modest threshold tests feasibility. It cannot establish useful ranking. Include a low-contrast case, a stronger contrast and a sham at changed packing. A fitted lifetime from those echoes cannot set the input rate.

A concrete difficulty is already visible. In ideal free transverse decay $S(u)=E[\exp(-\int_0^u R_v\,dv)]$, stationarity and mean-square continuity give $S''(0)=E[R^2]$ by expansion. Subtracting the weighted squared side means would give average within-side variance if those means were independently known. For the weak example, using twice the root mean square deviation from the side means as the bound on $H$ would require resolving a variance below $0.000175$ against a second moment near $11.13$, both in s⁻², just to certify 1 s⁻¹. **I would discard bulk curvature subtraction as the default calibration.** First look for independently bounded uniformity within each solution, including surface effects, or a direct limit on variation along noncrossing paths. If none exists, document the required precision and stop.

| Outcome of that calculation | What changes |
|---|---|
| Diffusion clears the hurdle and relaxation alone fails at equal cost | Seek a separate decision on a controlled bench test with an independent turnover reference and a packing control. |
| Relaxation alone does as well or better | Use the simpler measurement as the physical reference candidate. Require diffusion to predict something additional before funding it. |
| A correctly bounded sealed example appears to require crossing | The derivation or its signal mapping has failed. Resolve the counterexample before proceeding. |
| Only a smaller positive limit survives, or the result depends on unmeasurable uniformity | Narrow the claim to detection if that is valuable, otherwise stop. More fits to the same echoes cannot supply the missing constraint. |

The 9.4 T system makes a later test conceivable. Timing, phase cycling, precision, samples and permissions remain open. I would make no recommendation for the anticipated 3 T pulsed-gradient spin echo acquisition.

### The strongest alternative is to predict recovery in fixed spinal cords

The public Williamson diffusion exchange spectroscopy experiment crosses a preparation with a detector at several storage delays. It can test a useful claim about **whether the measured patterns evolve as a closed two-state system**. One literature synthesis conflated reversibility with low rank. Reversibility gives nonnegative spectral weights for matched autocorrelations. It places no limit of two on the number of visible modes. And fixed finite encoding blocks can be absorbed into preparation and detection maps, as the post-campaign notes correctly observed.

Here is a stronger test than fitting a plane through the delay grids. For a fixed, nonsingular two-by-two block of signed echoes with two visible, distinct real modes, write

$$
Y(t)=g_t D\,\operatorname{diag}(e^{-\lambda_1t},e^{-\lambda_2t})P .
$$

$P$ and $D$ are fixed invertible maps and $g_t$ is an arbitrary positive gain for a whole grid. For $a<b<c$ and $\theta=(b-a)/(c-a)$, the middle grid must satisfy

$$
Y(b)\ \propto\ Y(a)\,[Y(a)^{-1}Y(c)]^\theta .
$$

The product in brackets is a change of basis of a positive diagonal matrix times the gain ratio. Raising its eigenvalues to $\theta$ proves the prediction up to one scalar. This is a use of established generalized eigenvalue methods. It needs neither equal spacing nor reciprocal filters.

With both signs equally likely, the two-sign example in §3 has a response matrix with diagonal entries $1$ and $C(t)$ in the constant and centered filter basis. It stays in a plane forever. The endpoint prediction for the middle correlation is $\sqrt{0.40}=0.632$, whereas the true value is 0.600. It fails closure even though **the membrane could be sealed or conducting**.

The full grids were acquired at 0.2, 4, 20 and 160 ms. No three are equally spaced as required in §3. The delay order is undocumented, the bath adds a relaxation process, and weak second modes make inversion unstable. A later test should fit noisy endpoints jointly, withhold an interior grid, allow only its common scale and decline interpretation if drift or poor conditioning can explain the error. I would prioritize this if predicting omitted echoes were the goal. Even success leaves the boundary assignment open.

## 7. Evidence and scope

Sections 3–5 and the middle-grid prediction are my mathematical analysis. The examples are calculations, not observed scanner performance or new study results. The literature supplies precedents for the ingredients. I make no priority claim for the mathematics.

- **Human result.** [CDMD design](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md#L36-L40), also lines 93–100, 112–119 and 242–249. Recounting signs of all pair differences from the [full-mask medians](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageA_output.txt#L53-L88) gives the within- and cross-visit counts. Perturbation signs and geometry checks are at lines 164–245 and 265–266. [Stage B](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L711) lines 711, 795–807 and 857–860, [independent checks](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt#L185-L208) and [accepted decision](../research_decision_record.md#L382-L400). The independent regional draws and the study draws differ slightly. Both fail the geometry control.
- **Resolution.** [Original screen](../analysis/reconciliation/phase1_dictionary_screen/prereg.md#L20-L30), lines 55–59 and [branch results](../analysis/reconciliation/phase1_dictionary_screen/results/report/branches.json#L8-L18). [Post hoc calculation](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md#L41-L64), [implementation](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N.py#L84-L92) and [output](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N_output.txt#L4-L40). The maximum of the last column over lines 4–40 is 0.658586, rounded upward. The simultaneous 95% protection concerns the numerical sampling. [First benchmark](../analysis/2026-12-14_refusal_block1/verify_block1_output.txt#L161) and [repeat](../analysis/2026-12-14_refusal_block1_repeat/verify_block1_repeat_output.txt#L205).
- **Exploratory only, Class 2.** [Constant-label artificial cohort](../analysis/sandbox/2026-12-16_cohort-inversion/out/p2_stdout.txt#L6), [size-control warning counts](../analysis/sandbox/2026-12-16_residual-rank/out/a12_R25_s0.06.json#L331-L364) and [first-exit output](../analysis/sandbox/2026-12-16_window-crossing/out/p1_stdout.txt#L9-L13). The two interval rates are $\log(S_{19}/S_{49})/0.030$ for survival fractions in rows 10 and 12. These examples cannot explain the human inversion by themselves.
- **Geometry and labels.** [MADI I supplement](../docs/papers/extracted/springer_2023_madi_part1.txt#L1391-L1393), [implementation](../docs/deviations_from_paper.md#L74-L85), [lattice counts and labels](../analysis/connected_cell_validation/stage2/out/tables/lattice.csv#L1-L5), [connected-cell comparison](../analysis/independent_review_2026_12_06/connected_results/rescore.csv#L10) and [failed convergence gate](../analysis/connected_cell_validation/stage2/out/gates_production.json#L1661-L1684). The [sealed-tube generator](../analysis/astra_campaign/A_shared_clock/prereg.md#L20-L30) and [case table](../analysis/astra_campaign/A_shared_clock/derived/per_case.csv#L2-L37) give equal-weight means 0.73892 and 0.01742 at noise standard deviation 0.004. See the [verdict](../analysis/astra_campaign/A_shared_clock/reports/verdict.json#L3-L8) and [relaxation controls](../analysis/astra_campaign/A_shared_clock/derived/secondary.csv#L182-L195). For the [slit study](../analysis/astra_campaign/C_neck_wall/reports/review01/decision.json#L1-L49), compare the three mean errors at lines 14–21 and the sealed intervals at lines 41–49 and 102–109.
- **Closest theory.** [Dhar et al.](https://arxiv.org/abs/2007.04562) discuss the conserved projection bound on long-time correlations. The three-echo test uses finite-time change and constructs an attaining sealed example. [Kiselev and Li](../docs/papers/extracted/kiselev_li_2026_fexi_neurons.txt#L73-L91) and [Cai, Williamson and Basser](https://pmc.ncbi.nlm.nih.gov/articles/PMC13387582/) give sealed spatial mechanisms. [Williamson et al.](../docs/papers/extracted/williamson_2025_multisite_passive_exchange.txt#L35-L40) separate mixing modes from microscopic rates.
- **Physical comparisons.** [Thelwall et al.](../docs/papers/uploads/thelwall_2002_erythrocyte_ghosts.pdf), pp. 651–654, especially p. 652 for relaxation, Fig. 4 and Table 1 for times and accepted fits, Fig. 5 for the displayed blockade comparison. [Latour et al.](../docs/papers/uploads/latour_1994_packed_erythrocytes_dt.pdf), pp. 1230–1232, Table 1 and discussion of sample C. [Obata et al.](../docs/papers/extracted/obata_2018_dwi_cars_aqp4.txt#L34-L62), especially the time convention and discrepancy discussion. The [first search](../docs/research_campaigns/exchange_identifiability_2026-12/physical_validation_search/RESEARCH_RECOMMENDATION.md#L11-L16), [second pass](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/RESEARCH_SYNTHESIS.md#L7-L40) [neural alternatives](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/2026-12-16_neon_literature_search/agent-2/research_synthesis.md#L13-L30) and [previous briefing](2026-12-16_PI_BRIEFING.md#L110-L125) are assessments. See also the [spine simulations](../docs/papers/extracted/chakwizira_2026_spines_dde_fwf.txt#L55-L69). [Eriksson et al.](../docs/papers/extracted/eriksson_2017_yeast_exchange_t2.txt#L16) combined diffusion and relaxation in yeast, with assumptions at line 126. [Dortch et al.](https://pubmed.ncbi.nlm.nih.gov/19894951/) developed relaxation-based exchange methods.
- **Cord alternative.** [Williamson et al.](https://doi.org/10.7554/eLife.51101), Fig. 3, NMR methods and Appendix 7. [File inspection](../analysis/2026-12-16_williamson_dexsy_feasibility/inspection_output.txt#L47-L75), [feasibility assessment](../analysis/2026-12-16_williamson_dexsy_feasibility/FEASIBILITY_REPORT.md#L114-L155), also lines 239–246. Compare the [reversibility argument](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/NEW_EVIDENCE.md#L261-L276) with the [finite-block correction](../analysis/astra_campaign/reports/post_campaign_ideas.md#L191-L203) and [Blossier et al.](https://arxiv.org/pdf/0902.1265), §2. No measured cord recovery was analyzed here.

## 8. Decisions for review

- [ ] Keep the cortical ranking result as a finding about the two analyses. Reserve biological ordering for evidence that can distinguish the boundary assignments.
- [ ] Make a lower limit on one-way turnover across a named membrane the next physical objective. Choose omitted-echo prediction instead if signal description is the higher priority.
- [ ] Commission only the paper calculation in §6, with the proposed 1 s⁻¹ feasibility threshold or a minimum you consider useful. Return for review even if it succeeds.

Until a separate ruling, no study is reopened and no acquisition, participant analysis, simulation campaign or decision-record change follows.
