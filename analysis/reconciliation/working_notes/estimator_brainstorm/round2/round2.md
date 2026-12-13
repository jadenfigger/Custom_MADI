# How much geometry change can an exchange comparison tolerate?

**I would fund a controlled paired experiment that measures how much composition can move.** For a heterogeneous specimen, a very useful result would be an independently verified limit on motion, partial volume, packing and baseline drift under the intervention. If we cannot establish such limits, I would fund a resolution study and withhold the general exchange ranking. For people with different anatomy the paired assumption is particularly hard to defend.

The [first investigation](../brainstorm.md) found a four-shell ambiguity, then a different nine-shell ambiguity. I expected a sufficiently different pulse sequence to separate those examples. This time I let the rival anticipate **every** pulse pair in the existing dense library.

**The most consequential new result.** There is one example in which shifting 5% of baseline signal between environments can mimic a uniform 60 → 70 s⁻¹ step well enough to defeat *any allocation* of 192 measurements over 22,364 simulated settings. Even an observer told the two explanations can achieve at most **55.3%** correct increases at that null's 5% call limit. A separate example needs only two environments per sample. Conversely, for tightly controlled geometry changes, a single b=500 shell came surprisingly close to being all we needed. The amount and kind of geometry change matter more than my choice of optimizer.

This is **conditional on the bank and observation law**. The first result is an existence proof for unresolved mixtures, not a bound on average human performance. The second is an exploratory calculation, not a proposed human protocol. The same symbol $k$ below always denotes the MADI Eq. 5 outward label. A uniform step means each environment has the sample's label. It does not imply a uniform permeability change or identify the two-way exchange time.

![A worst-case mixture bound and an off-grid calibration comparison](tradeoffs.png)

## 1. A stronger counterexample, and why acquisition cannot simply route around it

### The small version you can check by hand

**New calculation.** Each specimen is observed as one vector of normalized shell means. Environments contribute in proportion to their b0 signals without exchange *between* environments during the encoding. Exchange within each follows the bank. No relaxation-driven change of weights across sequences is modeled.

| Environment ID | Nominal volume in pL | Packing | Initial and true step mix U | Constant-rate rival mix V |
|---|---:|---:|---:|---:|
| 177 | 2.869 | .770 | 85% | 85% |
| 236 | 1.117 | .897 | 15% | 0 |
| 227 | .816 | .587 | 0 | 15% |

Start at U with label 60. Faster exits can make the more restricted water lose signal. Replacing part of the tightly packed component with a looser environment also reduces the signal here. At 19 ms / 1500 the first sample measures .1430. The second measures .1301 for U at 70 and .1308 for V at 60. All pass the noiseless ADC threshold. The relevant discrepancy is the **small difference between the two proposed second samples**, not the large drop from the first.

On nine shells at their original counts this rival has distance 1.015. Across the much wider menu below its best possible 192-measurement distance is 2.247, which limits power to 72.6%. [Weights](compact_pairmiddle0.15.csv) · [Sparse search](sparse.py) · [Recheck](audit.csv)

### The version that needs only 5% redistribution

[Full weights](compact_middle200_0.05.csv) share 95% of baseline mass. The rival takes 0.779 percentage points from node 236 and 4.221 from node 276 and moves 0.953 to node 127 and 4.047 to node 242. The average packing falls by .0224. The average log volume changes by only .0070. The 1500 signals are .1257 initially, .1150 after the step and .1151 for the equal-rate rival. The search required all three signals ≥.115. It did not use a noisy selection rule.

I measure redistribution as $\mathrm{TV}(u,v)=\|u-v\|_1/2$. This counts the smallest mass one must reassign between labeled nodes. **5% does not mean a 5% change in every cell**, or 5% of tissue by volume. A slight displacement of an entire distribution can have large TV. Conversely a small high-signal component can have substantial leverage.

**Another deduction.** If packing can change in both worlds, let the common first sample have weights $(u+v)/2$ at 60. The same proposed second samples U70 and V60 now each require only **2.5%** redistribution from the first. The distance and all bounds below are unchanged. This construction does not assume that an experimenter knows which components changed.

### Proof for all allocations

I used rectangular finite lobes in the existing source, $b=500,1000,\ldots,12000$ s/mm², $\Delta>\delta$, nominal gradient ≤300 mT/m. This leaves 22,364 columns, including many that could be impractical at a common TE. I gave them all the same performance law. Let $r_j=u^T S_{70,j}-v^T S_{60,j}$ and allocate $n_j$ directions per sample with sum 192. The first sample has the same mean in both worlds. With independent Gaussian normalized noise, 16 homogeneous effective repeats and SD .005 at 64 directions before those repeats,

$$
d^2=\sum_j\frac{n_j r_j^2}{64(.005/4)^2}
\le \frac{\max_j |r_j|^2}{s_*^2},\qquad
s_* = \frac{.005}{4\sqrt{3}} = .00072169.
$$

For this fixed pair the inequality is sharp if the entire budget can go to the single most informative setting. It even grants knowledge of that setting. A simple Gaussian likelihood-ratio test then has power $\Phi(d-1.64485)$. Any rule controlling either directional call at 5% must obey that upper bound for an increase. The necessary distance for 80% is 2.4865.

**The search** minimizes $t$ subject to $-ts_*\le r_j\le ts_*$ for every setting, unit-sum nonnegative weights, signal floors and the movement budget. For TV ≤ $\tau$, write $u=c+p,v=c+q$ with masses $1-\tau,\tau,\tau$. The residual parts may overlap. This describes the whole TV ball. I solved a linear program by adding violated columns and checking the result over all columns. A single feasible witness is enough for the upper bound, even if the optimizer missed a worse one. The dual signs give a candidate weighted signal contrast. They optimize this restricted comparison and need separate protection against other nulls.

| Allowed movement | Geometry support (pL, packing) | Best possible distance for the found rival | Upper correct increase |
|---|---|---:|---:|
| 5% | 0.4–4, .40–.90 | 1.778 | 55.3% |
| 10% | 0.4–4, .40–.90 | 1.201 | 32.9% |
| 5% | 1.1–4, .50–.90 | 4.792 | Uninformative |
| 10% | 1.1–4, .50–.90 | 1.609 | 48.6% |

The rows describe different rivals. **There is no universal 5% breakpoint.** For the first witness, at least 376 DWIs per sample would be needed even with the best column, unchanged precision scaling and known alternatives. This is a necessary count for one pair. [Movement sweep](mobility.csv) · [Solver](mobility.py)

**What if the scanner adapts?** Under an additional independent, equal-noise Gaussian observation per direction assumption, adaptive selection cannot beat this particular limit. Center each candidate observation at the midpoint of its two means and standardize it. A measurement with shift $r_j$ can be simulated from the maximum-shift observation by multiplying by $r_j/r_{max}$ and adding independent Gaussian noise to restore unit variance. The midpoint is known in the oracle problem. Do this successively for whatever setting a policy requests. Thus even the adaptive record can be generated from 192 maximal observations. Angular information, unknown direction-specific means, changing visibility or correlated noise invalidate this extension.

### Attempts to break it

- **Give the designer even more choices.** Re-reading the source directly, including touching lobes raises the first witness to 1.791. Across all 29,880 nonzero-b columns from 1,245 timing pairs, even ignoring the gradient ceiling, the maximum is 1.836, or 57.6% power. The optimum for that last check exceeds scanner limits. The simple 85/15 witness does break if arbitrarily high gradients are allowed. [Independent arithmetic](verification.txt)
- **Change the Monte Carlo realization.** The source stores 40 paired ensemble indices for eight timing pairs. I matched indices across geometries and rates, optimized a *new* 5% witness on indices 0–19 using 162 eligible settings, froze it, and checked 20–39. Maximum distance rose from 1.173 to 1.589, still below threshold. The fixed simple 85/15 example gives 2.416 and 1.871 on the two halves. No disjoint ensemble data exist here for every timing. This checks simulation noise in one model. It does not validate geometry, calibration or real noise. [Split weights](splitmiddle0.05.csv) · [Code](verify2.py)
- **Keep cell volumes effectively fixed.** I restricted paired components to local signal chords. With endpoints at most .06 apart in packing and log-volume differences ≤$2\times10^{-10}$, each endpoint can be reached from the common midpoint by at most .03 packing change. The aggregate rival has distance ≤1.383 including touching lobes. [Moves](motion0.03_same_moves.csv) · [Code](nearby.py). This conserves nearly all of the volume coordinate but permits substantial redistribution across packing nodes. The chords are exact as mixtures. Their interpretation as homogeneous intermediate geometries is unverified.
- **Supply external structural information.** In the 0.4–4 pL window, forcing equal mean packing alone gave a rival at .979, equal mean log volume alone .778 and both together 1.879. Holding both means, both second moments and their cross-moment equal raised the minimum in this restricted search to 14.52. That last calculation provides a reason to investigate structural spread. It assumes exactly known baseline-weighted moments, a fixed-composition step and a 60 null. It cannot by itself justify a direction claim. A segmentation-derived mean is a weak substitute.

**Boundary.** These are small searches within the stored model. They cannot veto measurements outside it, distinguish actual membrane transport from other motion, or certify that these worst cases are common. The result has no force against an algorithm supplied the separately resolved component signals. That prompted the next test.

## 2. Keep differences between voxels instead of averaging them away

**Prediction.** If a region contains separately measured environments, two regions with the same mean vector can have different second moments. A scalar computed before averaging could use these. I tried a quadratic because we can remove its noise bias exactly under the working law and inspect its worst error without a neural network.

For whitened per-voxel observations $Y=\mu+Z$, $Z\sim N(0,I)$, use
$$
q(Y)=a^T Y+Y^T B Y-\mathrm{tr}(B),\qquad B=B^T.
$$
Then $E q=a^T\mu+\mu^TB\mu$ and $\mathrm{Var}(q)=\|a+2B\mu\|^2+2\|B\|_F^2$. Across a region, the extra term beyond scoring the pooled mean is the contraction of $B$ with the between-voxel covariance of the noise-free means. The known noise correction cancels between equal-noise samples. It matters when noise differs. Scores in code use a factor of 20 for conditioning.

For each rate let $[l_k,h_k]$ enclose all candidate expectations. Maximize
$$
(l_{70}-h_{60})-\max_{k\in\{60,65,70\}}(h_k-l_k)
$$
subject to worst per-voxel SD ≤1. I used linear cuts on the variance norms, then rescaled and recomputed the extrema directly. At inference, subtract regional mean scores. Threshold the signed difference symmetrically. This targets a uniform regional label, not a voxel median under mixed rates. No voxel registration is needed for this idealization, but the allowed support must be known externally.

For fixed voxel means and $N$ independent voxels per region, a one-sided conservative noise margin at tail $e^{-x}$ is $2\sigma_{max}\sqrt{x/N}+2\|B\|_{op}x/N$. To see this, diagonalize the stacked quadratic form. Its moment-generating function after centering has log bounded by $t^2\mathrm{Var}/[2(1-2|t|\|B\|_{op}/N)]$, by expanding the Gaussian log determinant and bounding the linear term. The difference has variance ≤$2\sigma_{max}^2/N$. Use $x=\log 40$ for each null tail and $\log 5$ for missing the desired sign. The bound covers fixed heterogeneous arrays of allowed means, conditional on the noise law. A raw cortical voxel count cannot supply $N$.

**What worked.** Eight shells at 24 directions each, $(\delta,\Delta):b$ of (5,15) 1500/2000, (7,25) 3000/5000, (10,30) 4500, (12,36) 2000 and (15,40) 1500/5500. In 44 small-volume nodes (0.4–1 pL and packing .40–.90), no linear score had positive worst margin by this criterion. The quadratic fitted on ensemble means 0–19 separated the expectations on 20–39 by .4725 for steps versus a maximum .2579 for nulls. At the training midpoint cutoff .3524, the conservative check requires 1,664 independent measurements per region on that test bank. On the broader 0.4–4 pL bank the same method found no positive margin for these shells.

**Why I rejected it for now.** At 1,024 independent voxels, 20,000 Gaussian trials for the extremal-mean cases gave 99.8% correct and 1.2% false. These simulations probe particular cases, not necessarily the worst probability. Adding local midpoint mixtures raised false calls to 8.7%. Multiplying just the first shell's mean by 1.01 raised them to 56.3%. The original 10-ensemble fit with another ten for calibration had already failed, with 44.5% correct and 8.1% false on the last twenty. Reoptimizing over both ten-ensemble sets separately, even adding neighbors and global scaling, did not reliably fix the tails. Quadratics can exploit a slight bend in the response that calibration errors overwhelm. Reopen only with adequate independent precision, demonstrated stability to shellwise error and an external reason to exclude within-voxel mixtures. [Score design](score.py) · [Initial failure](testq.csv) · [Robustness](robust.csv)

The idea connects to [convex testing](https://arxiv.org/abs/1311.6765) and [indirect estimation of quadratic forms](https://arxiv.org/abs/1612.01508). What transfers is optimization over sets of possible observations and explicit control of a target functional. Neither paper validates these MRI assumptions. The unproven contribution would be a prediction of when resolving environments reverses the decision to abstain.

## 3. A paired experiment changes the answer

Suppose a perturbation can change exchange while moving each portion of baseline signal only to a nearby geometry. A resolved voxel need not stay fixed and an unresolved mixture is allowed, provided its contributions can be paired under the movement rule. This is a substantive experimental assumption. It is much stronger than observing a stable regional average.

**First attempt.** I allowed motion from each node along a local chord, both directions, with endpoints differing by at most .005 in realized packing and .0125 in log nominal volume (about 1.26%). The 110 starting nodes span 0.4–4 pL and packing .40–.90. I compared a single shell with two-shell differences $S_i-rS_j$ for $r=0,.1,\ldots,.9$ in the 90 eligible ensemble columns with $\delta+\Delta\le57$ ms. I chose the pair within each ratio by unstandardized gap before rounding counts to multiples of 32, then compared standardized gaps. This is a screen, not a global design optimum. On the first twenty ensembles, one shell at (15,40) / 500 won; on the second twenty its worst correct and false probabilities were 98.30% and 2.69%. [Search](two.csv)

**Attack on the geometry assumption.** Starting exactly at a grid point was generous. I added positions free to move inside the same local triangle in (packing, log nominal volume), using linear interpolation of signals. Enumerate the vertices of the joint polytope of the two sets of barycentric coordinates under the movement constraints. A linear contrast attains its extrema at vertices. Include the original chords too. This does not cover arbitrary displacements across triangle boundaries, nonlinear interpolation, changes of signal weights unrelated to geometry, or independently varying microstructure outside the bank.

**Revised candidate.** Choose $\delta=10$ ms, $\Delta=30$ ms, $b=500$ s/mm² (subset column 51). Nominal gradient is about 51 mT/m. The earlier 15/40 shell is almost tied. The timing winner is less credible than the repeated preference for low b. These are simulated measurements. They would need baseline, relaxation, angular and distortion controls.

1. Use all 192 thermal-equivalent measurements at this setting per sample, known fixed normalization and 16 effective homogeneous repeats as before. Define $T=Y_1-Y_2$ so that a signal loss calls an increase. The contrast SD is $s=\sqrt{2}s_*=.0010206$. Estimate $H$, the largest absolute change at any fixed 60, 65 or 70 across all allowed motions. Let $L$ be the smallest signed change over all increases and reversed decreases. These extrema also bound arbitrary convex averages of the allowed pairs.
2. If differential systematic error is bounded by $e$ in the **contrast**, use cutoff $H+e+1.960s$. Report increase above it, decrease below its negative, otherwise abstain. The two-sided null probability is ≤5% under the model and worst correct probability is at least $\Phi((L-H-2e)/s-1.960)$. This protects the sign. Magnitude and equivalence remain unidentified. Repeatability alone does not establish $e$.
3. In the first twenty ensembles the triangle calculation gave $H=.004109$ and $L=.007958$. With $e=.0005$ the cutoff is .006610. On the other twenty, $H=.004159$, $L=.008025$. Including the adverse offset gives **81.5% minimum correct, 2.8% maximum false**. With $e=0$ and the corresponding lower cutoff, correct rises to 97.0%. These are analytic conditional probabilities with the selected cutoff, not sampling confidence limits. The second set has been examined in earlier analyses. It is a descriptive check.

**This is a narrow success.** The first-half gap exceeds the sufficient requirement at $e=.0005$ by less than .00001. At 15/40 and the same error allowance, the result is 74.5% correct. Doubling both motion bounds makes the best screened single-shell training gap negative. A global one-percent scale difference could easily exceed the proposed allowance. Low b is exposed to free water, flow, perfusion, diffusivity shifts and changes in visibility. Even a one-shell success would establish the direction of a controlled label under those restrictions. It would not attribute a human signal loss to membrane transport. [Triangle calculations](facets.csv) · [Timing checks](low.csv) · [Bias and broader support](low.txt)

**Why this surprised me.** The most exchange-sensitive weighting in isolation need not give the largest usable separation. On the same triangle family at 15/40 the first-half worst step minus worst null is .003831 at 500 but only .000722 at 1500. Low b buys a combination of absolute signal and reduced motion penalty here. It is also the more vulnerable end of the model. The smallest useful change to the research question may be to ask about a controlled within-preparation change, with independently measured motion and drift, before tackling uncontrolled comparisons.

## 4. Does b=500 repair the original problem?

I returned to the original panel because the restricted experiment might merely have sidestepped its hardest cases. **No new mask.** Baseline A2+1500 has 19/1500 and 49/2300 at 32 directions, then 49/4250 and 49/6750 at 64. Replace the first slot, second slot or both as indicated. Original rates, equal-row and edge weights, adverse family, CAL cutoffs, 16 effective repeats and 200 paired draws are unchanged. Standardized noise follows the slot. These new 500/1000 columns are source-grid simulations, not retroactively acquired CDMD shells.

The endpoint test profiles geometry independently under (60,70), (70,60) and three common rates. Its signed score is the winning direction's reduction in summed whitened squared error against the better of equality and the opposite direction, or zero when equality wins. Strictly exceed the largest CAL null stratum's 97.5th percentile of absolute score. This test has the advantage of knowing exactly which steps are possible.

| Design | Original nodes, correct / false | Moved signals, node fit | Moved signals, segment fit | Upper bound on original worst correct |
|---|---:|---:|---:|---:|
| Original | 49.3 / 2.8 | 34.7 / 9.8 | 44.0 / 3.3 | 59.3 |
| Short 500 | 48.9 / 2.5 | 34.4 / 10.3 | 39.6 / 3.0 | 69.1 |
| Long 500 | 59.7 / 3.0 | 34.0 / 9.9 | 44.7 / 3.3 | 70.9 |
| Both 500 | 57.3 / 2.4 | 34.8 / 11.3 | 42.9 / 3.2 | 73.2 |
| Short 1000 | 51.9 / 3.0 | 40.0 / 10.0 | 46.2 / 3.3 | 64.3 |
| Long 1000 | 55.1 / 2.7 | 32.1 / 9.2 | 44.8 / 3.4 | 65.8 |

Percentages on EVAL. Minima over six step strata and maxima over nine null strata are separate. Bounds are rounded upward to one decimal place. The moved cases use the [previous inward shift](../stress.py), up to half an edge in signal, with unchanged weights. The segment fit searches all adjacent within-row chords. It has the advantage of using the same interpolation law as this challenge. [All results](replay.csv)

### A tighter limit without choosing pairs of cases

The earlier mathematical check pitted step+_same against null60_down. Both 500 gives .806 and .803 with those bounds, so that comparison alone leaves the target open. I replaced the pairing with **the full probability distributions of the strata**.

Let $f_i$ be the normalized density of the two stacked observations under step stratum $i$, and $g_j$ the corresponding null densities. Each is a finite Gaussian mixture with the actual conditional EVAL weights. Take any nonnegative weights $w_i$ summing to one and nonnegative penalties $\lambda_j$. Let $F_+$ and $F_-$ be the sums of $w_i f_i$ for each direction, and $G=\sum_j\lambda_j g_j$. Then every rule with ≤5% calls at each null satisfies

$$
\min_i P_i(\text{correct})
\le .05\sum_j\lambda_j+\int\max(0,F_+-G,F_--G)\,dy.
$$

**Proof.** Replace the minimum by the weighted mean. Subtract the penalized null call rates, then add back their maximum permitted contribution. For each observation the rule can choose increase, decrease, abstain or randomize. Its remaining payoff is at most the best of the three. Integrate. Any feasible weights certify a bound. Finding the optimum is optional.

**Computation.** Fit weights using 500 draws per stratum, seed 555. Freeze them. On separate draws, seed 979, divide the integrand by $F_++F_-$ to obtain a quantity in [0,1]. Its integral is the $w$-weighted average of six step-stratum expectations. With 4,000 independent draws per step stratum add
$\sqrt{\log(6/.05)\sum_i w_i^2/(2\times4000)}$
by weighted Hoeffding and a union bound over the six designs. Sharing draws between designs is fine. This gives simultaneous one-sided 95% **numerical integration** protection for the six fixed designs under the stipulated bank. It provides no uncertainty interval for new tissues, new simulation seeds or the true noise law. The optimal-looking action from the penalty fit itself exceeded the 5% cap on at least one null for every design. I use its dual bound, not that action as a safe estimator.

For the original design most weight landed on increasing rate with increasing packing and its mirror, while the penalties concentrated on fixed-geometry 60 and 70 nulls. The dangerous case can look like **nothing happened** because the two effects cancel. This adds a complementary failure mode to an apparently large change caused by geometry alone. [Weights and error allowances](dual.csv) · [Proof implementation](dual.py)

### A practical change that survived a difficult family

Pooling within a null stratum diluted the unusual rows. I replaced the threshold by the **maximum over CAL volume rows and null strata** of their weighted 97.5th percentiles. No true row is needed at inference. The adverse row never supplies the cutoff. I retained the segment fit. Long 500 illustrates the tradeoff.

| Calibration | Moved EVAL correct / false | Moved adverse correct / false | Original adverse correct / false |
|---|---:|---:|---:|
| Pooled, cutoff 1.173 | 44.7 / 3.3 | 80.5 / 10.0 | 78.9 / 10.7 |
| Worst CAL row, cutoff 3.731 | 40.0 / 0.8 | 67.9 / 3.1 | 63.1 / 3.1 |
| Conservative squared-error margin 15.507 | 25.2 / 0 | 14.4 / 0 | 13.1 / 0 |

The last threshold uses the fact that a spurious improvement over an included true null cannot exceed that truth's eight-coordinate noise energy. Zero observed calls do not imply zero risk. Row calibration also reduced moved adverse false calls on original A2+1500 from 11% to 2%, with 51.8% correct. **This is the practical comparator I would retain.** It costs a few EVAL points and addresses a demonstrated tail failure. It still misses most steps. It still assumes a discrete endpoint question and a permitted geometry set. For general rates use the compatible-difference approach in the first report. [All strata](localcal.csv)

## 5. What I would do next

I would keep two decisions separate. For existing people, **withhold exchange ordering** under the current evidence. Keep the observed protocol dependence as a finding about measurements and inference. A stable prior, geometry, shared drift or different physical time windows could survive repeat scans. If the clinical or biological target requires subjects with independent compositions, obtain an additional observation that constrains those compositions or separates environments. Repeating the same unresolved signal cannot reliably substitute for that. For controlled preparations, test whether we can defend the movement and noise assumptions of the simple b=500 comparison.

### Reproduce

All files here are exploratory. Run from this directory in PowerShell. Python needs NumPy, pandas, SciPy and Matplotlib. The 15 GB source is read by memory map. No new trajectories, human fits, training campaign, external uploads or cluster jobs were used.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B search.py
python -B allocation.py
python -B mobility.py
python -B sparse.py
python -B nearby.py
python -B audit.py
python -B verify2.py | Set-Content verification.txt
python -B score.py
python -B testq.py
python -B robust.py
python -B simplepaired.py
python -B lock.py
python -B two.py
python -B low.py | Set-Content low.txt
python -B facets.py
python -B vertices.py
python -B replay.py
python -B dual.py
python -B localcal.py
python -B plot.py
~~~

[Initial hypotheses](ideas.md). The 200-draw replay uses Phase 1 seed 20261212, second-sample offset 100. Quadratic checks use 101 and 102. The source contract pairs 40 ensemble indices across entries. Disjoint halves are simulation checks, not fresh physical families. All EVAL results are development evidence. The timing menu omits ramps, angular quadrature error, TE penalties and prospective hardware checks. The b0 reference is fixed. Bounds concern the stated noise experiment. The row and movement tests describe the declared distributions, without claiming anatomical prevalence. Two broader unrestricted contrast optimizations were stopped for runtime. The reported paired comparisons use the completed one- and two-shell searches and the smaller eight-column diagnostic. No global acquisition optimality follows.

### One experiment worth funding

**Independently test the low-b margin at the envelope of allowed geometry motion.** Fix the 10/30 ms, b=500 candidate and its .006610 threshold before generating new outcomes. Compare 15/40 at b=500 and 1500, with the same precision and independently locked thresholds from [the table](facets.csv). Include the original four-shell row-calibrated rule as a secondary reference if the same trajectories supply its columns. Check equal effective precision, baselines and differential scaling explicitly.

- Use the [saved extreme cases](vertices.json) for each of the three single shells. The two b=500 settings share their hardest step near 0.51 pL and packing .409. All three have the same worst fixed-rate motion near 0.51 pL and packing .880. The b=1500 step adds one pair near 3.4 pL. The file records target packing, nominal pL, component weights, rates, predictions and cutoffs. Match realized geometry and document any mismatch. Simulate at those parameter values directly rather than trusting the chords. This is a test of their homogeneous-geometry interpretation. Also evaluate the interpolated mixtures separately. Include unchanged geometry, reverse order and the three common labels, plus doubled motion as a deliberate failure control. Use independent geometry and walker seeds, with direct b values and a time-step refinement on the decisive cases.
- Three distinct pairs × two endpoints × three rates gives 18 direct vectors. Budget four batches each initially, 72 vector batches plus a capped 48 for refinement and doubled movement. Use the existing node weights and source signals for the interpolation comparator. Time one batch before pricing compute. Allow one to two analyst days for setup and scoring. No such run was launched. The experiment alone cannot demonstrate that real preparations obey the motion or drift limits.
- With independently justified absolute differential bias ≤.0005, require simultaneous lower and upper bounds on the step and null envelopes to support 80% correct and ≤5% either sign at the frozen cutoff. Propagate simulation uncertainty, discretization and the actual acquisition variance. A conservative sufficient check is $L_{lo}-.0005-c\ge .842s$ and $c-H_{hi}-.0005\ge1.960s$. If these fail, use the exact two-sided Gaussian null probability before declaring a contradiction. If equal shortcuts pass, take the simpler one.
- **If successful**, advance only to a controlled perturbation with independent evidence of geometry stability. **If a converged case violates the operating goal**, abandon the single-shell rule for that domain. Return to the mixture witnesses and look for an independent structural measurement. **If ambiguous**, report the numerical and bias tolerance actually achieved. Do not spend a larger campaign trying to infer a common human rate from this screen.
