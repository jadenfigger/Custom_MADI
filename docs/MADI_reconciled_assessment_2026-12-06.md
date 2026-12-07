# What does MADI volume measure in neural tissue?

**Reconciled scientific assessment and paper decision · 6 December 2026**

## Decision

Proceed with a methods paper on the physical interpretation of MADI. **A second diffusion time can constrain a volume parameter even when the tissue contains no compact cell of that volume.** That statement has direct support. The stronger claim that MADI fails to measure whole neurons in human cortex remains open.

The additional review and my independent review agree on the direction of the paper, the need for a connected-cell test, and the limitations of the human comparison. We disagree on how strongly several numerical and biological claims can be stated. Two new checks below address the additional review's requests using the existing bank and the actual diffusion directions. A third resolves an important part of the SANDIX discrepancy.

**Recommended title**  
*Diffusion timing and the interpretation of apparent cell volume and efflux in gray matter*

**Hypothesis.** Compact cells link volume, surface area and confinement time. A long thin process can change whole-cell volume substantially while leaving transverse confinement nearly unchanged. A compact-cell library may therefore report an acquisition-dependent size and efflux when it represents signals from extended processes. Test this against the possibility that the fitted size still tracks whole-cell volume across relevant morphologies.

[Springer et al., MADI II, p. 14](https://doi.org/10.1002/nbm.4782) suggested effective integration of cell and process volumes for many cells, with exceptions. They did not assert universal protocol invariance. Invariance of an absolute quantity under otherwise comparable conditions is a useful test we propose. Failure between dissimilar subjects and scans alone cannot settle their hypothesis.

## What the human measurements show

| Evidence | Defensible conclusion |
|---|---|
| CDMD, real cortical means, shared baseline, fixed TE | The three-shell contrast was negative in all 14 participants and all 7 rescans. It challenges a shared convex decay under matched measurement assumptions. |
| Within CDMD, one pulse width and two separations | One Voronoi parameter set can come close to both separate minima for every cortical mean at the working error scale. A single best fit can nevertheless transfer very poorly. |
| CDMD versus C2, anatomical cortical estimates | Apparent Voronoi volume changes from roughly 0.77 to 0.40 pL. Timing, TE, participant, scanner, preprocessing and potentially tissue weighting all change. |
| Seven signal-selected cross-dataset comparisons | Neuropil predicts substantially better than Voronoi. Copying the source signals at matching b and short/long block gives still lower median error. The pairs reuse one CDMD participant, three C2 participants and processing variants. |
| Newer anatomical transect | The primary nine-region association between inferred soma share and anatomical rank is null. Regional variation in transfer is interesting, but there is no measured histological rank or validated threshold. |

### A reproducible contrast with a specific null hypothesis

For a common convex decay $S(b)$, the ordered secant slopes imply

$$C=S_{49}(4250)-1.4S_{19}(4750)+0.4S_{19}(6000)\ge0.$$

Here the subscripts are pulse separations in milliseconds. Positive mixtures of fixed Gaussian kernels obey the inequality under common directional and spatial weighting. The median cortical $C$ was −0.00421 of baseline on session 1 and −0.00336 on session 2. Six of seven rescans moved closer to zero. Cerebral white-matter medians were +0.00263 and +0.00371. The contrast was selected retrospectively. A negative value cannot by itself distinguish time dependence, nonconvexity, directional averaging or acquisition error. In particular, it does not prove non-Gaussian diffusion or membrane crossing.

**New direction audit.** I matched antipodally equivalent unit directions in all 21 part-real sessions by minimizing summed $1-|\mathbf n_i\cdot\mathbf n_j|$ under one-to-one assignment. These are the supplied vectors, without a fitted rotation or an assumption of nominal equality.

| Shell pair in s/mm² | Median of session median angles | Largest matched angle |
|---|---:|---:|
| 4250 / 4750 | 0.95° | 6.58° |
| 4250 / 6000 | 0.86° | 7.32° |
| 4750 / 6000 | 0.29° | 3.36° |

The directions are close but unequal. Sub-002, session 2 has **60 directions at 6000** versus 64 at the other shells. In that session, matching to the smaller set leaves four directions out of the angular comparison only. The other 20 sessions have 64 in each shell. These angles do not bound signal error without the angular signal profile. Recompute on matched directions or project all shells to a common angular mean, then test the effect of omitting the incomplete rescan. The earlier sign counts used the saved regional means.

### Two complementary checks within CDMD

The additional review correctly emphasizes an underreported result. The [P1.2 profile](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/README.md) fits $V_{49}/V_{19}=(46.33/16.33)^\beta$ holding packing and nominal efflux common. Cortical median $\hat\beta=+0.1$ (range −0.2 to +0.2) and median score increase at zero is only 0.275. White matter gives −0.4 (range −1.0 to −0.2). Report **both**. The 95% overlap is the fraction of noisy draws from **one** closed-cell example landing in the observed cortical range. It is neither a model probability nor 95% validation. Several alternate substrates can yield similar exponents.

My [independent calculation](MADI_independent_review_2026-12-06.md) asks a different question. Set $Q=\sum[(S_{\rm obs}-S_{\rm pred})/0.010934]^2$ and $d_w=Q_w-\min Q_w$. The smallest common loss tolerance $T=\min_\theta\max(d_{19},d_{49})$ is 0.86 at the median, maximum 2.46. Only a median 14.4% of short-time posterior mass lands within four units of the long-time minimum, and 8.3% in reverse. This explains how adding a time can narrow the solution without rejecting the model. Reweighting by a voxel covariance proxy raises median $T$ to 2.61. Neither scale is calibrated to errors in the regional mean.

The oft-quoted 1.15–2.00, 0.26–0.59 and 0.12–0.23 decade widths are **density $\rho$ profiles**, as labeled in [the primary table](../analysis/two_delta_hypotheses/FINDINGS.md). The direction of weak sensitivity is near constant packing, so log density and log volume vary oppositely. The widths do not measure their log ratio. Regional scan–rescan repeatability is real. Its interpretation as accuracy is the mistake. Prior support, population averaging and estimator shrinkage can all contribute.

## New controlled check of the proposed timing law

The additional review proposed fitting the same nonexchanging stick model over pairs of diffusion times. I tested a minimal crossed design directly against the saved universal Voronoi bank. No new random walks or scanner data were used.

The target is 40% straight impermeable sticks with axial diffusivity 2 µm²/ms and 60% isotropic Gaussian water of diffusivity 1 µm²/ms. It has no finite soma, no membrane crossings and **exactly the same signal at each b-value in every timing**. Use eight identical b-values at both separations, fixed amplitude, original unrefined bank, $0.4\le v_i\le0.99$, no free-water atom. These are 16 idealized shells per protocol. Some high-b combinations would be impractical on the nominal scanners.

| Pulse width δ (ms) | Separation pair Δ (ms) | Best apparent V (pL) | V range within 4 Q units (pL) | Best nominal efflux (s⁻¹) | Minimum Q |
|---:|---|---:|---:|---:|---:|
| 6 | 13 / 30 | 0.318 | 0.271–0.318 | 40 | 25.56 |
| 6 | 19 / 49 | 0.435 | 0.435–0.509 | 28 | 30.29 |
| 8 | 13 / 30 | 0.318 | 0.271–0.371 | 45 | 26.67 |
| 8 | 19 / 49 | 0.508 | 0.508–0.595 | 24 | 29.28 |

**What this resolves.** Changing only the pair of separations changes fitted volume at both pulse widths. The effect does not require δ and Δ to change together. At fixed width the two near-best ranges do not overlap on this bank. With both changed, the short-window/long-window best-volume ratio is 0.624. Forcing zero efflux costs another 277–367 Q units. The fit introduces exchange to approximate a signal with none. This is evidence about the *inverse model* even though the physical signal is timing-independent.

**What it leaves open.** The residual RMSE remains about 1.4–1.5% of baseline. This is a measurable model mismatch, not an exact mimic. The four-unit tolerance is illustrative. This one substrate, coarse bank and b-grid cannot establish a universal law or reproduce the exact human ratio. The separation pair also changes spacing. A broader factorial study should vary the timing ratio separately, use multiple substrates and confirm interpolation/convergence.

Within-CDMD $\hat\beta$ and the ratio between two fitted windows answer different questions. The first allows volume to vary between two separations while enforcing common nuisance parameters. The second fits a shared volume and rate inside each pair, then compares optima between pairs. Opposite results do not form a logical contradiction. In particular, the asymptotic $V\propto[\delta(\Delta-\delta/3)]^{3/4}$ at fixed intracellular attenuation is not a fitted law for mixed exchanging tissue.

## Where the reviews disagree

| Claim in the added review | Resolution |
|---|---|
| Every MADI rate should be multiplied by 1.382. | Reject a universal correction. A planar Gaussian crossing calculation identifies a calibration question. Area weighting, finite steps and the definition of the rate intervene. |
| The density and membrane area are both wrong by a specified factor. | The cell-count discrepancy deserves attention. The exact cortical and membrane-area factors require comparable anatomy, counting and surface definitions. The permeability conversion uses a different geometric average. |
| The inversion of human measurements is an “inverse crime.” | The same-family pilot recovery tests model-internal performance. Human data were independently acquired. Using inferred human soma share as independent truth would be circular. |
| An exchanging stick pool is required. | A stick model is a strong comparator. Its necessity is unproved. Same-b copying performs well, and impermeable geometry can yield exchange-like signals. |
| White-matter and thalamic estimates are caused by isotropic orientation averaging. | Plausible mechanisms remain unisolated. Ideal powder averaging of rotated copies is orientation invariant. Finite sampling, re-entry axis memory, heterogeneous tissue and angular RMS versus mean can matter. |
| Agreement leaves “>50% size error” because intracellular diffusivity differs. | Of 105 agreeing fits, 54 missed a ±20% sphere-volume tolerance in at least one window. This is a fraction of cases, not error magnitude or proof of cause. P1.3 varied diffusivity at one geometry and cannot exclude a successful joint refit. |
| A localization regime invalidates the simulation. | The length-scale comparison questions the asymptotic explanation. The finite-pulse path calculation does not assume Gaussian phase. Localization in the actual tissue remains unestablished. |
| A universal visibility horizon would settle whole-cell integration. | Use a probability bound for a specified initial distribution, transport process and encoding duration. Remote changes within the imaged voxel may change the initial distribution and total spin weights. |

### Rate and area calibration

For uniform density at a plane and Gaussian steps, the positive normal displacement averaged over proposals is $\sqrt{D\,dt/\pi}$. Thus a transmitted crossing probability $p$ corresponds locally to a flux coefficient $p\sqrt{D/(\pi dt)}$. The [Eq. 5 label](../madi/walker_gpu.py) uses $p\sqrt{D/(6dt)}\,\langle A/V\rangle_{\rm cell}$. For a whole population, total crossings per intracellular occupancy time instead involve $\sum A/\sum V$. Even in the ideal planar limit the ratio of this aggregate rate to the label is

$$\sqrt{6/\pi}\;\frac{\sum A/\sum V}{\langle A/V\rangle_{\rm cell}}.$$

The averages need not agree. Therefore $68\to94$ s⁻¹ is not a measured correction. For $v_i=0.89$, $V=0.76$ pL, the [reference table calculation](../madi/ensemble.py) gives $\langle A/V\rangle_{\rm cell}=0.699$ µm⁻¹. Nominal $68/\langle A/V\rangle=97.3$ µm/s. Dividing by an area per tissue volume of 0.5 to obtain 136 µm/s mixes denominators. Neither quotient is an independently validated cortical permeability. Record accepted crossings, pool occupancy, survival and the three area averages before comparing to culture, NEXI or FEXI.

The same example implies $1.17\times10^6$ cells/mm³. [García-Marín et al.](https://doi.org/10.1093/cercor/bhad512) report DAPI-positive counts near $1.5\times10^5$/mm³ in example human V1 columns. The mismatch is large enough to challenge literal counting. It is an unmatched regional comparison. Compare total cells with total cells, account for processing and shrinkage, and do not substitute neuron-only density. The proposed 5–13 µm⁻¹ neuropil benchmark needs a source with compatible species, denominator, membrane categories and counting conventions. I would omit the 10–20-fold surface-area claim.

The approximate 80% figure survives only as the ratio of two *library crossing rates* at fixed geometry. It cannot separate fictitious from physiological flux. Zero-permeability phantoms offer a much cleaner counterexample. For the specific tight-cleft corner $v_i\ge0.95,V\le0.4$ pL, the previous audit found mass below $7.3\times10^{-13}$ for the fixed-amplitude regional/class comparisons. This does not clear every voxel or adjacent geometry. No empirical Voronoi crossing or dwell-time test was performed here.

### SANDIX, low b and localization

[Dong et al.](https://doi.org/10.1016/j.neuroimage.2025.121258) report roughly 25 ms in cortex but fit **15–150 ms**. The [local SANDIX fit](../analysis/cdmd_cohort/sphere_exchange_comparison/README.md) allows **1–150 ms**, fixes soma diffusivity at 3, uses 32 starts and permits a broad range of fractions and radii. Dong's fit could not return the local 1 ms optimum. That resolves the apparent direct contradiction, without explaining the whole numerical gap. Refit an identical decay with both bounds and compare full profiles and loss at 1, 15 and 25 ms. Match the signal representation, shells and other bounds before judging physiology.

[Lee et al.](https://www.sciencedirect.com/science/article/pii/S1053811920305401) motivate testing structural disorder at low b. The time-dependent parts of diffusivity and kurtosis may show similar power-law tails under particular assumptions. A finite set of two times cannot establish an exponent or exclude simultaneous exchange. The project already has [all-b fits](../analysis/cdmd_cohort/nexi_mezzano/fit_allb.py) and a [cumulant proxy](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/README.md). A stronger test holds low-b measurements out of fitting and predicts their actual shell signals. The long-time low-b grid is sparse. Report sensitivity to the expansion range before interpreting kurtosis.

At 460 mT/m and $D=3$ µm²/ms, $\ell_g=(D/\gamma G)^{1/3}\approx2.9$ µm and $\sqrt{D\delta}\approx4.2$ µm for δ=6 ms. These comparable scales motivate a [localization check](https://arxiv.org/abs/1904.10877). They do not establish an asymptotic regime for every shell, geometry and exchanging path. Compare an exact restricted-sphere reference to the Gaussian-phase approximation and examine waveform-specific signal and phase statistics. At fixed effective time, varying δ changes the waveform history of exchange as well as restriction. Calculate both effects.

## What the paper should carry forward

1. **Lead with the controlled counterexample.** A timing-independent ideal stick signal yields an apparent size and positive efflux. Show residuals alongside the fitted parameters.
2. **Demonstrate whole-cell versus local sensitivity in a connected substrate.** Separate paired, locally initiated paths from a volume-weighted equilibrium voxel. Include compact positive controls, matched-volume shape changes, capped twins and independent numerical checks. Failure to recover global volume in a disconnected model alone cannot refute a hypothesis about connected cells.
3. **Keep the human evidence in two parts.** Within CDMD the near-best sets overlap and the sign repeats. Across scanners the apparent volumes differ substantially, but the anatomical and signal-selected analyses disagree about how much neuropil improves prediction. Keep those results separate.
4. **Give simpler models a fair opportunity.** Selected-pair median absolute $Q$ forward/reverse is 2.60/2.60 for copying, 3.41/7.72 for SMEX point fits, 4.42/4.26 for neuropil posterior means of signals and 45.97/22.29 for Voronoi posterior means. There is no SMEX posterior score in that comparison. Changing only the neuropil size prior moves the volume ratio from 0.996 to 1.413. After dropping V1 alone the regional rank correlation rises from 0.500 to 0.833, close to 0.857 after erosion. These checks belong in the evidence record.
5. **Postpone claims of metabolic specificity and clinical readiness.** The optimized waveform pilot misses its precision target and returns median posterior mean permeability 0.0344 µm/ms for a cortical truth of 0.020. It is a design lead. The current evidence cannot establish a tumor threshold, calibrated membrane permeability or sodium-pump activity.

### Literature that sharpens the argument

[Novikov et al.](https://doi.org/10.1002/nbm.3998) and [Jelescu et al.](https://pubmed.ncbi.nlm.nih.gov/26615981/) supply the framework for scale dependence and degeneracy. The added review's strongest analogy is [Burcaw et al.](https://www.sciencedirect.com/science/article/abs/pii/S1053811915002578) and the subsequent [pulse-width experiment](https://arxiv.org/abs/1707.09426). An omitted source of time dependence can be assigned to an apparent size. That is a productive experimental precedent. It does not establish the same microscopic mechanism in cortex.

Use [CEXI](https://pubmed.ncbi.nlm.nih.gov/37279007/) and [multi-TE IMPULSED](https://pubmed.ncbi.nlm.nih.gov/39164611/) as compact-cell precedents. Their targets and levels of validation differ. Discuss [Mezzano](https://doi.org/10.1002/mrm.70507), [Jallais](https://doi.org/10.1162/IMAG.a.1317) and [Oliveira](https://doi.org/10.1162/IMAG.a.1381) before claiming novelty in exchange models or CDMD. [Chan's paired protocols](https://pubmed.ncbi.nlm.nih.gov/40726825/) show that apparent rates can shift even within a cohort. [OpenNeuro ds008771](https://github.com/OpenNeuroDatasets/ds008771) documents a reduced NEXI protocol and seven repeat participants. It does not establish access to Chan's paired C1-like and C2 acquisitions. [Spine simulations](https://doi.org/10.1002/nbm.70382) and [FEXI in neurons](https://arxiv.org/abs/2601.20657) reinforce the importance of separating movement inside a cell from crossing its membrane.

**What would change the verdict?** If MADI tracks independently measured whole-cell volume over finite morphologies while local features are held similar, narrow the critique. If only disconnected substrates produce the discrepancy, stop attributing it to neurons. If matched human measurements remove the cross-window shift, present it as an acquisition or processing sensitivity. If the discrepancy survives all three controls, a mechanism-specific paper becomes substantially stronger.

## Scope and reproducibility

This document reconciles the supplied review, the [independent review and evidence figure](MADI_independent_review_2026-12-06.md), the [December 5 evidence audit](MADI_paper_proposal_and_evidence_audit_2026-12-05.md), [original synthesis](critical_review_and_synthesis_2026-12-05.md) and [unified plan](unified_master_synthesis_and_paper_plan_2026-12-05.md). Earlier files remain intact. The additional work used existing signals, direction files and geometry tables. No new Monte Carlo production, scanner measurements, matched SANDIX refit or connected-cell test is claimed. The [two-stage implementation prompt](Opus_Terra_connected_cell_Sol_prompt.md) defines the next study.

The following checks run from the repository root using the project dependencies. The four timing fits use the same analytical signal across all shells and timings. No interpolation or GP surrogate is involved.

```python
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,"scripts")
from prepare_protocol_library import member_memmap
from pathlib import Path
import numpy as np
from scipy.special import erf
p=Path("data/libraries/madi_dense_universal_remediated.npz")
A=lambda s: np.asarray(member_memmap(p,s))
vi,V,k=A("vis"),A("Vs"),A("kios")
ok=(~A("is_free_water"))&(vi>=.4)&(vi<=.99)
b=A("b_values")
sel=np.isin(b,[1500,2500,3500,4500,6000,7000,8500,10000])
B=b[sel]/1000
assert len(B)==8
y=.4*np.sqrt(np.pi/(8*B))*erf(np.sqrt(2*B))+.6*np.exp(-B)
vec=member_memmap(p,"vectors")
for d in [6,8]:
    for t in [(13,30),(19,49)]:
        E=np.zeros(len(V))
        for D in t:
            j,=np.flatnonzero((A("pair_deltas")==d)&(A("pair_Deltas")==D))
            X=vec[:,j*len(b)+np.flatnonzero(sel)].astype(float)
            E+=np.sum(((X-y)/.010934)**2,axis=1)
        E[~ok]=np.inf
        i=E.argmin()
        print(d,t,int(i),V[i],vi[i],k[i],E[i])
        g=E<=E[i]+4
        print(V[g].min(),V[g].max(),k[g].min(),k[g].max(),E[k==0].min()-E[i])

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
files=sorted(Path("data/subjects/cdmd").glob("sub-*/ses-*/dwi/*part-real_dwi.bvec"))
rows=[]
for f in files:
    b=np.loadtxt(f.with_suffix(".bval"))
    n=np.loadtxt(f).T
    dirs=[]
    for s in (4250,4750,6000):
        a=n[np.abs(b-s)<5]
        assert len(a) in (60,64)
        dirs.append(a/np.linalg.norm(a,axis=1)[:,None])
    for i,j in [(0,1),(0,2),(1,2)]:
        a,c=dirs[i],dirs[j]
        cost=1-np.clip(abs(a@c.T),0,1)
        angle=np.degrees(np.arccos(1-cost[linear_sum_assignment(cost)]))
        rows.append((i,j,np.median(angle),max(angle)))
print(len(files))
for pair in [(0,1),(0,2),(1,2)]:
    x=np.array([r[2:] for r in rows if r[:2]==pair])
    print(pair,np.median(x[:,0]),np.min(x[:,1]),np.max(x[:,1]))
z=np.load('data/geometry_reference_si_kappa_0p9.npz')
rho=.89/.76*1e6
area_ratio=np.interp(.89,z["vi"],z["mean_A_over_V_norm"])*(rho/1e9)**(1/3)
print(rho,area_ratio,68/area_ratio)
```
