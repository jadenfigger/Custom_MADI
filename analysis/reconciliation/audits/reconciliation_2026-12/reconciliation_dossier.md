# Which exchange comparisons should a short scan decline?

Independent reconciliation · 13 December 2026 · Research proposal for PI review

## 1. Executive verdict

**Choose Option 3.** Predict when a directional comparison must be refused, then test that prediction on independent forward signals. Keep a mixed triplet as the reference. Withhold a human ranking and a six-shell confirmation.  
**Immediate experiment.** Regenerate one sparse mixture rival and a pure positive control at the actual timings. The longer project is to find which extra observation or externally measured constraint makes the comparison defensible.  
**Confidence.** High for the finite stored experiment, moderate for the research priority, low for translation. My new simultaneous upper limit on worst-stratum correct calls is **0.659 across the original designs even at n64** (§2, numerical check N).  
**Biggest trap.** A rule can learn the exact dictionary rows. Its apparent safety disappears between rows even when its assumed thermal noise is correct.  
**PI decisions.** Approve the sample-level target and error costs, decide whether the sparse mixture belongs in scope, and authorize only the capped verification in §6. A controlled perturbation needs a separate decision.

### Scope and source key

The requested path ends in “reports/researc”. The unique matching record is **R**, §6 of which calls for dated appendices. The diff targets R. The official root record (research_decision_record.md:1–17) records reorganization only. No scientific choice here is adopted. The edited prompt predates this review. Only the two deliverables are new.

Paths and line numbers below are relative to the repository, with these abbreviations. CSV lines include the header. Group ranges include intervening rows, so use the stated filters.

| Key | Location |
|---|---|
| D | analysis/reconciliation/phase1_dictionary_screen/. PR = prereg.md, F = reports/final.md, X = results/, S = src/ under D |
| H, J, V | analysis/reconciliation/audits/phase1_blind_2026-12/phase1_blind_audit.md, independent_branches.json and verify_phase1.py respectively |
| R | analysis/astra_campaign/reports/research_decision_record.md |
| W | analysis/reconciliation/working_notes/. K = kappa_and_kio.md, O = open_problems_and_ideas.md |
| B, T | W/estimator_brainstorm/ and its round2/ subfolder. B or T followed by a line number means brainstorm.md or round2.md |
| L | W/lit_synthesis/. L1, L2, L3 = astra_field_first.md, astra_field_first_v2.md, astra_field_first_v3.md. LS = astra_field_synthesis.md, LO = opus_madi_connected.md |
| C, KX | analysis/cdmd_cohort/ and its kappa_comparison/ subfolder |
| A, B-study, C-study | analysis/astra_campaign/A_shared_clock/reports/final.md, B_solver_audit/reports/review_r02_v1/final.md and C_neck_wall/reports/review01/final.md under the same campaign |
| N | New post hoc calculation below, including runnable code. Inputs X/panel_primary.csv:1–4916, X/panel_summary.json:2–39, S/common.py:84–116,176–208,256–281,350–397 and data/libraries/madi_cdmd_d8_D19-49.npz |

I read the manifest, audit, machine record, verifier and estimator proposals before the planning record. My provisional choice was to bracket attainable performance, keep a row-calibrated rule as a control and test a composition counterexample before increasing model complexity. R restored two missing obligations, an actual voxel-first explanation and the strongest fixed-cost comparator. K changed which nulls I would construct. Neither supplies a reason to replace the target after seeing human agreement. Historical proposals below identify questions. Evidence comes from the executed studies, saved tables, explicit recalculations and stated assumptions.

## 2. Rulings on the five blind-audit challenges

### 2.1 The original estimator loss was unidentified. A narrower question is now answerable

**Sustain H:93,127,184.** At n16 the original EVAL worst-stratum matching ceilings span 0.66928–0.79417. They bound what any one rule could do with at most 5% either-direction calls in each null stratum. A separated case can still be confused with another step or null. The original rule strictly exceeded the largest CAL null absolute-score 97.5th percentile, targeting 2.5%. Realized rates vary. Subtracting a realized score from that ceiling supplies neither achievable gain nor its cause (PR:38–44,59,83, S/s05_noisy.py:92–110, X/expA/ceilings_thermal.csv:272–19981, J:1711–2563).

The first brainstorm explicitly warns against that subtraction (B:49–53). It demonstrates improvement in an exposed **amended** experiment. It does not estimate the avoidable loss of an original design. Round two's penalized rule itself overspends the null budget (T:130–147). I used its inequality, added a separately calibrated attainable rule and tested **the same** decision problem on both sides. This closes part of the mathematical question without validating a new fitter. Throughout, n16 and n64 are effective homogeneous thermal repeats. ADJ searches same or adjacent packing at a common label. I, P and Cnv are the SEL information, practical and mean-absolute-error triplets respectively (X/noisy/selection.json:2–18).

### N · What is attainable if the entire EVAL distribution is known?

**New, exploratory, conditional on the archived means.** Each observation consists only of two normalized shell vectors. Give the designer the exact EVAL distribution of cases within each stratum, never the realized row, geometry, direction or label. Use the empirical weights, independent Gaussian thermal errors and no ADC selection. Take the minimum correct sign over six step strata and constrain the maximum probability of either call over nine null strata to 0.05. Abstention misses the step. This is an intentionally privileged observer. Knowledge of a finite menu of possible truths can itself be informative.

| Design at n16 | Max false count | Min correct count | Upper risk | Attainable lower limit | Upper limit for **any** rule | Shifted correct / false |
|---|---:|---:|---:|---:|---:|---:|
| P, original practical triplet | 396 | 5,175 | 0.03863 | 0.4165 | 0.4775 | 0.1981 / 0.0713 |
| SIX, original | 437 | 5,763 | 0.04230 | 0.4654 | 0.5263 | 0.2378 / 0.0900 |
| A2+1500, exploratory only | 490 | 6,322 | 0.04703 | 0.5119 | 0.5786 | 0.3339 / 0.1068 |

Counts are extrema from 12,000 fresh index/noise draws per stratum. Limits round outwards. Shifted results are descriptive at unchanged cutoffs. Move each end of each row inward by half an edge in signal space, tapering to zero at the center (B/stress.py:3–12). Keep all strata and weights. All three violate safety. This is a model stress, not independent geometry. The first two intervals overlap, and neither the gap between them nor either gain over ORD is a matched-risk, transferable advantage. A distribution-aware change test can do materially better inside the bank. Its prior information, operating point and decision statistic all changed.

**The decisive result.** At n64 the largest new upper limit over all 37 original protocol labels was 0.658586 rounded to six decimals (SIX), followed by 0.658509 (19/2400,3450 and 49/4250). Use **0.659** as the conservative summary. The tiny difference does not rank designs. The grid includes aliases and numerical controls. At n16 one can simulate its observations from n64 by adding independent thermal noise with the missing covariance, so this exclusion extends to n16. It uses no MC variance subtraction. This is a stronger post hoc exclusion than the preregistered matching test, **whose Branch 4 remains false**. It concerns stratum averages on these signals. Broader tissue populations, extra observations or changed estimands require a new calculation.

**Why the two limits are valid.** Let $f_i$ and $g_j$ be the exact mixtures of stacked whitened observations in step and null strata. Choose nonnegative step weights summing to one and nonnegative null penalties. Set $F_\pm=\sum_{i:\,\mathrm{sign}(i)=\pm}w_i f_i$, $G=\sum_j\lambda_j g_j$. For any feasible rule,

$$
 \min_i P_i(\mathrm{correct})\ \le
 .05\sum_j\lambda_j+\int[\max(F_+,F_-)-G]_+\,dy .
$$

Replace the minimum by a weighted mean, subtract the penalized null call probabilities and pay back their allowed budgets. Pointwise the largest remaining payoff is the best of increase, decrease and refusal. This holds for randomized rules too. Optimization merely tightens the inequality. Average the integrand divided by $F_++F_-$ within each step, then weight by $w_i$. The ratio lies in [0,1]. Add $\sqrt{\log(85/.05)\sum_i w_i^2/(2N)}$ by weighted Hoeffding. For an attainable rule, choose the higher signed density if it beats a multiple of G. Freeze the multiplier at the maximum pilot null 96.3rd percentile of that ratio of winning density to penalty. This discretionary safety buffer was chosen for the calculation, not taken from Phase 1. Test fresh draws using one-sided exact binomial limits per stratum. The worst upper false limit is below 0.05 for each rule.

There are 37 high-precision upper bounds and three primary-precision sets of one upper bound, nine safety bounds and six power bounds. Allocate .05/85 per event for simultaneous 95% **numerical sampling** protection by the union bound. Shared random draws across designs are permitted. This statement concerns the specified calculation, conditional on the fitted weights and pilot. No inference over people, walker realizations, model choice or the later shift stress follows. There is no claim that SLSQP found an optimum. Fresh draws here reuse every archived mean.

<details>
<summary>Reproduce N from the repository root with Python -B and single-threaded BLAS</summary>

NumPy 2.1.0, SciPy 1.14.1 and pandas 2.2.2. Input groups sort as nulls, increases, decreases. The case probabilities sum to one within each. The independent draws for each group include fresh noise on both samples. The common density normalization cancels. In the stress test, very distant shifted points can underflow all raw densities. The code recenters their log likelihoods. It prints the n16 multiplier, maximum null and minimum correct counts, three limits and two shifted counts, then each n64 bound.

~~~python
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.stats import beta
from pathlib import Path
import sys
p=Path("analysis/reconciliation/phase1_dictionary_screen")
sys.path.insert(0,str(p/"src"))
import common as c
D=c.load_dictionary()
t=pd.read_csv(p/"results/panel_primary.csv").query("family=='EVAL'")
def densities(name,n,seed):
    # 961/962/963 fit/calibrate/test. 964 shifts truth. 971/972 fit/test at n64.
    pr=c.protocol_by_name(name)
    S=D.S[:,:,pr.cols]/(c.thermal_sd(pr)/(8 if seed in (971,972) else 4))
    rng=np.random.default_rng(seed)
    G=[]
    for key,x in t.groupby("stratum",sort=True):
        m=np.hstack([S[x["g"+i],[D.kidx(k) for k in x["k"+i]]] for i in "12"])
        G.append((m,x.w.to_numpy()/x.w.sum()))
    if seed==964:
        target=S.copy()
        for _,x in t.query("stratum=='step+_same'").groupby('row_V'):
            g=x.sort_values('vi1').g1.to_numpy()
            a=np.linspace(.5,-.5,len(g))
            target[g]+=abs(a[:,None,None])*(S[g[np.arange(len(g))+np.sign(a).astype(int)]]-S[g])
        blocks=[]
        for key,x in t.groupby("stratum",sort=True):
            m=np.hstack([target[x["g"+i],[D.kidx(k) for k in x["k"+i]]] for i in "12"])
            blocks.append(m[rng.choice(len(x),n,p=x.w.to_numpy()/x.w.sum())])
        y=np.vstack(blocks)
    else:
        samples=G[9:] if seed==972 else G
        y=np.vstack([m[rng.choice(len(w),n,p=w)] for m,w in samples])
    y+=rng.normal(size=y.shape)
    def block(x):
        # Same density scale in each row. Recenter distant points on underflow.
        f=np.stack([np.exp(-.5*cdist(x,m,"sqeuclidean"))@w for m,w in G],1)
        if np.any(f.sum(1)==0):
            mask=f.sum(1)==0
            logd=[-.5*cdist(x[mask],m,"sqeuclidean") for m,w in G]
            center=np.max([h.max(1) for h in logd],axis=0)
            f[mask]=np.stack([np.exp(h-center[:,None])@w for h,(m,w) in zip(logd,G)],1)
        return 15*f/f.sum(1,keepdims=True)
    return np.vstack([block(y[i:i+512]) for i in range(0,len(y),512)])
def scores(d,v):
    return np.c_[d[:,9:12]@v[:3],d[:,12:]@v[3:6]],d[:,:9]@v[6:]
def fit(d):
    def obj(v):
        # Order is nine nulls, three increases, three decreases.
        f,g=scores(d,v)
        up=(f[:,0]>g)&(f[:,0]>=f[:,1])
        dn=(f[:,1]>g)&~up
        grad=np.r_[up@d[:,9:12],dn@d[:,12:],-((up|dn)@d[:,:9])]/len(d)
        grad[6:]+=.05
        return np.maximum(f.max(1)-g,0).mean()+.05*v[6:].sum(),grad
    v=minimize(obj,np.r_[np.ones(6)/6,np.ones(9)/9],jac=True,method="SLSQP",
        bounds=[(0,1)]*6+[(0,20)]*9,
        constraints={"type":"eq","fun":lambda z:z[:6].sum()-1},
        options={"ftol":1e-10,"maxiter":150}).x.clip(1e-12)
    v[:6]/=v[:6].sum()
    return v
def run(name):
    v=fit(densities(name,1500,961))
    f,g=scores(densities(name,3000,962),v)
    cutoff=np.quantile((f[:27000].max(1)/g[:27000]).reshape(9,-1),.963,axis=1).max()
    N=12000
    f,g=scores(densities(name,N,963),v)
    e=.05/85
    h=(np.maximum(f[9*N:].max(1)-g[9*N:],0)/f[9*N:].sum(1)).reshape(6,N)
    u=v[:6]@h.mean(1)+.05*v[6:].sum()+np.sqrt(np.log(1/e)*(v[:6]@v[:6])/(2*N))
    calls=np.where(f.max(1)>cutoff*g,np.where(f[:,0]>=f[:,1],1,-1),0).reshape(15,N)
    z=(calls[:9]!=0).sum(1).max()
    k=(calls[9:]==np.repeat([1,-1],3)[:,None]).sum(1).min()
    hi=beta.ppf(1-e,z+1,N-z)
    lo=beta.ppf(e,k,N-k+1)
    assert hi<.05
    f,g=scores(densities(name,N,964),v)
    shifted=np.where(f.max(1)>cutoff*g,np.where(f[:,0]>=f[:,1],1,-1),0).reshape(15,N)
    print(name,cutoff,z,k,hi,lo,u,(shifted[:9]!=0).sum(1).max(),
          (shifted[9:]==np.repeat([1,-1],3)[:,None]).sum(1).min(),flush=True)
for name in ["T_19-2400_19-6000_49-9850","SIX","A2+1500"]:
    run(name)
def extra(name):
    v=fit(densities(name,600,971))
    N=4000
    f,g=scores(densities(name,N,972),v)
    h=(np.maximum(f.max(1)-g,0)/f.sum(1)).reshape(6,N)
    u=v[:6]@h.mean(1)+.05*v[6:].sum()+np.sqrt(np.log(85/.05)*(v[:6]@v[:6])/(2*N))
    print(name,round(u,6),flush=True)
for pr in c.all_protocols():
    extra(pr.name)
~~~

</details>

### 2.2 MC cancellation is material. Resolve it alongside method development and before promotion

**Sustain H:101–107.** For the same entry on both sides, its simulator error cancels exactly. For different entries the variance of a difference includes minus twice their covariance. A shared entry occurs for 776 SIX DEV steps (J:123642–123653). The fixed-winner correction in S/s06_numerics.py:103–133 does not reselect the closest rival. V:208–233,430–441,653–682 cancels identical entries, approximates distinct entries as independent, clips negative squared distances and rebuilds the graphs.

| Maximum worst matching ceiling | Archived n16 / n64 | Reoptimized proxy n16 / n64 | Branch 4 under proxy |
|---|---|---|---|
| DEV, includes EVAL | .785 / .903 | .747 / .782 | Crosses below .80 |
| EVAL | .794 / .926 | .760 / .822 | No crossing |

Source X/expA/ceilings_thermal.csv:272–39961 and J:123570–123641,124677–124686,125371–125379. A clipped distance matrix need not be Euclidean. Injection adds noise. Refined BROAD changes the rival set without supplying the corresponding ADJ matching law. None repairs the physical likelihood. The saved ensemble subset misses both actual timing pairs (X/data_contract.json:1528–1534, S/s00_data_contract.py:142–163). The bound N uses complete, unaltered distributions and answers a different question. Repeatedly observing the same simulated error can make a bank easier to classify. The size and even direction of the real correction are unresolved. Cheap rule diagnostics can continue. Require fresh, paired forward checks before inference about physical resolution or allocating an acquisition. A few regenerated cases cannot correct the full graph.

### 2.3 Branch 7 fails

**Replace “degenerate” in the interpretation** (D/reports/decision.json:16–24, F:214, PR:63,82). At n16, worst correct / worst false is 0 / .02323 for ΔC, .12426 / .02711 for P REF and .11438 / .01997 for P ORD. Both fitted differences exceed .10. The same-shell DC ORD fit also scores zero, which explains the misleading tie. Including cheaper replays makes the best fitted value .14828 for A2 DW. P ORD alone suffices even at lower realized false risk. At retrospectively equalized EVAL risk near .05, C scores .00102 versus .25463 for the best fitted diagnostic. Those latter cutoffs use outcomes. The direct recalculation uses X/noisy/noisy_strata.csv:4847–4861,13847–13861,14297–14311 (calibrated, EVAL). Keep C as a check of common-weight convex attenuation, never as an adequate ordering rule on this evidence (J:1051–1060,1201–1210,27534–27549,28862–28893,32094–32109,32254–32269,125274–125323, V:284–291,491–530).

### 2.4 Amendment A1 merits a challenger, with no primary vote

PR:79–81 discloses pooled noiseless exposure and early amended EVAL information. A2+1500 won both mechanical SEL rankings (X/amendment/selection_amendment.json:2–6,109–114). The 19 ms, 1500 s/mm² shell adds 32 directions to A2 and A4, taking each from 160 to 192. Cnv+1500r19-3450 instead reallocates 32 from 19/3450. It scores .21260 on EVAL ORD versus .19725 for A2+1500. A4 moves .07707 → .07657. See X/noisy/noisy_strata.csv:3722–3736 and X/amendment/noisy/noisy_strata.csv:572–586,1922–1936,4622–4636. Keep the SEL result frozen.

I joined J:126633–126894 to J:1711–2563,98592–99053 by reference and challenger. Across the 18 equal-DWI changes, worst ADJ improves .03214–.07976 and matching ceilings .01968–.10136. Only 9 of 20 comparisons lose more than half the conditional rescue after rivals refit. This is a DEV rival diagnostic, distinct from the EVAL gains. Keep acquisition, use in fitting and use in eligibility as separate factors. Debit screening to both arms under the same policy. See S/common.py:85–97,350–379, J:28494–28509,96083–96098,96563–96578,97523–97538,126325–126335,126358–126368,126479–126489.

### 2.5 Narrow the holdout and TW claims

The adverse row was excluded from development edges, the reference median, ordinary ADJ rivals and SEL ranking. It appeared in pre-freeze controls, posterior support and summaries computed before selection. EVAL was also scored before selection. This establishes neither manual leakage into SEL nor complete blinding. The command history is partly reconstructed. Log future compute, release and first access separately. Exclude entire generating families and their interpolants from training in any transport test, and state whether the candidate prior includes those families (PR:4–18,48–50,79–80, D/run_commands_snapshot.txt:1–10,18–23, S/s02_panel.py:131–150, s03_expA.py:56–60,245–274, s05_noisy.py:40–53,139–212, X/controls_reproduction.json:60–121).

TW uses $0.005\sqrt{64/N_j}$, the n1 thermal width, **four times** the n16 SD. DW direction-scales the working width. ORD and REF use .010934 with different candidate grids. The matched-width mean is a later test. Do not rename TW “true noise” at primary precision (S/s04_expB.py:27–34, S/common.py:40,256–281, B/test_rules.py:13–18).

## 3. Evidence and claim audit

“Confirmed” refers to the stated narrow claim. Theoretical includes new deductions and post hoc calculations using a declared law. “Amendment” also identifies derivative experiments on that design, without giving them formal amendment status. All quoted rates are fractions unless marked %. Neither J nor a reproduced CSV converts development into independent evidence. D/MANIFEST.md:10–45 defines the classes. I parsed the verified J record, recomputed extrema, checked the source and reran selected calculations in memory. I did not rehash the dense library or run new forward trajectories.

| Claim | Origin Doc | Evidence Class | Verified Source | Status |
|---|---|---|---|---|
| Internal screen. Six signed step strata and nine nulls, equal row then edge weight, half shares on unchanged endpoints. DEV pools CAL, SEL and EVAL. | H:54–57, R:199–216 | Primary | PR:4–22, X/panel_summary.json:1–39, J:3–67,188–205, V:138–174 | Confirmed |
| I selects ADJ, P safe ORD calls, Cnv mean absolute error. SIX gains .03452 and .06012 over I and P. No .80 lift. 27/30 triplets within both .10 tolerances. | H:59–92, R:171–185 | Primary | X/noisy/selection.json:2–18, X/expA/strata_scan.csv:4454–5539, J:1483–1492,124633–124686,125313–125323 | Confirmed |
| The tolerance pass suffices for reliable ORD calls. | R:13,173 as a question, F:17–22 | Primary | PR:26–30, J:28014–28029,31054–31069,32094–32109,33374–33389. A3 .01084, SIX .06733, P .11438, I .00860 ORD. | Contradicted |
| Branch 3 gate closed. Separate sign reading positive for all original labels. SIX reverses 8/320 separated ordered EVAL steps. | H:93,140 | Primary | PR:59,83, J:1758–1780,125235–125274, S/s07_report.py:167–175 omits sign within gate | Confirmed |
| Branches 4–6 stay negative on original EVAL under tested checks. | H:94–96,103–107 | Primary | J:125313–125323,126015–126025, §2.2. Physical covariance still unknown. | Confirmed |
| All original DEV ORD worst median responses are .5–4.2 s⁻¹ and worst Q values 4–20. | F:101–104, H:124 | Primary | X/expB/strata_noiseless.csv:2–6241. Per protocol take minimum median oriented response and maximum Q, then range over protocols. Actual .224–1.306 s⁻¹ and 4.045–28.439. | Contradicted |
| Contrast meets Branch 7, row entirely hidden, TW matched, all ceiling slack recoverable. | F:30–32,127,214,219,270 | Primary | §§2.1–2.5 above. Recoverable magnitude was unmeasured. | Contradicted |
| Entire planned coverage and one-command regeneration. | H:130–156, D/README.md:24–57 | Primary | S/s03_expA.py:236–280, s04_expB.py:127–163, s05_noisy.py:32,104–123, s07_report.py:161–189,369–402, X/expA/strata_scan.csv:1 | Contradicted |
| Complete historical first-view chronology, independent prior digest for dense library. | H:33–35,136–139 | Primary | D/MANIFEST.md:66–78, D/run_commands_snapshot.txt:1, PR:79–81 | Unverified |
| Larger absolute raw rate and packing responses at b1500 than b2400 imply uniform ORD improvement. | F:170–174,226–237, H:170–178 | Amendment | X/amendment/local_sensitivity.csv:2–8, §2.4. Larger absolute responses confirmed, uniform gain fails. | Contradicted |
| A2+1500 ADJ .47321 and ceiling .82075. DW .27526 correct but adverse false .13643. | B:47–72 | Amendment | J:98731–98753,95923–95938, B/original.csv:167–195,242–284, rescored from saved K draws | Exploratory Only |
| ADC at normalized signal ≥.105399 changes population. DEV retention .52355 → .49861. Noiseless volume extremes all/none at 65. | H:175, B:86–102 | Amendment | X/amendment/adc/adc_summary.json:2–24, adc_panel_strata.csv:17–31, J:126940–126950. Identical nulls never flip. | Confirmed |
| Passing/failing EVAL same-geometry median whitened amplitudes 183.9/23.3, fractional displacements 10.89/9.96%. | B:84–100 | Amendment | B/geometry.py:4–22, geometry.csv:2–120, weighted within gate from D.S, X/amendment/adc/adc_panel_strata.csv:27 | Exploratory Only |
| Narrowing the width alone restores calls. Matched mean .02408 at a 32.58 s⁻¹ cutoff, standardized .43931, sign .45907, full profile .45599, specified endpoints .49293. | B/notes.md:3–5, B:61–80 | Amendment | B/original.csv:407–449,572–614,737–779,902–944,1067–1109. B/test_rules.py:18–97, S/s05_noisy.py:35–45 | Contradicted |
| Sign beats ORD .19725 on nodes with lower worst false (.02495 vs .03178). Passing sign .86012 with minimum retention .49179. Passing ORD and DW exceed .05 false. | B:63–76,102, K:77 | Amendment | B/original.csv:77–120,242–285,737–780, J:96083–96098. Noisy shell reused for gate. | Exploratory Only |
| On shortened passing replay, sign false .02753 → .23719 after inward shift and .05476 after +1% shell bias. Standardized gap and profile fail too. | B:106–120 | Amendment | B/subset.csv, shift.csv and bias.csv:243–285,408–450,573–615, B/stress.py:3–41 | Exploratory Only |
| Segment profile reduces shifted false to .03044, refined rises to .08115. Endpoint .80113/.03375 falls to .68929/.08929 on adverse. Strict profile .54390/.00222, adverse power .13571. | B:115–141 | Amendment | B/segmove.csv:78–120,168–196,243–285,333–361,408–450, finemove.csv:78–120, continuous.py:3–52. Empty indicator is separate. | Exploratory Only |
| Wide/size sign scores exist in the brainstorm despite gaps in primary drivers. Local mixtures lower passing adverse separation from 1 to .35714. | B:74,124, H:132 | Amendment | B/broad.csv:422–479, triangles.csv:181–188, triangles.py:27–46. Different rival set includes adverse atoms. | Exploratory Only |
| Capacity / revealed-pair bounds at n16 are .63068/.63344 for SIX and .68277/.68825 for A2+1500. | B:49–53 | Theoretical | analysis/reconciliation/phase1_interpretation_check.py:25–93, B/check.txt:6–7,88–89. Recomputed step+_same vs null60_down separately. | Confirmed |
| All six four-shell variants in T have dual limits below .80. Their raw fitted actions all exceed .05 false. | T:130–147 | Theoretical | T/dual.py:5–63, dual.csv:2–7. Maximum padded .73153. N independently tests the original four-shell design. | Exploratory Only |
| Long 500 helps on nodes (.59686), collapses on moved nodes (.34030/.09926). Short, both and 1000 alternatives do not rescue safety. | T:113–128 | Theoretical | T/replay.py:40–72, replay.csv:752–766,872–886,512–526,1232–1246,1592–1606,1952–1966. Direct source columns from X/source_aux_19.npz and source_aux_49.npz | Exploratory Only |
| Worst-row calibration reduces moved adverse false .110 → .020 on A2+1500. EVAL correct .44029 → .37241. Long 500 moved adverse .100 → .03071. | T:149–159 | Theoretical | T/localcal.csv:182–226,242–286,542–586,602–646, localcal.py:11–37. Recomputed chord projections and CAL cuts from signals. | Exploratory Only |
| Four- and nine-column exact rivals exist under linear baseline mixtures. Residual acceptance cannot exclude them. | B:11–39 | Theoretical | §4, B/interior.csv:2,13,26–27,43,49, witness1.5.csv:2–6, pass0.9_2.csv:2–12, verify.py:6–27 | Confirmed |
| Small-TV and sparse rivals bound all fixed allocations on the stated menu. No universal TV threshold. | T:15–69 | Theoretical | §4, T/audit.csv:2–8, search.py:7–31, allocation.py:43–47, compact_middle200_0.05.csv:2–15 and compact_pairmiddle0.15.csv:2–4 | Confirmed |
| Split ensembles, nearly fixed volume, equal first moments and added second moments settle physical ambiguity. | T:64–69 as probes | Theoretical | T/verification.txt:1–10, verify2.py:3–26, mobility.csv:50–53, mobility.py:48–53, compact_motion0.03_same.csv:2–15. Different subsets and restricted constraints. | Unverified |
| Quadratic resolved-voxel score survives new mixtures or calibration. False .01195 → .08695 at neighbor midpoints and .56325 with first-shell scale change. | T:71–93 | Theoretical | T/robust.csv:2–6, robust.py:4–23, testq.py:13–31. Replayed small_mean.txt on second ensemble half at the frozen cutoff. | Contradicted |
| Controlled b500 at 10/30 ms, motion .005 packing and .0125 log volume, absolute differential bias .0005 gives .8152/.0280. Doubling motion erases the training margin. | T:95–111,197–202 | Theoretical | T/facets.csv:219,315,319,362–541, facets.py:3–44, vertices.json:3–80. Reconstructed extrema from ensemble subset. | Exploratory Only |
| Full-mask refined A1/A2 reversals 76/91, 27/27 after both margins, 1/21 per arm between visits and 20/21 crossed. | R:47–78, B:45, O:55–57 | Primary | C/pi_update/sd_region_medians_allrois_rhoV2x.csv:2–467 and C/abstract/table1_retest_medians_rhoV2x.csv:2–467. Filter cortical_GM, align IDs, recompute paired signs and R:57 RMS margins. | Confirmed |
| Across-arm freezing agrees despite median false gaps 19.87/22.92 s⁻¹. Ordinary step positive in 301/369 and 344/369. | R:84–103, O:59 | Primary | X/controls_reproduction.json:18–23,45–50,82–121. Single-protocol freezing is distinct (X/expB/freezing_control.csv:2–8, S/s04_expB.py:101–121). | Confirmed |
| Sampled original-grid summary changes 73/91 → 54/91 and A1 repeat reversals 2/21 → 8/21. A2 changes 3/21 → 2/21. | K:29–47 | Primary | KX/sampled_cortex.csv:2–29, sampled_repeats.csv:2–15, ranking.py:2–13, repeat.py:2–9. Recomputed paired signs, ranks and dispersion (§4). | Confirmed |
| The A8 within-cortex rank correlation of .958 validates physical permeability or predicts subject ranks. | K:49–60 as a warning | Primary | KX/regions.csv:2–4, estimate.py:12–49. Map statistic supported. No independent flux measurement. | Unverified |
| Equal-label upward edges also have equal permeability. Transforming posterior means is sufficient. | K:11–27,64–85 argue against both | Theoretical | X/data_contract.json:1528–1537, X/panel_primary.csv:2–4916, KX/estimate.py:11–21, analysis/reconciliation/kappa_record_check.py:41–57, §4 | Contradicted |
| Selection can shift inferred times under another model. Matched b helped a SANDIX simulation. | B:143, R:236–238 | Literature | docs/papers/extracted/jallais_2026_bayesian_exchange_restriction.txt §4.2:151–154 and Fig. 8:128–133. dong_2025_sandix_high_gradient.txt supplement Fig. S10:1418–1421 | Confirmed |
| Precision design and recovery in impermeable cells provide relevant comparators. | R:239–240, O:98–106 | Literature | docs/papers/extracted/farooq_lenglet_2026_dmri_design.txt Methods, experimental design Eq. 1:76–81. kiselev_li_2026_fexi_neurons.txt Results, Impermeable Cells:184–199,250 | Confirmed |

The last two rows justify controls within the described regimes only. Claims about priority over BENCH, its microscopy extension, POLAR, sparse design or compatible-set inversion remain **[SECONDARY-UNVERIFIED]** (B:143, O:163). No decision below depends on those claims. Likewise I do not use an external dataset's putative availability as a reason to fund a study.

**Audit qualifications.** I used the already checked J (J:2–187,925–939, V:640–650), not the mixed report tables as primary authority. Calibration, adverse use, reoptimized bounds and rescore checks are separable from historical timing. The saved proximity graphs and noisy rates do not authenticate first views. Reproduce the wide/size panel explicitly, distinguish it from BROAD rival searches, add required repeats, use endpoint-specific curve units, isolate class filters, supply missing generators and check matched risk and signs directly before release. The noisy variants are incomplete by design (PR:81). H:119–128,144–158 also flags subset ranges, rounding, figure scope and the missing regeneration steps. They do not reverse the allocation decision. A trial shortcut for the standardized score changed a strict CAL boundary by a draw. Using the original quadrature implementation and an unrounded weighted cutoff reproduced the evaluated results. The later pilot N uses separate seeds for weights, cutoff and integration. References in earlier working notes to phase1_interpretation_check.py and kappa_record_check.py resolve directly under analysis/reconciliation/.

## 4. Conflict, drift and idea-fate crosswalk

### First decide what changed

**Label, tissue and readout.** For geometry $g$, the stored calibration is $k_{io}=\kappa a_g$ with $a_g=\langle A/V\rangle_g$ in µm⁻¹, permeability in µm/s and outward rate in s⁻¹. Check the candidate conversion $1000p_p\sqrt{D_0/(6\Delta t)}$ against the analytic label field first (KX/estimate.py:11–21, X/data_contract.json:1528–1537). At fixed geometry a fractional change transfers. At equal outward rate across different geometries, permeability need not agree. Using the supported original entry order in S/common.py:176–208, the 312 null60_up edges give permeability increases of 1.155–1.529%, unweighted median 1.434% (X/panel_primary.csv:2–4916, X/panel_summary.json:24–27). No inference about remote rivals follows.

For well-mixed stationary exponential pools only, detailed balance gives $f k_{io}=(1-f)k_{oi}$, one-way mean residence $1/k_{io}$ and two-way relaxation time $(1-f)/k_{io}$ in seconds. Here f is participating equilibrium water fraction. Spectator tissue, visibility and T₂ can change its relation to fitted fractions. A reciprocal ensemble label need not be mean residence. Apparent filter recovery depends on preparation, window, plateau and detector. None measures an active transport pathway by definition.

**What the human summaries add.** At each voxel use $E[k]=E[\kappa]E[a]+\operatorname{Cov}(\kappa,a)$. Transform atoms before averaging, then take the median across the same eligible voxels. Never divide regional medians. KX/sampled_cortex.csv:2–29 and sampled_repeats.csv:2–15 give 25 discordant-to-concordant switches and six in reverse. My calculation of first-visit sample SD divided by first-visit mean for short-time A1 falls from 3.91% for rate to 1.89% for permeability. Between-person SD divided by RMS within-person error $\sqrt{\mathrm{mean}(\Delta^2)/2}$ falls from 2.37 to 1.20. For A2 the latter goes from 2.24 to 2.16. This favors checking compression of between-person differences first. The sampled visits use independent voxel draws. The ratio includes visit bias and sampling noise and is not a reliability coefficient. Neither higher agreement nor a similar A8 image chooses the physically correct target.

**A new equal-mean-permeability challenge.** I recomputed the B and T witnesses by multiplying the original supported signal rows by their unrounded b0 shares. Assume linear addition, no exchange between environments during encoding and fixed visibility across settings. Start both worlds at U60. Compare U70 with V60. The first sample cancels from the mean discrepancy. For B/interior.csv the maximum absolute four-shell discrepancy is below $10^{-14}$, yet the baseline-weighted permeability moves from 118.45 to 138.19 or 116.29 µm/s. The latter is a decrease, not equality. Nine original columns give whitened distance 3.036 against this fixed rival. Reoptimizing produces another match below $10^{-14}$ on nine, at TV .649 (B/pass0.9_2.csv:2–12, B/verify.py:4–13). A concentrated four-shell alternative shares .846 at one node but uses extreme packing (B/witness1.5.csv:2–6). Identical conditional data laws remain identical after the same selection. A residual check cannot restore lost information.

For residual $r_j=U S_{70,j}-V S_{60,j}$, a fixed 192-direction allocation has $d\le\max_j|r_j|/(.005/(4\sqrt3))$ at n16. Sum the independent squared standardized differences and put all directions on the largest residual. The oracle's one-sided power is at most $\Phi(d-\Phi^{-1}(.95))$. This pointwise comparison does **not** bound a stratum average. With independent equal-variance Gaussian directions the strongest observation can also simulate a weaker shift by scaling the centered observation and adding noise. This adaptive extension fails with unknown angular means, correlated draws or changing visibility.

I indexed data/libraries/madi_dense_universal_remediated.npz by the original geometry and rate IDs, reading only selected vector rows and timing metadata. T/search.py:7–31 and T/allocation.py:43–47 define 22,364 positive-b rectangular settings with Δ>δ and nominal gradient ≤300 mT/m. T/compact_middle200_0.05.csv:2–15 gives $d_{\max}=1.77759$, power ≤.55280, TV .05. Giving both worlds the midpoint as first composition halves their respective TV, changing the fixed-composition step assumption. TV is displaced baseline signal mass, not tissue volume or a local motion limit.

**New deduction using those same inputs.** That V60 mean permeability misses U60 by only .00283 µm/s. With $p_g$ here denoting candidate **permeability** at label 60, transfer $(U-V)^\top p/(p_{127}-p_{242})=0.0000400761$ of V from node 242 to 127. Both were net recipients. Weights remain nonnegative, sum to one and preserve TV .05. I get equal means 115.31327 µm/s versus U70 at 134.53215 µm/s. Rechecking all columns gives $d_{\max}=1.78423$ and power ≤.55543. The 1500 signal remains above .115 for that rival. This explicitly rebuilds one null for a baseline-weighted **mean**. It says nothing about uniform component permeability or a median voxel endpoint. If mixtures vary with TE or compartment communication, simulate the changed law and redo the search.

### What survives and what would change it

The middle column distinguishes a failed test from an untested extension. The last column gives my decision, including a way to reverse it. Neither silence in R nor a later mention in a brainstorm counts as a verdict.

| Historical record and stated reason | Evidential reach and false success | Judgment today and discriminating check |
|---|---|---|
| R:8–13,84–103 retired discordance reduction after a common-weight counterexample. B:45 retains it. | Shared bias can preserve spread, repeat ranks and induce agreement at constant truth. | **Retire** agreement as a gate. **Keep** ordinary, fixed prior, cross-arm pooled leave-pair-out and single-arm freezing as adverse controls. Require true-change and fixed-label gains independently. |
| R:107–169 and O:65–72 proposed a posterior explanation. K:89–94 asks first for a full-mask target comparison. | The covariance with the likelihood score is an inverse sensitivity. A pair-specific symmetric split is descriptive. A median of derivatives or fit to median signals can reverse the voxel result. | **Merge** as a bounded diagnostic. Reproduce a spatially stratified nested pilot then full masks. Vary individual shells, common baseline and offsets, recompute voxel posteriors and medians after each intervention and average interaction orders. Predict held-out effects against high-b intensity. Drop the mechanism if it fails. |
| R:138–167 proposes size/count reweighting within packing bands and A8 weights. | Exact conditioning can leave singleton nodes. A8 reuses data. Changing unsupported mass can drive a result. | **Keep** bin-width and offset sweeps, occupancy, overlap and drift, leave both people and visits out of learned references. Use a fixed external reference for prediction and constant-packing transects if unstable. A8 stays a dependent diagnostic. |
| K:79–98 proposes target and prior tests. O:70–72 adds edge checks. | Uniform conditional density on identical mapped support is invariant with the Jacobian. Changing the wedge or geometry marginal changes the problem. | **Revive** paired fixed-κ and fixed-rate nulls with fresh off-grid truth. First check Jacobian invariance, then vary geometry mass, conditional density and common-support truncation separately. Compare equal-node, quadrature, log with explicit zero, boundary or capacity sensitivities. Track lost mass. Drop a gain tied to prior edges. |
| R:159–169, O:157–160 prioritize cheaper processing explanations. | Shrinkage, floor clipping, CSF and baseline division can mimic stable anatomy. One free-water atom does not model partial volume. | **Keep** measured residual covariance, separate thermal and discrepancy terms, bounded amplitude and Bretthorst floor, common support, explicit CSF mixtures and erosion. Compare matched real and magnitude data with averaging, phase and floor modeled. Check head position, gradient rotation, missing directions, motion, depth, curvature and B₁. Prefer a correction only after fresh truth and null improvement. |
| R:171–195 and O:165 nominated SIX against A3. PR:46–65 strengthens the competitors. | Phase 1 tests a finite powder-mean trade. The angular variance model cannot measure sampling anisotropy. Timing, b and count differ between human A1 and A2. | **Keep** I/P/Cnv and A3. **Defer** SIX, balanced rotated direction subsets and the separate 160-DWI A1/A2/A4 trial until a predicted gain survives actual common masks, TE, gradients, slew, duty, b0, ADC and overhead. MATCH stays numerical. More supported shells require new predictions and nuisance checks. |
| R:199–224 proposed fixed-gap loss, response and coverage. PR:38–65 chose information and calibrated sign gates. | A tolerable ADJ gap is not the earlier replacement gate. Direct signals, posterior probabilities and rate gaps have different units. | **Keep** signed D, null F, fixed 5 s⁻¹ and $Q_P=q_{.95}(\lvert F\rvert)/\mathrm{median}(D)$ for positive denominators, misses, ties, errors, refusals and coverage curves. **Defer** R:220–222 replacement and spread thresholds. Require a new prospective utility decision for direction-only or selected targets. |
| F:219 favors an estimator. B:55–80 and T:149–159 compare less expensive repairs. | Width, support, score, case prior and calibration can change together. Row protection costs sensitivity. Endpoints know possible truths. | **Keep** matched mean, standardized gap, posterior sign with ties explicit, unrestricted profile, endpoint profile and worst-CAL-row segment rule. Freeze one factor at a time. Compare pooled and row cuts at matched safety. Only train a joint-change classifier or sparse-change model if simple methods fail where a safe lower limit remains useful. |
| B:82–124 and H:170–179 separate low-weighting acquisition from selection. | A high conditional hit rate can come from losing low-amplitude comparisons. Interpolating and fitting the same chords rewards the model. | **Keep** independent eligibility and all-pair denominators, noiseless and measured ADC gates, inclusion flips, masked calibration, retained and missing mass. Reopen b1500 with funded equal-cost swaps, sham reallocation, noisy b0, scale and shell bias, actual intermediate geometries and the adverse family. |
| B:128–141 proposes compatible differences. B:173–180 favors the six-geometry witness. T:29–69 generalizes the rival. | Independent geometry fits may overfit noise. One compatible equality is insufficient for equivalence. Tight residuals can hide a rival. | **Pursue** fixed and refitted rivals, simplex, chord, triangle, TV and transport constraints justified externally. **Keep** the six-geometry comparison as a rescue test if extra columns help. Prefer the sparse test first for fewer independent entries and a direct long-scan challenge. |
| T/ideas.md:3–6, T:39–69, T/quick.py:24–60 and T:99–111 test allocation, two-shell and single-shell designs. | Dual signed coefficients, local projections and continuous direction allocation can fail after rounding, refitting or relaxing motion. Some broad searches stopped for runtime (T:193). | The initial chord-only search favored 15/40 b500 (T/two.csv:12–21). The richer movement set changed the preferred timing, so **defer** global optimization claims. **Keep** single, two and rounded sparse contrasts, repeat-best-shell, exact timing and allocation bounds. Reopen only if limits survive cost, thermal scaling and refitted full rival families. |
| T:95–111,195–202 favors a controlled perturbation. K:96 separates this use. | Low b may detect diffusivity, flow, perfusion, free water, T₂ or normalization. The best training margin barely covers the proposed drift. A chord is not a homogeneous intermediate geometry. | The first-half gap .003849 exceeds the sufficient margin $2(.0005)+(1.960+.842)\sqrt2(.005)/(4\sqrt3)$ by less than .00001 (T/facets.csv:219). **Defer** until external motion and drift limits exist. Then compare direct 10/30 b500 and 15/40 b500 and b1500 vertices, unchanged, reversed, doubled motion, triangle boundaries and shams. Lock thresholds before fresh signals. Kill on a converged unsafe or underpowered case. |
| T:64–93 and O:74–78 separate resolved structure, aggregation and prevalence. | Mean packing or log volume alone need not identify a mixture. Exact structural moments are optimistic. Quadratic features amplify bias, effective N is not voxel count. | **Revive** independently measured spread or resolved components as information. **Defer** quadratic scoring until stable under covariance, neighbors, within-voxel mixing and gain errors. Compare voxel-first, pooled and hierarchical summaries to the declared median. For prevalence use mixture twins, bounded indicator scores, spatial uncertainty and worst-case missing voxels. A tolerance band changes the target. |
| LO:53–72,114–115 and R:211–216,254–260 seek transfer beyond the bank. | One operating point or an underdetermined single-time fit cannot show portability. Region pairs share participants. | **Keep** secondary low/high rates, joint and opposing changes, wide/size, ANYRATE, OPP and refined challenges. Simulate two visits with empirical residuals, correlated, permuted and anticorrelated geometry and rates. Use weak regions and within-person hierarchies as controls. Replicate on informative multi-time schedules with converged finite pulses, posterior and multistart fits, alternate minima, transformed draws and new people/sites. Verify the proposed Uhl subsets and visit manifests before freezing predictions. Keep exposed magnitude cases secondary. Cluster visits by person and noise replicates by geometry. Refit learned references within splits and exclude duplicate-self comparisons. |
| R:188–195,258, B:147–151 and O:80–98 propose a signal fallback. | For one convex time-independent decay, common-weight means imply $C=S_{49}(4250)-1.4S_{19}(4750)+.4S_{19}(6000)\ge0$. Negative C challenges the joint assumptions. A positive sum of decays can change apparent rate with log-slope derivative equal to minus the tilted variance. Neither identity identifies membrane transport. | **Keep** C as a falsifier. Test matched-b versus fixed-gradient, low-b diffusivity/kurtosis cancellation, high-b tail and floor, angular harmonic and copying baselines. Test two-way low-b vs one-way stick loss only with independent fraction, adequate asymptotics and visibility. Vary the noise floor before assigning a dot pool. Compare raw noise-free crossings before fitting and predict a third timing. If crossings persist, use a named window endpoint. Fit one shared physical nuisance realization across windows, allowing calibrated visibility changes. |
| LO:31–52,111–113, O:96–98 propose soma, arbor, spine and leakage twins. | Restricted paths, beads, exterior disorder or a two-rate mixture can fit a sign. A null-compatible sealed case permits zero transport. No compatible case rejects the family. | **Keep** sealed apparent-rate distribution separate from a minimum compatible flux profile. Test matched volume, area and exterior, smooth/spiny, sealed/permeable, same-shape SDE and filter recovery, held-out widths, committed crossings and returns. Require convergence (analysis/connected_cell_validation/REPORT.md:63–78). |
| L1:17–37, L2:159–169, L3:311–364, LS:57–88, O:100–117 move from pooling and a shared clock to prediction and compression. | A:5,96,109–114 supports its sealed test. Relaxation mimics rejection. Common time and separable loadings are distinct. Rank one can hide multiple rates. | **Keep** projection/memory error, equal-delay differences, early/late anchors, independent plateau, no-filter references, reciprocal controls and held-out filters. Compare free loadings and multimode fits at matched size. **Defer** sparse matrix completion until hidden-middle prediction beats fixed and reciprocal sampling after pivot, repeat and refusal costs. |
| R:246–256, O:121–135 and analysis/astra_campaign/reports/post_campaign_ideas.md:173–189 compare numerical refinement and waveform redesign. | B-study:13–18 rejects a meaningful narrow-pulse advantage in scope. C-study:3,19,25–35 is inconclusive against the full gate. Accurate forward solves need not win inverse loss. A dramatic comparison against repeated DDE can hide a useful simple repeat. | **Revive** targeted refinement if the decision flips with numerics. Hide whole planes, charge probes, compare curvature and signed nuisance-projected errors against uniform, spline, signal-error and direct refits at boundaries. Keep repeated A, optimized DDE, transient kurtosis, matched spectral coordinates, higher moments, low-b leakage, tensor/angle and low-diffusivity sealed controls. Reopen only on incremental held-out value. |
| L3:341–376, LS:89–146, O:143–150 propose biological discriminators. | A fitted radius or volume can measure local confinement. A membrane and a neck with identical generators and emissions are indistinguishable under that reduction. | **Defer** anatomy to constant-packing and composition series with sphere, mesh, caliber and pulse checks. Test rival soma assignments by nonlinear branch refits, parallel/orthogonal encoding, spectral pairs and high-b repeats with blinded microscopy. For area plus recovery verify interface, fraction, visibility and short-time regime. Prefer crossed neck/wall standards with independent washout, sealed sensitivity and withheld width. |
| L1:47–57, LS:131–178, O:143–151, LO:119–127 preserve other endpoints. | Surface contact, domain count, turnover and apparent exchange can move without membrane permeability changing. Shared errors mimic temperature trends. | **Keep as controls** calibrated surface sink vs no sink, septum first-hit bounds vs long-time connectivity, RF/crusher/storage and reversed echo-order vs single-echo. **Defer** count, turnover products, osmotic rescue, temperature and current to independent anatomical, volume, energetic, repeat-covariance or circulation-reversal evidence. Retire ATP attribution, atlas novelty, unpaired scanner causality, speed, residual rank, peak counts, TE alone or summary tuning as success criteria. |

**Conditions for reopening the deferred physical proposals.** Domain count needs a finite-radius resolution prediction with a long-time positive control. Boundary contact needs unchanged geometry and independent leakage and relaxivity calibration. Validate turnover per cell and per tissue volume separately, forming products before aggregation. Require incremental held-out value over ADC, relaxation and anatomy. For osmotic rescue predict withheld intermediate extracellular fractions, substitution and washout with viability and energy controls. Temperature compensation needs disjoint windows and a fixed-pathway comparator. A current claim needs a reversible sign under circulation reversal with drift, polarity, flow and relaxation controls. These are separate experiments (O:144–151). The clinical waveform precision failure (analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md:13–21) does not answer them.

For the compatible-set control retain every feasible $b-a$ after minimizing the joint whitened squared residual over admissible compositions at rates a and b. Compare with the 95th percentile of the noise energy for the stacked coordinates, without subtracting fitted parameters. At the truth, the feasible residual is bounded by the noise energy if the covariance and forward set are correct. Keep disconnected sets. Empty means model or error-budget failure, mixed signs mean unresolved, and equivalence requires a nonempty set wholly within an independently chosen tolerance. Recheck conditional safety after selection. Shared nuisance variables cannot be freely reset by shell, timing or sample when physics couples them.

## 5. Three options and the strongest practical baseline

| Path | Scientific support and useful output | False success and separating test | Relative cost and decision |
|---|---|---|---|
| 1 · Minimal record update | Class 1 supports retaining a simpler comparator. R's paired human diagnostic asks why two fitted endpoints disagree. | A mask or geometry prior erases subject spread. Require prediction on new cases, fixed-target controls and visit scatter alongside agreement. | Low for reporting, moderate for full-mask refits. Do the corrections now. A mechanism memo alone leaves the experimenter without a prospective decision. |
| 2 · Conditional estimator and acquisition | A2+1500 sign, standardized and endpoint scores show real in-bank gains. Explore Cnv reallocation and the long-500 challenger separately. | Changed eligibility, row leakage or an exact interpolation family creates high apparent power. Test transferred cutoffs against direct off-grid, adverse and bias cases, fixed-cost parents and the original denominator. | Low for replay, substantial for credible validation. Keep baselines, withhold an estimator campaign. N excludes the full goal even in a favorable finite experiment. |
| 3 · Predict a limit and test how to escape it | N addresses stratum power. A sparse counterexample challenges pointwise specificity. A separate structural observation or controlled perturbation can change the experiment. | A contrived mixture fits a numerical artifact. Regenerate the frozen rival directly, test a pure positive, then let the rival refit. Require independent evidence for its admissibility. | A small forward panel first. Prefer this because either separation or ambiguity changes which information to buy. Kill the methods project if a simple rule makes the same reliable decisions on fresh challenges. |

**Strongest practical baseline depends on the purpose.** For Class 1 use P ORD with P REF as the best observed equal-budget fit, preserving its retrospective status. Keep I for information and Cnv for mean error. For a new specified-endpoint study, profile every adjacent segment at each permissible rate, allow independent positions, and give the winning direction its residual advantage over the better of equality and the reverse. Refuse if equality wins. Use the maximum weighted 97.5th percentile over CAL row × null cells. Compare the pooled cutoff, a fixed noise-energy cutoff and posterior sign on the same vectors. T/localcal.csv:242–286,602–646 shows why row protection is worth its power cost. For unrestricted rates use the full profile and compatible differences. A universal abstainer and a fixed signal contrast anchor the safety and complexity comparisons.

All comparisons price the same observations, baseline and screen. Under PR:26 and J:126325–126335,126479–126489 the planning time for 192 DWIs is 13.24 min before setup. A separate ADC acquisition raises the original to 15.39 min. No saving follows under fixed inclusion. Use actual direction tables, independent reconstruction covariance, shared baseline within visit, finite pulses, relaxation along exchanging paths and physical overhead for a scanner decision. Neither thermal n16 nor n64 means that many independent cortical voxels.

## 6. Smallest decisive next experiment

**Proposed gate.** Freeze the 85/15 sparse rival (nodes 177/236 versus 177/227) from T/compact_pairmiddle0.15.csv:2–4. Test a uniform 60→70 s⁻¹ outward-label step against constant 60 with changing b0 composition. Primary P, secondary SIX and A2+1500 at 192 DWIs, longer nine-column control at 512. Use n16, no ADC exclusions, 80% correct and ≤5% either-sign false per specified null. A one-sided oracle needs d* = 2.4865 (unrounded quantiles govern). Include pure, unchanged, reversed and adverse controls. Generate paired direct signals at both time-step resolutions in independent blocks, 72 vector batches initially and 144 total at most. Require simultaneous 95% limits including discretization. No production authorization is implied.

- If the P upper distance limit is below d*, refuse this pair for P. If longer or alternate measurements clear d* from below, challenge them with a refitted rival on development data and fresh validation. If all upper limits are below d*, seek external composition information or resolved observations.
- If the P lower limit exceeds d*, retire this specific obstruction for P. Reopen simple estimation only if fresh simultaneous power and safety limits clear both targets on all required cases. Kill a rule on a conclusive violation. Distance alone cannot advance a rule.
- If bounds straddle or touch d*, controls fail, or convergence is uncertain, use at most the one planned refinement, then record unresolved. No human ordering or protocol change follows from any branch.

**Why this pair.** Two environments per sample require only three unique geometries. U is .85 of 177 and .15 of 236, V substitutes 227 for 236. Its plausibility is an experimental question. From the original signals, my whitened distances are .650 for P, .579 for SIX, .574 for A2+1500 and 1.015 for the nine-column reference. For the pure 177 step against unchanged 177 the P distance is 5.148. Thus the seed of the test contains both a hard comparison and a potentially visible signal. The sparse witness also yields $d_{\max}=2.247$ on the dense menu. The proposed experiment checks just the listed protocols. It cannot validate the entire menu or give the mixture population weight. Inputs T/compact_pairmiddle0.15.csv:2–4, T/audit.csv:6, S/common.py:84–97,176–208,256–260,361, X/noisy/selection.json:8–13, B/verify.py:4–13.

**Lock the observation.** Use the listed nominal volumes and realized packings, check the realized distribution, untrimmed area-to-volume calibration and crossing convention independently. Direct δ=8 ms, Δ=19 ms at b=1500/2400/3450/4750/6000 and Δ=49 ms at 2300/4250/6750/9850 s/mm². Use 32 directions on 1500 and 2300 and 64 otherwise for the longer reference. Use the same waveform conventions and normalize by the same ideal b0. Verify zero-gradient unity, free diffusion, equilibrium flux balance and sealed-boundary behavior. P uses 19/2400, 19/6000 and 49/9850 at 64 each. SIX uses 32 on the six PR:10 columns. The thermal per-sample SD is $0.005\sqrt{64/N_j}/4$. Stack both samples, use the full declared covariance, subtract alternative and rival **means** and whiten. With common first sample its contribution to this distance vanishes. A shared noisy b0 would change that likelihood. Include a separate common-normalization and shell-specific gain stress with no claim of known scanner bias.

**Development stops at the archive.** Freeze code, formulas, seeds, caps, thresholds, masks, inclusion, node IDs, shell order and numerical tolerances before release. Use the original bank only for calibration, including the row rule and candidate bank with explicit support. Compare P ORD/REF, sign and row-calibrated endpoints on P. Recalibrate P on CAL only, never transplant the four-shell cutoff. Run the compatible-set refusal on both pure and mixture support. The challenge includes U60/U70 versus U60/V60 and their reversals, pure 177 step and null, U/U, V/V and U/V at each common rate 60, 65, 70. Treat composition-only change as the primary adverse null. Retain the old adverse row as a known stress outside the fresh inference. A new transport claim requires additional unseen geometry families. For that extension, re-estimate safety and power across independently generated families with simultaneous uncertainty and preserve failures. Do not extrapolate the fixed-pair binomial intervals. Do not refit rivals on the verification blocks or treat reversed samples as replicas.

**Cost and uncertainty.** Three geometries × three rates × four independent simulation blocks × two time steps gives 72 nine-column vector batches. Use the bank step and a halved step, coupled within block where feasible, with independent layouts and walker seeds across blocks. Double to eight blocks only at the second look. Time the first complete paired block before committing the balance. Budget roughly two analyst days for configuration and analysis plus measured compute at that cap. Actual wall time is unknown. Reuse each block across protocols. Archive joint contrasts and paired differences, including cross-rate and cross-shell covariance. Exact common entries cancel. Measurement noise remains distinct from simulator error.

Use joint block contrasts, not separate error bars on library atoms. Allocate .025 family error to forward uncertainty and .025 to scoring, split across both planned looks and all tested coordinates or outcomes by Bonferroni. For approximately Gaussian block means use two-sided t intervals for fine means and coarse-minus-fine differences. Require prespecified evidence of a convergent error order and a bound on the remaining fine-step bias. For example, under a justified leading-order law of order at least one half and negligible higher orders, add the upper absolute step difference divided by $\sqrt2-1$. Without such justification or credible block tails, report sensitivity only. Propagate the simultaneous box through whitening and norm extrema, preserving shared coordinates. Verify that the pure anchor clears the distance threshold and identical means cancel before interpreting a negative.

For a fixed pair, Gaussian likelihood ratios give the oracle test exactly. For fitted rules start with 10,000 independent synthetic noise pairs per case per look at the estimated means. Use simultaneous one-sided binomial limits, increasing upper risks and decreasing lower powers by the maximum Gaussian total variation $2\Phi(\delta/2)-1$ for a possible whitened mean error of norm δ from the confidence box. This protects a fixed rule under the specified common covariance. Report correct, wrong, refusal, ties, errors, false calls and coverage over all eligible pairs. Failures count against power and safety. If the numerical allowance swamps a score, withhold that score. Keep sensitivity runs descriptive. The PI may prefer another target, in which case rebuild the two worlds and freeze the altered cost and error contract first.

## 7. What remains unproven

- **[BLOCKER - NEEDS PI DECISION] Target and loss.** Is the priority a controlled uniform efflux change, a fixed-population regional median or a permeability functional? The recommended test uses the first as an engineering challenge. The tolerable risk, effect size and value of refusal require approval. The old continuous-response gates and a direction-only task cannot silently substitute for one another.
- **[BLOCKER - NEEDS PI DECISION] Admissibility.** Does the intended use allow the sparse redistribution at fixed b0 visibility? If excluded, require independent support for a narrower family before adopting the low-b alternative. A selected dictionary counterexample cannot establish anatomical prevalence.
- **[BLOCKER - NEEDS PI DECISION] Resources.** Approve the paired simulation cap and independent verification before launch. This review commits no cluster, scanner or cohort resources.

There is no measured human rate truth, validated whole-region safety threshold, independent explanation of the ranking inversion, recovery of a general continuous magnitude, proof of optimal acquisition, calibrated timing-pair MC correction, or evidence of a membrane-specific mechanism. N certifies an ideal finite calculation within numerical sampling uncertainty. A different case distribution, direction-resolved data, extra baselines, a realistic spatial noise process or an eligibility-defined population changes it. Neither a sampler nor a prior creates observables missing from identical data laws. A useful methods paper still needs a prospective decision that a simpler measurement, mean-error or precision comparison would have missed.

## 8. Proposed decision record updates

The companion diff appends a single dated proposal to R and preserves the historical baseline. Its source key points to this dossier.

| Proposed change | Reason and return condition |
|---|---|
| Add final Class 1 disposition and frozen comparators. Close the open SIX funding question for this screen. | Margins failed, equivalence tolerance passed. Return only on a robust, useful gain against strong fixed-cost alternatives and independent controls. |
| Correct Branch 7 and retain C only for signal diagnostics. Record both Branch 3 readings, numerical dependence and the original Branch 4/6 decisions. | Avoid the same-shell tie, preserve the gate and keep a new bound separate from frozen decisions. Reopen after genuine matched-risk and numerical evidence. |
| Deprecate complete holdout, matched TW and ceiling-minus-ORD claims. Add N and its stress test. | A different decision can work on exact nodes yet break its safety promise. Require transferred calibration and paired forward evidence. |
| Separate Amendment A1, account for cost and declare ADC policy. | Post-exposure selection, a replay extension and a negative ORD change rule out a general replacement claim. Reopen only with independent equal-cost evaluation. |
| Restore target-specific nulls, voxel-first checks, shared nuisances, row calibration and refusal. Keep agreement, geometry freezing and a longer reference out of the success definition. | Compression, prior support, mixtures and true window differences remain alternatives. Withdraw mechanisms that fail prospective prediction. |
| Add the capped verification gate, its three outcomes and PI decisions. Defer optimization, low-b translation and human ordering. | A verified obstruction changes the next observation. Separation reopens only controlled scoring. An inconclusive result stops at the cap. |

No patch to sealed studies, retrospective results or the official root decision log is proposed.
