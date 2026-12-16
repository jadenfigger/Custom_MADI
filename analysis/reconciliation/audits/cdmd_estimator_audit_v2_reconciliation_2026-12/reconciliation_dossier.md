# CDMD estimator audit v2 | Stage 2 reconciliation | 2026-12-15

Routing note — use `analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/` as `<RECON_DIR>` to keep Phase 1 separate.

## 1. Executive verdict

**Propose retracting the claim that packing-band redistribution robustly explains the human ranking inversion.** Keep the observed inversion and the signed response to perturbing a high-b shell. These answer different questions.  
No eligible processing change passes. Withhold the acquisition comparison for these estimators. Even the best reduction in reversals leaves frequent false differences when only simulated geometry changes.  
Long term, keep asking which directional differences can be defended. For now, stop. If the PI needs to distinguish lack of support from an unstable decomposition, the smallest follow-up is a stored-array diagnostic (§6). It cannot validate exchange in people.  
**PI decision** — accept or decline the scoped retraction and hold. This document authorizes no work.

## 2. Rulings on audit findings

Paths below use [S](../../../2026-12-14_cdmd_estimator_audit_v2/) for the study, [B](../cdmd_estimator_audit_v2_blind_2026-12/) for Stage 1, [R](../../../../research_decision_record.md) for the decision record and [W](../../working_notes/) for notes. P = S/prereg.md, A = B/cdmd_estimator_audit_v2_blind_audit.md, O = B/verify_output.txt, L = B/independent_branches.json. Line numbers are one-based.

Stage 1 at `e8a140e` disclosed exposure to V4 and integrity hints and a draft verification run (A:34–60). The lock SHA-256 matches A:35. Credit independent recomputation with **partial blinding**. I had the routing summary up front. My provisional reading before R was that the support problem made attribution inconclusive. R:108,163–170 and P:257–262 require a stronger action on the claim itself. Withdraw the explanation while preserving the local response as a separate finding. R:375–380 also resolves the apparent choice still offered at the end of S/REPORT.md.

**Medium findings** (all three, A:194–217). No High finding was listed.

1. **Support sensitivity sustained.** Class 1 fails the full grid by span, despite low primary unsupported mass. The reference replaces conditional rates within bands while keeping each voxel’s masses. At poor support, retaining own values restores the original answer. Dropping almost everything can erase differences or produce ties, which never count as reversals (B/verify_cdmd_estimator_audit_v2.py:97–101,1035–1046). Neither extreme validates a ranking. The post hoc breakdown below explains leverage. It cannot redefine the gate.
2. **V4 classification sustained.** For sub-009, D19 b6000 s/mm², the 95th percentile of paired absolute second-order gap/noise ratios is 0.250543 against 0.25. Dividing separate percentiles gives 0.155537 and loses voxel pairing (S/raw/A/noise/sub-009_ses-01.npz, keys in code, O:62, P:180). Keep the implemented paired statistic. Thermal calibration and variance clipping limit generalization. No retrospective switch.
3. **V4 invalid as computed.** Across first visits, 16 arm files have nonfinite rows, exactly at nonpositive magnitude baselines (S/raw/B/variants, O:19–50, L:B0/B3). This is an independent defect even under a passing bound. The global integrity flag remains FAIL. R:378 confines its consequences to Class 2. No exclusions, refit or deviation 3. The origin of the zeros is unknown.

**Other findings** (A:218–247). Preserve the initial STOP-T and subsequent authorized tolerance correction in provenance. The verifier robustness change and pause/resume are covered by R:375–377. The cumulative watchdog is unauditable. Future jobs should persist elapsed time. Freeze the unsupported-mass population, retention denominator, SNR mask, regional random stream and sampling without replacement in any successor. Use the executed validation draw in S/config/audit_config.json:25 over ambiguous P:67. Region draws differ between verifiers, so quote O’s stream throughout. V4 binning error and exploratory V4u sensitivity warrant no promotion. No change to sealed code.

## 3. Evidence and claim audit

Opposite means two participants reverse order between A1 (19 ms) and A2 (49 ms) after taking regional medians of voxel posterior means. Ties stay in the denominator. The 91 pairs share 14 participants. They are dependent. S/MANIFEST.md:3–32 governs classes.

| Claim | Origin | Class | Verified source | Status |
|---|---|---|---|---|
| Full cortex 76/91 opposite, nested 4,096-voxel sample 79/91 | Replay and sampling | 1 | S/raw/A/replay and perturb, O:65–80, L:A2–A4 | Reproduced. Use sample for variant comparisons |
| Adding 0.001 normalized high-b signal raises A1 and lowers A2, subtracting reverses both. All 14 first visits per sign and arm, geometry-share criterion passes all six schemes | P:242–250 | 1 | S/raw/A/fullmask and perturb, O:88–97, L:A10 | Local perturbation survives. No STOP-S redirect. Other perturbations descriptive, O:126–135 |
| Cross-arm reference 17/91 primary, median unsupported 0.00367. Grid 0–79 exceeds allowed span 15 | P:144–156,257–262 | 1 | S/raw/B/step3, O:145–185, L:B2 | Unstable. Primary mass passes 0.10 |
| A8 exact geometry weighting gives 2/91, band analogue 66–75/91, prior freezing 10/91 | P:157–159 | 1 | Same files, O:145, L:B2 | Geometry resolution matters. Shared A8 data and adverse freezing can manufacture agreement |
| V0 baseline, V1 thermal plus discrepancy, V2 bounded baseline, V3 Bretthorst give 79, 74, 78, 62 opposite of 91 | P:263–270 | 1 | S/raw/B/variants, O:191–194, L:B3 | All exceed 45. No processing priority |
| Both arms recover every simulated direction under each eligible variant. A1 geometry false-gap fractions in that order are 1.000, 1.000, 1.000, 0.295 versus cap 0.05 | P:200–209,271–274 | 1 | S/raw/{A/controls/controlsA,B/controls/controlsB}.npz, O:204–208,219–223,243 | Acquisition gate fails for every variant |
| CSF mixtures challenge specificity. Only first erosion in caudate, putamen and cerebellar cortex qualifies among eroded masks | P:275–276 | 1 | O:214–218,229–233,248–257, L:B5–B6 | Support only. Neither diagnoses cortical contamination |
| Cortical erosion, secondary widths/bounds, V4 family, voxel controls and post-run diagnostics | S/MANIFEST.md:20 onward | 2 | O:195–200,234–243,248–249, A:182–191 | Exploratory only. V4 unusable |
| Report decision and open integrity question | S/REPORT.md:193 onward | 3 | Branches above and R:378–380 | Branch summary supported. Integrity question superseded |

The control step is 60 to 70 s⁻¹ and its reverse. Correct sign can coexist with strong compression. With V0 at ceiling, the rule requires a 25% slope increase in **both** arms and at most 0.01 recovery loss, alongside the false-gap safeguard. V3 improves A2 slope from 0.068 to 0.183 while A1 falls from 0.259 to 0.206 (O:204,208,219,223). A1 alone also defeats the acquisition gate despite recovery above 0.80. These are internal dictionary controls with arm-specific margins, not human error probabilities or a trial of the separate refusal rule.

**Exploratory calculation on Class 1 rows, no vote.** Across widths, offsets and treatments, cutoff 0.001 gives 12–15 opposite, 0.01 gives 13–49 and 0.05 gives 0–79. Excluding width 0.01 narrows the middle range to 13–17 but leaves the last at 0–79 (O:149–185). Thus dropping only the highest cutoff still fails. Selecting the lowest cutoff after seeing this would answer a different question.

<details>
<summary>Read-only reproduction from repository root with PYTHONDONTWRITEBYTECODE=1</summary>

Uses the committed Stage 1 functions without invoking their file-writing entry point. The Stage A sign and scheme counts come from the lock cross-checked against O:89–97. Stage 2 recomputes the cortical grid, variant ranks, affected files, limiting shell and control decisions from stored arrays. The V0 medians supply the consistency check for the grid. No independent refitting.

```python
from pathlib import Path
import sys, json, numpy as np
b = Path("analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12")
sys.path.insert(0, str(b.resolve()))
import verify_cdmd_estimator_audit_v2 as v
v.log = lambda *args: None
lock = json.loads((b/"independent_branches.json").read_text())["class1"]
names = v.CFG["variants"]["class1"][:4]
med = {k:[[],[]] for k in names}
pa, bad = {}, 0
for s, visit in [(s,"ses-01") for s in v.FIRST]:
    for i,a in enumerate(v.ARMS):
        with np.load(v.RAW/f"B/variants/{s}_{visit}_{a}.npz") as z:
            invalid = ~np.isfinite(z["V4_magnitude_rician"]).all(1)
            assert np.array_equal(invalid,z["s0_mag"]<=0)
            bad += int(invalid.any())
            for k in names:
                med[k][i].append(np.median(z[k][z["region"]==0,0]))
            pa[s,visit,a]={"medians":{"cortical_GM":{"reference":med[names[0]][i][-1]}}}
rows = {k:{"opposite":int(v.opp_count(*x))} for k,x in med.items()}
print(rows,bad)
with np.load(v.RAW/"A/noise/sub-009_ses-01.npz") as z:
    p="jensen_D19_b6000_"
    x,y=abs(z[p+"second"]),z[p+"shell_noise"]
    print(np.quantile(x/y,.95),np.quantile(x,.95)/np.quantile(y,.95))
v.REGIONS=["cortical_GM"]
g=v.step3_section(pa)
print(g["cortex_range"],g["primary"],g["a8"],g["priorfrozen"])
for cut in ("0.001","0.01","0.05"):
    for wide in (False,True):
        c=[d["opposite"] for k,d in g["combos"].items()
           if k.split("|")[2]==cut and (not wide or "w0.01_" not in k)]
        print(cut,wide,min(c),max(c))
ctl=v.controls_section(False,rows)
for k in names:
    print(k,[(m["recovery"],m["slope"],m["false_geometry"]) for m in
             (ctl["metrics"][a+"|"+k] for a in v.ARMS)])
print(ctl["branch1_flag"],ctl["acquisition_justified"])
assert ctl["acquisition_justified"]=={k:False for k in names}
assert g["cortex_range"]==lock["B2_step3_attribution"]["cortex_range"]
print(lock["A10_mechanism"]["M1_counts"],lock["A10_mechanism"]["M2_schemes"])
```

</details>

## 4. Conflict, drift and idea fate

| Historical reason | Evidential reach today | Judgment and reversal condition |
|---|---|---|
| R:106–108,154,163–170 sought a voxel explanation of a proxy response | A local shell change moves geometry weights. Between people, many shells, shared baseline, partial volume and fit discrepancy may move together | Retain response as diagnostic. Retract robust packing attribution. Reopen only with adequate support, preserved differences and independent nuisance challenges |
| R:81–105,164–168 warned that freezing geometry can align rankings | Low reversal counts under shared weights neither identify a true order nor show a transferable score | Keep A8 and prior freezing as controls. Require an external frozen reference and known-change specificity before use |
| R:165–170 separated processing repair from acquisition choice | Eligible variants fail. Matched calibrated magnitude remains unresolved. Erosion selects different tissue | Defer repair until independent calibration, mask accounting and both gates pass. Keep the trust floor off and forbid agreement tuning |
| W/kappa_and_kio.md:79–98 proposed permeability and covariance checks | Changing the estimand changes weighting and prior sensitivity. No permeability validation here | Support role only. Compute the expectation of the voxel product including covariance before regional aggregation. Require separate fixed-permeability and fixed-rate controls and repeats |
| W/estimator_brainstorm/notes.md final hypotheses and round2/ideas.md:3–6 proposed pairwise rivals, independent geometry constraints and mixture tests | Neither a single-clock model nor the relative contributions of estimator, acquisition and model are identified | Defer rival testing until authorized independent off-grid and mixture challenges. Retain voxel heterogeneity. Never define admissibility by a successful fit |
| W/open_problems_and_ideas.md §§2–6 and R:304–327 considered mixed triplets, SIX, direct contrast, richer waveforms and refusal | This audit did not compare those designs. P remains the practical simulation baseline. The simple contrast is a check. SIX and the low-b amendment gain no confirmation | Preserve Phase 1 disposition and Block 1 Hold (R:346–348). Reopen design work only for independent useful gains against strong equal-cost controls. New waveforms, multiple clocks, relaxation and readout-specific hypotheses need separate discriminating data |
| W/estimator_brainstorm/round2/round2.md §§2–5 proposed controlled paired changes | Stable composition within a specimen is a different assumption from comparing people | Defer until composition drift and differential signal bias can be independently bounded. No transfer to cortical ordering |

The target here is the dictionary outward rate k_io (s⁻¹). Its reciprocal is a one-way residence time under a single constant escape rate. Two-way exchange includes the reverse rate. Apparent recovery (AXR, s⁻¹) is a separate observable. Permeability κ (length/time) needs a surface-to-volume factor to yield a rate in the corresponding model. None is interchangeable by relabeling. No external literature claim drives this ruling.

## 5. Options and strongest practical baseline

Use V0 on identical voxels as the processing baseline and V3 as the strongest eligible challenger on reversals and A1 geometry specificity. P is a comparator for a future design study only.

| Path | Apparent success that could mislead | Discriminating check and tradeoff |
|---|---|---|
| Incremental support diagnostic | Almost no reversals because scores collapse to ties | Quantify supported mass, ties and retained spread on the same pairs. Cheapest explanation of instability, limited to the estimator |
| Paired permeability and rate analysis with rival-aware decisions | A changed prior or attenuated response makes permeability look stable | Preserve voxel covariance, compare matched priors and challenge both fixed-target nulls and known steps off grid. More interpretable only if specificity survives |
| Controlled within-specimen contrast | A composition shift mimics the intervention | Independent composition measurement, sham and reversed perturbation with shared calibration. Stronger control at the cost of changing the scientific population and question |

Choose hold now. Only the first path can resolve the narrow support question with already stored summaries. If the PI needs biological accuracy, skip that diagnostic. None of these data provide that answer.

## 6. Smallest decisive next experiment, proposed only

**Question.** Can unsupported bands alone account for the observed sensitivity to how those bands are treated? Use S/raw/B/step3 first visits only. Local CPU, one pass over stored band arrays, no fitting or new simulations. Cap a future run at one CPU-hour. This is a proposed budget, not a measured runtime.

Freeze all existing schemes and cutoffs. For each pair train on the other participants only, both arms equally weighted, with all visits of the pair excluded. Compare retained-own and renormalized results against unmodified V0 and a deliberately constant conditional rate as a collapse control. Never treat the already inspected cohort as independent confirmation.

For each voxel with unsupported mass u and positive supported mass, retained minus renormalized equals u times the difference between the unsupported own mean and supported reference mean (s⁻¹). Set the difference to zero at u = 0. At u = 1 flag undefined and report coverage, never impute agreement. Reaggregate each arm by its voxel median. Bound each regional change by the maximum absolute voxel difference, then sum the two participants’ bounds for each arm. An original retained-own gap larger in magnitude than this sum cannot change sign under renormalization. Report ties, undefined pairs, arm-specific gaps, spread and participant deletions. Keep common nuisances paired across arms.

- **Support explanation sufficient for treatment sensitivity** if switches localize to unsupported cases and the same well-supported pairs retain order across schemes. Require at most 10% unsupported mass per voxel in each pair-arm for this diagnostic subset, fixed before analysis. Show all exclusions. This cannot restore the preregistered claim.
- **Against support alone** if fully supported pairs reverse across schemes even with no dropped mass. A switch exceeding the mathematical bound instead kills the implementation and triggers review.
- **Ambiguous** if support is incomplete, few informative gaps remain, ties dominate or the bound is loose. Stop without cutoff searches. No predictive scoring, deployment or acquisition change.

## 7. What remains unproven

Input hashes across jobs do not establish original signal assembly, segmentation or independent noise calibration. Stored posteriors permit regional checks but the noisy control inputs were unavailable. V2/V3 implementation spot checks reused the fitter (A:95–97,239–247). Motion and head position remain unresolved (S/REPORT.md:193–201). A retrospective decomposition cannot establish subject-level prediction, anatomical causation, universal impossibility or which arm is biologically right.

**[BLOCKER - NEEDS PI DECISION]** Whether to adopt the scoped §4.1 ruling. Any follow-up requires separate authorization. Recommend no launch. Keep the existing prohibitions on new Monte Carlo, decision-rule testing, ds008771 image access or fitting, step 5 and human protocol advice.

## 8. Proposed decision-record updates

[proposed_rdr_patch.diff](proposed_rdr_patch.diff) appends a proposed entry only. It retains local sensitivity, retracts the robust explanation, advances no variant and withholds the comparison for the tested estimators. It leaves earlier rulings intact. Preserve both deliverables together before independent replay and a fresh briefing. No acceptance is implied.
