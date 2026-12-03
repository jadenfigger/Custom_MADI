# MADI cleanup and protocol-optimization recommendations

2026-09-26. Specification and proposed decisions only. No cleanup, analysis execution, build change or optimizer implementation was performed. The separate user-authorized preservation commit is `1b79968` on `main`. The evidence labels and scope are defined in `project_state_report.md`. A recommendation is a proposed choice, not an assertion that the underlying science is settled.

## B1. Executive summary

**INFERRED recommendation:** Preserve the current project, establish one reproducible comparison baseline, and evolve the existing adaptive optimizer into a configurable, auditable tool. Building another independent Fisher implementation would add to the present numerical drift. Evidence: the current adaptive source, saved runs, notebook evaluation paths and Phase-2/3 reproduction records catalogued in report A6 and A9.

**VERIFIED:** The latest analysis is now committed under the repository's existing author identity. This resolves its uncommitted status, not the distinction between the user's Windows account and this task's sandbox account. A repository-specific `safe.directory` override let read/commit operations proceed without changing ownership or weakening trust for all repositories. No persistent wildcard trust setting or recursive ownership change is recommended. The generated adaptive outputs remain ignored and locally preserved.

**INFERRED recommendation:** Keep historical execution profiles immutable. Phase 2 should remain reproducible exactly with its original selection, dtype, tie-breaking and S0 assumptions. A new scientific profile can optimize with finite amplitude precision, scanner-calibrated timing and a declared tissue population. Compare the profiles as different experiments, with one variable changed at a time where possible. Evidence: Phase-2 primary fixed-S0 search versus adaptive marginalized search, report A6.

**INFERRED recommendation:** Do sensitivity work before selecting a protocol for an experiment. The present evidence supports the value of more than one timing pair under certain budgets, but does not establish a universal optimum. The median objective, derivative uncertainty, S0 treatment, TE/T2, hardware limits and feasible scan time can all change the choice. Existing adaptive runs are a useful starting point, not the completion of planned estimator-efficiency or clinical validation work.

**INFERRED recommendation:** Avoid moves in the first cleanup pass. Preserve frozen build files, all verification assets, fitting procedures, every phase script, combined notebooks, manifold explorer and adaptive analysis. Extract shared consumer logic only after reproduction checks exist. A future deletion policy needs Jaden's decision because INDEX explicitly says nothing is deleted. No file has enough evidence for a REMOVE disposition in this audit.

## B2. Cleanup, preservation and Windows migration

### File dispositions and policy

**VERIFIED:** Every row of `file_inventory.csv` has exactly one disposition: KEEP-FROZEN, KEEP or ASK in this pass. All required categories are preserved. The complete CSV is the file-by-file cleanup plan, including purpose, imports, reverse imports, literal path references and evidence. ASK means retain until the missing evidence is obtained, not a pending request that stops this audit. No REMOVE is proposed; the absence of a static reference cannot prove no external/provenance dependency.

**INFERRED recommendation:** Use CONSOLIDATE later for duplicate live mathematical responsibilities, not as a reason to erase a notebook or historical result. Candidates are the combined notebook's evaluator, adaptive scoring/masking and explorer-specific evaluation around `madi.fisher_crlb`; their source files remain KEEP. Preserve historical Phase-2 arithmetic under a compatibility profile before routing new analyses to consolidated functions. `analysis/prod_inter_fisher_analysis.ipynb` is historical duplicated analysis, and should remain readable even if future live code stops relying on it. Sources: inventory DUPLICATE row and report A9.

**Owner decision, options:** (1) keep the current no-deletion rule, with clear active entry points and archive labels; or (2) adopt a future policy permitting deletion of proven unreferenced scratch after a pre-cleanup commit/tag and independent backup. Option 1 minimizes provenance risk but leaves clutter. Option 2 reduces clutter but needs evidence covering imports, text paths, executed commands, notebooks, configs, manifests and external workflows. A Git tag is insufficient for ignored results or raw data. Executed records must remain unchanged in provenance; stale plans need a superseder note. Sources: `docs/INDEX.md` opening conventions and user request.

### Conflicts with INDEX and existing contracts

| Conflict | Proposed handling; owner decision where needed |
|---|---|
| User interest in removal vs “Nothing is deleted” | Retain everything now. Adopt or reject a future deletion exception explicitly. |
| New layout vs immutable execution provenance | Do not rewrite recorded commands/hashes. Prefer new wrappers and aliases; archive executed records unchanged and stale plans with explicit superseders. |
| Consolidation vs frozen build provenance | Freeze mixed build/consumer files conservatively. Put adapters outside them; any consumer-boundary change needs a narrowly defined later review. Never change simulator/build behavior. |
| Central config vs immutable historical settings | Prereg remains the default authority; save versioned resolved run configs and historical profiles. Never reinterpret old output using today's defaults. |
| Smaller search domain vs full-substrate convention | Restrict candidates and evaluation nodes only in a declared conditional analysis. Keep all stored columns represented by the reusable substrate and fail on missing requested columns. |
| New optimizer settings vs matching amendment logs | Draft amendments below, then add matching plan/JSON entries in a future approved documentation change. Current adaptive settings are not silently promoted to preregistration. |
| Windows migration vs historical POSIX commands | Retain source commands as evidence, add native wrappers and a path map. Sol execution remains POSIX/SLURM. |
| CURRENT designation vs known defective saved output | Current can remain an active reference with explicit limitations; issue corrected products under new IDs, not replacement of historical evidence. |
| Request for bit-exact Phase2 optima vs new arithmetic | Require an exact compatibility path first. Use a separate tolerance-tested scientific path for new dtypes, summation, PD rules or amplitude objectives. |

### Target layout and path impact

**Proposal:** This is a destination architecture, not a list of authorized moves. In the first implementation stage, all existing paths stay valid. The only additions are new live wrappers/modules/configs; there are therefore no concrete rename/move operations in this plan. If a later stage proposes a move, its review must enumerate every old-path reference using the inventory's `path references`, `imported by`, recorded commands and external-owner input. Dynamic/external references are currently UNKNOWN. Do not claim the literal list is complete.

```text
madi/                           Existing frozen build files remain in place
  fisher_crlb.py                Shared live mathematics
  protocol_design/              New live configuration, evaluator and search modules
configs/
  paths.example.json            Native Windows artifact/substrate roots
  protocol_design/              Versioned analysis profiles and sensitivity grids
scripts/                        Existing historical entry points remain valid
  windows/                     New local wrappers, including fit-input adaptation
  sol/                         Dedicated new Sol wrappers and submission documentation
analysis/                      Preserve combined/core/heatmap notebooks and exploratory work
tools/manifold_explorer/        Preserve current explorer
runs/protocol_design/           Small registry and per-run resolved manifests
artifacts/                     External/configured root for large derived products
tests/                         Preserve and extend consumer/math acceptance coverage
docs/provenance/                Immutable executed evidence
docs/archive/                  Superseded plans with named replacements
```

**INFERRED recommendation:** Dedicated `scripts/sol/` wrappers can reference the existing frozen build scripts, so a Sol area need not require physically moving them. Similarly, new CLI aliases can route to unchanged phase scripts. Only after path-reference review should live, nonfrozen files be considered for moves. Sources: inventory references and INDEX provenance convention.

### Ordered Windows checklist

1. **Technical default:** define one path configuration for native Windows roots, expand with `pathlib.Path`, validate readability and full `ColumnDomain` before scoring. Preserve stored canonical column IDs. Keep machine paths out of scientific cache identity. Check: small manifests resolve and missing roots produce actionable errors, without reading multi-GB members.
2. **Technical default:** provide a Windows fit-input wrapper that accepts separate timing/path fields or structured scan records. It can use safe relative paths/workspace staging conventions for the existing CLI without changing frozen source. Check: an absolute drive path, UNC path and path containing spaces reach the same intended input; no unquoted shell construction. Evidence: `scripts/fit_data.py:611` colon grammar.
3. **Technical default:** replace local bash orchestration with Python or PowerShell wrappers, preserving the original commands as provenance. Declare native alternatives or an explicit external environment for FSL/TumorSynth steps; do not silently call WSL while claiming a fully native workflow. Check: dry-run commands and a later small authorized fixture pipeline.
4. **Technical default:** establish one environment specification with optional GPU, viewer, plotting and workbook-export groups. Pin after a known-good Windows installation is measured, not by guessing versions here. Check: dependency import and optional-feature diagnostics in a later execution pass. Frozen Sol runtime remains documented separately.
5. **Technical default:** future parallel entry points use `if __name__ == '__main__'`, picklable top-level workers and explicit multiprocessing context. No specific fork defect was proved here. Check: a tiny Windows spawn job in later validation.
6. **Technical default:** propose `.gitattributes` with LF for `.sh`/`.sbatch`, explicit text handling and binary declarations for NPZ/NIfTI/images/workbooks. Review its scope without normalizing the frozen tree. Check: staged diff contains only intended live files and no mass line-ending churn.
7. **Technical default:** use the bounded column reader outside frozen loaders; memory-map extracted NPY caches, not NPZ members by assumption. Check: small-column requests have bounded allocation and match known columns. Evidence: explorer `KNOWN_ISSUES.md` and reader implementation.

### Small implementation stages and acceptance checks

| Stage | Work proposed | Evidence/check before proceeding |
|---|---|---|
| 0 | Preserve source and generated results independently | Source commit exists; ignored artifact backup/registry still needs a policy. No cleanup yet. |
| 1 | Recover readable full-domain manifests and historical Phase2 outputs on Windows | Exact library/substrate identity, complete ColumnDomain and expected overlap IDs; no masked extraction. |
| 2 | Add historical compatibility evaluator/profile | Reproduce all four Phase3-rechecked Phase2 optima and saved maps bit-exactly; single-delta section-6 assertions remain valid. Do not substitute the adaptive local comparison. |
| 3 | Add a small exhaustive b-subset oracle and budget tests | Quantify greedy gap; independent raw sums vs shared evaluator; repeat doubling, nuisance Schur and invalid-domain checks. |
| 4 | Consolidate live consumer mathematics behind wrappers | Same profile produces same scores, PD masks, tie order and outputs; fixed/marginal bounds agree with direct augmented Fisher inversion. |
| 5 | Generalize existing adaptive config and record identities | T2/offset are genuine options; saved resolved config round-trips; old runs remain interpretable. |
| 6 | Run preregistered sensitivity and finalist validation | Cross-evaluate every winner under every science profile; full-node validation after coarse screening; report objective regret and failure fraction. |
| 7 | Execute planned estimator-efficiency/model-mismatch work | Phase5 matching bound/likelihood and declared tissue/acquisition; Phase4 replication as separately approved. |
| 8 | Consider moves/archive/removal | Per-path reference and provenance review, backup, owner policy decision, then rerun affected acceptance anchors. |

These are future checks, not tests run during this audit.

## B3. Understanding and choosing the Fisher settings

The derivations below are **INFERRED mathematical explanations** of the inspected model. They specify assumptions explicitly. Repo evidence for tried values is `fim_knobs.csv` and the run ledger. The Gaussian and Schur primitives are in `madi/fisher_crlb.py`; historical aggregation is in `scripts/run_fisher_phase2.py:201-237`.

### 1. Parameters, units and interest versus nuisance

Let theta=(log rho, log V, k), and let j_c be the derivative of normalized signal s_c with respect to theta. A small displacement gives ds_c approximately j_c^T dtheta. Log coordinates make dlog rho approximately drho/rho, so their standard-deviation bounds already describe small relative errors. Exchange remains linear. For a relative exchange scale k_ref, set dtheta=D dz with D=diag(1,1,k_ref). Then ds=j^T D dz and F_z=D^T F_theta D. Its inverse has exchange variance C_kk/k_ref^2. This derives the required plus 2 log(k_ref) change in logdet F_z.

The intracellular fraction is vi=1e-6 rho V, hence dlog vi=dlog rho+dlog V. With g=(1,1,0), its bound is g^T F^-1 g, not the sum of independent parameter variances. If F is singular, g must lie in its estimable range before a pseudoinverse can support a finite bound. A nonzero numerical tolerance needs an explicit reporting policy.

**Tried / evidence:** joint three-parameter optimization, k_ref=max(k,5) in Phase2; floor1 in the combined notebook; Phase3 profiles k before examining rho/V; Phase4 sweeps vi estimability tolerance. Sources: knobs table; Phase3/4 records. **Options:** all three equally scaled, a prioritized parameter with the others as nuisance, or vi plus k. **Recommendation:** retain all three and floor5 in the historical profile; choose the actual science target explicitly before a new primary optimizer run. Report vi as a companion without claiming it makes rho and V separately identifiable. **Owner science decision. Sensitivity:** high in principle, measured optimal-protocol sensitivity UNKNOWN.

### 2. Observation noise, SNR and averages

For independent Gaussian y_c~N(mu_c,sigma_c^2), with sigma independent of theta, the score is (y-mu)j/sigma^2. Taking the expected score outer product yields F_c=j j^T/sigma^2. Independent repeats multiply this by n_c. If noise covariance depends on theta, a covariance-derivative term also enters; the current fixed-noise approximation does not include it.

If SNR_ref is defined before T2 attenuation, a normalized-signal model gives sigma_1,c=exp((TE_c-TE_ref)/T2)/SNR_ref. Averaging n independent Gaussian observations gives sigma_mean=sigma_1/sqrt(n). Therefore weight=n*SNR_ref^2*exp(-2(TE-TE_ref)/T2). Changing SNR uniformly changes uncertainty scale while masks may also change ranking.

**Tried / evidence:** prereg SNR20,50,100; executed Phase2 anchor50; T2=80ms/offset30ms; adaptive T2=40ms/offset14ms; some b plots constant sigma=.02. Declared SNR values are not proof each was run. **Options:** Gaussian at calibrated acquisition noise; exact Rician for a justified single-coil magnitude model; an appropriate noncentral-chi/correlated model for other reconstruction schemes. The original magnitude-noise result is documented by [Gudbjartsson and Patz](https://pubmed.ncbi.nlm.nih.gov/8598820/).

**Recommendation:** Gaussian plus the historical validity mask for reproduction; scanner-calibrated noise and explicit reconstruction assumptions for new science. An exact Rician option needs independent validation. Averaged magnitude samples are not automatically Rician with sigma/sqrt(n); distinguish raw repeats, complex averaging and magnitude averaging. **Noise/reconstruction is a science/acquisition decision; units/validation are technical defaults. Sensitivity:** unknown until measured, especially when masks change.

### 3. S0 and reference information

Write mu_c=a*s_c(theta), evaluated at normalized amplitude a=1. For one amplitude group, accumulation yields the augmented information blocks A=sum w j j^T, b=sum w j s and c=sum w s^2+lambda. Eliminating amplitude gives F_eff=A-b b^T/c. This follows by solving the amplitude row of the local quadratic system and substituting it into the tissue row. Known amplitude is lambda->infinity; unknown amplitude is lambda=0. A finite independent reference gives lambda=sum n_ref*(dmu_ref/da)^2/sigma_ref^2. Do not count its information both as an explicit b0 row and as an additional prior.

For separate amplitudes per timing group, use a vector of nuisance amplitudes and F_eff=A-B C^-1 B^T. Eliminating each independent group after its own accumulation is valid; eliminating each measurement before grouping generally discards information incorrectly. A true b0 is distinct from an attenuated lowest shell. Averaging removes variance, not reference bias.

**Tried / evidence:** fixed, unknown and n0=1,2,4,8 bounds; existing fit-S0 profiling; adaptive explicit two-b0/global nuisance objective. Phase2 research size8m2 penalty at n0=4 changes score .4831 to .5140, unlike the <=.4% smoke-test penalty. **Options:** global known/finite/unknown amplitude; per-group amplitudes; explicit reference measurements. **Recommendation:** explicit finite b0 counts within the total budget for a new design, both fixed and marginalized bounds reported; global amplitude only if reconstruction and TE normalization justify it. Per-group nuisance is a sensitivity arm. **Owner science decision. Sensitivity:** demonstrated for bounds; reoptimized protocol sensitivity remains unknown.

### 4. Derivatives and Monte Carlo uncertainty

A symmetric central derivative is Jhat=[S(theta+h)-S(theta-h)]/(2h). Its variance is [Var(S+)+Var(S-)-2Cov(S+,S-)]/(2h)^2. Stored variance across E ensemble means must be divided by E to obtain variance of their average. Shared seeds do not imply unit signal correlation. The asymmetric k=30 secant needs its own accuracy caveat even though its endpoint spacing is correct.

Let Jhat=J+e with zero-mean derivative error. E[Jhat Jhat^T]=J J^T+Cov(e). Subtracting the full derivative covariance is an unbiased quadratic correction under that assumption. The current diagonal subtraction corrects only the retained diagonal part. An estimated corrected contribution can be indefinite and is no longer a guaranteed physical information matrix.

For smooth centered derivatives D_h=D+c h^2+O(h^4), D_2h-D_h approximately 3c h^2, so the leading error estimate in D_h is (D_2h-D_h)/3. This diagnostic is not automatically independent random measurement noise. Correlated derivative bias can strongly alter a near-singular inverse even when its RMS is small.

**Tried / evidence:** widths1..4 historical; current rho/V1,2, exchange1; corrected /40; exact diagnostic CRN and endpoint-only/mixed variants. Probe40x100000 and final production40x50000 are distinct. **Recommendation:** reproduce endpoint k1 exactly first, show raw/debiased coverage and Richardson/CRN sensitivity. Never silently project negative eigenvalues to make a design look identifiable. A full covariance or new nonuniform derivative scheme is a separate amended analysis, using stored columns and frozen artifacts. **Technical baseline, scientific error-treatment decision. Sensitivity:** potentially high near weak directions, unknown quantitatively.

### 5. Tissue nodes and aggregation

At node t define r_tj=sqrt(C_t,jj)/scale_tj. The executed objective is max_j median_t r_tj, with infinity at invalid nodes. It is not median_t max_j r_tj, mean_t r_tj, or max_t,j r_tj; exchanging median and max changes the problem. A median only requires roughly half the node population to have finite bounds. A worst-node objective may remain infinite everywhere when part of the validated domain is structurally weak.

**Tried / evidence:** mean superseded by median; all11417 interior nodes in Phase2;699 nodes in adaptive; one-node notebooks; identifiable-only means diagnostic. **Options:** fixed population weights, quantile, CVaR/tail mean, maximum, or a documented prior. **Recommendation:** retain median for exact reproduction; for a new study report coverage and upper-tail quantiles beside the primary target, and cross-check a declared prior-weighted objective. Start sensitivity with uniform interior nodes and the existing699-node screening set, then validate finalists on all nodes. Do not learn a population prior from the same pathological fits without a separate justification. **Owner science decision. Sensitivity:** unknown; likely material because the domain includes weak/high-k_io and boundary regions.

### 6. Scalar objective

The covariance ellipsoid is controlled by C=F^-1. D-optimality minimizes logdet C, its volume surrogate; A-optimality minimizes tr(W C W^T), a weighted sum of variances; E-optimality minimizes the largest eigenvalue of scaled C, protecting the weakest direction. A single parameter uses e_j^T C e_j with all other unknown parameters still present. The current worst-parameter median relative SD is another objective, not a synonym for D-optimality.

Kappa_j=sqrt(F_jj*C_jj) compares joint variance with the conditional variance 1/F_jj, diagnosing parameter coupling. It can stay favorable when absolute precision is poor, so minimizing kappa alone is not a measurement-quality objective. Coverage alone also fails to rank precision within the valid region.

**Tried / evidence:** Phase2 relative-SD primary plus A/D diagnostics; adaptive robust, A/D/E alternatives; notebook traces/eigenratios. **Recommendation:** historical relative objective as baseline; use a science-targeted scaled A or parameter-specific bound as an alternative, with coverage and tail constraints. Treat D/E as sensitivity choices, never add unlike dimensional variances. Repair/rename the secondary Phase2 D interpretation only in a new live profile, preserving the original formula for reproduction. **Owner target/objective choice; coordinate validation technical. Sensitivity:** unknown, needs cross-scoring.

### 7. Acquisition constraints and fidelity

Under rectangular PGSE lobes, b=(gamma G delta)^2*(Delta-delta/3), with all units converted consistently. Rearranging gives G_required=sqrt[b/(delta^2*(Delta-delta/3))]/gamma. Hardware feasibility selects candidate measurements, not which stored columns exist in the reusable cache. Finite slew/ramp/sequence constraints are additional to a gradient ceiling.

TE enters exponentially through the noise weight. A per-column TE=delta+Delta+t_epi differs from common TE=max_selected(delta+Delta)+offset: under common TE, adding one long-timing column reduces the weight of every column. T2 must correspond to the signal model/population; unknown T2 treated as a fitted parameter would require new derivatives and validation beyond the current three-parameter scope.

**Tried / evidence:** G=.08/.3 T/m, trust=.015, averaged Rician threshold3; masks off in exploration; commonTE40/14 adaptive. **Options:** two declared scanner scenarios, measured sequence timing tables, fixed commonTE, protocol-maxTE, per-columnTE, masks on/off as explicit sensitivity. **Recommendation:** retain all stored columns in the substrate; restrict candidate support by a chosen scanner profile and annotate small-delta rectangular-lobe fidelity limitations. Use actual sequence timing once available. Keep trust/Rician masks explicit and log dropped cell counts. **Owner acquisition decision; unit checks and domain guards technical. Sensitivity:** likely substantial and must be measured.

### 8. Budget and repeats

For independent observations with fixed masks and weights, F=sum_c n_c F_c. Doubling every count doubles F and divides standard-deviation bounds by sqrt(2). This identity fails as a simple rescaling when masks, TE, relative reference precision or reconstruction change. A scan-time budget is sum n_c*t_c plus setup/reference costs, with t_c based on TR and sequence overhead, not TE alone.

**Tried / evidence:** Phase2 equal fractional averages and128DW; adaptive integer16/128 total including2b0; full-domain geometry1average per column. **Recommendation:** separate N_DW, N_b0, N_total and estimated seconds in every result; optimize integer repetitions for an implementable new protocol. Reproduce historical fractional averages unchanged. Require a sequence cost model before claiming equal scan time. **Owner resource constraint, bookkeeping technical. Sensitivity:** can change masks and timing support; measured protocol sensitivity unknown.

### 9. Single versus multiple timing pairs

Stacking measurements adds outer products of derivative vectors. Repeating parallel derivatives increases magnitude but not span; a timing change can rotate the derivatives and restore an otherwise weak direction. Extra timings also split repeats and may increase TE or nuisance-amplitude dimension. This explains why multi-timing can help without guaranteeing that more timings always help.

**Tried / evidence:** m=1..4 Phase2, with exhaustive timing enumeration for1/2 conditional on greedy b choices and forward selection for3/4; adaptive max4. **Recommendation:** report a frontier for1..4 timing pairs, using each pair's own b allocation. Do not force a shared b set or tie delta to Gmax without measuring the restriction's regret. **Owner operational limit; search implementation technical. Sensitivity:** Phase2 demonstrates meaningful changes, general optimum unknown.

### Interactions and decision sheet

**INFERRED:** The most consequential interactions are TE/T2 versus timing diversity; repetitions versus Rician masks; b0 allocation versus S0 nuisance information; parameter scaling versus objective; node weights versus the median's hidden failure tail; and derivative debiasing versus positivity/coverage. Per-group S0 can remove much of the information apparently gained by mixing timings. Candidate-dependent commonTE prevents reuse of already noise-weighted contributions without rescaling.

Decide in this order:

1. **Science target:** recommend keeping all three parameters for the baseline, with vi and exchange alternatives explicitly compared.
2. **Scanner/sequence:** recommend retaining both gradient scenarios until hardware is selected, then supplying a measured timing/cost model.
3. **Population and acceptable failure:** recommend a declared target distribution plus coverage and upper-tail reporting; do not accept a median alone.
4. **S0 acquisition:** recommend explicit b0 counts inside the total budget and finite-reference marginalization; compare per-group amplitude if justified.
5. **Budget:** recommend integer total volumes and a separate scan-time estimate; choose operational timing/support limits.
6. **Primary objective:** recommend the historical objective for compatibility, then choose the scientifically prioritized scaled loss after sensitivity results.
7. **Reporting tolerance and cleanup policy:** vi estimability tolerance and deletion exceptions require separate owner choices; neither should be inferred from optimizer convenience.

## B4. Protocol optimizer specification

### Existing implementation and proposed boundary

**VERIFIED:** `analysis/adaptive_protocol` already supplies a candidate evaluator, stochastic search, validation, registry/database, figures and export. Preserve and extend it; do not discard the important work. **INFERRED proposal:** factor its live reusable evaluation into `madi/protocol_design/` only after historical acceptance, and keep the old entry point as a wrapper. Read defaults from `madi/fisher_crlb_preregistration.json`; each override is explicit in the resolved run config and amendment/profile identity.

A run writes its full resolved configuration, configuration hash, Git commit, dirty-state/diff or source hashes, library cryptographic identity, substrate manifest hashes, canonical column and node IDs, software/environment versions, search seed/effort and validation results. It appends one record to a registry using an atomic write/lock. Store immutable run IDs and separate human-readable aliases. The existing run source-size/mtime fingerprints are useful, but are not a full library content hash. A previously certified hash can be reused only with explicit provenance; computing a new15GB hash is future I/O, not done in this pass.

### Protocol representation and fail-fast rules

Represent each protocol as canonical stored column ID plus positive integer repeat count, amplitude-group ID and any sequence grouping needed for common TE. Record the resolved `(delta,Delta,b)` tuple alongside the ID and verify they agree. No interpolation, invented b=50 columns or changed library. Equivalent duplicate columns within one compatible group combine counts. Sort deterministically for hashing and summation. Reject missing columns and incomplete manifests; do not silently intersect a requested acquisition with available columns.

Separate `substrate_domain`, `evaluation_nodes` and `candidate_support`. The complete substrate contains every stored column. A lazy reader may fetch a subset for a candidate without declaring an extracted permanently restricted substrate to be universal. All masks are applied at evaluation time and their effects recorded.

### Additivity, caches and limits

For known S0 and independent Gaussian measurements with fixed sigma, cache at each node and column the six unique entries of j j^T, signal s and derivative-variance/covariance information. Then assemble F=sum n_c*w_c*Q_c. Debiasing replaces Q with jhat jhat^T-Cov(Jhat) under its stated assumptions. Do not divide Monte Carlo derivative variance by acquisition repeats: the same estimated library derivative is reused, not independently re-simulated for each acquired image.

For unknown/global/per-group S0, cache the augmented terms j j^T, j*s and s^2, accumulate all contributions per group, add reference precision exactly once, then apply the Schur complement. The augmented matrix is additive; the marginalized tissue matrix is generally not a sum of pre-marginalized per-column matrices. Correlated noise from shared normalization must be modeled using the full covariance or an equivalent validated nuisance formulation, not independent scalar weights by convenience.

For an exact Rician scalar observation, the score uses dlog p(y|mu,sigma)/dmu times dmu/dtheta. Thus the expected scalar score-square gives a signal-dependent weight multiplying the derivative outer product, and independent raw repeats are still additive. Weight computation, amplitude dependence and debias treatment need independent validation; plug-in signal weights and estimated derivatives need not give an unbiased corrected Fisher. Non-independent reconstruction/noise breaks simple independent-column addition. No exact Rician evaluator is established in the current repository.

Fixed per-column TE/T2 weights can be cached by profile. For common protocol TE, cache unweighted terms and recompute the global factor and reference effects for each support change. Count-dependent masks require reevaluation when n changes. Trust masks depend on node signal; covariance, averaging and Rician-validity policies belong in cache keys where relevant. Truncation diagnostics remain separate annotations/sensitivity perturbations, not an automatic additive variance penalty. Negative/indefinite debiased matrices must retain an explicit invalid state.

Validate the fast path against `madi.fisher_crlb` and direct augmented-matrix calculations on small protocols covering fixed/finite/unknown/per-group S0, TE modes, masks and repeated columns. Require matching definitions before comparing tolerances. The first acceptance test remains exact historical Phase2 reproduction, including four documented optimum protocols and the section-6 notebook assertions. Additional phase2 sweep winners should then match the retained raw report, not rounded document tables.

### Search methods and tractability choices

| Method | Appropriate use and limitation |
|---|---|
| Exhaustive reduced enumeration | Essential correctness/gap oracle on a tiny column/count space; full support/count enumeration is combinatorial. |
| Greedy forward allocation | Fast seed and transparent baseline; weak-direction complementarity and masks can create large misses, as Phase2 timing gaps show. |
| Fedorov/coordinate exchange | Refine support and counts by swaps/transfers; deterministic local improvement, no global guarantee. |
| Simulated annealing | Existing useful multi-start exploration; fixed seeds, logged budgets and stagnation diagnostics; best found only. |
| Genetic search | Optional alternative if annealing/exchange stagnates; more tuning/evaluations, no present evidence it is superior. |
| Continuous design weights | Useful initializer and sometimes a certified lower bound for a compatible relaxation. Round and repair integer weights, then exchange. Not automatically convex for medians, masks, support-dependent TE or cardinality rules. |

**INFERRED recommendation:** combine a reduced exhaustive oracle, greedy/continuous seeds, multi-start annealing and deterministic exchange, then validate finalists on the full declared node domain. For fixed positive-semidefinite contributions, fixed node and affine weight constraints, negative logdet and trace of inverse are convex on the positive-definite domain. This is the restricted setting supporting a relaxation, not a global-convergence claim for the complete MADI problem. Reference: [Boyd and Vandenberghe, Convex Optimization, §7.5](https://stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf). Estimated indefinite debias terms remove the ordinary PSD interpretation; avoid claiming a physical-information relaxation bound without checking its assumptions.

**Recommended technical simplifications:** cache six symmetric entries, chunk nodes, shortlist support, use fixed deterministic seeds, screen on a declared coarse set and validate finalists on all nodes. Preserve all columns in the substrate. **Owner decisions required:** maximum1..4 timing pairs, maximum distinct columns, reference count, shared versus separate amplitude and any clinical bounds on b/delta. **Not recommended by default:** shared b-set across timing groups, delta fixed at a hardware limit, removal of high-k_io nodes, or excluding short-delta columns from the substrate. Each would change the scientific question and needs a measured sensitivity comparison.

### Sensitivity mode

Start with exact historical Phase2 and the existing adaptive configuration as separately named anchors. Change node domain, objective/aggregation, T2/TE model, SNR, S0/reference count, gradient scenario, trust/Rician masks, derivative-error handling and budget in controlled arms. Use a staged design rather than an uncontrolled full Cartesian product. Record all settings in every row.

For each winner, cross-score it under every other compatible profile and report objective regret, PD/coverage, tail uncertainty, timing/column overlap, repeat-allocation distance, estimated scan time and stability across seeds. A stable objective with unstable support may indicate several near-equivalent protocols. Evaluate shared baseline protocols in every profile to separate a changed scoring scale from a search improvement. This should precede selecting one protocol for acquisition.

### Windows resource plan and CLI

**VERIFIED / DOCUMENTED:** The production NPZ is15.24GB, full derivative substrate about8.61GiB and each transposed signal/variance member about2.18GiB. **INFERRED sizing:** six float64 entries for11,417 nodes x29,880DW columns require about15.25GiB before signals, nuisance terms or variance. Caching every weighted matrix in RAM is not a modest-local-memory design. At699nodes x1,128DW columns, six float64 entries require about36MiB. Store source arrays on disk and use chunked/lazy column caches; choose cache ceilings from available RAM.

**VERIFIED:** Saved adaptive run reports record roughly43-53seconds for their main runs before the full product export burden. **DOCUMENTED:** the historical Phase2 search took about7,300 compute seconds; a larger recorded wall time included suspension. **UNKNOWN:** full-domain new-search/export runtime, UNC throughput and machine RAM headroom have not been benchmarked here. Do not extrapolate699-node seconds to all-node global search as a promise. Start with a small measured benchmark and a bounded cache after this report pass.

Proposed live modules: `config.py`, `substrate.py`, `evaluate.py`, `search.py`, `sensitivity.py`, `registry.py`, with mathematical primitives delegated to `madi.fisher_crlb`. Proposed invocation: `python -m madi.protocol_design run --config <path>`; companion `reproduce-phase2`, `validate`, `sensitivity` and `report` commands. Preserve the existing adaptive entry point. The schema below is illustrative and is not implemented by this pass:

```json
{
  "profile": "candidate_science_v1_unapproved",
  "preregistration": "madi/fisher_crlb_preregistration.json",
  "paths_config": "configs/paths.local.json",
  "substrate": {"require_complete": true, "column_selection": "all_stored"},
  "parameters": {"coordinates": ["log_rho", "log_V", "k_io"], "k_io_scale_floor": 5},
  "nodes": {"screen": {"k_io": [5, 20, 40]}, "validate": "all_complete_stencils", "weights": "uniform"},
  "noise": {"model": "gaussian", "snr_ref": 50, "te_ref_ms": 0, "T2_ms": 80},
  "timing": {"mode": "per_column", "offset_ms": 30, "scan_cost_model": null},
  "amplitude": {"model": "global_nuisance", "reference": "explicit_b0", "report_known_bound": true},
  "derivatives": {"width": 1, "variance": "endpoint", "debias": true, "report_richardson": true},
  "constraints": {"G_max_T_m": 0.3, "trust_floor": 0.015, "rician_snr_min": 3, "max_timing_pairs": 4, "max_columns": 12},
  "budget": {"kind": "total_volumes", "total": 128, "reserved_b0": 2, "integer_repeats": true},
  "objective": {"kind": "max_parameter_median_relative_sd", "amplitude": "marginal", "invalid": "infinity", "coverage_min": null},
  "search": {"method": "multistart_anneal_exchange", "seed": 20260925, "starts": 4, "iterations": 450, "local_passes": 2},
  "numerics": {"profile": "new_science", "pd_rtol": 1e-12},
  "memory": {"cache_GiB": 2},
  "outputs": {"immutable_run": true, "registry": "runs/protocol_design/registry.jsonl"}
}
```

This example deliberately labels unapproved scientific choices, including coverage and scan-time data still unresolved. It is not a substitute for the exact Phase2 compatibility profile.

### Draft amendment entries, not adopted

These entries follow the house previous/now/why format. Add matching dated IDs to the plan and JSON only when the owner adopts the relevant science choices.

**2026-09-26-protocol-registry (PROPOSED)**

- **Previously:** historical phase outputs and newer exploratory runs have separate settings/identity conventions.
- **Now:** every new run carries a resolved config, code/dirty-state identity, certified artifact identity, substrate domain, node IDs, seed and immutable registry record.
- **Why:** settings and source history must be reconstructable without reading current notebook state.
- **Effect:** technical provenance change; historical results remain unchanged.

**2026-09-26-optimizer-compatibility (PROPOSED)**

- **Previously:** Phase2 uses its declared timing/greedy-b search and fixed-S0 selection, with an S0 report sweep.
- **Now:** an immutable compatibility profile must reproduce those outputs exactly; a separately named optimizer profile may change amplitude objective and integer allocation after declared approval.
- **Why:** improved configurability must not silently redefine an executed optimum.
- **Effect:** no new science settings are adopted by this entry alone.

**2026-09-26-optimizer-sensitivity (PROPOSED)**

- **Previously:** fixed phase assumptions and isolated exploratory configurations answer different questions.
- **Now:** report controlled sensitivity across target population, objective, timing/noise, S0, masks, derivative error and budgets; cross-score all winners and validate finalists on the full declared domain.
- **Why:** choose an acquisition based on robust scientific priorities, not one convenient setting.
- **Effect:** expands planned analyses; preregister the actual grid, population and primary outcome before running.

**2026-09-26-budget-amplitude-timing (PROPOSED, OWNER DECISION)**

- **Previously:** Phase2's executed N=128 DW and finite-reference sweep differ from adaptive total-volume/commonTE settings.
- **Now:** new profiles distinguish DW, reference and total counts and scan seconds, declare global/per-group amplitude, and use a measured or explicitly assumed timing model.
- **Why:** these choices determine information and feasibility and cannot be inferred from a single N field.
- **Effect:** no retrospective reinterpretation of historical N or S0 bounds.

**2026-09-26-consumer-numerics (PROPOSED)**

- **Previously:** consumers differ in covariance handling, PD rules, exchange scaling and secondary D reporting.
- **Now:** named numerical profiles and direct-matrix checks make these differences explicit; corrected/new semantics receive new result identities.
- **Why:** matching labels do not guarantee matching mathematics.
- **Effect:** historical profile retained; frozen build code unaffected.

## B5. Proposed INDEX rows

These are proposed additions using the existing five-column format. This task did not edit INDEX. The bookkeeping documents describe a dated snapshot; “CURRENT” here means an active navigation reference, with snapshot limitations.

| Document | Classification | Purpose | Status / superseder | Date |
|---|---|---|---|---|
| `bookkeeping_2026-09-26/project_state_report.md` | CURRENT | Evidence-labeled repository, artifact and FIM state audit with run/decision appendices. | Snapshot; includes authorized analysis preservation commit and known evidence gaps. | 2026-09-26 |
| `bookkeeping_2026-09-26/recommendations.md` | CURRENT | Proposed cleanup, Windows migration, settings decisions and optimizer specification. | Proposal only; owner science/deletion decisions remain open; no implementation claim. | 2026-09-26 |
| `bookkeeping_2026-09-26/file_inventory.csv` | CURRENT | File-level inventory, dependencies, evidence and dispositions. | Dated companion to project state report. | 2026-09-26 |
| `bookkeeping_2026-09-26/fim_run_ledger.csv` | CURRENT | Executed/saved FIM runs and historical evidence, with explicit unknowns. | Historical reported numbers are distinguished from inspected result files. | 2026-09-26 |
| `bookkeeping_2026-09-26/fim_knobs.csv` | CURRENT | Preregistered, saved-run and notebook settings with sources. | Static expressions and planned values are not automatically executed settings. | 2026-09-26 |

Also propose dedicated CURRENT entries for `../analysis/phase2_multi_delta_combined.ipynb`, `../tools/manifold_explorer/README.md` and `../analysis/adaptive_protocol/README.md`, each explicitly conditional on its recorded configuration. Preserve existing provenance and stale-plan classifications.
