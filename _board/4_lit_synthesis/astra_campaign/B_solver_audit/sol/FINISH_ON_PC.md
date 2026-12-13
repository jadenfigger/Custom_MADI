# Prompt for the finishing agent

Copy everything below this line into a new agent chat on my Windows PC.

---

Finish Study B (solver audit: narrow-pulse versus converged finite-pulse exchange-time estimators) **locally on my Windows PC**. The study directory is

```text
C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\_board\4_lit_synthesis\astra_campaign\B_solver_audit
```

I ran the jobs manually on ASU Sol following sol/RUN_ON_SOL.md (release r02, folder madi-b-614102-r02; r01 failed before producing results, see prereg.md §8). Do not connect to Sol, submit jobs, use web research, run production locally, or change the frozen methods. Work only inside this study directory. First read ../B_solver_audit.md, prereg.md, config/config.json, README.md, status.md, sol/RUN_ON_SOL.md and the actual Python sources in src/bsolver and cli.py. Preserve original inputs, unsuccessful attempts, signed code and raw outputs. Give no verdict based on a partial return.

1. Find incoming/B-return.zip and incoming/B-return.sha256. Check the archive's SHA-256 against the first token of the sidecar. Use a fresh short subfolder such as work/r01 under this study. Before extracting, inspect the archive for unsafe, duplicate or case-colliding paths and symlinks, and check CRC and disk space. Extract with Python zipfile, keeping folders intact. The archive's root is the runnable project. Leave the original local raw/ untouched. Resume only from a verified extraction with this same hash.

2. Use the local Python 3.11.9 environment matching environment/requirements.lock.txt. From the original study root, run `python sol/control.py verify`. Before executing any returned code, compare the returned sol/upload.json with the trusted local copy (SHA-256 65581143c83b239b842711b6495e4abd3881b5bd06301d9b90d243cf4c978ee8) and compare every file it lists with its trusted hash. Check the returned operator/ files against the local sol/B-Sol.zip (SHA-256 9c355b88799fb7e894a66e67b5cb1364cad7dbdde89b175a082c07c562dc587c).

3. In the extracted root, check gate/GO.json (code manifest 61d1b10a65ba477c2673f97cbdd85ac98c0a6f694bcfde5b44e87f114eecbb0f) and review all 17 verification checks. Verify raw/canary.ok against raw/canary.json: passed, job ID, package versions, hardware, and echo differences within 1e-10. Check:
   - raw/requests, accounting/, failed/ and the Slurm logs;
   - raw/shards.ok and derived/check.json;
   - all 128 truth IDs T000–T127, each with shard_Txxx.npz, shard_Txxx.json and truth_cache/Txxx_ref.npz;
   - truth_secret/truth_table.npz, with no leftover locks or duplicate keys;
   - shapes, units, finite values, seeds, arm pairing, and that truth was not exposed to the estimators.

   Reconcile any original failures and retries. Never backfill a missing seal or alter a tolerance. If blocked, give me the exact truth ID, its one-based index in sol/shards.txt, the failed check and the smallest corrective action I need to perform manually. Distinguish a missing accounting log from invalid science.

4. In the extracted root, run the commands below, checking every exit code. Keep logs separate from reports/.

```powershell
python operator/ops.py preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
python sol/control.py return
if ($LASTEXITCODE -ne 0) { throw 'Return validation failed' }
python cli.py return-driver --run-id sol_prod
if ($LASTEXITCODE -ne 0) { throw 'Driver failed' }
```

The driver runs check, analyze and report. It rechecks all 128 IDs, hashes, finite values, dimensions, recomputed SSEs and the 9 frozen F★ production sentinels, then runs the 10,000-resample truth-cluster bootstrap and writes reports/final.md, reports/verdict.json and figures. Do not loosen replay tolerances if Windows and Linux differ; diagnose numerical drift separately. Never patch the signed project in place.

5. Independently verify the analysis against the brief. Recompute selected summaries from the raw arrays, including:
   - capped log loss with the cap assigned to failed fits;
   - noise-within-truth averaging, then equal weighting over the 128 truths;
   - the primary G = E[ℓ_F★ − ℓ_N] at SNR 50 with its 95% interval against ±0.02;
   - the Bonferroni 98.33% mechanistic test (F2 gap, F★ gap, F2−F★ reduction, F8 signal error below F2);
   - split-half and leave-one-quartile-out sensitivity;
   - the label-swap / sign-flip negative control;
   - the >1% failure rule, the 48-start reversal check and the expanded-bound reversal check.

   Check bound occupancy, near-ties within Δχ²=1, projected gradients, held-out Δ=34 ms prediction RMSE/σ, and the 70:30 mixture scored by prediction only. Separate numerical error, Monte Carlo uncertainty and uncertainty over physical cases. Do not attribute any pattern to the published software.

6. Treat the generated report as a starting point and audit it against every requested exhibit: continuum error versus solver cost, paired loss differences with uncertainty, bound occupancy, held-out timing prediction, alternate minima, at least one adverse case, executed design versus plan, exact costs and hardware. Add missing plots or tables from retained attempts, and label any extra post-unblinding analysis exploratory. Preserve the generated report. Put a self-contained reviewed final.md, a machine-readable decision and results, tidy tables, figures, a run/provenance log and relative links to the verification and raw evidence in a new versioned directory under the original study's reports/, and make sure the links work from there. Distinguish recorded shard time from scheduler cost. Do not invent missing site details.

7. Give me a concise plain-language answer: does the narrow-pulse estimator keep a meaningful advantage over converged finite-pulse inference for recovering exchange time? Can coarse discretization alone create the apparent advantage? Cover robustness to starts and support, and what this idealized experiment cannot establish. Provide absolute links to the reviewed report and the most informative figures and tables. State supported, contradicted, equivalent or inconclusive only after the audit. If blocked, give a status report with actionable recovery steps and no scientific verdict.
