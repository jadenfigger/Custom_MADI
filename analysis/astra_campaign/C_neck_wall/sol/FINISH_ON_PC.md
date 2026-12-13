# Prompt for the finishing agent

Copy everything below this line into a new agent chat on my Windows PC.

---

Finish Study C (neck versus permeable wall) **locally on my Windows PC**. The study directory is

```text
C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\_board\4_lit_synthesis\astra_campaign\C_neck_wall
```

I ran the jobs manually on ASU Sol. Do not connect to Sol, submit jobs, use web research, run production locally, or change the frozen methods. Work only inside this study directory. Read ../C_neck_wall.md, prereg.md, config/design.json, config/numerics.md, README.md, status.md, sol/RUN_ON_SOL.md and the actual Python sources. Treat local state.json as a pre-transfer snapshot. Preserve original inputs, unsuccessful attempts, signed code and raw outputs. No verdict based on a partial return.

1. Find incoming/C-return.zip and incoming/C-return.sha256. Check the archive SHA-256 against the first token of the sidecar. Use a fresh short subfolder such as work/r01 under this study. Inspect the archive for unsafe, duplicate or case-colliding paths and symlinks. Check CRC and disk space before extraction. Use Python zipfile on Windows with long-path support if needed. Extract without flattening. The archive includes the runnable project at its root. Keep the original local raw directory untouched. Resume only a verified extraction of this same hash.

2. Use the original local Python 3.11.9 environment with environment/requirements.txt. From the original study root run python sol/control.py verify. Compare the returned sol/upload.json to the trusted local copy (SHA-256 e0db9aa94765fcaaa9572b6f483e5f744176bc9b0154bca5a3a05992529fd051), and compare every listed file to its trusted hash **before executing returned code**. Check returned operator files against the local sol/C-Sol.zip (SHA-256 344d8e057452db70dc2a8c6c065c5dcdcb818541e12b631f0e7175348e741f81). The deliberately damaged logs/gate01/damaged.npz is a signed gate fixture. Never treat it as a production shard.

3. From the extracted root check logs/gate01/GO and receipt SHA-256 ee912bf432dcd7542f6754fde9bdc2e12c81e56f2d35b2d70ec50c29549a61ca. Review all 83 checks. Verify raw/canary.ok against raw/canary.json, passed, job, versions and echo differences. Check raw/requests, accounting, Slurm logs, failures, stage seals, chronology of calibration before inference, all 4,040 signal, 1,280 calibration and 2,300 inference keys and their 7,620 matching sidecars, no dangling locks or duplicate keys. Verify shapes, units, finite values, seeds and blinding. Reconcile original failures and retries. Never backfill missing seals or alter thresholds. If blocked, give me the exact key, one-based manifest index, failed check and smallest corrective action I need to perform manually. Distinguish a missing accounting log from invalid science.

4. Execute in the extracted project root, checking every exit code. Keep separate logs outside the report directory. Use a new unused report ID if return01 already exists.

```powershell
python operator/ops.py preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
python sol/control.py return
if ($LASTEXITCODE -ne 0) { throw 'Return validation failed' }
python return_driver.py logs/gate01 return01
if ($LASTEXITCODE -ne 0) { throw 'Driver failed' }
```

The driver calls check, analyze and report. Wait for completion. Do not loosen replay tolerances if Windows and Linux differ. Diagnose numerical drift separately. Never patch the signed project in place.

5. Independently verify the scientific analysis against the brief. Recompute selected summaries from raw arrays, including paired observation regeneration, calibrated strict calls and the largest substrate 97.5th percentile, failure penalties, equal weighting, 5,000 tuple resamples, 97.5% intervals and simultaneous Wilson bounds. Confirm arm order D, AB, AA and a=125P per second. Check all four refinement corners, distinct numerical perturbations, dense sign reversals, shifted slit, alternate noise, boundary hits and near ties. Withhold support if any frozen safeguard fails. Do not describe finite perturbation scenarios as a rigorous worst-case bound. Check low-b linear and quadratic coefficients and halving uncertainty, null bands, imaginary echoes, transport diagnostics and most confusable pair. Separate PDE error, interpolation bias, measurement uncertainty and the fixed physical panel.

6. The generated report is a starting point. Audit against every requested exhibit, especially permeability profiles, classified denominators, worst cases, calibration tables, solver convergence, hardware and cost. Add missing plots and tables from retained attempts, clearly distinguish cell minima from continuous profiles, and label any extra post-unblinding analysis exploratory. Keep plots clean and legible. Preserve the generated report. Put a self-contained reviewed final.md, machine-readable decision and results, tidy tables, figures, run/provenance log and relative links to verification and raw evidence in a new versioned directory under the original study's reports/. Make sure links work from their final location. Distinguish recorded shard time from scheduler cost. Do not invent missing site details.

7. Give me a concise plain-language answer covering whether AB improves actual outward-rate prediction over D and AA, sealed specificity, high-P sensitivity, robustness and what this idealized experiment cannot establish. Provide absolute links to the reviewed report, most informative figures and tables. State supported, contradicted or inconclusive only after the audit. If blocked, supply a status report with actionable recovery steps and no scientific verdict.
