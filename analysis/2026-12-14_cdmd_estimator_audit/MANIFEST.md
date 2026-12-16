# Output classes · CDMD voxel-level estimator audit

- **Class 1 (preregistered, `prereg.md` §§2–3, and §5 once approved).** `raw/step1/{n256,n1024,n4096,full}/` replay
  NPZ/JSON. `raw/step2/n4096/` perturbation refits. `raw/step3/`, `raw/step4/` after PI approval. Also
  `verify_cdmd_estimator_audit_output.txt` sections computed from them.
- **Class 2 (exploratory).** None planned. Any added analysis is logged in `DEVIATIONS.md` and reported apart.
- **Class 3 (derived).** `raw/step*/smoke/`, `smoke_output.txt`, `REPORT.md`, `STATUS.md`.

`raw/` stays local (never staged). It holds voxel signals derived from `data/subjects/cdmd/`.
