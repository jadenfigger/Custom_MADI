# Amendments after the freeze
- **T1 (technical, before any map was read):** `extract_rois.py` caches region masks and uses fewer workers because of memory limits. Definitions unchanged.
- **T2 (technical):** `predict.py` as hashed ran unchanged for the primary test; `secondary.py` fixed to allow a model with no covariates.
- **T3 (technical):** `verify.py` first counted overlapping sequences that share one keypress; corrected to the authors' rule. The overlapping variant is kept as a sensitivity result.
- **E1 (exploratory, after the primary result):** `reliability.py`, reliability of individual change from the three-session variance structure.
- **E2 (exploratory, after seeing Figure 4):** `gradient.py`, smooth spatial gradient (position in the head) as an alternative to task-related topography.
- **E3 (exploratory):** influence analysis for the primary model.
- **T4 (technical):** `raw_shells.py` header offset bug found with a synthetic archive before any output existed; fixed and jobs restarted.
- **T5 (technical):** `remote_zip.py` reused stale bytes when every retry of a range request failed (seen once, sub-025 ses-01, caught by decompression error). Fixed; every accepted session passes the gzip checksum.
- **T6 (technical):** native-to-MNI registration of raw data uses mutual information at 2 mm for speed; quality is reported as the correlation with the released MNI MD map.
- **T7 (technical, set before any signal result was viewed):** raw-signal cohort = 26 people. sub-025 (baseline) and sub-029 (24 h) raw 4D files are unreadable in the public archive.
  Registration redesigned (sessions rigidly aligned, one shared warp per person). Strict QC sensitivity set: r_mni >= 0.70 and both session-to-session r >= 0.85. Main result uses all 26.
- **E4 (exploratory):** b0-drift correction and one-parameter signal explanations in `raw_analysis.py`.
- **E5 (exploratory, after seeing a systematic head-pitch difference between sessions):** `position.py`, does head repositioning predict the individual MD change pattern?
- **E6 (exploratory, falsification of E5):** `position_checks.py`: position from image centre of mass and header geometry instead of registration; white matter and ventricular CSF as negative-control tissue; published clusters; all session pairs.
- **E7 (exploratory):** `verify_position.py`: registration-free native-space check; prediction models adjusted for head displacement.
