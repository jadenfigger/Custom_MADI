# W2 amendments

## T1. Technical repair of alignment and distortion correction (2026-12-23, after perfusion QC, before any perfusion–microstructure pairing)

Found by the frozen perfusion QC. In three people (`sub-36346`, `sub-61926`, `sub-73121`) perfusion did not follow the cortex (r <= 0.10). Their perfusion images are normal: the person was repositioned between the T1w and the pCASL scan (20-35 mm along the head-foot axis), beyond the reach of the penalised correction. Also, two people have pCASL phase encoding along image axis i (left-right), which the code treated as j; their M0 images use j. Each image is now corrected along its own axis.

Rule (`scripts/s01b_repair.py`), applied to everyone who meets it: perfusion-GM r < 0.40, or alignment shift > 5 mm, or AP/PA agreement not improved by distortion correction, or phase encoding along i. The starting position is found by a wide search (-45..45 mm along z); the same penalised refinement then runs around it. The field map is read in the anatomical frame if that raises AP/PA agreement. `s01_perfusion.py` received three optional arguments; its default behaviour is unchanged for everyone else. **QC limits are unchanged.**

## E1. Exploratory checks added after seeing A, B and the controls (2026-12-23)

`scripts/s08_exploratory.py`. (a) Is the regional thickness–perfusion relation a partial-volume effect? Repeated in all perfusion versions, and in a phantom where perfusion is constant but the segmented cortex is wrongly thin or thick. (b) Do regional maps replicate in the separate reduced-correction sample? (c) Does the hematocrit–perfusion relation survive individual blood T1? These do not change any frozen verdict.

## T2. Technical corrections without effect on the frozen DKT results (2026-12-23)

- `s03_schaefer.py`: an array was unintentionally double precision and exhausted memory for 9 people; now single precision, those 9 rerun.
- `s06_controls.py`, parcellation: the myelin index was read from the whole cohort, including 5 people without usable qMT, giving an empty estimate with a meaningless p value. It now uses the qMT cohort. No spatial null is computed for that row.
- In Schaefer-200, label thickness is unavailable; the diffusion-grid CSF fraction takes its place as covariate. `H_rc` is not available there, because W0 released no noise-corrected signal maps.
- `s07_verify.py`, `s08_exploratory.py`, `s09_figures.py`, `surfplot.py` were written after the freeze. They define no primary result.
