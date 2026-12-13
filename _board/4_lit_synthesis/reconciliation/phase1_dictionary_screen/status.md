# Phase 1 status

**Complete — 2026-12-12.** Final report: `reports/final.md`; decision: `reports/decision.json`.

- [x] s00 data contract, manifest (`results/data_contract.json`, `results/input_manifest.json`)
- [x] s01 controls reproduced exactly
- [x] s02 panel (CAL/SEL/EVAL, held-out row)
- [x] prereg + config frozen (deviation log in `prereg.md`)
- [x] s03 Experiment A: 31 scenarios, ceilings, secondary operating points
- [x] s04 Experiment B noiseless (ORD/DW/TW/REF, freezing control, contrast C, T_b)
- [x] s05 noisy fits: 37 protocols at primary; sensitivity runs (see deviation log); scored; selection frozen (`results/noisy/selection.json`)
- [x] s06 numerics (MC injection, MC pair, refined rivals, b-interpolation)
- [x] s07 report tables + figures F1–F7, FA1–FA2
- [x] Amendment A1 (b1500, exploratory): s08 (designs, info, noiseless, noisy, ADC, contributions, SEL selection), s09 (numerics)
- [x] final.md, decision.json; pytest 15/15 pass

To regenerate the report from stored results: `cd src && python -B s07_report.py`.
Every command run is listed in `results/logs/run_commands.txt`.
Not done, by instruction: the recommended next experiment; any remote/Sol job; new simulations; human-data analyses.
