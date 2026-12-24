# W0 → W1 / W2 / W3 handoff

**Released 2026-12-23.** Class 2, exploratory. No W1–W3 hypothesis was tested and no outcome data were opened.
All data are local and outside Git: `P = data/external/wand_w0_private/`, tables in `P/release/`.

## Read this before using `H`

1. **`H` is partly a noise measure.** At b = 6000 the cortical signal is close to the scanner's noise floor: pure noise would give 57–77% of the observed signal in the visual, motor and somatosensory parcels. Between people, `H` correlates with the noise level `sigma_rel` at r = 0.46–0.83 in those parcels. Anything that changes signal-to-noise (head size, distance from the coil, motion) can therefore change `H`. Always report `H` together with `H_rc` (noise floor removed) and with `sigma_rel` as a covariate. A result that appears only in `H` is not evidence about tissue. `H_rc` is not a perfect fix: it over-corrects slightly (r with noise −0.12 to −0.49).
2. **A few parcels are dominated by one voxel.** 96 of 8,308 parcels (42 in the visual regions) have `H_unstable = True`. `H_b0w` is the same log ratio, normalised after averaging, and does not have this problem. Left–right agreement rises from 0.61 to 0.89 in lingual cortex and from 0.57 to 0.72 in cuneus; pericalcarine is unaffected. **`H` remains primary until the PI rules otherwise. Report `H_b0w` beside it.**
3. `H_dirhalf0/1` agree at r = 0.99, but noise bias repeats too, so this is not evidence of reliability. WAND has no repeat scan.

## Tables (`P/release/`)

| File | Content |
|---|---|
| `release_status.json` | `RELEASED`, counts, SHA-256 of every table and script |
| `participants.csv` | one row per ID (183): registration, identity note, acquisitions, QC values, pass/fail reasons, status for each experiment |
| `{W1,W2,W3_rest,W3_visual,W3_global_ses03}_eligibility.csv` | frozen lists, each independent of the others |
| `predictors_wide_gm70.csv` | one row per person × hemisphere × parcel, people passing diffusion QC only. Start here |
| `measurements_long.parquet` | everything: GM thresholds 0.5/0.7/0.8, partial-volume regression (threshold 0), reduced-correction set, units, QC |
| `axcaliber_long.parquet` | AxCaliber shell means; use rows with `run_qc_pass` |
| `file_index.csv` | paths to maps, transforms, T1w, labels, official MEG co-registration |
| `data_dictionary.json` | exact definition and unit of every column, region definitions |
| `incomplete_official_files.csv` | faulty files in the official release |

## Eligibility

| List | `eligible` | also passing qMT | no age/sex | reduced correction only |
|---|---:|---:|---:|---:|
| W1 visual gamma | 125 | 114 | 1 | 33 |
| W2 resting perfusion | 128 | 118 | 1 | 29 |
| W3 rest (ses-07) | 32 | 29 | 0 | 4 |
| W3 visual (ses-07) | 31 | 28 | 0 | 4 |
| W3 global (ses-03, secondary) | 126 | 116 | 1 | 28 |

- `eligible`: use for the main analysis.
- `eligible_no_demographics`: complete data, but the ID is not in the official participant table. Sensitivity only.
- `reduced_correction_sensitivity_only`: no official corrected diffusion. Never pool these with the main set.
- `dwi_flag` and `dwi_qc_pass_original_rule` give stricter subsets.

These lists certify the **predictors** and the **presence** of the outcome files. Each study must still do QC of its own outcome.

## Reading examples (run from the repository root)

```python
import json, numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
P = Path('data/external/wand_w0_private'); R = P / 'release'
assert json.loads((R / 'release_status.json').read_text())['status'] == 'RELEASED'

# W1: visual predictors for the frozen main cohort (W2, W3: change the list name)
e = pd.read_csv(R / 'W1_eligibility.csv'); ids = e.participant_id[e.status == 'eligible']
w = pd.read_csv(R / 'predictors_wide_gm70.csv')
v = w[w.participant_id.isin(ids) & w.in_visual & (w.parcel_qc == 'pass')]
cols = ['H', 'H_b0w', 'H_rc', 'sigma_rel', 'MD', 'FA', 'MK', 'BPF', 'thickness_label_mm', 'csf_fraction', 'iso_dist_mm']
person = v.groupby('participant_id')[cols].mean()          # bilateral mean over the four visual parcels
print(len(person), 'people'); print(person.describe().loc[['mean', 'std']].round(4))

# myelin-sensitive index only for people who passed qMT QC
a = pd.read_csv(R / 'participants.csv').set_index('participant_id')
print(int(a.qmt_qc_pass.reindex(person.index).sum()), 'with usable qMT')
```

```python
# every version of H for one parcel, including other tissue thresholds
L = pd.read_parquet(R / 'measurements_long.parquet')
q = L[(L.source == 'CHARMED official topup+eddy') & (L.parcel == 'pericalcarine') & L.measurement.isin(['H', 'H_b0w', 'H_rc', 'H_pvc'])]
print(q.pivot_table(index='gm_threshold', columns='measurement', values='value', observed=True).round(3))
```

```python
# maps and transforms: position of one diffusion voxel in the T1w image
f = pd.read_csv(R / 'file_index.csv').set_index('participant_id').loc[ids.iloc[0]]
H = nib.load(P / f.maps_dir / 'H.nii.gz'); lab = nib.load(P / f['labels']); M = np.loadtxt(P / f.charmed_to_t1)
ijk = np.array(H.shape) // 2
t1_world = nib.affines.apply_affine(M @ H.affine, ijk)      # CHARMED voxel -> CHARMED world -> T1w world (mm, RAS)
t1_vox = np.rint(nib.affines.apply_affine(np.linalg.inv(lab.affine), t1_world)).astype(int)
print('DKT label there:', int(np.asarray(lab.dataobj)[tuple(t1_vox)]))
```

Transforms are 4 × 4 matrices from the named source to ses-02 T1w, world RAS millimetres. They include a 1–4% stretch, so do not treat them as rigid.

## Regions

Desikan–Killiany–Tourville labels, 31 per hemisphere, as in C2. `in_V1_proxy` pericalcarine; `in_visual` pericalcarine, cuneus, lingual, lateral occipital; `in_M1_proxy` precentral; `in_S1_proxy` postcentral. These follow gyri, not cytoarchitecture.

## Limits for each predictor

- **MK**: weak (left–right r = 0.53) and heavy-tailed. Not usable in the reduced-correction set (r = 0.39 with the official correction).
- **BPF** (qMT): a relative myelin-sensitive index. The saturation pulse shape is unpublished and B0 is uncorrected. Do not quote absolute values.
- **Thickness, curvature**: label-based, as in C1, not surface measurements.
- **Gradient nonlinearity** is not corrected. Use `iso_dist_mm` as a covariate.
- **AxCaliber**: b-value differs with Δ, and TE differs from CHARMED (80 against 59 ms). It cannot isolate Δ. Reduced correction only.
- `sigma_rel.nii.gz` **maps** of people flagged `sigma_default` need multiplying by `sigma_calibration`; the tables already include it.

## Notes for each experiment

- **W1**: official MEG–MRI co-registrations exist for 171 people (`meg_coregistered_t1`). For 10 they are manual only: 19003, 23322, 24613, 33639, 62533, 74516, 77660, 88686, 89440, 95985. `sub-14445`'s visual MEG file is empty.
- **W2**: register perfusion through the ses-03 T1w. Perfusion voxels (3.4 × 3.4 × 5 mm) are larger than cortex, so partial-volume correction is needed.
- **W3**: no calibrated CMRO2 maps are public, and the physiology traces needed for calibration were not found. The ses-03 route gives one global value per person, not a regional map. Resolve calibration before planning a regional test.

## Ignore

The files directly in `P/` named `*_candidates.csv`, `*_eligible.csv`, `participant_accounting.csv` and `release_status.json` come from the first, blocked session and are superseded by `P/release/`.

## Rebuild and check

From the study folder: `PY="../../data/external/wand_w0_private/env/Scripts/python.exe -B"`, then `$PY build_release.py final` and `$PY verify_release.py`.
