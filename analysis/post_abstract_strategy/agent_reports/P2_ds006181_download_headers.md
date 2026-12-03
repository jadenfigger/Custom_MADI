# P2: ds006181 sub-01 download, integrity, and NIfTI header facts

Dataset: OpenNeuro ds006181 (Connectome 2.0, sub-01), CC0. Destination: `data/subjects/connectome2_ds006181/`.
Probe: `analysis/post_abstract_strategy/probes/c2_sub01_headers.py`. Log: `analysis/post_abstract_strategy/work/c2_sub01_headers.log` (contains every per-volume line).

## 1. Download and integrity

25 files downloaded (27 listed; `.datalad/config` and `.gitattributes` skipped). Expected total 856,092,869 bytes, which with the two skipped files (490 bytes) gives the 856,093,359 in the brief. Every file matched its listing size on the first curl attempt. The `_survey/` folder was not modified.

| file (relative to destination) | expected bytes | actual bytes | size match | gzip -t |
|---|---|---|---|---|
| CHANGES | 60 | 60 | yes | n/a |
| README.md | 1279 | 1279 | yes | n/a |
| dataset_description.json | 830 | 830 | yes | n/a |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed.diffusionTime | 2687 | 2687 | yes | n/a |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed.phaseEncoding | 1801 | 1801 | yes | n/a |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed.pulseWidth | 1791 | 1791 | yes | n/a |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.bval | 4127 | 4127 | yes | n/a |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.bvec | 35720 | 35720 | yes | n/a |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.nii.gz | 605569347 | 605569347 | yes | PASS |
| sub-01/anat/sub-01_T1w.nii.gz | 2280650 | 2280650 | yes | PASS |
| sub-01/dwi/sub-01_acq-D13d6highb64dirs_dir-AP_dwi.bval | 1320 | 1320 | yes | n/a |
| sub-01/dwi/sub-01_acq-D13d6highb64dirs_dir-AP_dwi.bvec | 7455 | 7455 | yes | n/a |
| sub-01/dwi/sub-01_acq-D13d6highb64dirs_dir-AP_dwi.nii.gz | 75588653 | 75588653 | yes | PASS |
| sub-01/dwi/sub-01_acq-D13d6lowb32dirs_dir-AP_dwi.bval | 556 | 556 | yes | n/a |
| sub-01/dwi/sub-01_acq-D13d6lowb32dirs_dir-AP_dwi.bvec | 3760 | 3760 | yes | n/a |
| sub-01/dwi/sub-01_acq-D13d6lowb32dirs_dir-AP_dwi.nii.gz | 48498725 | 48498725 | yes | PASS |
| sub-01/dwi/sub-01_acq-D30d6b0_dir-PA_dwi.bval | 20 | 20 | yes | n/a |
| sub-01/dwi/sub-01_acq-D30d6b0_dir-PA_dwi.bvec | 60 | 60 | yes | n/a |
| sub-01/dwi/sub-01_acq-D30d6b0_dir-PA_dwi.nii.gz | 3502296 | 3502296 | yes | PASS |
| sub-01/dwi/sub-01_acq-D30d6highb64dirs_dir-AP_dwi.bval | 1778 | 1778 | yes | n/a |
| sub-01/dwi/sub-01_acq-D30d6highb64dirs_dir-AP_dwi.bvec | 9312 | 9312 | yes | n/a |
| sub-01/dwi/sub-01_acq-D30d6highb64dirs_dir-AP_dwi.nii.gz | 84377985 | 84377985 | yes | PASS |
| sub-01/dwi/sub-01_acq-D30d6lowb32dirs_dir-AP_dwi.bval | 454 | 454 | yes | n/a |
| sub-01/dwi/sub-01_acq-D30d6lowb32dirs_dir-AP_dwi.bvec | 2836 | 2836 | yes | n/a |
| sub-01/dwi/sub-01_acq-D30d6lowb32dirs_dir-AP_dwi.nii.gz | 36199367 | 36199367 | yes | PASS |

Transfer notes: two curl runs (for `sub-01_acq-D30d6lowb32dirs_dir-AP_dwi.nii.gz`) printed "Operation too slow" twice, and curl's internal retry completed the file, so no manual re-issue was needed. No file was larger than expected, and no gzip failure occurred, so no file was truncated or restarted.

Free disk on C: `df -h /c`: 39G available before the download, 38G after (96% used both times).

Two cleanup items, both disclosed: a `.datalad/config` file was downloaded by mistake in the first batch, then deleted, along with the `.datalad` folder it created. A stderr capture from the probe run went to a file in the session temp directory (outside the repository and `data/`).

## 2. Header facts (items 1 to 3)

Every raw run and the T1w have qform_code 1 and sform_code 1, identical affines, `scl_slope` and `scl_inter` both NaN (no scaling), and the descrip string `2203.11-dirty 2023-08-23T14:21:21+01:00`. The T1w descrip is empty.

| file | shape | voxel sizes (zooms) | xyzt_units | on-disk dtype | scl_slope / scl_inter | qform / sform | descrip | TR (zooms[3]) |
|---|---|---|---|---|---|---|---|---|
| raw D30d6b0 PA | 110x110x66x10 | 2.0, 2.0, 2.0, 3.6 | mm, sec | float32 | NaN / NaN | 1 / 1 | 2203.11-dirty 2023-08-23T14:21:21+01:00 | 3.6 |
| raw D30d6highb64dirs AP | 110x110x66x345 | 2.0, 2.0, 2.0, 3.6 | mm, sec | float32 | NaN / NaN | 1 / 1 | same | 3.6 |
| raw D30d6lowb32dirs AP | 110x110x66x115 | 2.0, 2.0, 2.0, 3.6 | mm, sec | float32 | NaN / NaN | 1 / 1 | same | 3.6 |
| raw D13d6highb64dirs AP | 110x110x66x276 | 2.0, 2.0, 2.0, 3.6 | mm, sec | float32 | NaN / NaN | 1 / 1 | same | 3.6 |
| raw D13d6lowb32dirs AP | 110x110x66x150 | 2.0, 2.0, 2.0, 3.6 | mm, sec | float32 | NaN / NaN | 1 / 1 | same | 3.6 |
| T1w | 192x224x224 | 1.0, 1.0, 1.0 | mm, sec | int16 | NaN / NaN | 1 / 1 | (empty) | n/a |
| preprocessed DWI | 110x110x66x896 | 2.0, 2.0, 2.0, 1.0 | mm, sec | float32 | NaN / NaN | **0 / 2** | same as raw | **1.0** |

The 4x4 affine is the same for every 3D grid (T1w excepted, which is its own grid):

```
-2.000000   0.000000  -0.000000  110.000000
-0.000000   2.000000  -0.000000 -104.042999
 0.000000   0.000000   2.000000  -70.253601
 0.000000   0.000000   0.000000    1.000000
```

Grid comparison (item 3): all five raw runs and the preprocessed file have the same xyz shape (110x110x66) and the same affine (max abs difference below 1e-6). Only the volume count differs. The preprocessed file differs from the raw headers in qform_code (0 vs 1), sform_code (2 vs 1) and TR (1.0 vs 3.6 s).

## 3. Per-file value statistics (item 2)

All volumes were read sequentially. "Frac neg" and "frac zero" are over all voxels of all volumes. `int_b0` and `int_hi` are `np.all(x == np.round(x))` on the first b0 volume and on the first volume of the highest shell. "Highest shell" is the largest nominal shell present in that file.

| file | nvol | global min | global max | vols with any negative | frac voxels < 0 | frac voxels == 0 | n b0 | mean of b0 whole-volume means | highest shell | n in it | mean over highest shell | int_b0 | int_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw D30d6b0 PA | 10 | 0 | 1555 | 0 | 0 | 0.767407 | 10 | 67.5594 | none | 0 | n/a | True | n/a |
| raw D30d6highb64dirs AP | 345 | 0 | 1932 | 0 | 0 | 0.767273 | 25 | 65.3776 | 17800 | 64 | 2.86443 | True | True |
| raw D30d6lowb32dirs AP | 115 | 0 | 1814 | 0 | 0 | 0.764443 | 19 | 67.1367 | 2300 | 32 | 11.6995 | True | True |
| raw D13d6highb64dirs AP | 276 | 0 | 1783 | 0 | 0 | 0.760376 | 20 | 66.7446 | 6000 | 64 | 5.13328 | True | True |
| raw D13d6lowb32dirs AP | 150 | 0 | 1805 | 0 | 0 | 0.765088 | 22 | 66.2732 | 1500 | 32 | 17.708 | True | True |
| preprocessed DWI | 896 | -35.1765 | 1522.59 | 885 | 4.36268e-05 | 0.779699 | 96 | 66.0128 | 17800 | 64 | 2.81535 | **False** | **False** |

Pooled b0 check: the 96 raw b0 volumes (10+25+19+20+22) average 66.443 (weighted from the per-run means). The preprocessed file's 96 b0 volumes average 66.013, a difference of -0.430 (-0.65%). I did not test whether this is a scale factor or a background effect.

Negative values: none in any raw run. The preprocessed file has negative voxels in 885 of 896 volumes (minimum -35.18). Zero-masked background: about 77% of the raw voxels are exactly zero, and about 78% of the preprocessed voxels. The preprocessed b0 mean is computed over the whole volume including those zeros and negatives.

## 4. Volume-order mapping (item 4)

Of all 120 orders of the five raw runs, exactly one matches the preprocessed bvals after rounding to the nominal shells:

`D30d6b0_PA (10)` -> `D30d6lowb32dirs_AP (115)` -> `D30d6highb64dirs_AP (345)` -> `D13d6highb64dirs_AP (276)` -> `D13d6lowb32dirs_AP (150)`

| run | preprocessed index range [start, end) | n |
|---|---|---|
| sub-01_acq-D30d6b0_dir-PA_dwi | [0, 10) | 10 |
| sub-01_acq-D30d6lowb32dirs_dir-AP_dwi | [10, 125) | 115 |
| sub-01_acq-D30d6highb64dirs_dir-AP_dwi | [125, 470) | 345 |
| sub-01_acq-D13d6highb64dirs_dir-AP_dwi | [470, 746) | 276 |
| sub-01_acq-D13d6lowb32dirs_dir-AP_dwi | [746, 896) | 150 |

Bvec agreement for this order (|dot|, b > 0, n = 800 volumes, no zero-norm vectors): mean angle 0.314 deg, max 0.794 deg.

Caveat: before rounding, only 746 of 896 preprocessed bvals equal the raw bvals exactly. The 150 differing entries equal the length of the D13 low-b run, which suggests that block differs in value and not only in rounding. I did not investigate this further (one follow-up check was denied by the sandbox), so the cause is unverified. The mapping still holds at the nominal-shell level and in the bvec angles.

The next-best orders had 50 or more mismatches, so the ranking is unambiguous.

## 5. Image-level correlation (item 5)

Pearson r on the central 20 z-slices (z indices 23 to 42 of 66), best order above. "r(raw_j)" is the mapped raw volume; "r(raw_j+1)" is the next raw volume in the same run.

| k (preprocessed) | raw run | raw j | r(pre_k, raw_j) | r(pre_k, raw_j+1) |
|---|---|---|---|---|
| 0 | D30d6b0_PA | 0 | 0.892788 | 0.892761 |
| 9 | D30d6b0_PA | 9 | 0.893136 | n/a (last of run) |
| 10 | D30d6lowb32dirs_AP | 0 | 0.910033 | 0.909781 |
| 124 | D30d6lowb32dirs_AP | 114 | 0.909848 | n/a (last of run) |
| 125 | D30d6highb64dirs_AP | 0 | 0.912106 | 0.715775 |
| 297 | D30d6highb64dirs_AP | 172 | 0.920950 | 0.606936 |
| 469 | D30d6highb64dirs_AP | 344 | 0.904016 | n/a (last of run) |
| 470 | D13d6highb64dirs_AP | 0 | 0.904686 | 0.827415 |
| 608 | D13d6highb64dirs_AP | 138 | 0.901471 | 0.735355 |
| 745 | D13d6highb64dirs_AP | 275 | 0.888998 | n/a (last of run) |
| 746 | D13d6lowb32dirs_AP | 0 | 0.911240 | 0.911680 |
| 895 | D13d6lowb32dirs_AP | 149 | 0.910680 | n/a (last of run) |

In all 12 cases r(pre_k, raw_j) is about 0.89 to 0.92. In the high-b blocks the correlation with the next raw volume drops to 0.61 to 0.83, so the mapping is supported at the image level. In the b0-only and low-b blocks the neighbouring volumes are nearly identical, so those rows do not discriminate between adjacent volumes.

## 6. Unexpected or unverified items

1. Preprocessed data are not raw-like: negative voxels in 885 of 896 volumes (min -35.18), so the preprocessed values are not non-negative magnitudes. Raw data have no negatives.
2. Zero-masked background: about 78% of preprocessed voxels are exactly 0, close to the raw value of about 77%.
3. Non-integer values: the preprocessed b0 and highest-shell volumes are not integer-valued (int_b0 and int_hi False). All raw checked volumes are integer-valued.
4. Preprocessed b0 mean (66.013) is about 0.65% below the pooled raw b0 mean (66.443). This is not explained.
5. The preprocessed header has qform_code 0 and sform_code 2 (raw: 1 and 1), and zooms[3] = 1.0 (raw: 3.6). The affine itself is identical.
6. 150 of 896 preprocessed bvals differ from the raw bvals before rounding (the nominal-shell mapping still matches). The count equals the D13 low-b run length, which may be a coincidence; the cause is unverified.
7. The raw PA b0 run has a higher whole-volume mean (67.56) than the AP b0 volumes (about 65 to 67), which may be expected from the different acquisition but is not tested.
8. Not verified: nothing about the content of the data beyond the requested statistics; no analysis or fit was performed.
