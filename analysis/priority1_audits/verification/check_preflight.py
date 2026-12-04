import json
import os
import pandas as pd
import nibabel as nib
import numpy as np

BASE = "analysis/priority1_audits"
PRE = os.path.join(BASE, "preflight")
OUT = os.path.join(BASE, "verification", "results_preflight.json")

with open(os.path.join(PRE, "metrics.json"), "r", encoding="utf-8") as f:
    m = json.load(f)

df = pd.read_csv(os.path.join(PRE, "inputs.csv"))

# 1. Check all 260 paths exist and match recorded byte sizes
missing = []
size_mismatches = []
for _, row in df.iterrows():
    p = row["path"]
    if not os.path.exists(p):
        missing.append(p)
    else:
        sz = os.path.getsize(p)
        if int(sz) != int(row["bytes"]):
            size_mismatches.append({"path": p, "csv_bytes": int(row["bytes"]), "actual_bytes": int(sz)})

# 2. Check C2 tissue segmentation voxel counts independently
seg_path = "analysis/post_abstract_strategy/work/c2_sub01_harmonized/sub-01_tissue_seg.nii.gz"
seg = nib.load(seg_path).get_fdata()
gm_vox = int(np.sum(seg == 2))
wm_vox = int(np.sum(seg == 5))

# 3. Check universal library size & CDMD sessions count
univ_path = "data/libraries/madi_dense_universal_remediated.npz"
univ_bytes = os.path.getsize(univ_path)
cdmd_rows = df[df["kind"].str.contains("cdmd", case=False, na=False)]
n_cdmd_part_real = int((df["path"].str.contains("part-real", case=False, na=False) & df["path"].str.endswith(".nii.gz")).sum())

consistency_checks = [
    {
        "quantity": "inputs.csv total existing files",
        "readme_value": 260,
        "recomputed_value": int(len(df) - len(missing)),
        "match": len(missing) == 0,
    },
    {
        "quantity": "universal_archive_bytes",
        "readme_value": m["universal_archive_bytes"],
        "recomputed_value": int(univ_bytes),
        "match": int(univ_bytes) == int(m["universal_archive_bytes"]),
    },
    {
        "quantity": "c2_cortical_gm_voxels_qc (label 2)",
        "readme_value": m["c2_cortical_gm_voxels_qc"],
        "recomputed_value": gm_vox,
        "match": gm_vox == int(m["c2_cortical_gm_voxels_qc"]),
    },
    {
        "quantity": "c2_deep_wm_voxels_qc (label 5)",
        "readme_value": m["c2_deep_wm_voxels_qc"],
        "recomputed_value": wm_vox,
        "match": wm_vox == int(m["c2_deep_wm_voxels_qc"]),
    },
    {
        "quantity": "cdmd_sessions_with_part_real_nifti (inputs.csv distinct sub/ses)",
        "readme_value": m["cdmd_sessions_with_part_real_nifti"],
        "recomputed_value": int(
            df[df["path"].str.contains("part-real", case=False, na=False)]["path"]
            .str.extract(r"(sub-\d+[/\\]ses-\d+)")[0]
            .nunique()
        ),
        "match": int(
            df[df["path"].str.contains("part-real", case=False, na=False)]["path"]
            .str.extract(r"(sub-\d+[/\\]ses-\d+)")[0]
            .nunique()
        ) == int(m["cdmd_sessions_with_part_real_nifti"]),
    },
]

unit_checks = {
    "gpu_total_mib_positive": m["gpu_total_mib"] == 6144,
    "ram_total_gb_plausible": 15.0 <= m["ram_total_bytes"] / 1e9 <= 17.0,
    "universal_archive_gb_plausible": 15.0 <= m["universal_archive_bytes"] / 1e9 <= 15.5,
    "all_inputs_exist": len(missing) == 0,
    "size_mismatches_count": len(size_mismatches),
}

out = {
    "consistency_checks": consistency_checks,
    "unit_checks": unit_checks,
    "missing_files": missing,
    "size_mismatches": size_mismatches,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("PREFLIGHT CHECKS:", json.dumps(consistency_checks, indent=2))
print("UNIT CHECKS:", unit_checks)
