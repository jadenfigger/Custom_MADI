"""P1 shared paths. Stage A rule: nothing in this folder may compute or print an MD change between sessions before `approved, run`."""
from pathlib import Path
import numpy as np, nibabel as nib
ROOT = Path(__file__).resolve().parents[1]; REPO = ROOT.parents[1]
RAW = REPO/"data/subjects/cdmd"; DER = RAW/"derivatives/cdmd"
WORK, RES, FIG = ROOT/"work", ROOT/"results", ROOT/"figures"
C1W = REPO/"analysis/2026-12-22_C1_cdmd_cortical_timing/work"; L1 = REPO/"analysis/2026-12-22_L1_motor_learning"
SUBS = [f"sub-{i:03d}" for i in range(1, 8)]; SES = ("ses-01", "ses-02"); JOBS = [(s, e) for s in SUBS for e in SES]
def t1(s, e): return RAW/s/e/"anat"/f"{s}_{e}_T1w.nii.gz"
def seg_t1(s, e): return DER/s/e/"anat"/f"{s}_{e}_desc-aparcaseg_dseg.nii.gz"
def pre(p): return "part-real_" if p == "real" else ""
def dwi(s, e, p="real"): return RAW/s/e/"dwi"/f"{s}_{e}_{pre(p)}dwi.nii.gz"
def seg_dwi(s, e, p="real"): return DER/s/e/"dwi"/f"{s}_{e}_{pre(p)}space-dwi_desc-aparcaseg_dseg.nii.gz"
def lab(p): im = nib.load(str(p)); return np.round(np.asanyarray(im.dataobj)).astype(np.int32), im.affine
