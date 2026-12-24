from pathlib import Path
import numpy as np, nibabel as nib
REPO = Path(__file__).resolve().parents[3]; ROOT = Path(__file__).resolve().parents[1]
RAW = REPO/"data/subjects/cdmd"; DER = RAW/"derivatives/cdmd"
WORK, TAB, FIG = ROOT/"work", ROOT/"tables", ROOT/"figures"
SESSIONS = [(f"sub-{i:03d}", "ses-01") for i in range(1, 15)] + [(f"sub-{i:03d}", "ses-02") for i in range(1, 8)]
DK = {1:"bankssts",2:"caudalanteriorcingulate",3:"caudalmiddlefrontal",5:"cuneus",6:"entorhinal",7:"fusiform",8:"inferiorparietal",
 9:"inferiortemporal",10:"isthmuscingulate",11:"lateraloccipital",12:"lateralorbitofrontal",13:"lingual",14:"medialorbitofrontal",
 15:"middletemporal",16:"parahippocampal",17:"paracentral",18:"parsopercularis",19:"parsorbitalis",20:"parstriangularis",
 21:"pericalcarine",22:"postcentral",23:"posteriorcingulate",24:"precentral",25:"precuneus",26:"rostralanteriorcingulate",
 27:"rostralmiddlefrontal",28:"superiorfrontal",29:"superiorparietal",30:"superiortemporal",31:"supramarginal",32:"frontalpole",
 33:"temporalpole",34:"transversetemporal",35:"insula"}
LABELS = np.array([h+k for h in (1000, 2000) for k in DK]); NP = len(LABELS)
HEMI = np.array(["L" if l < 2000 else "R" for l in LABELS]); NAME = np.array([DK[l % 1000] for l in LABELS])
WM = np.array([2, 41, 77, 85, 251, 252, 253, 254, 255]); VENT = np.array([4, 43])
SHELLS = [(0, 0)] + [(19, b) for b in (50, 350, 800, 1500, 2400, 3450, 4750, 6000)] + [(49, b) for b in (200, 950, 2300, 4250, 6750, 9850, 13500, 17800)]
def pre(part): return "part-real_" if part == "real" else ""
def dwi_path(s, e, part): return RAW/s/e/"dwi"/f"{s}_{e}_{pre(part)}dwi.nii.gz"
def seg_dwi(s, e, part): return DER/s/e/"dwi"/f"{s}_{e}_{pre(part)}space-dwi_desc-aparcaseg_dseg.nii.gz"
def seg_t1(s, e): return DER/s/e/"anat"/f"{s}_{e}_desc-aparcaseg_dseg.nii.gz"
def load_lab(p):
    im = nib.load(str(p)); return np.round(np.asanyarray(im.dataobj)).astype(np.int32), im.affine
