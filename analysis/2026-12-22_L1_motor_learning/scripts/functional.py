"""Released group T maps (FWE-thresholded) resampled to the 1 mm grid, summarised per atlas region and parcel."""
import glob, sys, os, numpy as np, pandas as pd, nibabel as nib
from nibabel.processing import resample_from_to
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_rois import masks, R, HERE
m, parc = masks(); ref = nib.load(R + "/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz"); T = {}
for tag, g in (("task", "Task-Rest"), ("rest", "Rest-Task")):
    f = glob.glob(R + f"/fmri/**/*{g}*.nii", recursive=True)[0]; i = nib.load(f); x = np.nan_to_num(i.get_fdata())
    print(tag, i.shape, "nonzero", (x > 0).sum(), "min pos T", x[x > 0].min().round(2), "max", x.max().round(1))
    T[tag] = resample_from_to(nib.Nifti1Image(x, i.affine), ref, order=1).get_fdata()
rows = [(n, q.sum(), (T["task"][q] > 1).mean(), T["task"][q].mean(), (T["rest"][q] > 1).mean()) for n, q in m.items()]
print(pd.DataFrame(rows, columns="roi nvox task_frac task_T rest_frac".split()).round(3).to_string(index=False))
pd.DataFrame(dict(parcel=np.arange(1, 401), task_T=[T["task"][parc == i].mean() if (parc == i).any() else np.nan for i in range(1, 401)],
     rest_T=[T["rest"][parc == i].mean() if (parc == i).any() else np.nan for i in range(1, 401)], nvox=np.bincount(parc.ravel(), minlength=401)[1:])).to_csv(HERE + "/work/functional_parcels.csv", index=False)
