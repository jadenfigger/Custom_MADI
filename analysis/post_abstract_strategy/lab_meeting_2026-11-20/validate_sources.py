"""Read-only check of archived meeting inputs; no model refits or output writes.

Run from repository root: python -B analysis/post_abstract_strategy/lab_meeting_2026-11-20/validate_sources.py
"""
from pathlib import Path
import importlib.util
import sys
import numpy as np
import pandas as pd
import nibabel as nib

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
POST = HERE.parent
ROOT = POST.parent.parent
spec = importlib.util.spec_from_file_location("prior_free_readonly", POST / "prior_free_figures/make_prior_free_figures.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
summary = pd.read_csv(POST / "prior_free_figures/prior_free_summary.csv")
signals = pd.read_csv(POST / "cortical_decay_figures/shell_signals_and_residuals.csv")
fits = pd.read_csv(POST / "cortical_decay_figures/fit_parameters.csv")
libs = {}
for ds, cfg in mod.DATASETS.items():
    lib = mod.pas.Lib(cfg["lib"])
    libs[ds] = lib
    bn = mod.kio_bins(lib.kio)
    lib.kio_w = bn["width"][bn["idx"]]
    assert lib.N == 74613
    result = mod.compute_dataset(ds, "cortex", lib)
    for proto, res in result.items():
        for param in mod.PARAMS:
            saved = summary[(summary.figure == "fig1_cortex") & (summary.dataset == ds)
                            & (summary.protocol == proto) & (summary.parameter == param)].iloc[0]
            calc = res[param]
            np.testing.assert_allclose(calc["eq_q"], saved[["q025", "median", "q975"]].to_numpy(float), rtol=1e-5)
            np.testing.assert_allclose(calc["prof_ci"], saved[["prof_lo", "prof_hi"]].to_numpy(float), rtol=1e-5)
            np.testing.assert_allclose(calc["eq_mode"], saved.eq_mode, rtol=1e-5)
    row = fits[(fits.model == "M1") & fits.dataset.str.startswith("CDMD" if ds == "CDMD" else "Connectome")].iloc[0]
    np.testing.assert_allclose(result["all9"]["chi2_min"], row.chi2, rtol=1e-8)
    print(f"PASS {ds}: N={lib.N}; kio={np.unique(lib.kio).min():g}..{np.unique(lib.kio).max():g}; all12 cortex marginal/profile summaries reproduced")
for attr in ("kio", "rho", "V", "vi", "q"):
    np.testing.assert_allclose(getattr(libs["CDMD"], attr), getattr(libs["C2"], attr))
stem = ROOT / "data/subjects/cdmd/sub-002/ses-01/dwi/sub-002_ses-01_part-real_dwi"
b = np.loadtxt(str(stem) + ".bval").ravel()
d = np.loadtxt(str(stem) + ".delta").ravel()
im = nib.load(str(stem) + ".nii.gz")
assert len(b) == len(d) == im.shape[3] == 850
assert (b == 0).sum() == 50
print("CDMD on-disk image:", im.shape, "zooms", im.header.get_zooms())
for timing in (19, 49):
    print("CDMD acquired Delta", timing, [(float(bb), int(((d == timing) & (b == bb)).sum())) for bb in np.unique(b[d == timing])])
pre = ROOT / "data/subjects/connectome2_ds006181/derivatives/preprocessed_dwi/sub-01"
b = np.loadtxt(pre / "sub-01_preprocessed_dwi.bval").ravel()
d = np.loadtxt(pre / "sub-01_preprocessed.diffusionTime").ravel()
assert len(b) == len(d) == 896 and (b == 0).sum() == 96
assert (b == 2401).sum() == 64
for timing in (13, 30):
    print("C2 acquired Delta", timing, [(float(bb), int(((d == timing) & (b == bb)).sum())) for bb in np.unique(b[d == timing])])
for name, count in (("CDMD sub-002", 60786), ("Connectome 2.0 sub-01", 15901)):
    ss = signals[signals.dataset == name]
    assert len(ss) == 9 and (ss.n_voxels == count).all()
print("PASS shell tables: nine rows per dataset, stated voxel counts; physical parameter grids and q identical")
print("NOTE masks/signal extraction are traced to generating code, not reconstructed in this lightweight check.")
