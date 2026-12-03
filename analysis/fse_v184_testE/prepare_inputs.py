#!/usr/bin/env python3
"""Data preparation for MADI fits of the single-slice rodent-brain FSE-DWI scan
FSE-DWI_11-03-2026_v184_testE (delta = 5 ms; Delta in {15, 40} ms; b in
{1000, 2500, 4000, 6000}; 6 directions per shell per Delta; 4 b0).

Writes (to data/outputs/<exp>/prep/): brain mask, Rician-corrected and
uncorrected per-Delta shell-average 4D NIfTIs (+ .bval) loadable by
scripts/fit_data.py with --direction-scheme prescanner_averaged, a sidecar
JSON, DTI FA/MD, a crude tissue-class map and a QC figure.

Brain mask: Rician-corrected mean b0 m; k = m > 0.4*Otsu(m); columns x < 36 and
x > 81 are zeroed (MANUAL x bounds for this one scan: the column profile drops
sharply at x~35 and x~83, the skull boundaries); binary opening (1 iter),
largest 2D component, fill holes, one erosion.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from fit_data import rician_correct_secondmoment  # noqa: E402

EXP = "FSE-DWI_11-03-2026_v184_testE"
E = Path(r"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing"
         r"\DWI-FSE-Sequence\experiments") / EXP
DEFAULT_ROOT = REPO / "data" / "outputs" / EXP
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("--raw", type=Path, default=E / f"{EXP}.nii.gz",
                 help="raw magnitude NIfTI (128x128x1x52, same volume order); default: the original recon")
_ap.add_argument("--out-root", type=Path, default=DEFAULT_ROOT,
                 help="output root (prep/ is written below it); default: the as-acquired root")
_ap.add_argument("--mask-from", type=Path, default=None,
                 help="use this brain mask NIfTI instead of the recipe (sigma, shell averages, DTI and "
                      "tissue classes are still recomputed; the recipe mask is also computed, for the Dice)")
ARGS = _ap.parse_args()
RAW = ARGS.raw
OUT = ARGS.out_root / "prep"
OUT.mkdir(parents=True, exist_ok=True)

DELTAS = (15, 40)
BS = (1000, 2500, 4000, 6000)
N_DIR = 6
FA_WM, FA_GM, MD_CSF = 0.35, 0.25, 1.5

img = nib.load(str(RAW))
raw = np.asarray(img.dataobj, dtype=np.float64)
assert raw.shape == (128, 128, 1, 52), raw.shape
data = raw[:, :, 0, :]                       # (128,128,52) magnitude
print("data range", data.min(), data.max(), "n<=0:", int((data <= 0).sum()),
      "nonfinite:", int((~np.isfinite(data)).sum()))

# ---- protocol -------------------------------------------------------------
bval = np.loadtxt(E / f"{EXP}.bval")
beff = np.loadtxt(E / f"{EXP}_beff.bval")
rows = list(csv.DictReader(open(E / "acquisition_rows.csv")))
acq_b = np.array([float(r["acq_b"]) for r in rows])
acq_dir = np.array([[float(r["acq_x"]), float(r["acq_y"]), float(r["acq_z"])] for r in rows])
acq_D = np.array([float(r["acq_deltas_us"]) for r in rows]) / 1000.0     # ms
assert [int(r["row_1based"]) for r in rows] == list(range(1, 53))
meta = json.load(open(E / f"{EXP}.json"))
assert np.allclose(bval, acq_b) and np.allclose(beff, acq_b, rtol=1e-6)
assert np.allclose(meta["BigDeltaByVolume_ms"], acq_D)
assert np.allclose(meta["SmallDeltaByVolume_ms"], 5.0)
norms = np.linalg.norm(acq_dir, axis=1)
print("direction norm range (x1000 units), non-b0:", norms[acq_b > 0].min(), norms[acq_b > 0].max())
b0_idx = np.where(acq_b == 0)[0]
assert len(b0_idx) == 4
shell_idx = {}
for D in DELTAS:
    for b in BS:
        idx = np.where((acq_b == b) & (acq_D == D))[0]
        assert len(idx) == N_DIR, (D, b, len(idx))
        shell_idx[(D, b)] = idx
assert len(b0_idx) + sum(len(v) for v in shell_idx.values()) == 52
for k, idx in shell_idx.items():          # the 6 directions in each shell are distinct
    u = acq_dir[idx] / np.linalg.norm(acq_dir[idx], axis=1, keepdims=True)
    assert len({tuple(np.round(r, 2)) for r in u}) == N_DIR, k
print("protocol verified: 4 b0 + 2 Delta x 4 b x 6 dirs = 52")

# ---- mean b0, mask --------------------------------------------------------
m0 = data[:, :, b0_idx].mean(-1)

# ---- noise sigma ----------------------------------------------------------
obj = ndi.binary_dilation(m0 > 0.05 * m0.max(), iterations=10)
bgB = ~obj                                                   # (b) no ghost exclusion
# Phase-encode is along y (dim1); ghost streaks span all y at the x (read) columns
# of the object and of the bright structure to its right.
ox = np.where((m0 > 0.05 * m0.max()).any(1))[0]
ghost_cols = np.zeros(128, bool)
ghost_cols[max(ox.min() - 3, 0):ox.max() + 4] = True          # object x extent +/- 3
col_rms = np.array([np.sqrt((data[x][bgB[x]] ** 2).mean() / 2) if bgB[x].sum() > 5 else np.nan
                    for x in range(128)])
med_col = np.nanmedian(col_rms)
elevated = np.nan_to_num(col_rms, nan=0.0) > 1.15 * med_col   # data-driven streak columns
ghost_cols |= ndi.binary_dilation(elevated, iterations=2)
edge = np.zeros(128, bool); edge[:6] = True; edge[-6:] = True  # apodised edge columns (lower sigma)
bgA = bgB & ~ghost_cols[:, None] & ~edge[:, None]
print("ghost/edge excluded columns:", np.where(ghost_cols | edge)[0].tolist())
sigA = float(np.sqrt((data[bgA] ** 2).mean() / 2.0))        # pooled over all voxels x 52 vols
sigB = float(np.sqrt((data[bgB] ** 2).mean() / 2.0))
SIGMA = sigA

# ---- Rician correction & shell averages ----------------------------------
corr = rician_correct_secondmoment(data, SIGMA)


def shells(arr):
    b0 = arr[:, :, b0_idx].mean(-1)
    return b0, {D: np.stack([b0] + [arr[:, :, shell_idx[(D, b)]].mean(-1) for b in BS], -1)
                for D in DELTAS}


b0c, avg_c = shells(corr)
b0u, avg_u = shells(data)

# ---- brain mask (manual recipe, see docstring) ----------------------------
# Applied to the Rician-corrected mean b0. The x bounds are MANUAL for this scan.
thr = threshold_otsu(b0c)
k = b0c > 0.4 * thr
k[:36] = 0
k[82:] = 0
k = ndi.binary_opening(k, iterations=1)
lab, n = ndi.label(k)                          # default 4-connectivity (2D)
sizes = ndi.sum(k, lab, range(1, n + 1))
brain = ndi.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))
brain = ndi.binary_erosion(brain, iterations=1)
print(f"Otsu thr={thr:.4f}; mask thr=0.4*Otsu={0.4 * thr:.4f}; components={n}; "
      f"mask voxels={int(brain.sum())}")
brain_recipe = brain.copy()
mask_note = None
if ARGS.mask_from is not None:
    brain = np.asarray(nib.load(str(ARGS.mask_from)).dataobj)
    brain = (brain[:, :, 0] if brain.ndim == 3 else brain) > 0
    assert brain.shape == (128, 128), brain.shape
    dice = 2.0 * float((brain & brain_recipe).sum()) / float(brain.sum() + brain_recipe.sum())
    mask_note = dict(mask_from=str(ARGS.mask_from), recipe_mask_voxels_on_this_data=int(brain_recipe.sum()),
                     reused_mask_voxels=int(brain.sum()), dice_recipe_vs_reused=dice)
    print(f"MASK reused from {ARGS.mask_from}: {int(brain.sum())} voxels; recipe mask on this data: "
          f"{int(brain_recipe.sum())} voxels; Dice(recipe, reused) = {dice:.4f}")
blob_in = bool(brain[85:101, 55:63].any())
print("right-side blob (x85-100,y55-62) in brain mask =", blob_in)
bx = np.where(brain.any(1))[0]; by = np.where(brain.any(0))[0]
print("mask x range", bx.min(), bx.max(), "y range", by.min(), by.max())
sigC = float(np.median(data[:, :, b0_idx].std(axis=-1, ddof=1)[brain]))
print(f"sigma (a) background w/ ghost+edge exclusion: {sigA:.6f}  (n_vox={int(bgA.sum())})")
print(f"sigma (b) full dilated complement, no ghost excl.: {sigB:.6f}  (n_vox={int(bgB.sum())})")
print(f"sigma (c) in-brain temporal SD of 4 b0 (median, new mask):  {sigC:.6f}")


def save4d(arr, path):
    hdr = img.header.copy(); hdr.set_data_dtype(np.float32); hdr.set_slope_inter(None, None)
    nib.save(nib.Nifti1Image(arr[:, :, None, :].astype(np.float32), img.affine, hdr), str(path))


def save3d(arr, path, dtype):
    hdr = img.header.copy(); hdr.set_data_dtype(dtype); hdr.set_slope_inter(None, None)
    out = nib.Nifti1Image(arr[:, :, None].astype(dtype), img.affine, hdr)
    out.header.set_data_dtype(dtype)
    nib.save(out, str(path))


for D in DELTAS:
    for tag, av in (("", avg_c), ("_nocorr", avg_u)):
        p = OUT / f"fse_v184_testE_delta{D}_shellavg{tag}.nii.gz"
        save4d(av[D], p)
        (OUT / f"fse_v184_testE_delta{D}_shellavg{tag}.bval").write_text(
            "0 " + " ".join(str(b) for b in BS) + "\n")
        print("wrote", p.name, nib.load(str(p)).shape)
save3d(brain, OUT / "brain_mask.nii.gz", np.uint8)
print("brain_mask shape", nib.load(str(OUT / "brain_mask.nii.gz")).shape)
if mask_note is not None:
    save3d(brain_recipe, OUT / "brain_mask_recipe.nii.gz", np.uint8)

# ---- noise summary --------------------------------------------------------
S0_med = float(np.median(b0c[brain]))
S0_med_raw = float(np.median(b0u[brain]))
implied = SIGMA / (S0_med * np.sqrt(N_DIR))
print(f"median brain mean-b0 (corrected) = {S0_med:.5f} (uncorrected {S0_med_raw:.5f}); "
      f"implied shell-mean noise/S0 = {implied:.5f}; single-vol sigma/S0 = {SIGMA / S0_med:.5f}")

# ---- DTI ------------------------------------------------------------------
idx15 = shell_idx[(15, 1000)]
g = acq_dir[idx15] / np.linalg.norm(acq_dir[idx15], axis=1, keepdims=True)
bmat = 1000.0 * np.stack([g[:, 0] ** 2, g[:, 1] ** 2, g[:, 2] ** 2,
                          2 * g[:, 0] * g[:, 1], 2 * g[:, 0] * g[:, 2], 2 * g[:, 1] * g[:, 2]], 1)
X = np.vstack([np.concatenate([[1.0], np.zeros(6)]), np.hstack([np.ones((6, 1)), -bmat])])
Xp = np.linalg.pinv(X)                                    # ln S = ln S0 - b g^T D g
Sdti = np.concatenate([b0c[..., None], corr[:, :, idx15]], -1)       # (128,128,7)
ok = brain & (Sdti > 0).all(-1)
coef = np.log(np.where(Sdti > 0, Sdti, 1.0)) @ Xp.T                  # (128,128,7)
Dm = np.zeros((128, 128, 3, 3))
for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
    Dm[..., i, j] = coef[..., 1 + k]; Dm[..., j, i] = coef[..., 1 + k]
ev = np.linalg.eigvalsh(Dm * 1000.0)                                 # um^2/ms
MD = ev.mean(-1)
den = np.sqrt((ev ** 2).sum(-1))
FA = np.where(den > 0, np.sqrt(1.5 * ((ev - MD[..., None]) ** 2).sum(-1)) / np.where(den > 0, den, 1), 0)
FA = np.where(ok, FA, 0.0); MD = np.where(ok, MD, 0.0)
print("brain voxels with nonpositive corrected DTI signal (excluded):", int((brain & ~ok).sum()))
cls = np.zeros((128, 128), np.uint8)
csf = ok & (MD > MD_CSF)
rest = ok & ~csf
cls[rest & (FA < FA_GM)] = 1
cls[rest & (FA >= FA_WM)] = 2
cls[rest & (FA >= FA_GM) & (FA < FA_WM)] = 3
cls[csf] = 4
names = {1: "GM-like", 2: "WM-like", 3: "intermediate", 4: "CSF-like"}
cls_stats = {}
for c, nm in names.items():
    m = cls == c
    cls_stats[nm] = dict(n=int(m.sum()),
                         median_FA=float(np.median(FA[m])) if m.any() else None,
                         median_MD_um2_ms=float(np.median(MD[m])) if m.any() else None)
    print(f"class {c} {nm}: {cls_stats[nm]}")
print("brain voxels not classified:", int((brain & (cls == 0)).sum()))
save3d(FA, OUT / "dti_FA.nii.gz", np.float32)
save3d(MD, OUT / "dti_MD.nii.gz", np.float32)
save3d(cls, OUT / "tissue_class.nii.gz", np.uint8)

# ---- Delta ratio ----------------------------------------------------------
ratio = {}
for tag, av in (("rician_corrected", avg_c), ("uncorrected", avg_u)):
    ratio[tag] = {str(b): float(np.median(av[40][..., k][brain] / av[15][..., k][brain]))
                  for k, b in enumerate(BS, start=1)}
    print(f"median S(D40)/S(D15) over brain [{tag}]:", {b: round(v, 4) for b, v in ratio[tag].items()})


# ---- extra reported numbers (not in figures) -------------------------------
hi = brain & (MD > 1.0)
extra = {"n_MD_gt_1.0": int(hi.sum()), "median_ratio_MD_gt_1.0": {}, "class_median_ADC_um2_ms": {}}
for tag, av in (("rician_corrected", avg_c), ("uncorrected", avg_u)):
    extra["median_ratio_MD_gt_1.0"][tag] = {
        str(b): float(np.median(av[40][..., k][hi] / av[15][..., k][hi])) for k, b in enumerate(BS, start=1)}
for c, nm in names.items():
    m = cls == c
    extra["class_median_ADC_um2_ms"][nm] = {
        f"delta{D}": (float(np.median(np.log(avg_c[D][m][:, 0] / avg_c[D][m][:, 1]) / 1000.0 * 1000.0))
                      if m.any() else None) for D in DELTAS}
print("EXTRA", json.dumps(extra, indent=1))

# ---- sidecar JSON ---------------------------------------------------------
side = dict(
    source_file=str(RAW), source_bval=str(E / f"{EXP}.bval"),
    delta_small_ms=5.0, Delta_ms=list(DELTAS), shell_b_s_mm2=list(BS),
    output_volume_order="0 = mean b0 (4 volumes); 1..4 = b 1000, 2500, 4000, 6000",
    direction_scheme_for_fit="prescanner_averaged",
    n_b0_volumes=int(len(b0_idx)),
    per_shell_direction_counts={f"delta{D}_b{b}": int(len(shell_idx[(D, b)]))
                                for D in DELTAS for b in BS},
    sigma_estimates=dict(
        a_background_rayleigh_ghost_excluded=sigA, b_background_rayleigh_no_ghost_exclusion=sigB,
        c_inbrain_b0_temporal_sd_median=sigC, used="a_background_rayleigh_ghost_excluded",
        n_voxels_a=int(bgA.sum()), n_voxels_b=int(bgB.sum()),
        method="sigma = sqrt(mean(M^2)/2) pooled over all 52 volumes"),
    rician_correction="A = sqrt(max(M^2 - 2 sigma^2, 0)) per volume before averaging",
    S0_median_in_brain_corrected=S0_med, S0_median_in_brain_uncorrected=S0_med_raw,
    implied_shell_mean_noise_over_S0=float(implied),
    implied_shell_mean_noise_over_S0_note="sigma / (median brain mean-b0 (corrected) * sqrt(6))",
    brain_mask_voxels=int(brain.sum()), otsu_threshold=float(thr),
    brain_mask_recipe="Rician-corrected mean b0 > 0.4*Otsu; MANUAL x-bounds: columns x<36 and x>81 zeroed "
                      "(skull boundaries, this scan only); opening x1; largest component; fill holes; erosion x1",
    brain_mask_x_bounds_manual=[36, 81], right_blob_in_mask=blob_in,
    tissue_class_codes={"0": "outside mask / invalid", "1": "GM-like (FA<0.25)",
                        "2": "WM-like (FA>=0.35)", "3": "intermediate",
                        "4": "CSF-like (MD>1.5 um2/ms)"},
    tissue_classes=cls_stats, extra_numbers=extra, median_S_delta40_over_delta15_in_brain=ratio,
    fit_data_usage="--input 5,15:<delta15 nii.gz>:<delta15 .bval> 5,40:<delta40 nii.gz>:<delta40 .bval> "
                   "--direction-scheme prescanner_averaged (no .bvec needed)",
)
(OUT / "fse_v184_testE_shellavg.json").write_text(json.dumps(side, indent=2) + "\n")

# ---- QC figure ------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(17, 10))
T = lambda a: a.T  # noqa: E731
ax[0, 0].imshow(T(m0), origin="lower", vmax=np.percentile(m0, 99.5), cmap="gray")
ax[0, 0].contour(T(brain.astype(float)), [0.5], colors="r", linewidths=0.8)
ax[0, 0].set_title("mean b0 + brain mask")
ov = np.zeros((128, 128, 3)); ov[..., 0] = np.clip(m0 / np.percentile(m0, 99.5), 0, 1) * 0.5
ov[bgB & ~bgA] = (0.55, 0.55, 0.1)
ov[bgA] = (0.1, 0.6, 0.1)
ax[0, 1].imshow(ov.transpose(1, 0, 2), origin="lower")
ax[0, 1].set_title(f"sigma bg: green=(a) {sigA:.2e}; yellow=ghost/edge cols excluded\n"
                   f"(b)={sigB:.2e}, (c)={sigC:.2e}", fontsize=9)
ax[0, 2].imshow(T(np.where(brain, FA, np.nan)), origin="lower", vmin=0, vmax=1)
ax[0, 2].set_title("FA (D15 b1000 DTI)")
ax[1, 0].imshow(T(np.where(brain, MD, np.nan)), origin="lower", vmin=0, vmax=2, cmap="magma")
ax[1, 0].set_title("MD (um2/ms)")
cmap = matplotlib.colors.ListedColormap(["black", "tab:blue", "tab:red", "tab:green", "gold"])
ax[1, 1].imshow(T(cls), origin="lower", cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
ax[1, 1].set_title("class: blue GM, red WM, green interm., gold CSF")
cols = {1: "tab:blue", 2: "tab:red", 3: "tab:green", 4: "goldenrod"}
for c, nm in names.items():
    m = cls == c
    if not m.any():
        continue
    for D, ls in ((15, "--"), (40, "-")):
        y = np.median(avg_c[D][m][:, 1:] / avg_c[D][m][:, [0]], axis=0)
        ax[1, 2].plot(BS, y, ls, marker="o", color=cols[c], label=f"{nm} D{D}")
ax[1, 2].set_yscale("log"); ax[1, 2].set_xlabel("b (s/mm2)")
ax[1, 2].set_ylabel("median S/S0 (Rician-corrected)")
ax[1, 2].legend(fontsize=7); ax[1, 2].set_title("per-class median decay")
for a in ax.ravel()[:5]:
    a.set_xlabel("x (read)"); a.set_ylabel("y (phase)")
plt.tight_layout(); plt.savefig(OUT / "qc_prep.png", dpi=110)
print("done")
