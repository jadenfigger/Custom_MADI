"""P6: cheap anatomical grey-matter mask for connectome2 sub-01.

T1w (1 mm, not skull-stripped) is rigidly registered (dipy mutual information) to the distortion-corrected
diffusion b0 on the 2 mm grid, resampled to that grid, segmented into CSF/GM/WM by intensity, and cross-checked
against the signal-based rule used in the main analysis.

  python analysis/post_abstract_strategy/probes/c2_sub01_anat_gm.py      (run from the repository root, PYTHONUTF8=1)
"""
import time
from pathlib import Path
import numpy as np, nibabel as nib, scipy.ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.mixture import GaussianMixture
from dipy.align.imaffine import AffineRegistration, MutualInformationMetric, transform_centers_of_mass
from dipy.align.transforms import TranslationTransform3D, RigidTransform3D
from dipy.segment.tissue import TissueClassifierHMRF

REPO = Path(__file__).resolve().parents[3]
WORK = REPO / "analysis/post_abstract_strategy/work"
T1_PATH = REPO / "data/subjects/connectome2_ds006181/sub-01/anat/sub-01_T1w.nii.gz"
MAPS = WORK / "c2pre_sub-01_maps.npz"
LOG = WORK / "c2_sub01_anat_gm.log"
OUT_NPZ = WORK / "c2pre_sub-01_anat_gm.npz"
QC_PNG = WORK / "c2_sub01_anat_gm_qc.png"

LOGF = open(LOG, "w", encoding="utf-8")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


T0 = time.time()

# ---------------------------------------------------------------- diffusion maps and masks
z = np.load(MAPS)
b0 = z["b0"].astype(np.float64)
aff_d = z["affine"].astype(np.float64)
shells = z["shells"]
M = z["mean"]                                    # (16, 110, 110, 66) float32, shell-mean / b0


def shell_idx(D, b):
    hits = np.where((shells[:, 0] == D) & (shells[:, 1] == b))[0]
    assert len(hits) == 1, (D, b)
    return int(hits[0])


i1500, i4750, i800, i350 = shell_idx(13, 1500), shell_idx(13, 4750), shell_idx(13, 800), shell_idx(13, 350)
s1500 = M[i1500].astype(np.float64)
s4750 = M[i4750].astype(np.float64)
s800 = M[i800].astype(np.float64)
s350 = M[i350].astype(np.float64)
del M

thr = 0.3 * np.percentile(b0, 98)
brain = ndi.binary_fill_holes(b0 > thr)          # filled, un-eroded diffusion brain mask
mask = ndi.binary_erosion(brain, iterations=2)   # the mask the main analysis uses
P(f"[{time.time()-T0:.0f}s] diffusion grid {b0.shape}, b0 thr {thr:.2f}, brain voxels {brain.sum()}, mask voxels {mask.sum()}")

# ---------------------------------------------------------------- T1
img = nib.load(str(T1_PATH))
t1 = np.asanyarray(img.dataobj).astype(np.float64)
t1_aff = img.affine.astype(np.float64)
P(f"T1 shape {img.shape}, zooms {tuple(float(x) for x in img.header.get_zooms())}, T1 range {t1.min():.0f}..{t1.max():.0f}")


# ---------------------------------------------------------------- registration
def mutual_info(x, y, nb=32):
    h, _, _ = np.histogram2d(x, y, bins=nb)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / np.outer(px, py)[nz])))


def register(static, label):
    t = time.time()
    reg = AffineRegistration(metric=MutualInformationMetric(nbins=32, sampling_proportion=0.3),
                             level_iters=[400, 100, 20], sigmas=[3.0, 1.0, 0.0], factors=[4, 2, 1], verbosity=0)
    c = transform_centers_of_mass(static, aff_d, t1, t1_aff)
    mt = reg.optimize(static, t1, TranslationTransform3D(), None, aff_d, t1_aff, starting_affine=c.affine)
    mr = reg.optimize(static, t1, RigidTransform3D(), None, aff_d, t1_aff, starting_affine=mt.affine)
    R = mr.affine[:3, :3]
    shift = float(np.linalg.norm(mr.affine[:3, 3]))
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) / np.cbrt(abs(np.linalg.det(R))) - 1) / 2, -1, 1))))
    tt = mr.transform(t1, interpolation="linear")    # T1 resampled onto the 2 mm diffusion grid
    P(f"  [{label}] rigid: translation norm {shift:.2f} mm, rotation {ang:.2f} deg  ({time.time()-t:.0f}s)")
    return mr.affine, tt


static_attempts = {
    "A_b0": b0,
    "B_b0xS800": b0 * s800,
    "C_brainmasked_S1500": np.where(brain, s1500, 0.0),
}
results = {}
for lab, st in static_attempts.items():
    P(f"registration attempt {lab}")
    A, tt = register(st, lab)
    mi = mutual_info(b0[mask], tt[mask])
    corr_s1500 = float(np.corrcoef(tt[mask], s1500[mask])[0, 1])
    results[lab] = dict(affine=A, t1r=tt, mi_b0=mi, corr_s1500=corr_s1500)
    P(f"  [{lab}] MI(T1_res, b0) in mask = {mi:.4f} nats ; corr(T1_res, S1500) in mask = {corr_s1500:.3f}")

# choice: highest MI with the common reference b0 (same for every attempt; attempt A optimises it directly,
# so B/C only win if A is stuck in a poor optimum)
chosen = max(results, key=lambda k: results[k]["mi_b0"])
P(f"chosen registration: {chosen}")
rigid = results[chosen]["affine"]
t1r = results[chosen]["t1r"]
mi_chosen = results[chosen]["mi_b0"]
corr_chosen = results[chosen]["corr_s1500"]

# ---------------------------------------------------------------- segmentation (2 mm grid, intensity only)
P("\nsegmentation")
P("  bias correction: NOT applied. A Gaussian of sigma 15 voxels (30 mm) of the T1 is itself dominated by the tissue"
  " contrast, so dividing by it would remove the signal the classes need.")
sl_ = ndi.find_objects(brain.astype(int))[0]
sub_t1 = t1r[sl_]
sub_brain = brain[sl_]


def relabel(final_lab, pve_list, lab_in_brain):
    """Order classes by mean T1 inside the brain: CSF (lowest), GM, WM (highest)."""
    means = [lab_in_brain[sub_brain & (final_lab == k)].mean() if (sub_brain & (final_lab == k)).any() else np.nan
             for k in range(3)]
    order = np.argsort(means)
    return order, means


def check(order, final_lab, bg_check):
    """Accept only if every class holds >=5% of brain voxels and (if bg_check) the CSF class is not background."""
    n = sub_brain.sum()
    ok = True
    counts = [int((sub_brain & (final_lab == k)).sum()) for k in order]
    P(f"    voxel counts in brain (CSF, GM, WM): {counts}")
    for cnt in counts:
        if cnt < 0.05 * n:
            ok = False
    csf_k = order[0]
    frac_csf_in_brain = (sub_brain & (final_lab == csf_k)).sum() / max((final_lab == csf_k).sum(), 1)
    if bg_check and frac_csf_in_brain < 0.5:
        ok = False
    return ok, frac_csf_in_brain


def to_full(p_sub):
    out = np.zeros(t1r.shape, np.float32)
    out[sl_] = p_sub
    out[~brain] = 0
    return out


seg_result = None
# attempt 1: literal HMRF, outside-brain voxels set to zero
P("  HMRF attempt 1: outside-brain voxels = 0")
img1 = np.where(sub_brain, sub_t1, 0.0)
try:
    hm = TissueClassifierHMRF(verbose=False)
    _, final_lab, pve = hm.classify(img1, nclasses=3, beta=0.1)
    order, means = relabel(final_lab, pve, sub_t1)
    ok, frac = check(order, final_lab, bg_check=True)
    P(f"    class means in brain (raw labels): {np.round(means, 1).tolist()}; fraction of lowest class inside brain {frac:.2f}; accepted {ok}")
    if ok:
        seg_result = ("HMRF (outside=0)", order, pve)
except Exception as e:
    P(f"    HMRF attempt 1 raised {type(e).__name__}: {e}")

# attempt 2: HMRF with outside-brain voxels filled by the nearest brain value
if seg_result is None:
    P("  HMRF attempt 2: outside-brain voxels = nearest in-brain T1 value")
    idx = ndi.distance_transform_edt(~sub_brain, return_distances=False, return_indices=True)
    img2 = sub_t1[tuple(idx)]
    try:
        hm = TissueClassifierHMRF(verbose=False)
        _, final_lab, pve = hm.classify(img2, nclasses=3, beta=0.1)
        order, means = relabel(final_lab, pve, sub_t1)
        ok, frac = check(order, final_lab, bg_check=False)
        P(f"    class means in brain (raw labels): {np.round(means, 1).tolist()}; accepted {ok}")
        if ok:
            seg_result = ("HMRF (outside=nearest)", order, pve)
    except Exception as e:
        P(f"    HMRF attempt 2 raised {type(e).__name__}: {e}")

if seg_result is not None:
    name, order, pve = seg_result
    pve_sub = [pve[..., order[c]] for c in range(3)]         # CSF, GM, WM probabilities
    pve_sub = [np.where(sub_brain, p, 0.0) for p in pve_sub]
    seg_method = name
else:
    P("  HMRF failed twice; falling back to 3-component Gaussian mixture on in-brain T1")
    vals = sub_t1[sub_brain]
    gmm = GaussianMixture(n_components=3, random_state=0, n_init=3).fit(vals[:, None])
    order = np.argsort(gmm.means_.ravel())
    post = gmm.predict_proba(sub_t1.reshape(-1, 1)).reshape(sub_t1.shape + (3,))
    pve_sub = [np.where(sub_brain, post[..., order[c]], 0.0) for c in range(3)]
    seg_method = "GMM (3 comp, intensity only)"
P(f"  segmentation used: {seg_method}")

p_csf = to_full(pve_sub[0]); p_gm = to_full(pve_sub[1]); p_wm = to_full(pve_sub[2])
hard = np.stack([p_csf, p_gm, p_wm], -1).argmax(-1)     # 0 CSF, 1 GM, 2 WM
lab_full = np.where(brain, hard + 1, 0)                 # 1 CSF, 2 GM, 3 WM for display

P("  class table (inside filled brain mask, hard labels):")
for c, nm in enumerate(["CSF", "GM", "WM"]):
    sel = brain & (hard == c)
    P(f"    {nm}: mean T1 {t1r[sel].mean():.1f}, median {np.median(t1r[sel]):.1f}, voxels {sel.sum()}")
P(f"  brain voxels {brain.sum()}, mask voxels {mask.sum()}")

# ---------------------------------------------------------------- alignment QC
P("\nalignment QC")
P(f"  MI(T1_res, b0) in mask: {mi_chosen:.4f} nats")
P(f"  corr(T1_res, S1500) in mask: {corr_chosen:.3f}")
dark_thr = np.percentile(t1r[brain], 15)
dark = brain & (t1r < dark_thr)
with np.errstate(divide="ignore", invalid="ignore"):
    adc_like = -np.log(s800 / s350) / 0.45
valid = dark & (s800 > 0) & (s350 > 0) & np.isfinite(adc_like)
csf_like = valid & (adc_like > 2.0)
frac_csf_like = csf_like.sum() / max(valid.sum(), 1)
P(f"  T1 15th percentile inside brain: {dark_thr:.1f}; T1-dark brain voxels {dark.sum()} (valid diffusion {valid.sum()})")
P(f"  fraction of T1-dark voxels that are CSF-like (-ln(S800/S350)/0.45 > 2.0): {frac_csf_like:.3f} ({csf_like.sum()}/{valid.sum()})")

# ---------------------------------------------------------------- definitions on the 2 mm grid
gm = mask & (p_gm >= 0.7)
good = mask & (p_gm >= 0.5)
gm_strict = gm & ndi.binary_erosion(good, structure=ndi.generate_binary_structure(3, 1), border_value=0)
dist = ndi.distance_transform_edt(brain)                # voxels to un-eroded brain boundary (2 mm voxels)
cortex = gm & (dist <= 3)                               # within 6 mm
deep = gm & (dist > 6)                                  # more than 12 mm
wm = mask & (p_wm >= 0.7)
csf = mask & (p_csf >= 0.7)
if gm_strict.sum() < 3000:
    P(f"  NOTE gm_strict has only {gm_strict.sum()} voxels (< 3000); kept anyway")

# ---------------------------------------------------------------- signal-based rule cross-check
with np.errstate(invalid="ignore", divide="ignore"):
    x = -np.log(np.where(s1500 > 0, s1500, np.nan)) / 1.5
rule = mask & (x >= 0.55) & (x <= 0.95) & (s4750 > 0.04) & (s4750 < 0.115)

P("\ncross-check table (counts within mask)")
for nm, a in [("gm", gm), ("gm_strict", gm_strict), ("cortex", cortex), ("deep", deep), ("wm", wm),
              ("csf", csf), ("rule", rule)]:
    P(f"  {nm:<10s} {int(a.sum()):>8d}")
nr = max(int(rule.sum()), 1)
un = rule & ~(gm | wm | csf)
P(f"  rule voxels: gm {(rule & gm).sum()/nr:.3f}, wm {(rule & wm).sum()/nr:.3f}, csf {(rule & csf).sum()/nr:.3f}, "
  f"unassigned {un.sum()/nr:.3f}")
P(f"  fraction of gm voxels passing rule: {(gm & rule).sum()/max(gm.sum(),1):.3f}")
P(f"  rule & gm voxels: {(rule & gm).sum()}; gm voxels: {gm.sum()}; rule voxels: {rule.sum()}")
for nm, a in [("gm", gm), ("gm_strict", gm_strict), ("wm", wm)]:
    P(f"  median S1500 in {nm}: {np.median(s1500[a]):.4f}; median S4750 in {nm}: {np.median(s4750[a]):.4f}")

# ---------------------------------------------------------------- save
np.savez_compressed(OUT_NPZ, gm=gm, gm_strict=gm_strict, cortex=cortex, deep=deep, wm=wm, csf=csf, mask=mask,
                    t1_resampled=t1r.astype(np.float32), p_gm=p_gm.astype(np.float32), rigid=rigid)
P(f"\nwrote {OUT_NPZ.name}")

# ---------------------------------------------------------------- QC figure
brain_k = np.where(brain.any(axis=(0, 1)))[0]
k_lo, k_hi = int(brain_k.min()), int(brain_k.max())
ax_bg = int(round(k_lo + 0.55 * (k_hi - k_lo)))
mid = [33, 55, 55]
rows = [("axial", 2, 33), ("coronal", 1, 55), ("sagittal", 0, 55), ("axial (BG level)", 2, ax_bg)]


def sl(a, axis, idx):
    if axis == 2:
        return a[:, :, idx].T
    if axis == 1:
        return a[:, idx, :].T
    return a[idx, :, :].T


seg_cmap = ListedColormap(["black", "blue", "orange", "white"])
fig, axs = plt.subplots(4, 6, figsize=(20, 13))
cols = ["b0", "T1 resampled", "T1 + mask contour", "segmentation (blue CSF, orange GM, white WM)",
        "gm (red) on S1500", "rule (cyan) on S1500"]
for r, (rname, axis, idx) in enumerate(rows):
    for c in range(6):
        a = axs[r, c]
        a.set_xticks([]); a.set_yticks([])
        if c == 0:
            a.imshow(sl(b0, axis, idx), origin="lower", cmap="gray")
        elif c == 1:
            a.imshow(sl(t1r, axis, idx), origin="lower", cmap="gray")
        elif c == 2:
            a.imshow(sl(t1r, axis, idx), origin="lower", cmap="gray")
            a.contour(sl(brain.astype(float), axis, idx), levels=[0.5], colors="yellow", linewidths=0.8, origin="lower")
        elif c == 3:
            a.imshow(sl(lab_full, axis, idx), origin="lower", cmap=seg_cmap, vmin=0, vmax=3, interpolation="nearest")
        elif c == 4:
            a.imshow(sl(s1500, axis, idx), origin="lower", cmap="gray")
            a.imshow(np.ma.masked_where(~sl(gm, axis, idx), sl(gm, axis, idx)), origin="lower", cmap="autumn", alpha=0.45)
        else:
            a.imshow(sl(s1500, axis, idx), origin="lower", cmap="gray")
            a.imshow(np.ma.masked_where(~sl(rule, axis, idx), sl(rule, axis, idx)), origin="lower", cmap="cool", alpha=0.5)
        if r == 0:
            a.set_title(cols[c], fontsize=10)
    axs[r, 0].set_ylabel(f"{rname} idx {idx}", fontsize=10)
    axs[r, 0].set_ylabel(f"{rname} idx {idx}", fontsize=10)
fig.suptitle(f"c2 sub-01 anat GM QC: registration {chosen}, segmentation {seg_method}, "
             f"MI {mi_chosen:.3f}, corr(T1,S1500) {corr_chosen:.3f}", fontsize=12)
plt.tight_layout()
plt.savefig(QC_PNG, dpi=90)
plt.close(fig)
P(f"wrote {QC_PNG.name}; BG-level axial index {ax_bg} (brain z-index range {k_lo}..{k_hi}); total {time.time()-T0:.0f}s")
LOGF.close()
