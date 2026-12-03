"""ds006181 (Connectome 2.0) sub-01: NIfTI header facts, per-volume value checks, and the volume-order
mapping of the preprocessed DWI onto the five raw DWI runs.  Volumes are read one at a time through
iter_volumes (never a whole 4D array).

Run from the repository root:
  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_headers.py > analysis/post_abstract_strategy/work/c2_sub01_headers.log
"""
import sys
import itertools
from pathlib import Path

import numpy as np
import nibabel as nib

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes  # noqa: E402

DS = REPO / "data" / "subjects" / "connectome2_ds006181"
DWI = DS / "sub-01" / "dwi"
PRE = DS / "derivatives" / "preprocessed_dwi" / "sub-01"
PRE_STEM = "sub-01_preprocessed_dwi"
RUNS = [  # (stem, nvols) in the order given by the task
    ("sub-01_acq-D30d6b0_dir-PA_dwi", 10),
    ("sub-01_acq-D30d6highb64dirs_dir-AP_dwi", 345),
    ("sub-01_acq-D30d6lowb32dirs_dir-AP_dwi", 115),
    ("sub-01_acq-D13d6highb64dirs_dir-AP_dwi", 276),
    ("sub-01_acq-D13d6lowb32dirs_dir-AP_dwi", 150),
]
NOMINAL = np.array([0, 50, 200, 350, 800, 950, 1500, 2300, 2400, 3450, 4250, 4750,
                    6000, 6750, 9850, 13500, 17800], float)
B0_MAX = 25  # b < 25 counts as b0


def nearest_shell(b):
    b = np.asarray(b, float).reshape(-1)
    return NOMINAL[np.argmin(np.abs(b[:, None] - NOMINAL[None, :]), axis=1)]


def load_bvec(path):
    v = np.loadtxt(path)
    if v.shape[0] != 3:
        v = v.T
    return v


def header_facts(label, path):
    img = nib.load(str(path))
    h = img.header
    zooms = h.get_zooms()
    descrip = bytes(h["descrip"]).rstrip(b"\x00").decode("latin-1", "replace")
    print(f"### {label}")
    print(f"  file: {path.relative_to(REPO).as_posix()}")
    print(f"  shape: {tuple(int(s) for s in img.shape)}")
    print(f"  voxel sizes (zooms): {tuple(round(float(z), 6) for z in zooms)}  xyzt_units: {h.get_xyzt_units()}")
    print(f"  on-disk dtype: {h.get_data_dtype()}")
    print(f"  scl_slope: {float(h['scl_slope'])}  scl_inter: {float(h['scl_inter'])}")
    print(f"  qform_code: {int(h['qform_code'])}  sform_code: {int(h['sform_code'])}")
    print("  affine (4x4):")
    for row in img.affine:
        print("    " + "  ".join(f"{x: 12.6f}" for x in row))
    print(f"  descrip: {descrip!r}")
    if len(img.shape) == 4:
        print(f"  TR (zooms[3]): {float(zooms[3])}")
    print(flush=True)
    return img


def pass_file(label, img, bval, want):
    """One sequential pass over all volumes of a 4D file.  Stores central-slice arrays for volumes in `want`."""
    nvol = int(img.shape[3])
    nvox = int(np.prod(img.shape[:3]))
    nom = nearest_shell(bval)
    is_b0 = np.asarray(bval, float) < B0_MAX
    has_hi = bool((~is_b0).any())
    hi_shell = float(nom[~is_b0].max()) if has_hi else None
    hi_mask = (~is_b0) & (nom == hi_shell) if has_hi else np.zeros(nvol, bool)
    b0_first = int(np.flatnonzero(is_b0)[0])
    hi_first = int(np.flatnonzero(hi_mask)[0]) if has_hi else None
    z = int(img.shape[2])
    z0 = max(0, z // 2 - 10)
    z1 = min(z, z0 + 20)

    print(f"### {label}")
    print(f"  scaling applied by iter_volumes: slope={img.dataobj.slope} inter={img.dataobj.inter}")
    print(f"  central z-slices used for correlations: [{z0}, {z1})  (z dim = {z})")
    print("  per-volume: v, min, max, mean, n_neg_voxels, n_zero_voxels")
    vmin = np.zeros(nvol); vmax = np.zeros(nvol); vmean = np.zeros(nvol)
    nneg = np.zeros(nvol, np.int64); nzero = np.zeros(nvol, np.int64)
    int_chk = {}
    central = {}
    for v, vol in iter_volumes(img):
        x = np.asarray(vol, np.float64)
        vmin[v] = x.min(); vmax[v] = x.max(); vmean[v] = x.mean()
        nneg[v] = np.count_nonzero(x < 0); nzero[v] = np.count_nonzero(x == 0)
        if v == b0_first or (hi_first is not None and v == hi_first):
            int_chk[v] = bool(np.all(x == np.round(x)))
        if v in want:
            central[v] = x[:, :, z0:z1].copy()
        print(f"    v={v:03d} min={vmin[v]:.6g} max={vmax[v]:.6g} mean={vmean[v]:.6g} "
              f"n_neg={nneg[v]} n_zero={nzero[v]}", flush=True)
    tot = float(nvox) * nvol
    summ = dict(
        label=label, nvol=nvol, gmin=float(vmin.min()), gmax=float(vmax.max()),
        n_vol_neg=int(np.count_nonzero(nneg > 0)), frac_neg=float(nneg.sum() / tot),
        frac_zero=float(nzero.sum() / tot), n_neg_total=int(nneg.sum()), n_zero_total=int(nzero.sum()),
        n_b0=int(is_b0.sum()), b0_mean=float(vmean[is_b0].mean()), b0_first=b0_first,
        int_b0=int_chk[b0_first], hi_shell=hi_shell, n_hi=int(hi_mask.sum()),
        hi_mean=float(vmean[hi_mask].mean()) if has_hi else None,
        hi_first=hi_first, int_hi=int_chk.get(hi_first) if has_hi else None,
    )
    print(flush=True)
    return summ, central


def pearson(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def main():
    # ---- sidecars and volume-order mapping (no image data) ----
    raw = []
    for stem, nv in RUNS:
        b = np.loadtxt(DWI / f"{stem}.bval").reshape(-1)
        v = load_bvec(DWI / f"{stem}.bvec")
        assert len(b) == nv and v.shape == (3, nv), (stem, len(b), v.shape)
        raw.append((stem, nv, b, v))
    pb = np.loadtxt(PRE / f"{PRE_STEM}.bval").reshape(-1)
    pv = load_bvec(PRE / f"{PRE_STEM}.bvec")
    assert len(pb) == 896 and pv.shape == (3, 896), (len(pb), pv.shape)

    pre_nom = nearest_shell(pb)
    raw_nom = [nearest_shell(r[2]) for r in raw]
    perm_res = []
    for perm in itertools.permutations(range(len(RUNS))):
        cat = np.concatenate([raw_nom[i] for i in perm])
        nmis = int(np.count_nonzero(cat != pre_nom))
        perm_res.append((nmis, perm))
    best_nmis, best_perm = sorted(perm_res, key=lambda t: t[0])[0]

    def blocks(perm):
        out, s = [], 0
        for i in perm:
            n = raw[i][1]
            out.append((i, s, s + n))
            s += n
        return out

    best_blocks = blocks(best_perm)
    sel = []
    for (_, s, e) in best_blocks:
        sel += [s, e - 1]
    for (_, s, e) in sorted(best_blocks, key=lambda t: -(t[2] - t[1]))[:2]:
        sel.append(s + (e - s) // 2)
    sel = sorted(set(sel))
    want_raw = {i: set() for i in range(len(RUNS))}
    for k in sel:
        i, s, e = next(bl for bl in best_blocks if bl[1] <= k < bl[2])
        j = k - s
        want_raw[i].add(j)
        if j + 1 < e - s:
            want_raw[i].add(j + 1)

    # ---- section 1: header facts (header-only reads) ----
    print("=" * 100)
    print("SECTION 1: header facts (7 NIfTI files)")
    print("=" * 100, flush=True)
    imgs = {}
    for stem, _ in RUNS:
        imgs[stem] = header_facts(f"raw {stem}", DWI / f"{stem}.nii.gz")
    header_facts("T1w sub-01_T1w", DS / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    pre_img = header_facts("preprocessed " + PRE_STEM, PRE / f"{PRE_STEM}.nii.gz")

    # ---- section 2: per-file value statistics (one sequential pass per 4D file) ----
    print("=" * 100)
    print("SECTION 2: per-file value statistics (all volumes, sequential reads)")
    print("=" * 100, flush=True)
    summaries = []
    central_raw = {}
    for i, (stem, nv, b, v) in enumerate(raw):
        s, c = pass_file(f"raw {stem}", imgs[stem], b, want_raw[i])
        summaries.append(s)
        central_raw[i] = c
    summ_pre, central_pre = pass_file("preprocessed " + PRE_STEM, pre_img, pb, set(sel))
    summaries.append(summ_pre)

    print("SUMMARY TABLE (section 2)")
    hdr = ("file", "nvol", "gmin", "gmax", "vols_neg", "frac_neg", "frac_zero", "n_b0", "b0_mean",
           "hi_shell", "n_hi", "hi_mean", "int_b0", "int_hi")
    print(" | ".join(hdr))
    for s in summaries:
        print(" | ".join([
            s["label"], str(s["nvol"]), f"{s['gmin']:.6g}", f"{s['gmax']:.6g}", str(s["n_vol_neg"]),
            f"{s['frac_neg']:.6g}", f"{s['frac_zero']:.6g}", str(s["n_b0"]), f"{s['b0_mean']:.6g}",
            "-" if s["hi_shell"] is None else f"{s['hi_shell']:.0f}", str(s["n_hi"]),
            "-" if s["hi_mean"] is None else f"{s['hi_mean']:.6g}", str(s["int_b0"]),
            "-" if s["int_hi"] is None else str(s["int_hi"]),
        ]))
    print(flush=True)

    # ---- section 3: grid comparison ----
    print("=" * 100)
    print("SECTION 3: grid comparison, preprocessed vs each raw run")
    print("=" * 100)
    for stem, _ in RUNS:
        r = imgs[stem]
        same_shape = tuple(r.shape[:3]) == tuple(pre_img.shape[:3])
        same_aff = bool(np.allclose(r.affine, pre_img.affine, atol=1e-6))
        print(f"  {stem}: raw shape {tuple(r.shape)}  pre shape {tuple(pre_img.shape)}  "
              f"same_xyz_shape={same_shape}  same_affine={same_aff}")
        if not same_aff:
            d = np.argwhere(np.abs(r.affine - pre_img.affine) > 1e-6)
            for (a_, b_) in d:
                print(f"      affine[{a_},{b_}]: raw={r.affine[a_, b_]:.6f} pre={pre_img.affine[a_, b_]:.6f}")
    print(flush=True)

    # ---- section 4: volume-order mapping ----
    print("=" * 100)
    print("SECTION 4: volume-order mapping (all 120 permutations of the 5 raw runs)")
    print("=" * 100)
    print(f"  bval total: raw {sum(r[1] for r in raw)}, preprocessed {len(pb)}")
    print(f"  exact nominal-shell matches: {sum(1 for n, _ in perm_res if n == 0)} of {len(perm_res)}")
    exact_raw_cat = np.concatenate([raw[i][2] for i in best_perm])
    print(f"  (best perm) preprocessed bvals equal to raw bvals before rounding: "
          f"{int(np.count_nonzero(exact_raw_cat == pb))} of {len(pb)}")
    print("  top 5 permutations by number of nominal-shell mismatches:")
    for nmis, perm in sorted(perm_res, key=lambda t: t[0])[:5]:
        print(f"    mismatches={nmis:4d}  order={[RUNS[i][0] for i in perm]}")
    matches = [p for n, p in perm_res if n == 0]
    if matches:
        for perm in matches:
            print(f"  MATCH order: {[RUNS[i][0] for i in perm]}")
            cat_b = np.concatenate([raw[i][2] for i in perm])
            cat_v = np.concatenate([raw[i][3] for i in perm], axis=1)
            m = cat_b >= B0_MAX
            a = cat_v[:, m]
            bb = pv[:, m]
            na = np.linalg.norm(a, axis=0); nb = np.linalg.norm(bb, axis=0)
            ok = (na > 0) & (nb > 0)
            cosv = np.abs(np.sum(a * bb, axis=0)[ok] / (na[ok] * nb[ok]))
            ang = np.degrees(np.arccos(np.clip(cosv, 0.0, 1.0)))
            print(f"    bvec angle (|dot|, b>0, n={int(m.sum())}, zero-norm skipped={int((~ok).sum())}): "
                  f"mean={ang.mean():.6g} deg, max={ang.max():.6g} deg")
            for (i, s, e) in blocks(perm):
                print(f"    run {RUNS[i][0]}: preprocessed index range [{s}, {e})  (n={e - s})")
    else:
        print("  NO exact match.")
        best_cat_nom = np.concatenate([raw_nom[i] for i in best_perm])
        k = int(np.flatnonzero(best_cat_nom != pre_nom)[0])
        print(f"  best permutation (mismatches={best_nmis}): {[RUNS[i][0] for i in best_perm]}")
        print(f"  first mismatching index k={k}: raw nominal={best_cat_nom[k]:.0f}, "
              f"preprocessed nominal={pre_nom[k]:.0f}, preprocessed bval={pb[k]:.6g}")
    print("  best-permutation run blocks in preprocessed file:")
    for (i, s, e) in best_blocks:
        print(f"    {RUNS[i][0]}: [{s}, {e})")
    print(flush=True)

    # ---- section 5: image-level correlation ----
    print("=" * 100)
    print("SECTION 5: image correlation, preprocessed volume k vs mapped raw volume (central 20 z-slices)")
    print("=" * 100)
    print(f"  mapping used: {[RUNS[i][0] for i in best_perm]} (exact match: {bool(matches)})")
    print("  k | raw run | raw j | r(pre_k, raw_j) | r(pre_k, raw_j+1)")
    for k in sel:
        i, s, e = next(bl for bl in best_blocks if bl[1] <= k < bl[2])
        j = k - s
        grid_ok = tuple(imgs[RUNS[i][0]].shape[:3]) == tuple(pre_img.shape[:3])
        if not grid_ok:
            r0 = r1 = "grid differs"
        else:
            r0 = f"{pearson(central_pre[k], central_raw[i][j]):.6f}"
            r1 = f"{pearson(central_pre[k], central_raw[i][j + 1]):.6f}" if (j + 1) < (e - s) else "n/a (last of run)"
        print(f"  {k} | {RUNS[i][0]} | {j} | {r0} | {r1}")
    print(flush=True)


if __name__ == "__main__":
    main()
