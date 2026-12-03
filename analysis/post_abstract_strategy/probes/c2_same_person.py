"""Same-person probe: is OpenNeuro ds006181 sub-01 the same person as ds007739 sub-02 or sub-03?

For each subject two images are built: A = b0 and B = b0 * shell-mean(Delta=13 ms, b=800).
Each ordered pair (moving -> static) is registered on A with dipy MI: translation, then rigid, then
12-parameter affine. Both the rigid and the affine results are evaluated inside the static brain mask:
Pearson r of A and of B, Pearson r of |grad B|, CSF-like Dice (B/A < 0.25), and the singular values of
the affine's 3x3 linear part (scale factors).

Run from the repository root:  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_same_person.py
"""
import itertools
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dipy.align.imaffine import AffineRegistration, MutualInformationMetric, transform_centers_of_mass
from dipy.align.transforms import TranslationTransform3D, RigidTransform3D, AffineTransform3D

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "analysis" / "post_abstract_strategy" / "work"
LOG = WORK / "c2_same_person.log"
PNG = WORK / "c2_same_person.png"
FILES = {"01": WORK / "c2raw_sub-01_maps.npz",
         "02": WORK / "c2_sub-02_maps.npz",
         "03": WORK / "c2_sub-03_maps.npz"}
DELTA, BVAL = 13, 800
CSF_THR = 0.25

lines = []


def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))


def load(path):
    with np.load(path) as z:
        b0 = np.asarray(z["b0"], dtype=np.float64)
        aff = np.asarray(z["affine"], dtype=np.float64)
        shells = np.asarray(z["shells"])
        idx = np.flatnonzero((shells[:, 0] == DELTA) & (shells[:, 1] == BVAL))
        assert idx.size == 1, (path, idx)
        mean_s = np.asarray(z["mean"][idx[0]], dtype=np.float64)
    A = b0
    B = b0 * mean_s
    mask = b0 > 0.3 * np.percentile(b0, 98)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_erosion(mask, iterations=2)
    return {"A": A, "B": B, "aff": aff, "mask": mask}


def register(moving, static):
    reg = AffineRegistration(metric=MutualInformationMetric(nbins=32, sampling_proportion=0.3),
                             level_iters=[200, 100, 20], sigmas=[3.0, 1.0, 0.0], factors=[4, 2, 1], verbosity=0)
    kw = dict(static_grid2world=static["aff"], moving_grid2world=moving["aff"])
    c = transform_centers_of_mass(static["A"], static["aff"], moving["A"], moving["aff"])
    t = reg.optimize(static["A"], moving["A"], TranslationTransform3D(), None, starting_affine=c.affine, **kw)
    r = reg.optimize(static["A"], moving["A"], RigidTransform3D(), None, starting_affine=t.affine, **kw)
    a = reg.optimize(static["A"], moving["A"], AffineTransform3D(), None, starting_affine=r.affine, **kw)
    return r, a


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def gradmag(img):
    g = np.gradient(img)
    return np.sqrt(sum(gi ** 2 for gi in g))


def ratio(B, A):
    out = np.zeros_like(B)
    np.divide(B, A, out=out, where=A > 0)
    return out


def dice(x, y):
    inter = np.logical_and(x, y).sum()
    return float(2.0 * inter / (x.sum() + y.sum())) if (x.sum() + y.sum()) > 0 else float("nan")


def evaluate(static, mov_A, mov_B):
    M = static["mask"] & (mov_A > 0)
    rA = pearson(static["A"][M], mov_A[M])
    rB = pearson(static["B"][M], mov_B[M])
    gS = gradmag(static["B"])
    gM = gradmag(mov_B)
    rG = pearson(gS[M], gM[M])
    csf_s = (ratio(static["B"], static["A"]) < CSF_THR) & M
    csf_m = (ratio(mov_B, mov_A) < CSF_THR) & M
    d = dice(csf_s, csf_m)
    return {"rA": rA, "rB": rB, "rG": rG, "dice": d, "nvox": int(M.sum())}


def sv_of(m):
    return np.linalg.svd(m.affine[:3, :3], compute_uv=False)


def main():
    subj = {k: load(p) for k, p in FILES.items()}
    for k, s in subj.items():
        log(f"sub-{k}: shape {s['A'].shape}, mask voxels {int(s['mask'].sum())}, "
            f"B median in mask {np.median(s['B'][s['mask']]):.4f}")
    log(f"Shell: Delta={DELTA} ms, b={BVAL}; CSF-like = B/A < {CSF_THR}")
    log("Pairs are moving -> static; registration on A (b0), evaluation inside static brain mask.")
    log("")

    results = {}
    for mv, st in itertools.permutations(["01", "02", "03"], 2):
        moving, static = subj[mv], subj[st]
        r_tf, a_tf = register(moving, static)
        out = {}
        for name, tf in (("rigid", r_tf), ("affine", a_tf)):
            mA = tf.transform(moving["A"])
            mB = tf.transform(moving["B"])
            out[name] = evaluate(static, mA, mB)
            out[name]["mB"] = mB
        out["sv"] = sv_of(a_tf)
        out["dev_pct"] = float(100.0 * np.max(np.abs(out["sv"] - 1.0)))
        results[(mv, st)] = out
        log(f"done {mv}->{st}")

    log("")
    hdr = (f"{'moving->static':<15}{'mode':<8}{'r(A)':>8}{'r(B)':>8}{'r(|gB|)':>9}{'CSF Dice':>10}"
           f"{'nvox':>8}  {'sv_affine (min, mid, max)':<36}{'max|s-1| %':>11}")
    log(hdr)
    log("-" * len(hdr))
    for (mv, st), out in results.items():
        sv = out["sv"]
        svs = f"{sv.min():.4f}, {np.sort(sv)[1]:.4f}, {sv.max():.4f}"
        for name in ("rigid", "affine"):
            o = out[name]
            label = f"{mv}->{st}" if name == "rigid" else ""
            svcol = svs if name == "affine" else ""
            devcol = f"{out['dev_pct']:.2f}" if name == "affine" else ""
            log(f"{label:<15}{name:<8}{o['rA']:>8.4f}{o['rB']:>8.4f}{o['rG']:>9.4f}{o['dice']:>10.4f}"
                f"{o['nvox']:>8d}  {svcol:<36}{devcol:>11}")
    log("")
    log("Note: sub-02 vs sub-03 is a baseline; it is not known for certain to be two different people.")

    # Figure: rows = pairs 01-02, 01-03, 02-03 (moving 01 / 01 / 02 onto static 02 / 03 / 03), affine result.
    pairs = [("01", "02"), ("01", "03"), ("02", "03")]
    fig, axes = plt.subplots(3, 9, figsize=(24, 8.5))
    for row, (mv, st) in enumerate(pairs):
        S_B = subj[st]["B"]
        M_B = results[(mv, st)]["affine"]["mB"]
        nx, ny, nz = S_B.shape
        views = [("axial", lambda v: v[:, :, nz // 2].T), ("coronal", lambda v: v[:, ny // 2, :].T),
                 ("sagittal", lambda v: v[nx // 2, :, :].T)]
        vmax = np.percentile(S_B[subj[st]["mask"]], 99.5)
        for vi, (vname, f) in enumerate(views):
            s_sl, m_sl = f(S_B), f(M_B)
            d_sl = np.abs(s_sl - m_sl)
            ax0, ax1, ax2 = axes[row, 3 * vi], axes[row, 3 * vi + 1], axes[row, 3 * vi + 2]
            ax0.imshow(s_sl, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            ax1.imshow(m_sl, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            ax2.imshow(d_sl, origin="lower", cmap="magma", vmin=0, vmax=vmax)
            ax0.set_title(f"{st} static B, {vname}", fontsize=8)
            ax1.set_title(f"{mv} affine-reg B, {vname}", fontsize=8)
            ax2.set_title(f"|diff|, {mv} vs {st}, {vname}", fontsize=8)
        axes[row, 0].set_ylabel(f"{mv} -> {st}", fontsize=10)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Static B (left), affine-registered moving B (middle), absolute difference (right); "
                 "pair = moving -> static", fontsize=11)
    fig.tight_layout()
    fig.savefig(PNG, dpi=110)
    plt.close(fig)
    log(f"wrote {PNG}")

    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
