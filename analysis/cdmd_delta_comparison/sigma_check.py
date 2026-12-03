"""Step 1 of the optimal-sigma run: sigma_noise, model-error check, sigma_m decision.

Writes outputs/sigma_m_decision.json.  Run from repo root:
    PYTHONUTF8=1 python analysis/cdmd_delta_comparison/sigma_check.py
Other sessions: --sub sub-002 --ses ses-01 --part mag --out PATH.json (reads the
[mag_]A8_all_map fit of that session).  compute(sess) is importable (cohort driver).
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_arms as ra  # noqa: E402  (Session paths)

REPO = ra.REPO
DERIV = ra.DERIV
SUB, SES = ra.SUB, ra.SES
CDMD = ra.SEG_DIR
PREP = ra.PREP
FITS = ra.FITS_DIR
OUT = Path(__file__).resolve().parent / "outputs"
MASK = ra.MASK
SEG = ra.DEFAULT_SESSION.seg
A8_SHELLS = {19: [1500, 2400, 3450, 4750, 6000], 49: [2300, 4250, 6750, 9850]}
GM = list(range(1000, 1036)) + list(range(2000, 2036))
WM = [2, 41]


def load3d(p):
    return np.asarray(nib.load(str(p)).dataobj)


def compute(sess=None, fit_dir=None) -> dict:
    """sigma_m decision record for one session (default sub-001 ses-01 real).

    fit_dir: folder holding residual_map.nii.gz (default: sess.fit_dir("A8_all_map")).
    """
    sess = sess or ra.DEFAULT_SESSION
    MASK, SEG = sess.mask, sess.seg
    fit_dir = Path(fit_dir) if fit_dir else sess.fit_dir("A8_all_map")
    per_shell = {}
    for D, bs in A8_SHELLS.items():
        j = json.loads(Path(str(sess.shellavg(D)) + ".json").read_text())
        implied = j["b0_noise"]["implied_shell_mean_noise_over_S0"]
        info = {s["b_s_mm2"]: s["n_directions_averaged"] for s in j["shells_kept"]}
        for b in bs:
            n = info[float(b)]
            # prep writes the implied noise only for n_dir 32/64; it is sigma/(S0*sqrt(n)),
            # so a session with dropped directions (e.g. 60) is scaled from the 64 value
            noise = implied.get(f"n_dir_{n}", implied["n_dir_64"] * np.sqrt(64 / n))
            per_shell[f"D{D}_b{b}"] = {"n_dir": n, "noise": noise}
    vals = np.array([v["noise"] for v in per_shell.values()])
    sigma_noise = float(np.sqrt(np.mean(vals ** 2)))

    mask = load3d(MASK) > 0
    seg = np.rint(load3d(SEG)).astype(np.int32)
    b0 = np.asarray(nib.load(str(str(sess.shellavg(19)) + ".nii.gz")).dataobj[..., 0])
    res = load3d(fit_dir / "residual_map.nii.gz").astype(np.float64)
    valid = mask & (b0 > 0) & np.isfinite(res)
    # residual_map = squared L2 distance ||m - lib||^2 = SSE over the 9 columns
    # (madi/library.py match_voxels_batch: dists = m2 + l2 - 2 m.l; may be tiny negative)
    rms = np.sqrt(np.clip(res, 0, None) / (9 - 3))
    out = {}
    for name, labs in (("cortical_GM", GM), ("cerebral_WM", WM)):
        sel = valid & np.isin(seg, labs)
        out[name] = {"n_voxels": int(sel.sum()),
                     "median_rms_resid_per_dof": float(np.median(rms[sel])),
                     "median_sse": float(np.median(res[sel])),
                     "p25_p75_rms": [float(np.percentile(rms[sel], 25)), float(np.percentile(rms[sel], 75))]}
    both = valid & np.isin(seg, GM + WM)
    med_tissue = float(np.median(rms[both]))
    out["GM_union_WM"] = {"n_voxels": int(both.sum()), "median_rms_resid_per_dof": med_tissue}
    thr = 1.5 * sigma_noise
    if med_tissue <= thr:
        branch, sigma_m = "noise", sigma_noise
        why = (f"median tissue RMS residual {med_tissue:.5f} <= 1.5*sigma_noise = {thr:.5f}")
    else:
        branch, sigma_m = "residual", med_tissue
        why = (f"median tissue RMS residual {med_tissue:.5f} > 1.5*sigma_noise = {thr:.5f}; "
               "sigma_m set to the median tissue RMS residual (reduced chi2 ~ 1, includes model/grid error)")
    rec = {"sigma_noise_rms_9_shells": sigma_noise, "per_shell_noise": per_shell,
           "residual_map_definition": "squared L2 distance (SSE over 9 shell columns) between S/S0 and best library entry",
           "dof": 6, "residual_check": out, "threshold_1p5_sigma_noise": thr,
           "branch": branch, "sigma_m": sigma_m, "reason": why,
           "note": "median tissue RMS residual = median over GM u WM voxels (b0>0, mask); per-region medians in residual_check"}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="sub-001")
    ap.add_argument("--ses", default="ses-01")
    ap.add_argument("--part", choices=["real", "mag"], default="real")
    ap.add_argument("--out", default=None, help="output JSON (default outputs/sigma_m_decision.json)")
    args = ap.parse_args()
    rec = compute(ra.Session(args.sub, args.ses, args.part))
    out = Path(args.out) if args.out else OUT / "sigma_m_decision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
