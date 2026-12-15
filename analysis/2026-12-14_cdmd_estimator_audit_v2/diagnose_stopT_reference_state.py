"""Post-gate diagnostic (not preregistered; written 2026-12-15 after the Stage A gate returned STOP-T).

The 12 Stage A integrity failures are all `fullmask/<scan>: reference state != replay`
(verify_cdmd_audit_v2.py line ~583). That check compares all four posterior-mean outputs
(k_io, rho, V, v_i) of the full-mask reference state with the Step 1 replay using one absolute
tolerance of 1e-9. This script reads raw/A only (no fitting) and reports, per job and per output
column, the absolute and relative differences, where the differing voxels sit, and whether the
preregistered Step 1 replay tolerances (prereg section 3: k_io abs 1e-6 s^-1, rho and V relative 1e-9,
v_i abs 1e-9) would be met. It changes nothing on disk.

Run: PYTHONDONTWRITEBYTECODE=1 python diagnose_stopT_reference_state.py
"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["k_io", "rho", "V", "v_i"]
PREREG = {"k_io": ("abs", 1e-6), "rho": ("rel", 1e-9), "V": ("rel", 1e-9), "v_i": ("abs", 1e-9)}


def main():
    jobs = sorted(glob.glob(os.path.join(HERE, "raw", "A", "validate", "*.npz"))) + \
        sorted(glob.glob(os.path.join(HERE, "raw", "A", "fullmask", "*.npz")))
    n_fail_verifier = n_fail_prereg = 0
    worst = {c: [0.0, 0.0] for c in COLS}
    print("job                                n_vox  verifier(abs<=1e-9 all cols)  prereg tolerances  "
          "max abs per column (k_io, rho, V, v_i)                  max rel   n_vox>1e-9  their positions  "
          "median k_io change")
    for f in jobs:
        part = os.path.basename(os.path.dirname(f))
        name = os.path.basename(f)[:-4]
        a = np.load(f)
        r = np.load(os.path.join(HERE, "raw", "A", "replay", name + ".npz"))
        loc = {v: i for i, v in enumerate(r["ras_idx"])}
        idx = np.array([loc[v] for v in a["ras_idx"]])
        ref, rep = a["means"][:, 0], r["replay"][idx]
        d = np.abs(rep - ref)
        rel = d / np.maximum(np.abs(rep), 1e-300)
        ok_verifier = bool(d.max() <= 1e-9)
        ok_prereg = all((d[:, j] if PREREG[c][0] == "abs" else rel[:, j]).max() <= PREREG[c][1]
                        for j, c in enumerate(COLS))
        n_fail_verifier += not ok_verifier
        n_fail_prereg += not ok_prereg
        for j, c in enumerate(COLS):
            worst[c][0] = max(worst[c][0], d[:, j].max())
            worst[c][1] = max(worst[c][1], rel[:, j].max())
        bad = np.where(d.max(1) > 1e-9)[0]
        pos = ",".join(f"{i}/{len(idx)}" for i in bad) if len(bad) else "-"
        dmed = float(np.median(ref[:, 0]) - np.median(rep[:, 0]))
        print(f"{part}/{name:28s} {len(idx):6d}  {'PASS' if ok_verifier else 'FAIL':28s}  "
              f"{'PASS' if ok_prereg else 'FAIL':17s}  "
              f"{' '.join(f'{x:.2e}' for x in d.max(0))}   {rel.max():.2e}  {len(bad):10d}  {pos:16s}  {dmed:+.2e}")
    print()
    print("worst over all 28 jobs, absolute / relative:")
    for c in COLS:
        print(f"  {c:5s} abs {worst[c][0]:.3e}  rel {worst[c][1]:.3e}")
    print(f"jobs failing the verifier's absolute 1e-9 check: {n_fail_verifier}/{len(jobs)}")
    print(f"jobs failing the preregistered replay tolerances (prereg section 3): {n_fail_prereg}/{len(jobs)}")


if __name__ == "__main__":
    main()
