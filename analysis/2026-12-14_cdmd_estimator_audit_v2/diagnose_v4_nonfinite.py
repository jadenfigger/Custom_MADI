"""Read-only characterization of the Stage B integrity failures (verify_cdmd_audit_v2_stageB_output.txt:778-793).

Not preregistered (logged in DEVIATIONS.md). Reads raw/B/variants/*.npz only: no fitting, no writes to raw/ or gate/,
no edits to the verifier. Reports, per first-visit variants job: the voxels whose V4_magnitude_rician posterior is
non-finite, whether the other variants are finite there, the magnitude baseline s0_mag and shell signal at those
voxels, and whether the verifier's per-scan median (np.median) is NaN. It then states how many first-visit pairs the
verifier's V4 opposite count could actually compare.

Run with PYTHONDONTWRITEBYTECODE=1; stdout saved as diagnose_v4_nonfinite_output.txt.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE / "raw" / "B" / "variants"
V4 = "V4_magnitude_rician"
OTHERS = ["V0_baseline", "V1_thermal_disc", "V2_bounded_baseline", "V3_bretthorst", "V4u_magnitude_uncorrected",
          "V4s_magnitude_rician_temporal"]


def main():
    print("# diagnose_v4_nonfinite (read-only; raw/B/variants)")
    print("job                     n_vox  nonfinite_rows  kind  others_finite_there  s0_mag<=0 there  "
          "s0_mag there (min..max)  signal_mag min there  s0_mag median (all)  np.median(V4 k_io)")
    nan_med = {}
    rows_by_scan = {}
    for f in sorted(D.glob("*_ses-01_*.npz")):
        z = np.load(f)
        a = z[V4]
        bad = ~np.isfinite(a).all(1)
        sub, _, arm = f.stem.split("_", 2)
        rows_by_scan.setdefault(sub, {})[arm] = z["ras_idx"][bad]
        med = float(np.median(a[:, 0]))
        nan_med[(sub, arm)] = not np.isfinite(med)
        if not bad.any():
            print(f"{f.stem:23s} {len(a):5d}  {0:14d}  -     -                    -                -"
                  f"                        -                     {np.median(z['s0_mag']):10.2f}           {med:.3f}")
            continue
        kind = "nan" if np.isnan(a[bad]).any() else "inf"
        others_ok = all(np.isfinite(z[o][bad]).all() for o in OTHERS)
        s0b = z["s0_mag"][bad]
        print(f"{f.stem:23s} {len(a):5d}  {int(bad.sum()):14d}  {kind:4s}  {str(others_ok):19s}  "
              f"{int((s0b <= 0).sum()):3d}/{len(s0b):<3d}          {s0b.min():9.3g}..{s0b.max():<9.3g}       "
              f"{z['signal_mag'][bad].min():10.3g}            {np.median(z['s0_mag']):10.2f}           {med}")
    print()
    for sub, d in sorted(rows_by_scan.items()):
        if len(d) == 2 and (len(d["A1_D19"]) or len(d["A2_D49"])):
            same = np.array_equal(np.sort(d["A1_D19"]), np.sort(d["A2_D49"]))
            print(f"{sub}: non-finite voxel set identical in A1 and A2: {same}")
    subs = sorted({s for s, _ in nan_med})
    finite = [s for s in subs if not nan_med[(s, "A1_D19")] and not nan_med[(s, "A2_D49")]]
    n = len(finite)
    print()
    print(f"first visits whose verifier V4 per-scan median is finite in both arms: {n}/{len(subs)} ({', '.join(finite)})")
    print(f"pairs the verifier's opposite count can compare (NaN comparisons count as not opposite): "
          f"{n * (n - 1) // 2}/{len(subs) * (len(subs) - 1) // 2}")


if __name__ == "__main__":
    main()
