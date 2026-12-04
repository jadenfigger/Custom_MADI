"""Summarize MC interpolation error only at acquired CDMD shells."""
from pathlib import Path
import csv, json
import numpy as np

root = Path.cwd()
out = Path(__file__).resolve().parent
thermal_file = root / "analysis/priority1_audits/p1_1_discrepancy_and_transfer/subject_noise_covariances.npz"
cov = np.load(thermal_file)["covariance"][:, 0]  # cortical GM, 14 subjects, 9 protocol shells
thermal_sd = np.median(np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1)), axis=0)
shells = [(19, 1500), (19, 2400), (19, 3450), (19, 4750), (19, 6000),
          (49, 2300), (49, 4250), (49, 6750), (49, 9850)]
rows = []
for path in sorted(out.glob("point_*.npz")):
    q = np.load(path)
    bvals = q["b_values"]
    ens = q["ensemble_S"]
    for si, (Delta, bval) in enumerate(shells):
        di = 0 if Delta == 19 else 1
        j = int(np.flatnonzero(bvals == bval)[0])
        mc = float(q["S"][di, j])
        se = float(np.std(ens[:, di, j], ddof=1) / np.sqrt(len(ens)))
        # Interpolated library prediction is joined by point/shell below.
        rows.append(dict(point=path.stem, delta=8, Delta=Delta, b=bval, S_mc=mc,
                         mc_se=se, sigma_thermal=float(thermal_sd[si])))

pred_path = out / "interpolation_partial.csv"
preds = {}
with pred_path.open(newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        preds[(r["point"], int(r["Delta"]), int(float(r["b"])))]=float(r["S_2x"])
for r in rows:
    r["S_2x"] = preds[(r["point"], r["Delta"], r["b"])]
    r["abs_error"] = abs(r["S_mc"] - r["S_2x"])
    r["error_sigma_m"] = r["abs_error"] / 0.010934
    r["error_sigma_thermal"] = r["abs_error"] / r["sigma_thermal"]
    r["mc_se_sigma_thermal"] = r["mc_se"] / r["sigma_thermal"]
with (out / "interpolation_acquired_shells.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def summary(key):
    x = np.asarray([r[key] for r in rows], dtype=float)
    return {"n": int(len(x)), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "max": float(np.max(x))}

result = {"scope": "50 off-grid GM points at nine acquired CDMD shells; cortical-GM thermal SD is median over 14 subjects from P1.1 b0-propagated covariance (approximate)",
          "points": len({r["point"] for r in rows}), "rows": len(rows),
          "thermal_sd_by_shell": {f"D{D}_b{b}": float(thermal_sd[i]) for i, (D, b) in enumerate(shells)},
          "absolute_error_sigma_m": summary("error_sigma_m"),
          "absolute_error_sigma_thermal": summary("error_sigma_thermal"),
          "mc_se_sigma_thermal": summary("mc_se_sigma_thermal")}
(out / "acquired_shell_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))

# C2 has its own voxelwise thermal proxy in the P1.1 transfer diagnostic.
c2noise = np.load(root / "analysis/priority1_audits/p1_1_discrepancy_and_transfer/c2_full_transfer_residuals_voxels.npz")
c2_shells = [tuple(map(float, x)) for x in c2noise["valid_shells"]]
c2_sd = np.median(c2noise["gm_sigma_proxy"], axis=0)
with (root / "analysis/priority1_audits/p1_1_discrepancy_and_transfer/c2_full_transfer_residuals.csv").open(newline="", encoding="utf-8") as f:
    fit_status = {(float(r["delta_ms"]), float(r["b_s_mm2"])): r["status"] for r in csv.DictReader(f) if r["region"] == "cortical_GM" and r["mode"] == "fixed"}
noise_map = {sh: float(c2_sd[i]) for i, sh in enumerate(c2_shells)}
c2rows = []
with (out / "interpolation_c2.csv").open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        sh = (float(row["Delta"]), float(row["b"]))
        if sh not in noise_map:
            continue
        r = dict(row)
        r["sigma_thermal"] = noise_map[sh]
        r["fit_status"] = fit_status.get(sh, "unclassified")
        r["error_sigma_thermal"] = float(r["abs_error"]) / r["sigma_thermal"]
        r["mc_se_sigma_thermal"] = float(r["mc_se"]) / r["sigma_thermal"]
        c2rows.append(r)
with (out / "interpolation_c2_acquired_shells.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(c2rows[0])); w.writeheader(); w.writerows(c2rows)

def c2_summary(key, rows):
    x = np.asarray([float(r[key]) for r in rows])
    return {"n": int(len(x)), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "max": float(np.max(x))}

fitted = [r for r in c2rows if r["fit_status"] == "fit_shell"]
heldout = [r for r in c2rows if r["fit_status"] == "held_out_low_b"]
c2result = {"scope": "C2 P1.1 cortical-GM shell thermal proxy; all matched P1.1 valid shells in P1.3 b grid; b=50 held-out shell was not simulated",
            "points": len({r["point"] for r in c2rows}), "rows": len(c2rows),
            "fitted_shell_rows": len(fitted), "held_out_low_b_rows": len(heldout),
            "error_sigma_m_fitted": c2_summary("error_sigma_m", fitted),
            "error_sigma_thermal_fitted": c2_summary("error_sigma_thermal", fitted),
            "mc_se_sigma_thermal_fitted": c2_summary("mc_se_sigma_thermal", fitted),
            "error_sigma_thermal_heldout_low_b": c2_summary("error_sigma_thermal", heldout),
            "thermal_sd_by_shell": {f"D{int(sh[0])}_b{int(sh[1])}": sd for sh, sd in noise_map.items()}}
(out / "c2_acquired_shell_metrics.json").write_text(json.dumps(c2result, indent=2), encoding="utf-8")
print(json.dumps(c2result, indent=2))
