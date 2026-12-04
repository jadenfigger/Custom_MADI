"""Summarize tight-packing cleft time-step convergence from cleft_comparison.csv."""
from pathlib import Path
import csv
import json
import math
import numpy as np

SIGMA_M = 0.010934


def is_finite_obj(obj) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(is_finite_obj(v) for v in obj.values())
    if isinstance(obj, list):
        return all(is_finite_obj(v) for v in obj)
    return True


def shell_label(r: dict) -> str:
    return f"d{r['delta']}_D{r['Delta']}_b{r['b']}"


def summarize_subset(rows: list[dict], include_thermal: bool = False) -> dict:
    if not rows:
        return {"n_rows": 0}
    abs_ds = np.array([abs(r["signal_difference"]) for r in rows], dtype=float)
    se = np.array([r["paired_ensemble_se"] for r in rows], dtype=float)
    imax = int(np.argmax(abs_ds))
    rmax = rows[imax]
    out = {
        "n_rows": int(len(rows)),
        "median_abs_dS": float(np.median(abs_ds)),
        "p95_abs_dS": float(np.percentile(abs_ds, 95)),
        "max_abs_dS": float(abs_ds[imax]),
        "signed_dS_at_max": float(rmax["signal_difference"]),
        "max_abs_dS_sigma_m": float(abs_ds[imax] / SIGMA_M),
        "median_abs_dS_sigma_m": float(np.median(abs_ds) / SIGMA_M),
        "paired_ensemble_se_at_max": float(rmax["paired_ensemble_se"]),
        "z_at_max": float(abs_ds[imax] / rmax["paired_ensemble_se"]) if rmax["paired_ensemble_se"] > 0 else 0.0,
        "median_paired_ensemble_se": float(np.median(se)),
        "max_location": {
            "vi": float(rmax["vi"]),
            "V": float(rmax["V"]),
            "kio": int(rmax["kio"]),
            "ts_us": float(rmax["ts_us"]),
            "reference_ts_us": float(rmax["reference_ts_us"]),
            "shell": shell_label(rmax),
            "delta": int(rmax["delta"]),
            "Delta": int(rmax["Delta"]),
            "b": int(rmax["b"]),
        },
    }
    if include_thermal:
        t_rows = [r for r in rows if r["sigma_thermal"] is not None]
        if t_rows:
            t_ratio = np.array([abs(r["signal_difference"]) / r["sigma_thermal"] for r in t_rows], dtype=float)
            it = int(np.argmax(t_ratio))
            rt = t_rows[it]
            out["acquired_thermal_n_rows"] = int(len(t_rows))
            out["median_abs_dS_sigma_thermal"] = float(np.median(t_ratio))
            out["p95_abs_dS_sigma_thermal"] = float(np.percentile(t_ratio, 95))
            out["max_abs_dS_sigma_thermal"] = float(t_ratio[it])
            out["max_thermal_location"] = {
                "vi": float(rt["vi"]),
                "V": float(rt["V"]),
                "kio": int(rt["kio"]),
                "ts_us": float(rt["ts_us"]),
                "shell": shell_label(rt),
                "abs_dS": float(abs(rt["signal_difference"])),
                "sigma_thermal": float(rt["sigma_thermal"]),
                "paired_ensemble_se": float(rt["paired_ensemble_se"]),
            }
    return out


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    cdmd_m = json.loads((out_dir / "acquired_shell_metrics.json").read_text(encoding="utf-8"))
    c2_m = json.loads((out_dir / "c2_acquired_shell_metrics.json").read_text(encoding="utf-8"))

    # Parse thermal SD maps keyed by (delta, Delta, b)
    thermal_map: dict[tuple[int, int, int], float] = {}
    cdmd_acquired_keys: set[tuple[int, int, int]] = set()
    for k, v in cdmd_m["thermal_sd_by_shell"].items():
        d_str, b_str = k.split("_b")
        key = (8, int(d_str[1:]), int(b_str))
        thermal_map[key] = float(v)
        cdmd_acquired_keys.add(key)

    c2_acquired_keys: set[tuple[int, int, int]] = set()
    for k, v in c2_m["thermal_sd_by_shell"].items():
        d_str, b_str = k.split("_b")
        key = (6, int(d_str[1:]), int(b_str))
        thermal_map[key] = float(v)
        c2_acquired_keys.add(key)

    rows = []
    non_finite_count = 0
    with (out_dir / "cleft_comparison.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ds = float(r["signal_difference"])
            se = float(r["paired_ensemble_se"])
            if not (math.isfinite(ds) and math.isfinite(se)):
                non_finite_count += 1
            delta = int(float(r["delta"]))
            Delta = int(float(r["Delta"]))
            b = int(float(r["b"]))
            key = (delta, Delta, b)
            rows.append({
                "vi": float(r["vi"]),
                "V": float(r["V"]),
                "kio": int(float(r["kio"])),
                "ts_us": float(r["ts_us"]),
                "reference_ts_us": float(r["reference_ts_us"]),
                "delta": delta,
                "Delta": Delta,
                "b": b,
                "signal_difference": ds,
                "paired_ensemble_se": se,
                "is_cdmd_acquired": key in cdmd_acquired_keys,
                "is_c2_acquired": key in c2_acquired_keys,
                "sigma_thermal": thermal_map.get(key, None),
            })

    cdmd_acq = [r for r in rows if r["is_cdmd_acquired"]]
    c2_acq = [r for r in rows if r["is_c2_acquired"]]
    all_acq = [r for r in rows if r["is_cdmd_acquired"] or r["is_c2_acquired"]]
    cdmd_all = [r for r in rows if r["delta"] == 8]
    c2_all = [r for r in rows if r["delta"] == 6]

    by_ts = {}
    for ts in [1.0, 0.5]:
        ts_rows = [r for r in rows if math.isclose(r["ts_us"], ts)]
        ts_cdmd_acq = [r for r in ts_rows if r["is_cdmd_acquired"]]
        ts_c2_acq = [r for r in ts_rows if r["is_c2_acquired"]]
        ts_all_acq = [r for r in ts_rows if r["is_cdmd_acquired"] or r["is_c2_acquired"]]
        label = f"ts_{ts:.1f}_vs_0.25_us"
        by_ts[label] = {
            "all_simulated": summarize_subset(ts_rows, include_thermal=True),
            "cdmd_acquired": summarize_subset(ts_cdmd_acq, include_thermal=True),
            "c2_acquired": summarize_subset(ts_c2_acq, include_thermal=True),
            "all_acquired": summarize_subset(ts_all_acq, include_thermal=True),
        }

    cells = sorted({(r["vi"], r["V"], r["kio"]) for r in rows})
    by_cell = {}
    for vi, V, kio in cells:
        ckey = f"vi{vi:.2f}_V{V:.1f}_k{kio}"
        c_rows = [r for r in rows if r["vi"] == vi and r["V"] == V and r["kio"] == kio]
        c_ts1 = [r for r in c_rows if math.isclose(r["ts_us"], 1.0)]
        c_ts05 = [r for r in c_rows if math.isclose(r["ts_us"], 0.5)]
        by_cell[ckey] = {
            "vi": vi,
            "V": V,
            "kio": kio,
            "overall_all_simulated": summarize_subset(c_rows, include_thermal=True),
            "ts_1.0_vs_0.25_us": summarize_subset(c_ts1, include_thermal=True),
            "ts_0.5_vs_0.25_us": summarize_subset(c_ts05, include_thermal=True),
        }

    result = {
        "source_file": "cleft_comparison.csv",
        "sigma_m": SIGMA_M,
        "thermal_sd_sources": {
            "cdmd": "acquired_shell_metrics.json (9 acquired cortical-GM shells)",
            "c2": "c2_acquired_shell_metrics.json (13 simulated P1.1 valid cortical-GM shells; b=50 not simulated)",
        },
        "n_rows": len(rows),
        "n_cells": len(cells),
        "ts_us_tested": [1.0, 0.5],
        "reference_ts_us": 0.25,
        "non_finite_rows": non_finite_count,
        "all_finite": non_finite_count == 0,
        "overall_all_simulated": summarize_subset(rows, include_thermal=True),
        "by_protocol": {
            "cdmd_acquired_9shells": summarize_subset(cdmd_acq, include_thermal=True),
            "c2_acquired_13shells": summarize_subset(c2_acq, include_thermal=True),
            "all_acquired_22shells": summarize_subset(all_acq, include_thermal=True),
            "cdmd_all_simulated": summarize_subset(cdmd_all, include_thermal=True),
            "c2_all_simulated": summarize_subset(c2_all, include_thermal=True),
        },
        "by_ts_us": by_ts,
        "by_cell": by_cell,
    }

    assert is_finite_obj(result), "Non-finite value detected in cleft_metrics.json!"
    out_path = out_dir / "cleft_metrics.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(rows)} rows, all_finite={result['all_finite']})")
    print("Overall max |dS|:", result["overall_all_simulated"]["max_abs_dS"],
          f"({result['overall_all_simulated']['max_abs_dS_sigma_m']:.3f} sigma_m)",
          "at", result["overall_all_simulated"]["max_location"])
    print("CDMD acquired max |dS|:", result["by_protocol"]["cdmd_acquired_9shells"]["max_abs_dS"],
          f"({result['by_protocol']['cdmd_acquired_9shells']['max_abs_dS_sigma_m']:.3f} sigma_m,",
          f"{result['by_protocol']['cdmd_acquired_9shells']['max_abs_dS_sigma_thermal']:.3f} sigma_thermal)")
    print("C2 acquired max |dS|:", result["by_protocol"]["c2_acquired_13shells"]["max_abs_dS"],
          f"({result['by_protocol']['c2_acquired_13shells']['max_abs_dS_sigma_m']:.3f} sigma_m,",
          f"{result['by_protocol']['c2_acquired_13shells']['max_abs_dS_sigma_thermal']:.3f} sigma_thermal)")
    for ts_k, v in result["by_ts_us"].items():
        print(f"  {ts_k}: all_sim max={v['all_simulated']['max_abs_dS']:.6f} "
              f"({v['all_simulated']['max_abs_dS_sigma_m']:.3f} sigma_m), "
              f"cdmd_acq max={v['cdmd_acquired']['max_abs_dS']:.6f}, "
              f"c2_acq max={v['c2_acquired']['max_abs_dS']:.6f}")


if __name__ == "__main__":
    main()
