import json
import math
import os
import pandas as pd
import numpy as np

BASE = "analysis/priority1_audits"
DIRS = [
    "preflight",
    "p1_1_discrepancy_and_transfer",
    "p1_2_scaling_and_kurtosis",
    "p1_4_springer_reconciliation",
]

report = {}

def check_json_finite(obj, path=""):
    issues = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(check_json_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(check_json_finite(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            issues.append(f"{path}={obj}")
    return issues

for d in DIRS:
    dpath = os.path.join(BASE, d)
    ws = {"json_files": {}, "csv_files": {}}
    for fn in sorted(os.listdir(dpath)):
        fp = os.path.join(dpath, fn)
        if fn.endswith(".json") and fn != "fontlist-v390.json":
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                nonfinite = check_json_finite(data)
                ws["json_files"][fn] = {"valid": True, "nonfinite": nonfinite}
            except Exception as e:
                ws["json_files"][fn] = {"valid": False, "error": str(e)}
        elif fn.endswith(".csv"):
            try:
                df = pd.read_csv(fp)
                col_info = {}
                total_nan = 0
                total_inf = 0
                for col in df.columns:
                    s = df[col]
                    n_na = int(s.isna().sum())
                    n_inf = 0
                    if pd.api.types.is_numeric_dtype(s):
                        arr = s.to_numpy(dtype=float, na_value=np.nan)
                        n_inf = int(np.isinf(arr).sum())
                        finite_vals = arr[np.isfinite(arr)]
                        vmin = float(np.min(finite_vals)) if len(finite_vals) else None
                        vmax = float(np.max(finite_vals)) if len(finite_vals) else None
                        col_info[col] = {"na": n_na, "inf": n_inf, "min": vmin, "max": vmax}
                    else:
                        n_empty_str = int((s.dropna().astype(str).str.strip() == "").sum())
                        col_info[col] = {"na": n_na, "empty_str": n_empty_str, "dtype": str(s.dtype)}
                    total_nan += n_na
                    total_inf += n_inf
                ws["csv_files"][fn] = {
                    "rows": int(len(df)),
                    "cols": int(len(df.columns)),
                    "total_na": total_nan,
                    "total_inf": total_inf,
                    "columns": col_info,
                }
            except Exception as e:
                ws["csv_files"][fn] = {"error": str(e)}
    report[d] = ws

with open(os.path.join(BASE, "verification", "scan_summary.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

# Print compact summary
for d, ws in report.items():
    print(f"=== {d} ===")
    for fn, info in ws["json_files"].items():
        print(f"  JSON {fn}: valid={info.get('valid')} nonfinite={info.get('nonfinite')}")
    for fn, info in ws["csv_files"].items():
        if "error" in info:
            print(f"  CSV {fn}: ERROR {info['error']}")
        else:
            na_cols = {c: v["na"] for c, v in info["columns"].items() if v.get("na", 0) > 0 or v.get("inf", 0) > 0 or v.get("empty_str", 0) > 0}
            print(f"  CSV {fn}: rows={info['rows']} cols={info['cols']} total_na={info['total_na']} total_inf={info['total_inf']} na_cols={na_cols}")
