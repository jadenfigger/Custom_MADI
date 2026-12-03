#!/usr/bin/env python3
"""Collect status/sub-NNN_ses-SS.json files into session_table.csv.

Sessions from figshare_manifest.json without a status file are listed with
state "not_fetched" so the table covers the whole cohort.

    python analysis/cdmd_cohort/data_prep/make_session_table.py [--dataset-root DIR]
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "data" / "subjects" / "cdmd"
MANIFEST_PATH = HERE / "figshare_manifest.json"


def book_dir(root):
    """Bookkeeping dir (status/, fetch.log, session_table.csv): data_prep/ for the
    real dataset root, the root itself for a scratch --dataset-root."""
    return HERE if Path(root).resolve() == DEFAULT_ROOT.resolve() else Path(root)

COLUMNS = [
    "sub", "ses", "session", "zip", "state", "verified", "has_part_real", "md5_ok",
    "n_volumes", "crosstab_matches_sub001", "bvals_match_sub001", "bvals_max_abs_diff",
    "gzip_ok", "part_real_n_volumes", "part_real_crosstab_matches_sub001",
    "part_real_bvals_match_sub001", "part_real_bvals_max_abs_diff", "mode", "n_errors",
    "updated_utc", "crosstab_acceptable", "volumes_vs_reference", "crosstab_deviation",
]


def sort_key(sub, ses):
    return (sub, ses)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args(argv)
    root = args.dataset_root.resolve()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = {}
    for stem, sess in manifest["sessions"].items():
        sub, ses = sess["bids_sub"], sess["bids_ses"]
        rows[(sub, ses)] = {
            "sub": sub, "ses": ses, "session": stem, "zip": sess["zip"], "state": "not_fetched",
            "verified": False, "has_part_real": sess["has_part_real"],
        }

    status_dir = book_dir(root) / "status"
    for path in sorted(status_dir.glob("sub-*_ses-*.json")) if status_dir.exists() else []:
        m = re.fullmatch(r"(sub-\d{3})_(ses-\d{2})\.json", path.name)
        if not m:
            continue
        st = json.loads(path.read_text(encoding="utf-8"))
        key = (m.group(1), m.group(2))
        row = rows.get(key, {"sub": key[0], "ses": key[1], "session": st.get("session"), "zip": st.get("zip")})
        row.update({
            "state": "verified" if st.get("verified") is True else "failed",
            "verified": st.get("verified") is True,
            "has_part_real": st.get("has_part_real", row.get("has_part_real")),
            "md5_ok": st.get("md5_ok"),
            "n_volumes": st.get("n_volumes"),
            "crosstab_matches_sub001": st.get("crosstab_matches_sub001"),
            "bvals_match_sub001": st.get("bvals_match_sub001"),
            "bvals_max_abs_diff": st.get("bvals_max_abs_diff"),
            "gzip_ok": st.get("gzip_ok"),
            "part_real_n_volumes": st.get("part_real_n_volumes"),
            "part_real_crosstab_matches_sub001": st.get("part_real_crosstab_matches_sub001"),
            "part_real_bvals_match_sub001": st.get("part_real_bvals_match_sub001"),
            "part_real_bvals_max_abs_diff": st.get("part_real_bvals_max_abs_diff"),
            "mode": st.get("mode"),
            "n_errors": len(st.get("errors", [])),
            "updated_utc": st.get("updated_utc"),
            "crosstab_acceptable": st.get("crosstab_acceptable"),
            "volumes_vs_reference": st.get("volumes_vs_reference"),
            "crosstab_deviation": json.dumps(st["crosstab_deviation"]) if st.get("crosstab_deviation") else "",
        })
        rows[key] = row

    out = book_dir(root) / "session_table.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for key in sorted(rows, key=lambda k: sort_key(*k)):
            w.writerow(rows[key])
    counts = {}
    for r in rows.values():
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    print(f"wrote {out} ({len(rows)} rows): {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
