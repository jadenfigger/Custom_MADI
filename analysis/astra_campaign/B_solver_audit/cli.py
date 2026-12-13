#!/usr/bin/env python3
"""Single CLI entry point for B_solver_audit: verify, profile, status, run, verify-canary, check, analyze, report, return-driver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bsolver.analysis import analyze_production_run, check_production_run  # noqa: E402
from bsolver.report import (  # noqa: E402
    generate_final_report_and_figures,
    prepare_sol_bundle_and_status,
    verify_site_canary,
)
from bsolver.run import run_shards_cli  # noqa: E402
from bsolver.verify import run_profile_and_sign_gate, run_verification_suite  # noqa: E402


def _parse_indices(spec: str) -> list[int]:
    """Parse '0', '0,16', or '0-15' into sorted unique integer truth indices."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for k in range(int(a), int(b) + 1):
                out.add(k)
        else:
            out.add(int(part))
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B_solver_audit workflow CLI")
    sub = parser.add_subparsers(dest="stage", required=True)

    sub.add_parser("verify", help="Run mandatory local verification checks V01..V17 and calibrate F*")
    sub.add_parser("profile", help="Benchmark paired vector & representative shard (3 repeats) and sign GO/NO-GO")
    sub.add_parser("status", help="Generate Sol shard/upload manifests, sol/HANDOFF.md, and reports/status.md after GO")

    p_run = sub.add_parser("run", help="Execute one or more truth shards (guarded by gate/GO.json)")
    p_run.add_argument("--run-id", required=True, help="Run directory name under raw/")
    p_run.add_argument("--truth-index", required=True, help="Truth index or range, e.g. '0', '0,16', '0-127'")

    p_can = sub.add_parser("verify-canary", help="Compare retrieved Sol canary shards (T000, T016) to local reference")
    p_can.add_argument("--run-id", required=True, help="Canary run directory name under raw/")

    p_chk = sub.add_parser("check", help="Verify completeness, SHA-256 hashes, and sentinels for a 128-shard run")
    p_chk.add_argument("--run-id", required=True)

    p_ana = sub.add_parser("analyze", help="Join verified shards with truth and run paired bootstrap statistics")
    p_ana.add_argument("--run-id", required=True)

    p_rep = sub.add_parser("report", help="Generate final figures, reports/verdict.json, and reports/final.md")
    p_rep.add_argument("--run-id", required=True)

    p_ret = sub.add_parser("return-driver", help="Post-return driver: check -> analyze -> report")
    p_ret.add_argument("--run-id", required=True)

    args = parser.parse_args(argv)

    if args.stage == "verify":
        res = run_verification_suite(PROJECT_ROOT)
        print(json.dumps({"all_passed": res["all_passed"], "passed": res["passed_tests"], "total": res["total_tests"]}, indent=2))
        return 0 if res["all_passed"] else 1

    if args.stage == "profile":
        res = run_profile_and_sign_gate(PROJECT_ROOT)
        print(json.dumps(res["gate_record"], indent=2))
        return 0 if res["gate_record"]["decision"] == "GO" else 1

    if args.stage == "status":
        res = prepare_sol_bundle_and_status(PROJECT_ROOT)
        print(json.dumps(res, indent=2))
        return 0

    if args.stage == "run":
        indices = _parse_indices(args.truth_index)
        res = run_shards_cli(PROJECT_ROOT, args.run_id, indices)
        print(json.dumps(res, indent=2))
        return 0

    if args.stage == "verify-canary":
        res = verify_site_canary(PROJECT_ROOT, args.run_id)
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1

    if args.stage == "check":
        res = check_production_run(PROJECT_ROOT, args.run_id)
        print(json.dumps(res, indent=2))
        return 0 if res["all_valid"] else 1

    if args.stage == "analyze":
        res = analyze_production_run(PROJECT_ROOT, args.run_id)
        print(json.dumps(res["primary_endpoint_snr50"], indent=2))
        return 0

    if args.stage == "report":
        res = generate_final_report_and_figures(PROJECT_ROOT, args.run_id)
        print(json.dumps(res, indent=2))
        return 0

    if args.stage == "return-driver":
        chk = check_production_run(PROJECT_ROOT, args.run_id)
        if not chk["all_valid"]:
            print(json.dumps(chk, indent=2))
            return 1
        analyze_production_run(PROJECT_ROOT, args.run_id)
        verdict = generate_final_report_and_figures(PROJECT_ROOT, args.run_id)
        print(json.dumps(verdict, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
