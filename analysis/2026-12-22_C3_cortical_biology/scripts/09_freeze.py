"""Write or check FREEZE.json (sha256 of plan, code, reference tables, download manifest). argv: write|check"""
import sys, json, hashlib, datetime; from pathlib import Path
S = Path(__file__).resolve().parents[1]; F = S / "FREEZE.json"
files = [S / "ANALYSIS_PLAN.md", S / "inventory/downloads_manifest.csv", S / "inventory/REFERENCE_MAPS.md", *sorted((S / "scripts").glob("*.py")), *sorted((S / "tests").glob("*.py")), *sorted((S / "derived").iterdir())]
h = {p.relative_to(S).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
if sys.argv[1] == "write":
    assert not F.exists(), "already frozen"; F.write_text(json.dumps(dict(frozen_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), sha256=h), indent=1)); print("frozen", len(h))
else:
    old = json.loads(F.read_text())["sha256"]; bad = [k for k in old if h.get(k) != old[k]]; print("OK" if not bad else "CHANGED", bad); sys.exit(bool(bad))
