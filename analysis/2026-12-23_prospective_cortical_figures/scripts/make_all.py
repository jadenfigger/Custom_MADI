"""Rebuild every table, figure and check. Run: PYTHONDONTWRITEBYTECODE=1 python -B scripts/make_all.py (about 30 s)."""
import subprocess, sys
from pathlib import Path
D = Path(__file__).resolve().parent; start = lambda *a: subprocess.Popen([sys.executable, "-B", *a], cwd=D)
def group(*jobs):
    if any([p.wait() for p in [start(*j) for j in jobs]]): sys.exit("a step failed")
group(["anchors.py"], ["sensitivity.py"]); group(["temporal.py"])
group(["fig4.py"], ["fig5.py"], *(["supp.py", s] for s in ("S1", "S2", "S3", "S4"))); group(["verify.py"])
