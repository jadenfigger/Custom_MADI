import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = json.loads((HERE / "config/design.json").read_text())
PAIR = ROOT / "analysis/reconciliation/working_notes/estimator_brainstorm/round2/compact_pairmiddle0.15.csv"
BANK = ROOT / "data/libraries/madi_cdmd_d8_D19-49.npz"
REF = ROOT / "data/geometry_reference_si_kappa_0p9.npz"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    files = [PAIR, BANK, REF, HERE / "config/design.json", HERE / "prereg.md",
             HERE / "run.py", HERE / "design.py", HERE / "verify_block1_repeat.py"]
    files.extend(ROOT / "madi" / f for f in ("config.py", "ensemble.py", "walker_gpu.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def geometries():
    with PAIR.open() as stream, np.load(BANK) as bank:
        rows = list(csv.DictReader(stream))
        out = {}
        for row in rows:
            vol, vi = float(row["pL"]), float(row["packing"])
            idx, = np.flatnonzero((bank["nominal_Vs"] == vol) &
                                  (bank["vis"] == vi) & (bank["kios"] == 60))
            out[int(row["id"])] = (float(bank["nominal_rhos"][idx]), vol, vi, float(bank["pps"][idx]))
        if list(out) != C["nodes"]:
            raise ValueError("Unexpected pair")
        return out


def cases():
    jobs = [(g, r, t) for g in C["nodes"] for r in C["rates"] for t in C["steps_ms"]]
    if len(set(jobs)) != len(jobs) or len(jobs) != C["cap"] or len(jobs) != 18:
        raise ValueError("Invalid schedule")
    return jobs
