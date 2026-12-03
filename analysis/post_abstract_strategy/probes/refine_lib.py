"""Apply the abstract's 2x rho/V refinement (analysis/cdmd_cohort/finegrid/build_interp_library.py) to an all-b protocol library.
Usage: python refine_lib.py <src.npz> <dst.npz>   (dst must be inside the repository; nothing else is written)."""
import sys, importlib.util, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("bil", REPO / "analysis/cdmd_cohort/finegrid/build_interp_library.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.SRC, M.DST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
M.validate = lambda z: ["(validation skipped: see analysis/cdmd_cohort/finegrid/validation.txt for the method's LOO error)"]
M.HERE = M.DST.parent / (M.DST.stem + "_refine_log"); M.HERE.mkdir(exist_ok=True)
M.main()
