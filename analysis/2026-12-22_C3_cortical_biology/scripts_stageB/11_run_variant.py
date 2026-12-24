"""Run the frozen 08_stageB.py unchanged except for its output folder. argv: adapter out_name"""
import sys; from pathlib import Path
S = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(S / "scripts")); src = (S / "scripts/08_stageB.py").read_text(encoding="utf8")
old = 'OUT = STUDY / "stageB"'; assert src.count(old) == 1
out = sys.argv[2]; sys.argv = ["08", sys.argv[1]]; exec(compile(src.replace(old, f'OUT = STUDY / "stageB" / "{out}"'), "08_stageB", "exec"))
