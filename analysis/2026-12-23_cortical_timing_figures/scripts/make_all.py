"""Rebuild every figure and the verification table. Usage: PYTHONDONTWRITEBYTECODE=1 python -B make_all.py"""
import subprocess, sys
from pathlib import Path
d = Path(__file__).parent; names = ["fig1_diffusion_time_response", "fig2_geography", "fig3_amplitude_versus_shape", "figS1_alternative_explanations", "figS2_repeatability", "verify"]
ps = [(n, subprocess.Popen([sys.executable, "-B", str(d / f"{n}.py")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for n in names]; bad = 0
for n, p in ps: out = p.communicate()[0]; bad += p.returncode != 0; print(f"== {n} (exit {p.returncode})\n{out.rstrip()}")
sys.exit(bad)
