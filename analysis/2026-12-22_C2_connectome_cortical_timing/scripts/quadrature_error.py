"""Size of the false T caused only by the 27 and 45 ms direction sets differing.
Axially symmetric Gaussian signal S = exp(-b[Dp + (Da-Dp)(n.u)^2]), identical at both times, so true T = 0. n covers 500 axes.
Not a model of, or fit to, the data. Usage: python -B quadrature_error.py <study>"""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
from common import *; from extract_visit import sh_basis
i = np.arange(500); z = (i + .5) / 500; ph = np.pi * (1 + 5 ** .5) * i; N = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
p = dwi_base(3, 1); b, d, v = (np.loadtxt(p + x) for x in (".bval", ".delta", ".bvec")); out = {}
for name, Da, Dp in (("cortex_like_FA0.2", 1.0, .72), ("strong_FA0.5", 1.3, .55), ("white_matter_like", 1.7, .3)):
    for B in (1000, 2500, 5000, 7500, 10000):
        r = {}
        for D in (27, 45):
            u = v[:, (b == B) & (d == D)]; S = np.exp(-B / 1000 * (Dp + (Da - Dp) * (N @ u) ** 2)); r[D] = (S.mean(1), (S @ np.linalg.pinv(sh_basis(u, 2 if u.shape[1] < 30 else 4)).T)[:, 0])
        m = np.log(r[45][0] / r[27][0]); s = np.log(r[45][1] / r[27][1]); out[f"{name}|b{B}"] = dict(mean_rms=float(np.sqrt((m ** 2).mean())), mean_max=float(np.abs(m).max()), sh_rms=float(np.sqrt((s ** 2).mean())), sh_max=float(np.abs(s).max()))
        print(name, B, {k: round(x, 5) for k, x in out[f"{name}|b{B}"].items()})
json.dump(out, open(f"{sys.argv[1]}/outputs/direction_quadrature_error.json", "w"), indent=1)
