"""Numerical, integrity and labelling checks. Prints PASS/FAIL lines and writes outputs/verify.txt. Runs in well under a minute."""
import json, subprocess, sys, numpy as np, sympy as sp
from pathlib import Path
from physics import *; import physics
from ribbon import *; import ribbon
from temporal import *; from temporal import _share
from style import TAG, COL, MECH
H = Path(__file__).resolve().parents[1]; LOG = []
def ck(name, ok, info=""): LOG.append(f"{'PASS' if ok else 'FAIL'}  {name}  {info}"); print(LOG[-1])
a1, c1, a2, c2, f1, f2, f3, d1, d2 = sp.symbols("a1 c1 a2 c2 f1 f2 f3 d1 d2"); E = lambda a, c: [a + c * f for f in (f1, f2, f3)]; X, Y = E(a1, c1), E(a2, c2)
ck("determinant vanishes for any shared f with regional offset and scale", sp.expand((X[0] - X[1]) * (Y[1] - Y[2]) - (X[1] - X[2]) * (Y[0] - Y[1])) == 0)
u1, v1, u2, v2 = c1 * (f1 - f2) + d1, c1 * (f2 - f3) + d2, c2 * (f1 - f2) + d1, c2 * (f2 - f3) + d2
ck("a common additive drift (d1, d2) breaks it: W = (c1 - c2)[(f1-f2) d2 - (f2-f3) d1]", sp.simplify(sp.expand(u1 * v2 - v1 * u2 - (c1 - c2) * ((f1 - f2) * d2 - (f2 - f3) * d1))) == 0)
C = sp.Matrix(3, 3, sp.symbols("k11:14 k21:24 k31:34")); bias = (C[0, 1] - C[0, 2] - C[1, 1] + C[1, 2]) - (C[1, 0] - C[1, 1] - C[2, 0] + C[2, 1])
ck("same-visit bias depends only on time-ASYMMETRIC cross-region error covariance", sp.expand(bias.subs({C[1, 0]: C[0, 1], C[2, 0]: C[0, 2], C[2, 1]: C[1, 2]})) == 0, f"general bias = {sp.expand(bias)}")
T = AN["reconciliation_table"]; ref = dict(V1=(2.32, .68, .776), S1=(7.13, 2.01, .785), M1=(7.37, 1.74, .814))
ck("section 3 table reproduced to its printed precision", all(np.allclose([T[r]["drop_early_pct"], T[r]["drop_late_pct"]], ref[r][:2], atol=.0051) and abs(T[r]["early_share"] - ref[r][2]) < .00051 for r in ref))
ck("model A determinant is zero, B and C are not", abs(det(*increments(curve("A", "V1", T3)), *increments(curve("A", "M1", T3)))) < 1e-15 < abs(det(*increments(curve("B", "V1", T3)), *increments(curve("B", "M1", T3)))))
ck("B and C agree at 12, 27, 45 ms", max(abs(curve("B", r, T3) - curve("C", r, T3)).max() for r in RG) < 1e-7)
from scipy.special import erf
fr = lambda b, D: np.sqrt(np.pi) / 2 * erf(np.sqrt(b * D)) / np.sqrt(b * D)
ck("exchange model: no-exchange limit", abs(exchange_signal([20.], tex=1e8)[0] - (.4 * fr(2.5, 2.) + .6 * np.exp(-2.5))) < 1e-5); ck("exchange model: fast-exchange limit", abs(exchange_signal([20.], tex=.01, dt=.02)[0] - np.exp(-2.5 * .6) * fr(2.5, .8)) < 2e-3)
def karger(t, tex, fn=.4, Dn=2., De=1., b=B):                        # textbook narrow-pulse solution, powder averaged
    x, w = np.polynomial.legendre.leggauss(40); mu = (x + 1) / 2; kn, ke = (1 - fn) / tex, fn / tex; q = b / t; p, r = kn + q * Dn * mu ** 2, ke + q * De; s = .5 * (p + r); d = np.sqrt(.25 * (p - r) ** 2 + kn * ke); P = (s + d - (fn * q * Dn * mu ** 2 + (1 - fn) * q * De)) / (2 * d)
    return ((P * np.exp(-(s - d) * t) + (1 - P) * np.exp(-(s + d) * t)) * w / 2).sum()
ck("exchange model: matches textbook Kaerger as pulses shrink", max(abs(exchange_signal([t], tex=13., delta=.1, dt=.02)[0] / karger(t, 13.) - 1) for t in (12., 45.)) < 3e-3)
ck("sphere: large radius gives free diffusion", abs(sphere_signal([12.], R=300., D=1.)[0] / np.exp(-2.5) - 1) < .06); ck("sphere: long-time displacement limit R^2/5t (instantaneous pulses, where it applies)", abs(-np.log(sphere_signal([400.], R=4., delta=.02)[0]) / (2.5 * 16 / (5 * 400)) - 1) < .02)
ck("sphere: roots of j1'(x)", np.allclose(physics._A[:3], [2.0816, 5.9404, 9.2058], atol=1e-4))
rb = Ribbon("V1"); w, _ = rb.weights(rb.centres(), 2.4); ck("PSF weights are a proper average", np.allclose(w.sum(1), 1) and (w >= 0).all())
flat = {}; 
for r in REG: q = Ribbon(r); flat[r] = q.parcel("A", 2., s0=dict(gm=1., wm=1e-9, csf=1e-9))
ck("with no signal outside gray matter, scenario A is identical everywhere", np.ptp([flat[r] for r in REG], axis=0).max() < 1e-9)
z = np.linspace(-.5, rb.h + 1, 60); true = np.where((z > 0) & (z < rb.h), drop(intrinsic("A", "V1", [.5], T3))[0, 0], 0.); g = rb.centres(); wrong = np.array([np.average(np.where(rb.gm | rb.opp, true.max(), 0.), weights=k) for k in rb.weights(g, 2.4)[0]]).mean(); right = drop(rb.parcel("A", 2.))[0]
ck("blurring a derived map would have been wrong", abs(wrong - right) > .1, f"signal-first {right:.2f}% vs map-first {wrong:.2f}% loss")
allE = np.concatenate([curve(m, r, np.geomspace(7.5, 105, 50)) for m in "ABC" for r in RG] + [intrinsic(m, r, np.linspace(0, 1, 50), np.array([12., 27., 45.])).ravel() for m in "ABC" for r in REG]); ck("every model signal lies between 0 and 1", allE.min() > 0 and allE.max() < 1, f"range {allE.min():.3f} to {allE.max():.3f}")
S = json.load(open(H / "outputs/sim.json"))["noise_check"]; ck("noise model within 20% of C2 dispersion", all(abs(S["sim"][k] / S["c2"][k] - 1) < .20 for k in S["c2"]), str({k: (round(S["sim"][k], 5), round(S["c2"][k], 5)) for k in S["c2"]}))
# are the drawn outcomes typical? repeat the n = 24 study over 400 other seeds and test V1 against the shared curve at 27 and 70 ms
tm = np.array([12., 19., 27., 45., 70.]); cb = [pos(tm), pos(tm, False)]; res = json.load(open(H / "outputs/fig5_outcomes.json")); rng = np.random.default_rng(1); sh = lambda E: (lambda g: (g[..., :1] - g) / (g[..., :1] - g[..., 3:4]))(E.mean((-4, -3)))[..., 0, :]
for k, m in (("1", "A"), ("2", "B")):
    D = np.array([sh(simulate(rng, 24, tm, m, orders=cb)) for _ in range(400)]); shown = np.array(res[k]["share"][0]); pc = [(D[:, i] < shown[i]).mean() for i in (1, 2, 4)]; ck(f"outcome {k}: drawn sample is unexceptional among 400 seeds", all(.01 < p < .99 for p in pc), f"percentiles at 19/27/70 ms {[round(float(p), 2) for p in pc]}")
def lab(c):                                                          # OKLab after Machado 2009 deuteranopia / protanopia
    M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]]); M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]]); return M2 @ np.cbrt(M1 @ c)
lin = lambda h: np.array([((v + .055) / 1.055) ** 2.4 if v > .04045 else v / 12.92 for v in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))])
CV = dict(normal=np.eye(3), deutan=np.array([[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]]), protan=np.array([[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]]))
for nm, pal in (("regions", list(COL.values())), ("mechanisms", list(MECH.values()))):
    m = {k: min(100 * np.linalg.norm(lab(np.clip(M @ lin(p), 0, 1)) - lab(np.clip(M @ lin(q), 0, 1))) for i, p in enumerate(pal) for q in pal[i + 1:]) for k, M in CV.items()}; lim = 8
    ck(f"palette separation, {nm} (limit {lim}; normal vision 15)", min(m.values()) >= lim and m["normal"] >= 15, str({k: round(float(v), 1) for k, v in m.items()}))
import struct
for f in sorted((H / "figures").glob("*.pdf")):
    t = subprocess.run(["pdftotext", str(f), "-"], capture_output=True).stdout.decode("utf8", "ignore"); png = f.with_suffix(".png").read_bytes(); wpx, hpx = struct.unpack(">II", png[16:24]); svg = f.with_suffix(".svg").read_text(encoding="utf8"); ck(f"{f.stem}: label in PDF, PNG and SVG", "SIMULATED" in t and "PROSPECTIVE EXPERIMENT" in t and (TAG.encode("utf8") in png or b"SIMULATED" in png) and TAG in svg, f"{wpx} x {hpx} px, raster images in SVG: {svg.count('<image')}")
(H / "outputs/verify.txt").write_text("\n".join(LOG) + "\n", encoding="utf8"); sys.exit(any(l.startswith("FAIL") for l in LOG))
