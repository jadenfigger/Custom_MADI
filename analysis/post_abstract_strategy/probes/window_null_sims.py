"""Gate for the window-tracking test: which unmodelled effects make a FIXED tissue look as if fitted V and k_io depend on the
diffusion-time window?  Library only, noise-free.  Truth = a fixed library entry (cell size, density, exchange) plus an
optional contaminant; the same truth is "acquired" with the CDMD protocol (delta 8, Delta 19/49), the Connectome 2.0 protocol
(delta 6, Delta 13/30; identical b-values) and WAND pairs (delta 7; Delta 18/30/42/55), then fitted with the plain library.
Pure window-tracking would give V(C2)/V(CDMD) = 0.51 and k_io(C2)/k_io(CDMD) = 1.57; a tissue property gives 1.
Run: PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/window_null_sims.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import erf
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
LIBS = {"CDMD": pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz"), "C2": pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz"),
        "WAND": pas.Lib(pas.WORK / "lib_d7_D18-30-42-55_allb_rhoV2x.npz")}
BS = [1500., 2400., 3450., 4750., 6000.]; BL = [2300., 4250., 6750., 9850.]
PROT = {"CDMD 19/49": ("CDMD", [(19., b) for b in BS] + [(49., b) for b in BL]),
        "C2 13/30": ("C2", [(13., b) for b in BS] + [(30., b) for b in BL]),
        "WAND 18+30": ("WAND", [(18., 2200.), (18., 4400.), (30., 4000.), (30., 8000.)]),
        "WAND 42+55": ("WAND", [(42., 5800.), (42., 11600.), (55., 7750.)]),
        "WAND 18+42": ("WAND", [(18., 2200.), (18., 4400.), (42., 5800.), (42., 11600.)]),
        "WAND 30+55": ("WAND", [(30., 4000.), (30., 8000.), (55., 7750.)]),
        "WAND all 7": ("WAND", [(18., 2200.), (18., 4400.), (30., 4000.), (30., 8000.), (42., 5800.), (42., 11600.), (55., 7750.)])}
for a, b in (("CDMD", "C2"), ("CDMD", "WAND")):
    assert LIBS[a].N == LIBS[b].N and np.allclose(LIBS[a].V, LIBS[b].V) and np.allclose(LIBS[a].kio, LIBS[b].kio)
lib0 = LIBS["CDMD"]


def stick(b, Da=2.0):
    x = np.asarray(b) / 1000.0 * Da
    return np.sqrt(np.pi / (4 * x)) * erf(np.sqrt(x))


def entry(rho, V, k):
    nd = lib0.node(rho, V)
    return nd[np.argmin(np.abs(lib0.kio[nd] - k))]


TRUTHS = {"cortex-like (rho 1.14, V 0.76, k 70)": entry(1.14, 0.76, 70), "deep-GM-like (rho 1.17, V 0.69, k 45)": entry(1.17, 0.69, 45),
          "larger cells (rho 0.37, V 2.1, k 20)": entry(0.37, 2.1, 20)}
CONT = ["none", "stick f=0.10", "stick f=0.20", "amplitude 1.13", "amplitude 0.90", "D0 scale 0.6 (truth has D0=1.8)", "dot f=0.02",
        "size mix (lognormal sd 0.7, same k)"]
rows = []
for tname, e in TRUTHS.items():
    for cont in CONT:
        for pname, (lk, sh) in PROT.items():
            lib = LIBS[lk]; bs = np.array([b for _, b in sh])
            L = lib.signals(sh)
            if cont.startswith("D0 scale"):
                s = lib.signals(sh, 0.6)[e]
            elif cont.startswith("size mix"):
                band = (np.abs(lib.vi - lib.vi[e]) < 0.03) & (lib.kio == lib.kio[e])
                w = np.where(band, np.exp(-0.5 * (np.log(lib.V / lib.V[e]) / 0.7) ** 2), 0.0); w /= w.sum()
                s = (w[:, None] * L).sum(0)
            else:
                s = L[e].copy()
                if cont.startswith("stick"):
                    f = float(cont.split("=")[1]); s = (1 - f) * s + f * stick(bs)
                elif cont.startswith("amplitude"):
                    s = float(cont.split()[1]) * s
                elif cont.startswith("dot"):
                    f = float(cont.split("=")[1]); s = (1 - f) * s + f
            for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
                c, i, a = pas.profile_chi2(s[None, :], L, np.full(len(sh), pas.SIGMA_M), amp)
                rows.append(dict(truth=tname, contaminant=cont, protocol=pname, mode=mode, chi2_sigma_m=c[0], amp=a[0], kio=lib.kio[i[0]],
                                 rho=lib.rho[i[0]], V=lib.V[i[0]], vi=lib.vi[i[0]], V_true=lib.V[e], k_true=lib.kio[e]))
df = pd.DataFrame(rows); out = pas.WORK / "window_null_sims.csv"; df.to_csv(out, index=False)
for mode in ("a=1", "a free"):
    d = df[df["mode"] == mode]
    for q, lab in (("V", "fitted V relative to the CDMD-protocol fit of the same truth"), ("kio", "fitted k_io relative to the CDMD-protocol fit")):
        p = d.pivot_table(index=["truth", "contaminant"], columns="protocol", values=q, sort=False)
        r = p.div(p["CDMD 19/49"], axis=0)[[c for c in PROT if c != "CDMD 19/49"]]
        print(f"\n=== {mode}: {lab} ===  (pure tracking predicts C2/CDMD: V 0.51, k_io 1.57)"); print(r.round(2).to_string())
    p = d.pivot_table(index=["truth", "contaminant"], columns="protocol", values="V", sort=False)[["CDMD 19/49", "C2 13/30"]]
    k = d.pivot_table(index=["truth", "contaminant"], columns="protocol", values="kio", sort=False)[["CDMD 19/49", "C2 13/30"]]
    c = d.pivot_table(index=["truth", "contaminant"], columns="protocol", values="chi2_sigma_m", sort=False)[["CDMD 19/49", "C2 13/30"]]
    print(f"\n--- {mode}: absolute fitted V (pL), k_io, and chi2 (sigma_m units) under the CDMD and C2 protocols ---")
    print(pd.concat({"V": p, "kio": k, "chi2": c}, axis=1).round(2).to_string())
