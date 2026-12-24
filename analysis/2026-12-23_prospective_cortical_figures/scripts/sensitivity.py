"""Early share under three baseline treatments, from saved C2 parcel tables, through the companion figure set's own read-only loaders.
Descriptive arithmetic on saved group summaries: no fit, no test, no image access. Writes outputs/sensitivity.json."""
import sys, json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; COMP = H.parent / "2026-12-23_cortical_timing_figures/scripts"
sys.dont_write_bytecode = True; sys.path.insert(0, str(COMP)); import common as c
B = c.bilateral(c.c2_signal()); OUT = {}
RAW = {b: {d: B[(b, d)] for d in (c.START[b], 27, 45)} for b in (2500, 5000)}
r = c.c2_series_b0().reindex(B.index); POOL = {b: {d: RAW[b][d] + r[d] for d in RAW[b]} for b in RAW}
for name, D in (("as acquired", RAW), ("b0 pooled", POOL)):
    for b in D:
        for p, lab in c.PROXY.items():
            L = [D[b][d].xs(lab, level="parcel").groupby("subject").mean().values for d in (c.START[b], 27, 45)]          # person means of ln E
            g = [x.mean() for x in L]; e, l = g[0] - g[1], g[1] - g[2]; loo = [(lambda q: (q[0] - q[1]) / (q[0] - q[2]))([np.delete(x, i).mean() for x in L]) for i in range(7)]
            lol = [(lambda q: (q[0] - q[1]) / (q[0] - q[2]))([np.exp(np.delete(x, i).mean()) for x in L]) for i in range(7)]
            E = np.exp(g); OUT.setdefault(name, {}).setdefault(str(b), {})[p] = dict(share_log=e / (e + l), share_linear=(E[0] - E[1]) / (E[0] - E[2]), loo=[min(loo), max(loo)], loo_linear=[min(lol), max(lol)], angle_linear=float(np.degrees(np.arctan2(E[1] - E[2], E[0] - E[1]))), b0_ratio_pct=[float(100 * (np.exp(r[d].xs(lab, level="parcel").mean()) - 1)) for d in (c.START[b], 27, 45)])
OUT["quoted floor-subtracted (companion FIGURES.md)"] = {"2500": dict(V1=.57, S1=.74, M1=.77), "5000": dict(V1=.85, S1=.69, M1=.67)}
ref = {("as acquired", "2500"): (.776, .785, .814), ("b0 pooled", "2500"): (.540, .728, .752), ("as acquired", "5000"): (.862, .700, .680), ("b0 pooled", "5000"): (.78, .67, .64)}
for (n, b), v in ref.items(): got = [OUT[n][b][p]["share_log"] for p in ("V1", "S1", "M1")]; assert np.allclose(got, v, atol=.0055), (n, b, got)
json.dump(OUT, open(H / "outputs/sensitivity.json", "w"), indent=1, default=float); print(json.dumps(OUT, default=lambda x: round(float(x), 4)))
