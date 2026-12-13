"""Read-only checks for kappa_and_kio.md. Run with python -B kappa_record_check.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

here = Path(__file__).resolve().parent
root = here.parents[1]
folder = root / "analysis/cdmd_cohort/kappa_comparison"
first = pd.read_csv(folder / "sampled_cortex.csv")
repeat = pd.read_csv(folder / "sampled_repeats.csv")
arms = ["A1_D19", "A2_D49"]


def compare(x, y):
    assert x.index.equals(y.index)
    i, j = np.triu_indices(len(x), 1)
    signs = (x.values[i]-x.values[j]) * (y.values[i]-y.values[j])
    assert not (signs == 0).any()
    print(len(x), round(spearmanr(x, y).statistic, 4), int(sum(signs < 0)), len(i))
    return signs < 0


flags = {}
for metric in ("kio", "kappa", "AV"):
    a = first.pivot(index="sub", columns="arm", values=metric)
    print(metric, "first visit, then repeatability A1 and A2 where available")
    flags[metric] = compare(a[arms[0]], a[arms[1]])
    if metric not in repeat:
        continue
    b = repeat.pivot(index="sub", columns="arm", values=metric)
    for arm in arms:
        compare(a.loc[b.index, arm], b[arm])
print("discordant to concordant, concordant to discordant",
      sum(flags["kio"] & ~flags["kappa"]), sum(~flags["kio"] & flags["kappa"]))
for arm in arms:
    print(arm, first[first.arm == arm][["kio", "kappa", "AV"]].corr(method="spearman"))

z = np.load(root / "data/libraries/madi_cdmd_d8_D19-49.npz")
meta = json.loads(str(z["build_metadata_json"]))
ok = (z["vis"] >= .4) & (z["vis"] <= .99) & ~z["is_free_water"] & (z["kios"] == 60)
order = np.lexsort((z["nominal_Vs"][ok], z["nominal_rhos"][ok]))
idx = np.flatnonzero(ok)[order]
p = z["pps"][idx] * np.sqrt(meta["D0_um2_ms"]/(6*meta["ts_ms"])) * 1000
panel = pd.read_csv(here / "phase1_dictionary_screen/results/panel_primary.csv")
edges = panel[panel.stratum == "null60_up"]
for g, vi in [(edges.g1, edges.vi1), (edges.g2, edges.vi2)]:
    np.testing.assert_allclose(z["vis"][idx][g], vi)
print("edges, percent change min/median/max", len(edges),
      np.percentile(100*(p[edges.g2]/p[edges.g1]-1), [0, 50, 100]))
mix = pd.read_csv(here / "working_notes/estimator_brainstorm/interior.csv")
np.testing.assert_allclose(z["vis"][idx][mix.id], mix.vi)
np.testing.assert_allclose([mix.u.sum(), mix.v.sum()], 1)
base = mix.u @ p[mix.id]
print("U60 U70 V60 in micrometres/s", base, base*70/60, mix.v @ p[mix.id])
