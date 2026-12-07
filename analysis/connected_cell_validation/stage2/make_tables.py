"""Compact markdown tables for REPORT.md from stage2/out/endpoints.json (lead-owned).

    python stage2/make_tables.py   ->  stage2/out/summary_tables.md, stage2/out/descriptor_correlations.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
R = json.loads((OUT / "endpoints.json").read_text())


def f(x, n=2):
    if x is None:
        return "—"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "—"
    return f"{x:.{n}f}"


def cells_table(key):
    L = ["| cell | V_cell | V_soma | f_p | V_app (median) | V_app (mean) | r_cell | ln(V_app/V_soma) | SE_MC | χ²_min | ok | k_io med [95%] | Δχ²(k=0) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in R[key]["cells"]:
        L.append(f"| {c['morph']} | {f(c['V_cell_pL'],3)} | {f(c['V_soma_pL'],3)} | {f(c['f_p'])} | {f(c['V_app_med_pL'],3)} | "
                 f"{f(c['V_app_mean_pL'],3)} | {f(c['r_cell_mean'])} | {f(c['r_soma_mean'])} | {f(c['se_mc_mean'],4)} | "
                 f"{f(c['chi2_min'],1)} | {'yes' if c['acceptable'] else 'NO'} | {f(c['k_med'],0)} [{f(c['k_q025'],0)}, {f(c['k_q975'],0)}] | "
                 f"{f(c['dchi2_k0'],1)} |")
    return "\n".join(L)


def correlations(key):
    cs = [c for c in R[key]["cells"]]
    y = np.array([math.log(c["V_app_mean_pL"]) for c in cs])
    desc = {"ln V_cell": [math.log(c["V_cell_pL"]) for c in cs],
            "ln V_soma (0 for caps_iso dropped)": [math.log(c["V_soma_pL"]) if c["V_soma_pL"] > 0 else np.nan for c in cs],
            "ln V/A": [math.log(1 / c["A_over_V"]) for c in cs],
            "ln V within L_D (radial only)": [math.log(c["V_within_LD_pL"]) if c["V_within_LD_pL"] == c["V_within_LD_pL"] else np.nan for c in cs],
            "f_p": [c["f_p"] for c in cs]}
    out = {}
    for k, x in desc.items():
        x = np.array(x, float)
        ok = np.isfinite(x)
        if ok.sum() >= 4:
            r = float(np.corrcoef(x[ok], y[ok])[0, 1])
            b = np.polyfit(x[ok], y[ok], 1)
            out[k] = dict(n=int(ok.sum()), pearson_r=r, slope=float(b[0]), intercept=float(b[1]),
                          rms_resid=float(np.sqrt(np.mean((np.polyval(b, x[ok]) - y[ok]) ** 2))))
    return out


def main():
    md = []
    for key, title in (("primary_D3_CDMD", "Primary: D = 3, v_i = 0.80, CDMD"), ("coprimary_D3_C2", "Co-primary: D = 3, C2"),
                       ("secondary_D2_CDMD", "Secondary: D = 2 (α = 2/3 bank), CDMD"), ("secondary_D2_C2", "Secondary: D = 2, C2")):
        md.append(f"### {title}\n\nVolumes in pL. r_cell = ln(V_app/V_true) with the posterior mean (capped twins: V_true = compartment count-mean).\n\n" + cells_table(key) + "\n")
    cor = {k: correlations(k) for k in ("primary_D3_CDMD", "coprimary_D3_C2")}
    (OUT / "descriptor_correlations.json").write_text(json.dumps(cor, indent=1))
    md.append("### Descriptor correlations with ln V_app (all D = 3 cells, descriptive)\n")
    md.append("| protocol | descriptor | n | Pearson r | slope | RMS residual |\n|---|---|---|---|---|---|")
    for k, d in cor.items():
        for name, v in d.items():
            md.append(f"| {k.split('_')[-1]} | {name} | {v['n']} | {f(v['pearson_r'])} | {f(v['slope'])} | {f(v['rms_resid'])} |")
    (OUT / "summary_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary_tables.md")


if __name__ == "__main__":
    main()
