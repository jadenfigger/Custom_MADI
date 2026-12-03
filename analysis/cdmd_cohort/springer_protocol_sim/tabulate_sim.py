"""Turn the CSV outputs in outputs/ into GitHub Markdown tables (outputs/sim_tables.md)."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DEST = OUT / "sim_tables.md"

TRUTHS = ["ourGM", "ourWM", "sprGM", "sprWM"]
NOISE_ORDER = ["inf", "48.0", "24.0", "12.0", "6.0"]
GEN_ORDER = ["eff_d10", "eff_d20", "eff_d30", "lit_d10", "lit_d20", "lit_d30", "narrow_d1"]
DEC = {"kio": 1, "rho": 3, "V": 2}


def f(x, n):
    if pd.isna(x):
        return "NaN"
    return f"{x:.{n}f}"


def snr(x):
    return "inf" if x == "inf" else f"{float(x):g}"


def med_iqr(r, pre, q):
    n = DEC[q]
    return f"{f(r[f'{pre}_med_{q}'], n)} [{f(r[f'{pre}_p25_{q}'], n)}–{f(r[f'{pre}_p75_{q}'], n)}]"


def med3(r, pre, suffix=""):
    return " / ".join(f(r[f"{pre}_med_{q}{suffix}"], DEC[q]) for q in ("kio", "rho", "V"))


def truth3(r):
    return " / ".join(f(r[f"truth_med_{q}"], DEC[q]) for q in ("kio", "rho", "V"))


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def add_keys(d):
    d = d.copy()
    d["_t"] = d["truth"].map({t: i for i, t in enumerate(TRUTHS)})
    d["_n"] = d["noise"].map({n: i for i, n in enumerate(NOISE_ORDER)})
    gl = {g: i for i, g in enumerate(GEN_ORDER + ["cdmd_A8"])}
    d["_g"] = d["gen"].map(gl)
    d["_f"] = d["fit_lib"].map(gl)
    return d


def headline(sim, window, compact):
    d = sim[(sim.gen == "eff_d30") & sim.fit_lib.isin(["eff_d30", "narrow_d1"])
            & (sim.vi_window == window)]
    d = add_keys(d)
    d["_f"] = d["fit_lib"].map({"eff_d30": 0, "narrow_d1": 1})
    d = d.sort_values(["_t", "_f", "_n"], kind="stable")
    if compact:
        hdr = ["truth", "fit_lib", "SNR0", "truth k / rho / V", "MAP k / rho / V (med)",
               "Bayes k / rho / V (med)", "map_frac_in_sprGM_box", "map_frac_gm_regime",
               "bayes_mean_mass_sprGM_box", "map_frac_in_sprWM_box"]
    else:
        hdr = ["truth", "fit_lib", "SNR0", "truth k / rho / V", "MAP k [IQR]", "MAP rho [IQR]",
               "MAP V [IQR]", "Bayes k / rho / V (med)", "map_frac_in_sprGM_box",
               "map_frac_gm_regime", "bayes_mean_mass_sprGM_box", "map_frac_in_sprWM_box"]
    rows = []
    for _, r in d.iterrows():
        tail = [f(r.map_frac_in_sprGM_box, 3), f(r.map_frac_gm_regime, 3),
                f(r.bayes_mean_mass_sprGM_box, 3), f(r.map_frac_in_sprWM_box, 3)]
        if compact:
            mid = [med3(r, "map"), med3(r, "bayes")]
        else:
            mid = [med_iqr(r, "map", "kio"), med_iqr(r, "map", "rho"), med_iqr(r, "map", "V"),
                   med3(r, "bayes")]
        rows.append([r.truth, r.fit_lib, snr(r.noise), truth3(r)] + mid + tail)
    return hdr, rows


def delta_table(sim, noise):
    d = sim[(sim.noise == noise) & (sim.vi_window == "vi050_095")
            & sim.truth.isin(["ourGM", "sprGM"]) & (sim.gen != "cdmd_A8")
            & ((sim.fit_lib == sim.gen) | (sim.fit_lib == "narrow_d1"))]
    d = add_keys(d)
    d["_f"] = (d.fit_lib != d.gen).astype(int)
    d = d.sort_values(["_t", "_g", "_f"], kind="stable")
    hdr = ["truth", "gen", "fit_lib", "MAP k / rho / V (med)", "Bayes k / rho / V (med)",
           "map_frac_in_sprGM_box", "map_frac_gm_regime"]
    rows = [[r.truth, r.gen, r.fit_lib, med3(r, "map"), med3(r, "bayes"),
             f(r.map_frac_in_sprGM_box, 3), f(r.map_frac_gm_regime, 3)] for _, r in d.iterrows()]
    return hdr, rows


def cdmd_table(sim):
    d = sim[sim.gen == "cdmd_A8"].copy()
    d["_t"] = d.truth.map({t: i for i, t in enumerate(TRUTHS)})
    d["_n"] = d.noise.map({"none": 0, "thermal": 1, "sigma_m": 2})
    d["_w"] = d.vi_window.map({"vi050_095": 0, "vi040_099": 1})
    d = d.sort_values(["_t", "_n", "_w"], kind="stable")
    hdr = ["truth", "noise", "window", "MAP k [IQR]", "MAP rho [IQR]", "MAP V [IQR]",
           "Bayes k / rho / V (med)", "map_frac_in_sprGM_box", "map_frac_in_sprWM_box",
           "bayes_mean_mass_sprGM_box", "bayes_mean_mass_sprWM_box", "map_exact_frac"]
    rows = [[r.truth, r.noise, r.vi_window, med_iqr(r, "map", "kio"), med_iqr(r, "map", "rho"),
             med_iqr(r, "map", "V"), med3(r, "bayes"), f(r.map_frac_in_sprGM_box, 3),
             f(r.map_frac_in_sprWM_box, 3), f(r.bayes_mean_mass_sprGM_box, 3),
             f(r.bayes_mean_mass_sprWM_box, 3), f(r.map_exact_frac, 3)] for _, r in d.iterrows()]
    return hdr, rows


def trace_table(sim, arith):
    keys = ["truth", "gen", "fit_lib", "noise", "vi_window"]
    a = arith[arith.vi_window == "vi050_095"]
    g = sim[(sim.vi_window == "vi050_095") & (sim.gen == "eff_d30")]
    m = a.merge(g, on=keys, suffixes=("_ar", "_geo"), how="left")
    m = add_keys(m)
    m["_f"] = m["fit_lib"].map({"eff_d30": 0, "narrow_d1": 1})
    m = m.sort_values(["_t", "_f", "_n"], kind="stable")
    hdr = ["truth", "fit_lib", "SNR0", "MAP k / rho / V (geo)", "MAP k / rho / V (arith)",
           "map_frac_in_sprGM_box (geo)", "map_frac_in_sprGM_box (arith)"]
    rows = [[r.truth, r.fit_lib, snr(r.noise), med3(r, "map", "_geo"), med3(r, "map", "_ar"),
             f(r.map_frac_in_sprGM_box_geo, 3), f(r.map_frac_in_sprGM_box_ar, 3)]
            for _, r in m.iterrows()]
    return hdr, rows


def degeneracy_table(deg):
    combos = [(t, b) for t in ("ourGM", "ourWM") for b in ("sprGM", "sprWM")]
    hdr = ["protocol"]
    for t, b in combos:
        hdr += [f"{t}>{b} sigma", f"{t}>{b} med_dchi2", f"{t}>{b} frac_dchi2_lt4"]
    order = [p for p in GEN_ORDER + ["cdmd_A8"] if p in set(deg.protocol)]
    order += [p for p in deg.protocol.unique() if p not in order]
    rows = []
    for p in order:
        row = [p]
        for t, b in combos:
            s = deg[(deg.protocol == p) & (deg.truth == t) & (deg.box == b)]
            if len(s) == 0:
                row += ["NA"] * 3
            else:
                r = s.iloc[0]
                row += [f(r.sigma, 4), f(r.med_dchi2, 1), f(r.frac_dchi2_lt4, 3)]
        rows.append(row)
    return hdr, rows


def sigma_tables(sg):
    sg = sg.copy()
    sg["_p"] = sg.protocol.map({p: i for i, p in enumerate(GEN_ORDER)})
    sg = sg.sort_values(["_p", "snr0"], ascending=[True, False], kind="stable")
    hdr = ["protocol", "snr0", "trace", "sigma_fit", "sd_per_dir_over_sqrt3"]
    rows = [[r.protocol, f"{r.snr0:g}", r.trace, f(r.sigma_fit, 5), f(r.sd_per_dir_over_sqrt3, 5)]
            for _, r in sg.iterrows()]
    e = sg[sg.protocol == "eff_d30"]
    hdr2 = ["protocol", "snr0", "rms_per_b", "mean_bias_per_b"]
    rows2 = [[r.protocol, f"{r.snr0:g}", json.dumps(json.loads(r.rms_per_b)),
              json.dumps(json.loads(r.mean_bias_per_b))] for _, r in e.iterrows()]
    return (hdr, rows), (hdr2, rows2)


def main():
    if DEST.exists():
        sys.exit(f"Refusing to overwrite existing {DEST}")

    def rd(n):
        return pd.read_csv(OUT / n, dtype={"noise": str})

    sim = rd("sim_summary.csv")
    arith_p = OUT / "sim_summary_arith.csv"
    arith = rd("sim_summary_arith.csv") if arith_p.exists() else None
    deg = pd.read_csv(OUT / "degeneracy.csv")
    sg = pd.read_csv(OUT / "sigma_fit.csv")

    parts = ["# Springer protocol simulation tables\n",
             "Generated by `tabulate_sim.py`. kio in 1/s, rho in 1e6 cells/uL, V in pL. "
             "Cells `med [p25-p75]`. SNR0 = noise level (inf = noiseless).\n"]
    counts = {}

    def add(title, desc, hr):
        hdr, rows = hr
        counts[title] = len(rows)
        parts.append(f"### {title}\n\n{desc}\n\n{md(hdr, rows)}\n")

    add("1. Headline, primary protocol eff_d30 (delta 30, Delta 46)",
        "Filter: gen=eff_d30, fit_lib in (eff_d30, narrow_d1), vi_window=vi050_095, all 4 truths, SNR0 in inf/48/24/12/6.",
        headline(sim, "vi050_095", False))
    add("2. Headline, eff_d30, wide VI window (vi040_099, compact)",
        "Filter: same as table 1 but vi_window=vi040_099; medians only.",
        headline(sim, "vi040_099", True))
    add("3. Delta sensitivity at SNR0 12",
        "Filter: noise=12.0, vi_window=vi050_095, truth in (ourGM, sprGM), all gen except cdmd_A8, fit_lib = gen (self) or narrow_d1.",
        delta_table(sim, "12.0"))
    add("4. Delta sensitivity, noiseless",
        "Filter: noise=inf, vi_window=vi050_095, truth in (ourGM, sprGM), all gen except cdmd_A8, fit_lib = gen (self) or narrow_d1.",
        delta_table(sim, "inf"))
    add("5. CDMD A8 control",
        "Filter: gen=cdmd_A8 (fit_lib cdmd_A8), all truths, noise none/thermal/sigma_m, both VI windows.",
        cdmd_table(sim))
    if arith is None:
        counts["6. Trace sensitivity"] = "skipped (no sim_summary_arith.csv)"
        parts.append("### 6. Trace sensitivity\n\n_sim_summary_arith.csv not found; table skipped. Rerun once it exists._\n")
    else:
        add("6. Trace sensitivity",
            "Filter: sim_summary_arith rows (gen=eff_d30, vi050_095) joined to the matching geometric-trace rows of sim_summary on truth/gen/fit_lib/noise/window.",
            trace_table(sim, arith))
    add("7. Degeneracy (ours vs Springer boxes)",
        "Source: degeneracy.csv pivoted; one row per protocol, columns per (truth>box) with sigma, med_dchi2, frac_dchi2_lt4.",
        degeneracy_table(deg))
    t8a, t8b = sigma_tables(sg)
    add("8a. Fitted sigma per protocol and SNR0",
        "Source: sigma_fit.csv as is (rms_per_b / mean_bias_per_b omitted here).", t8a)
    add("8b. Per-b rms and mean bias, eff_d30",
        "Source: sigma_fit.csv, protocol=eff_d30; lists are per b-value shell.", t8b)

    DEST.write_text("\n".join(parts), encoding="utf-8")
    for k, v in counts.items():
        print(f"{k}: {v} rows")
    print(DEST)


if __name__ == "__main__":
    main()
