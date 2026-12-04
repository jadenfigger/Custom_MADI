"""Stage 2.5: independent verifier for the Stage-2 outputs.

Deliberately does NOT import 04_figures_and_report. Recomputes from the raw npz/json inputs and checks:
  1. no NaN/Inf in any outputs/stage2/*.json, tables/*.csv, verified_pilot_metrics.json (null allowed, counted)
  2. SNR-50 median relCRLB (first 1024 Sobol rows) vs 02_fisher.json and crlb_summary.csv
  3. specificity medians (4000 * median posterior-mean kappa over 250 draws) vs 03_recovery.json and specificity.csv
  4. 5-fold CV median |S_cv - S_mc| / sigma_vol vs 01_validation.json
  5. C1 / C2 / overall criteria recomputed vs verified_pilot_metrics.json
  6. PILOT_DECISION_REPORT.md (if present): tables match CSVs at 3 significant figures, no "{{" placeholder
  7. figure files exist and are > 20 kB
Writes outputs/stage2/verification.json. Exit code 1 on any failure.

Run: python -m analysis.neuropil_waveform_pilot.stage2.05_verify
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
OUT = PILOT / "outputs" / "stage2"
TAB = OUT / "tables"
FIG = PILOT / "figures"
METRICS = PILOT / "verified_pilot_metrics.json"
REPORT = PILOT / "PILOT_DECISION_REPORT.md"
VERIF = OUT / "verification.json"

PROTOCOLS = ("Connectome_PGSE_A8", "Clinical80_PGSE", "Clinical80_LTE_STE_FEXI", "Clinical80_Optimized")
PARAMS = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i")
ARCH = ("cortical_GM", "deep_WM", "glioma_core", "infiltrated_edema")
FIGS = ("fig1_waveform_physics.png", "fig2_crlb_landscapes.png", "fig3_archetype_posteriors_and_specificity.png",
        "fig4_t2_and_explicit3d_sensitivity.png", "figS1_surrogate_noise_jacobian.png")
N_SOBOL = 1024
RTOL_JSON = 1e-6
RTOL_CSV = 1e-3

results = []


def check(name, ok, details):
    results.append(dict(name=name, pass_=bool(ok), details=details))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {details if isinstance(details, str) else ''}")


def close(a, b, rtol):
    a, b = float(a), float(b)
    return abs(a - b) <= rtol * max(1e-12, abs(a), abs(b))


def _reject_const(tok):
    raise ValueError(f"non-finite literal {tok}")


def load_json_strict(path):
    with open(path) as f:
        return json.load(f, parse_constant=_reject_const)


def count_nulls(o):
    if o is None:
        return 1
    if isinstance(o, dict):
        return sum(count_nulls(v) for v in o.values())
    if isinstance(o, list):
        return sum(count_nulls(v) for v in o)
    return 0


def fmt3(s):
    """Same 3-significant-figure rule the report uses (re-implemented here, not imported)."""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    if v == 0:
        return 0.0
    return float(f"{v:.3g}")


# ----------------------------------------------------------------------------------------------
# 1. finiteness scan
# ----------------------------------------------------------------------------------------------
def check_finiteness():
    files = sorted(p for p in OUT.glob("*.json") if p.name != "verification.json")
    files.append(METRICS)
    report, bad = {}, []
    for p in files:
        try:
            obj = load_json_strict(p)
            report[p.name] = dict(nulls=count_nulls(obj))
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p.name}: {e}")
    csv_nulls = {}
    for p in sorted(TAB.glob("*.csv")):
        with open(p, newline="") as f:
            rows = list(csv.reader(f))
        n_blank = 0
        for r in rows[1:]:
            for cell in r:
                if cell == "":
                    n_blank += 1
                elif cell.strip().lower() in ("nan", "inf", "-inf", "infinity", "-infinity"):
                    bad.append(f"{p.name}: non-finite cell '{cell}'")
        csv_nulls[p.name] = n_blank
    check("1_no_nan_inf_in_outputs", not bad,
          dict(json_files=report, csv_blank_cells=csv_nulls, failures=bad))


# ----------------------------------------------------------------------------------------------
# 2. CRLB medians
# ----------------------------------------------------------------------------------------------
def check_crlb(fisher):
    fp = np.load(OUT / "02_fisher_points.npz", allow_pickle=True)
    th = fp["theta"][:N_SOBOL]
    relevant = (th[:, 3] >= 0.01) & (th[:, 1] >= 0.1) & (th[:, 1] <= 0.9)
    held = np.arange(N_SOBOL) >= 256
    mism = []
    n = 0
    for P in PROTOCOLS:
        rel = fp[f"rel_{P}"][:N_SOBOL]
        for i, p in enumerate(PARAMS):
            ref = fisher["protocols"][P]["by_snr"]["50"]
            for key, mask in (("median_relCRLB_pct", None), ("median_relCRLB_pct_relevant", relevant),
                              ("median_relCRLB_pct_heldout", held)):
                x = rel[:, i] if mask is None else rel[mask, i]
                want = float(np.median(x))
                got = ref[key][p]
                n += 1
                if not close(want, got, RTOL_JSON):
                    mism.append(f"json {P} {key} {p}: {want} vs {got}")
    check("2a_crlb_json_matches_npz", not mism, dict(n_compared=n, relevant_n=int(relevant.sum()), mismatches=mism))

    rows = list(csv.DictReader(open(TAB / "crlb_summary.csv", newline="")))
    mism, n = [], 0
    for r in rows:
        if r["snr"] != "50":
            continue
        P, p = r["protocol"], r["param"]
        rel = fp[f"rel_{P}"][:N_SOBOL, PARAMS.index(p)]
        for col, mask in (("median_all", None), ("median_relevant", relevant), ("median_heldout", held)):
            want = float(np.median(rel if mask is None else rel[mask]))
            n += 1
            if not close(want, float(r[col]), RTOL_CSV):
                mism.append(f"csv {P} {p} {col}: {want} vs {r[col]}")
    check("2b_crlb_csv_matches_npz", not mism, dict(n_compared=n, mismatches=mism))


# ----------------------------------------------------------------------------------------------
# 3. specificity medians from draws
# ----------------------------------------------------------------------------------------------
def check_specificity(rec):
    dr = np.load(OUT / "03_recovery_draws.npz", allow_pickle=True)
    mism, n = [], 0
    spec_rows = {}
    with open(TAB / "specificity.csv", newline="") as f:
        for r in csv.DictReader(f):
            spec_rows[(r["protocol"], r["archetype"], r["variant"])] = r
    for P in PROTOCOLS:
        for a in ARCH:
            for variant, key, src in (("clean", "specificity", "__mean"), ("T2", "specificity_t2", "__t2mean")):
                draws = dr[f"{P}__{a}_kappa0{src}"][:, 3]
                k_med = float(np.median(draws))
                kne_med = 4000.0 * k_med
                want = rec[key][P][a]
                n += 1
                if not close(k_med, want["median_post_mean_kappa"], RTOL_JSON):
                    mism.append(f"json {P} {a} {variant} kappa: {k_med} vs {want['median_post_mean_kappa']}")
                if not close(kne_med, want["median_post_mean_k_ne_per_s"], RTOL_JSON):
                    mism.append(f"json {P} {a} {variant} k_ne: {kne_med} vs {want['median_post_mean_k_ne_per_s']}")
                row = spec_rows.get((P, a, variant))
                if row is None:
                    mism.append(f"csv missing {P} {a} {variant}")
                    continue
                n += 1
                if not close(kne_med, float(row["median_post_mean_k_ne_per_s"]), RTOL_CSV):
                    mism.append(f"csv {P} {a} {variant} k_ne: {kne_med} vs {row['median_post_mean_k_ne_per_s']}")
    check("3_specificity_medians_match_draws", not mism, dict(n_compared=n, mismatches=mism))


# ----------------------------------------------------------------------------------------------
# 4. CV error
# ----------------------------------------------------------------------------------------------
def check_cv(val):
    cv = np.load(OUT / "cv_predictions.npz", allow_pickle=True)
    sig = cv["sigma_vol"]
    z = np.abs(cv["S_cv"] - cv["S_mc"])[:, 1:] / sig[None, 1:]
    med = float(np.median(z))
    p95 = float(np.percentile(z, 95))
    want_med = val["surrogate_cv"]["median_abs_dS_over_sigma_vol"]
    want_p95 = val["surrogate_cv"]["p95_abs_dS_over_sigma_vol"]
    ok = close(med, want_med, RTOL_JSON) and close(p95, want_p95, RTOL_JSON)
    check("4_cv_median_matches_validation", ok,
          dict(recomputed_median=med, json_median=want_med, recomputed_p95=p95, json_p95=want_p95,
               n_rows=int(z.shape[0]), n_cols=int(z.shape[1])))


# ----------------------------------------------------------------------------------------------
# 5. criteria
# ----------------------------------------------------------------------------------------------
def recompute_criteria(fisher, rec):
    f50 = {P: fisher["protocols"][P]["by_snr"]["50"]["median_relCRLB_pct"] for P in PROTOCOLS}
    val = lambda P: max(f50[P]["kappa_m"], f50[P]["phi_soma"])  # noqa: E731
    P1 = ("Clinical80_LTE_STE_FEXI", "Clinical80_Optimized")
    ref = val("Clinical80_PGSE")
    ref_fails = ref >= 60
    v1 = {P: val(P) for P in P1}
    pass1 = {P: v1[P] <= 30 for P in P1}
    c1_pass = bool(ref_fails and any(pass1.values()))
    supp = rec["suppression_vs_clinical_pgse"]
    rc = {P: float(np.median([supp[P][a]["post_mean_kappa_ratio"] for a in ARCH])) for P in P1}
    rt = {P: float(np.median([supp[P][a]["post_mean_kappa_ratio_t2"] for a in ARCH])) for P in P1}
    pass2 = {P: rc[P] >= 3 and rt[P] >= 3 for P in P1}
    c2_pass = bool(any(pass2.values()))
    both = any(pass1[P] and ref_fails and pass2[P] for P in P1)
    overall = "GO" if both else ("CONDITIONAL" if (c1_pass or c2_pass) else "NO-GO")
    return dict(ref=ref, ref_fails=ref_fails, v1=v1, pass1=pass1, c1_pass=c1_pass, rc=rc, rt=rt, pass2=pass2,
                c2_pass=c2_pass, overall=overall)


def check_criteria(fisher, rec, metrics):
    exp = recompute_criteria(fisher, rec)
    c = metrics["criteria"]
    mism = []
    if not close(exp["ref"], c["C1"]["ref"], RTOL_JSON):
        mism.append(f"C1.ref {exp['ref']} vs {c['C1']['ref']}")
    for P, v in exp["v1"].items():
        if not close(v, c["C1"]["value_by_protocol"][P], RTOL_JSON):
            mism.append(f"C1 value {P}")
        if exp["pass1"][P] != c["C1"]["pass_by_protocol"][P]:
            mism.append(f"C1 pass {P}")
    if exp["ref_fails"] != c["C1"]["ref_fails"]:
        mism.append("C1 ref_fails")
    if exp["c1_pass"] != c["C1"]["pass"]:
        mism.append("C1.pass")
    for P in exp["rc"]:
        if not close(exp["rc"][P], c["C2"]["ratio_clean_by_protocol"][P], RTOL_JSON):
            mism.append(f"C2 clean {P}")
        if not close(exp["rt"][P], c["C2"]["ratio_t2_by_protocol"][P], RTOL_JSON):
            mism.append(f"C2 t2 {P}")
        if exp["pass2"][P] != c["C2"]["pass_by_protocol"][P]:
            mism.append(f"C2 pass {P}")
    if exp["c2_pass"] != c["C2"]["pass"]:
        mism.append("C2.pass")
    if exp["overall"] != c["overall"]:
        mism.append(f"overall {exp['overall']} vs {c['overall']}")
    summary = dict(C1_ref=exp["ref"], C1_values=exp["v1"], C1_pass=exp["c1_pass"], C2_clean=exp["rc"],
                   C2_t2=exp["rt"], C2_pass=exp["c2_pass"], overall=exp["overall"])
    check("5_criteria_recomputed", not mism, dict(recomputed=summary, mismatches=mism))


# ----------------------------------------------------------------------------------------------
# 6. report tables
# ----------------------------------------------------------------------------------------------
def csv_tables():
    out = {}
    for p in sorted(TAB.glob("*.csv")):
        with open(p, newline="") as f:
            rows = list(csv.reader(f))
        out[p.name] = rows
    return out


def parse_md_tables(text):
    tables, cur = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            cur.append(line)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    parsed = []
    for t in tables:
        cells = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in t]
        if len(cells) < 2:
            continue
        header, body = cells[0], cells[2:] if re.fullmatch(r"[\s:|-]+", "|".join(cells[1])) else cells[1:]
        parsed.append((header, body))
    return parsed


def cell_match(cell, want):
    if cell == "" or want == "":
        return cell == want
    fc = fmt3(cell)
    if fc is None:
        return cell == want
    fw = fmt3(want)
    if fw is None:
        return False
    return fc == fw or close(fc, fw, 1e-9)


_METRIC_NUMS = None


def _metric_numbers():
    global _METRIC_NUMS
    if _METRIC_NUMS is None:
        vals = []

        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, (int, float)) and not isinstance(x, bool):
                vals.append(float(x))
        walk(json.loads(METRICS.read_text()))
        _METRIC_NUMS = np.array(vals)
    return _METRIC_NUMS


def metric_number_match(tok):
    """True if tok equals some metrics number rounded to tok's displayed decimals (sign-insensitive for '+')."""
    v = float(tok)
    if "e" in tok.lower():
        return bool(np.any(np.isclose(_metric_numbers(), v, rtol=0.051)))
    nd = len(tok.split(".")[1]) if "." in tok else 0
    return bool(np.any(np.abs(np.round(_metric_numbers(), nd) - v) <= 0.5 * 10.0 ** -nd + 1e-12))


def check_report():
    if not REPORT.exists():
        check("6_report_tables_and_placeholders", True, "skipped: PILOT_DECISION_REPORT.md not present")
        return
    text = REPORT.read_text(encoding="utf-8")
    problems = []
    if "{{" in text:
        problems.append("unresolved '{{' placeholder present")
    csvs = csv_tables()
    n_tables = 0
    for header, body in parse_md_tables(text):
        n_tables += 1
        match = [name for name, rows in csvs.items() if rows and rows[0] == header]
        if not match:
            # hand-written table: every number shown must equal (at its displayed precision) a metrics value
            for row in body:
                for cell in row:
                    for tok in re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", cell.replace("−", "-")):
                        if not metric_number_match(tok):
                            problems.append(f"hand table {header[0]!r}: value {tok} (cell {cell!r}) not in metrics")
            continue
        csv_rows = []
        for name in match:
            csv_rows.extend(csvs[name][1:])
        for row in body:
            if len(row) != len(header):
                problems.append(f"row width mismatch {row}")
                continue
            hit = False
            for cr in csv_rows:
                if len(cr) == len(row) and all(cell_match(a, b) for a, b in zip(row, cr)):
                    hit = True
                    break
            if not hit:
                problems.append(f"row not found in CSV ({match[0]}): {row}")
    check("6_report_tables_and_placeholders", not problems,
          dict(tables_checked=n_tables, problems=problems[:50], n_problems=len(problems)))


# ----------------------------------------------------------------------------------------------
# 7. figures
# ----------------------------------------------------------------------------------------------
def check_figures():
    info, bad = {}, []
    for name in FIGS:
        p = FIG / name
        if not p.exists():
            bad.append(f"missing {name}")
            continue
        size = p.stat().st_size
        info[name] = size
        if size <= 20_000:
            bad.append(f"{name} only {size} bytes")
    check("7_figures_exist_and_nontrivial", not bad, dict(sizes_bytes=info, problems=bad))


def main():
    fisher = load_json_strict(OUT / "02_fisher.json")
    rec = load_json_strict(OUT / "03_recovery.json")
    val = load_json_strict(OUT / "01_validation.json")
    metrics = load_json_strict(METRICS)

    check_finiteness()
    check_crlb(fisher)
    check_specificity(rec)
    check_cv(val)
    check_criteria(fisher, rec, metrics)
    check_report()
    check_figures()

    n_fail = sum(1 for r in results if not r["pass_"])
    summary = dict(n_checks=len(results), n_failed=n_fail, all_passed=n_fail == 0)
    with open(VERIF, "w") as f:
        json.dump(dict(summary=summary, checks=[dict(name=r["name"], **{"pass": r["pass_"]},
                                                     details=r["details"]) for r in results]),
                  f, indent=2, allow_nan=False, default=str)
    print(f"\n[verify] {len(results) - n_fail}/{len(results)} checks passed -> {VERIF}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
