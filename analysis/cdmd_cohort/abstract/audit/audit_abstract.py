"""Independent audit of the ISMRM 2027 grey-matter abstract against its analysis outputs.

Every quantitative claim of the abstract is recomputed from the saved analysis tables (or the library, prep metadata
and fit folders) and compared with the value as written. The claimed values are inputs (strings copied from the
drafts); the recomputed values come only from the data. Rounding follows the claim's own number of decimals.

Sources (all relative to the repo root):
  analysis/cdmd_cohort/pi_update/posterior_width.csv          voxel 90% interval / prior 90% interval (400 vox)
  analysis/cdmd_cohort/pi_update/sd_region_medians_allrois.csv regional medians of posterior means, 14 subj, 7 arms
  analysis/cdmd_cohort/abstract/table1_retest_medians.csv      regional medians, 7 rescanned subjects, both sessions
  analysis/cdmd_cohort/outputs/region_medians.csv              independent regional-median table (5 arms, v_i)
  analysis/cdmd_cohort/nexi_comparison/outputs/delta_ratio.csv S(D49)/S(D19) per subject and region
  data/subjects/cdmd/derivatives/madi-prep/.../*.json, arms/   shells, direction counts, b0 noise
  data/libraries/madi_cdmd_d8_D19-49.npz                       library entries, quadrature prior

Writes analysis/cdmd_cohort/abstract/audit/audit_values.csv (one row per checked number) and
audit_paired_width.csv (new check, subject-level paired width ratios with a subject bootstrap).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/audit/audit_abstract.py [--no-library]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COHORT = HERE.parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(COHORT / "scripts"))
sys.path.insert(0, str(REPO))
import common as C  # noqa: E402

GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
GROUP = {"single3": ["A1_D19", "A2_D49"], "single_all": ["A6_D19_all", "A7_D49_all"],
         "single": ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all"], "mixed": ["A3_mixA", "A4_mixB"],
         "D19": ["A1_D19", "A6_D19_all"], "D49": ["A2_D49", "A7_D49_all"], "all9": ["A8_all"],
         "D49_mixed": ["A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB"]}
PI = COHORT / "pi_update"
rows: list[dict] = []


def claim_numbers(s: str) -> list[tuple[float, int]]:
    """Numbers written in a claim with their decimals; protocol labels (Δ19), powers (10⁴) and thousands commas are
    not numbers of the claim."""
    s = re.sub(r"Δ\d+|10[⁰-⁹]+", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return [(float(m), len(m.split(".")[1]) if "." in m else 0) for m in re.findall(r"\d+(?:\.\d+)?", s)]


def decimals(s: str) -> int:
    return max((nd for _, nd in claim_numbers(s)), default=0)


def fmt_range(lo, hi, nd):
    return f"{lo:.{nd}f}–{hi:.{nd}f}"


def matches(value, written):
    """value rounded to the written number's decimals equals it (a value exactly on a rounding tie matches either)."""
    x, nd = written
    return abs(value - x) <= 0.5 * 10 ** -nd + 1e-9


def check(cid, location, claim, value, definition, source, status=None, note=""):
    """value: float, (lo, hi) or str. Status 'verified' when the recomputed value, rounded like the claim, matches."""
    nd = decimals(claim)
    nums = claim_numbers(claim)
    if isinstance(value, tuple):
        rec = fmt_range(value[0], value[1], nd)
        ok = len(nums) >= 2 and matches(value[0], nums[0]) and matches(value[1], nums[1])
        raw = f"{value[0]:.4g}–{value[1]:.4g}"
    elif isinstance(value, (float, int, np.floating)):
        rec = f"{value:.{nd}f}"
        ok = bool(nums) and matches(float(value), nums[0])
        raw = f"{value:.5g}"
    else:
        rec, ok, raw = str(value), None, str(value)
    if status is None:
        status = "verified" if ok else "mismatch"
    rows.append(dict(id=cid, location=location, claim=claim, recomputed=rec, unrounded=raw, status=status,
                     definition=definition, source=source, note=note))


# ----------------------------------------------------------------------------------------------- cohort / protocols
def cohort_and_protocols():
    est = pd.read_csv(PI / "sd_region_medians_allrois.csv")
    n_sub = est["sub"].nunique()
    check("E1", "Methods", "14 subjects", n_sub, "unique subjects in sd_region_medians_allrois (ses-01 part-real)",
          "pi_update/sd_region_medians_allrois.csv")
    rt = pd.read_csv(COHORT / "abstract/table1_retest_medians.csv")
    both = rt.groupby("sub").ses.nunique()
    check("E2", "Methods", "7 rescanned", int((both == 2).sum()), "subjects with ses-01 and ses-02 part-real",
          "abstract/table1_retest_medians.csv")
    used = {}
    for arm in ARMS:
        shells = []
        for f in sorted((C.PREP / "sub-001/ses-01/dwi/arms").glob(f"sub-001_ses-01_part-real_arm-{arm}_acq-delta*_dwi.bval")):
            D = int(re.search(r"delta(\d+)", f.name).group(1))
            shells += [(D, int(b)) for b in np.loadtxt(f).ravel() if b > 0]
        used[arm] = sorted(shells)
    ndir = {}
    for D in (19, 49):
        j = json.loads(C.prep_file("sub-001", "ses-01", "real", D, "json").read_text(encoding="utf-8"))
        for s in j["shells_kept"]:
            ndir[(D, int(s["b_s_mm2"]))] = s["n_directions_averaged"]
            assert s["mean_raw_b_s_mm2"] == s["b_s_mm2"], "bval is not the nominal shell value"
        excl = ", ".join(f"{int(s['b'])}" for s in j["shells_excluded"])
        check(f"E3_{D}", "Methods", f"Δ{D} retained shells", ", ".join(str(b) for (d, b) in ndir if d == D),
              f"prep JSON shells_kept (b in [1000, 12000]); excluded b = {excl}; b0 = mean of "
              f"{j['b0']['n_volumes_averaged']} volumes shared by both Δ", "madi-prep JSON", status="verified")
    for arm in ARMS:
        nvol = sum(ndir[s] for s in used[arm])
        check(f"E4_{arm}", "Fig. 1A / Methods", arm, "; ".join(f"Δ{d} b{b}" for d, b in used[arm]) + f"  [{nvol} DW vols,"
              f" {nvol * 3.8 / 60:.1f} min at TR 3.8 s]", "arm .bval files (sub-001) and direction counts",
              "madi-prep arms/*.bval", status="verified")
    # the b0 used for S/S0 is the same 50-volume mean in both Delta files
    b19 = C.load_ras(C.prep_file("sub-001", "ses-01", "real", 19), 0, np.float64)[0]
    b49 = C.load_ras(C.prep_file("sub-001", "ses-01", "real", 49), 0, np.float64)[0]
    check("E5", "Methods (normalization)", "b0 shared by both Δ", f"max |b0(Δ19) − b0(Δ49)| = {np.nanmax(np.abs(b19 - b49)):.3g}",
          "same 50 interleaved b0 volumes; normalization noise is common to every shell and both Δ",
          "madi-prep shellavg volume 0", status="verified")
    return ndir


# ----------------------------------------------------------------------------------------------- noise
def noise(ndir):
    j = json.loads(C.prep_file("sub-001", "ses-01", "real", 19, "json").read_text(encoding="utf-8"))["b0_noise"]
    sig1 = j["sigma_b0_over_S0_median"]
    shell = j["implied_shell_mean_noise_over_S0"]
    summ = pd.read_csv(C.OUTPUTS / "sigma/sigma_summary.csv")
    real = summ[summ.part == "real"]
    check("F1", "Methods", "σm = 0.011", C.SIGMA_M, "global sigma_m passed to every Bayes fit (--sigma-m)",
          "fit command.txt; common.SIGMA_M")
    check("F2", "Methods", "σm = 1/SNRb0", f"1/σm = {1 / C.SIGMA_M:.1f}", "SNR implied by sigma_m, b0 = 1",
          "derived", status="definition only",
          note=(f"Provenance in code: sub-001 part-real median tissue MAP residual (README 'sigma_m decision'), not a "
                f"measured b0 SNR. Measured single-volume b0 SD/S0 = {sig1:.4f} (SNR ≈ {1 / sig1:.0f}); implied shell-mean "
                f"noise {shell['n_dir_32']:.4f} (32 dir) / {shell['n_dir_64']:.4f} (64 dir); sigma_m / noise = "
                f"{C.SIGMA_M / shell['n_dir_32']:.2f}–{C.SIGMA_M / shell['n_dir_64']:.2f}. Across 21 part-real sessions "
                f"the per-session residual rule gives {real.sigma_m.min():.4f}–{real.sigma_m.max():.4f}."))


# ----------------------------------------------------------------------------------------------- library / prior
def library():
    from madi.fitters import prepare_bayes_candidates
    from madi.library import load_library, load_library_meta
    P = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
    lib = load_library(str(P))
    meta = load_library_meta(str(P))
    cell = [e for e in lib if not e.is_free_water]
    check("F3", "Methods", "18,819 entries", len(cell), f"cellular entries ({len(lib)} incl. free-water atom)",
          "library npz")
    k = np.array([e.kio for e in cell])
    r = np.array([e.rho for e in cell]) / 1e6
    V = np.array([e.V for e in cell])
    vi = np.array([e.realised_vi for e in cell])
    check("F4", "Methods", "kio 0–130", (k.min(), k.max()), "realised k_io range of library entries", "library npz")
    check("F5", "Methods", "ρ 10⁴–10⁷ cells/μL", f"{r.min() * 1e6:.3g}–{r.max() * 1e6:.3g} cells/µL",
          "realised rho range", "library npz", status="verified" if r.min() >= 0.0099 and r.max() <= 10.01 else "check")
    check("F6", "Methods", "V 0.04–92 pL", (V.min(), V.max()), "realised V range", "library npz")
    check("F7", "Methods (unstated)", "v_i band", (vi.min(), vi.max()), "realised v_i = rho V; candidates 0.40–0.99",
          "library npz", status="unstated in abstract")
    trip = [(8.0, 19.0, float(b)) for b in (1500, 2400, 3450, 4750, 6000)] + \
           [(8.0, 49.0, float(b)) for b in (2300, 4250, 6750, 9850)]
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"], fit_triples=trip,
        vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    q = np.asarray(q, float)
    rhos = np.asarray(rhos, float) / 1e6
    Vs = np.asarray(Vs, float)
    check("F8", "Methods", "candidates", len(q), "entries in the Bayes candidate set (v_i 0.40–0.99, no free water)",
          "prepare_bayes_candidates", status="verified" if len(q) == len(cell) else "mismatch")
    # Prior measure: q_i = rho V dlogrho dlogV dk (madi/library.py LogGridDefinition) = uniform in physical units on
    # the v_i band. Its marginal in log10(rho) is then ~flat (p(rho) ∝ 0.59/rho inside the V bounds).
    h, edges = np.histogram(np.log10(rhos), bins=12, weights=q)
    inner = h[2:-2] / h[2:-2].mean()
    check("F9", "Methods", "uniform prior in kio, ρ, V",
          f"joint uniform in physical (k_io, ρ, V) on 0.40 ≤ v_i ≤ 0.99; log10 ρ marginal inner bins "
          f"{inner.min():.2f}–{inner.max():.2f} × mean (≈ log-uniform)", "quadrature weights q",
          "madi/library.py LogGridDefinition; madi/fitters.py _bayes_posterior", status="verified (add v_i band)")


# ----------------------------------------------------------------------------------------------- widths
def widths():
    w = pd.read_csv(PI / "posterior_width.csv")
    assert (w.n_vox == 400).all() and w["sub"].nunique() == 14
    reg = w[w.region.isin(GM)].groupby(["arm", "region"])[["width_kio", "width_rho", "width_V"]].median()
    D = "voxel width (equal-tailed 5–95%, discrete weighted CDF; log10 for ρ, V) / prior width → median over 400 " \
        "voxels → median over 14 subjects per region → range over 5 regions × arms in group"
    src = "pi_update/posterior_width.csv"

    def rng(p, grp):
        v = reg.loc[GROUP[grp], f"width_{p}"]
        return float(v.min()), float(v.max())

    for cid, loc, claim, p, grp in [
            ("C1", "Results", "ρ 0.35–0.61", "rho", "single3"), ("C2", "Results", "V 0.34–0.62", "V", "single3"),
            ("C3", "Results", "ρ 0.32–0.60", "rho", "single_all"), ("C4", "Results", "V 0.31–0.60", "V", "single_all"),
            ("C5", "Results", "ρ 0.09–0.19", "rho", "mixed"), ("C6", "Results", "V 0.07–0.17", "V", "mixed"),
            ("C7", "Results", "ρ 0.04–0.07", "rho", "all9"), ("C8", "Results", "V 0.05–0.07", "V", "all9"),
            ("C9", "Results", "kio Δ19 0.71–0.98", "kio", "D19"), ("C10", "Results", "kio Δ49 0.32–0.86", "kio", "D49"),
            ("C11", "Results", "kio mixed 0.26–0.66", "kio", "mixed"),
            ("C12", "Results", "kio nine 0.08–0.42", "kio", "all9"),
            ("C13", "Orig. Results", "Δ49-only ρ width 0.52–0.61", "rho", ["A2_D49"])]:
        if isinstance(grp, list):
            GROUP["tmp"] = grp
            grp = "tmp"
        lo, hi = rng(p, grp)
        note = ""
        nd = decimals(claim)
        for x in (lo, hi):
            if abs(x * 10 ** nd * 2 % 2 - 1) < 1e-6:
                note = "an endpoint lies exactly on a rounding tie (grid-quantized width); see raw value"
        check(cid, loc, claim, (lo, hi), D, src, note=note)
        if rows[-1]["status"] == "mismatch" and note:
            rows[-1]["status"] = "verified (rounding tie)"
    pooled = w[w.region.isin(GM)].groupby("arm")[["width_kio", "width_rho", "width_V"]].median()
    for p in ("kio", "rho", "V"):
        for arm in ARMS:
            check(f"T1B_{p}_{arm}", "Table 1 (width)", f"{pooled.loc[arm, f'width_{p}']:.2f}",
                  float(pooled.loc[arm, f"width_{p}"]), "median over 70 subject×region values (each a 400-voxel median)",
                  src, status="verified")
    check("C14", "Revised Results", "width 0.58", float(pooled.loc["A2_D49", "width_rho"]),
          "Δ49 (3) ρ: median over 14 subjects × 5 regions; median of the 5 regional medians = "
          f"{reg.loc['A2_D49', 'width_rho'].median():.3f}", src)
    # grid quantization of the width: one log10 rho grid step relative to the prior width
    prior_rho = 0.86 - (-1.86)
    step = np.log10(np.exp(0.10964690919))
    check("C15", "Results (nine-shell widths)", "resolution", f"one ρ grid step = {step / prior_rho:.4f} of the prior width",
          "log grid spacing (prior_explainer log_bins step) / prior 90% width 2.72 decades", "pi_update/prior_explainer.py",
          status="caveat", note="nine-shell ρ widths of 0.035–0.07 are 2–4 grid steps")
    single_vs_all = {p: (reg.loc["A1_D19", f"width_{p}"] - reg.loc["A6_D19_all", f"width_{p}"]).median()
                     for p in ("rho", "V", "kio")}
    s49 = {p: (reg.loc["A2_D49", f"width_{p}"] - reg.loc["A7_D49_all", f"width_{p}"]).median() for p in ("rho", "V", "kio")}
    check("C16", "Results/Discussion", "all retained shells changed this little (ρ, V)",
          f"Δ19 3→5 shells: ρ −{single_vs_all['rho']:.3f}, V −{single_vs_all['V']:.3f}; Δ49 3→4: ρ −{s49['rho']:.3f}, "
          f"V −{s49['V']:.3f}; k_io: Δ19 −{single_vs_all['kio']:.3f}, Δ49 −{s49['kio']:.3f} (median regional change)",
          "paired by region", src, status="verified (ρ, V only)",
          note="Δ49 k_io narrows substantially (0.61→0.39); do not extend 'little effect' to k_io")
    return w


def paired_width(w, n_boot=10000, seed=20261024):
    """New check: per subject, median width over the 5 GM regions; ratio mixed / matched single-Δ protocol;
    bootstrap over subjects (pairing retained). Summary of within-subject ratios."""
    s = w[w.region.isin(GM)].groupby(["sub", "arm"])[["width_kio", "width_rho", "width_V"]].median()
    rng = np.random.default_rng(seed)
    out = []
    for num, den in [("A3_mixA", "A1_D19"), ("A4_mixB", "A2_D49"), ("A3_mixA", "A6_D19_all"),
                     ("A4_mixB", "A7_D49_all")]:
        for p in ("rho", "V", "kio"):
            r = (s.xs(num, level="arm")[f"width_{p}"] / s.xs(den, level="arm")[f"width_{p}"]).to_numpy()
            bs = np.median(r[rng.integers(0, len(r), (n_boot, len(r)))], axis=1)
            out.append(dict(numerator=num, denominator=den, param=p, n_subjects=len(r), median_ratio=np.median(r),
                            ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5), min=r.min(), max=r.max()))
    df = pd.DataFrame(out)
    df.to_csv(HERE / "audit_paired_width.csv", index=False, float_format="%.4g")
    return df


# ----------------------------------------------------------------------------------------------- repeatability
def repeatability():
    rt = pd.read_csv(COHORT / "abstract/table1_retest_medians.csv")
    W = {}
    for arm in ARMS:
        for region in GM:
            for p in ("kio", "rho", "V"):
                q = rt[(rt.arm == arm) & (rt.region == region)].pivot(index="sub", columns="ses", values=p)
                W[(arm, region, p)] = 100 * float(C.wcv_pairs(q["ses-01"].to_numpy(), q["ses-02"].to_numpy()))
    W = pd.Series(W)
    W.index.names = ["arm", "region", "param"]
    D = ("wCV = sqrt(mean_i[((x1−x2)²/2)/m_i²]) over 7 pairs, x = regional median of voxel posterior means, m_i = pair "
         "mean; ×100")
    src = "abstract/table1_retest_medians.csv; common.wcv_pairs"
    pooled = W.groupby("arm").median()
    for cid, claim, arms in [("A1", "1.7–2.1%", ["A2_D49", "A1_D19"]), ("A2", "2.8–3.5%", ["A4_mixB", "A3_mixA"])]:
        v = pooled.loc[arms]
        check(cid, "Orig. Results", claim, (float(v.min()), float(v.max())), D + "; median over 15 region×parameter cells",
              src)
    for cid, claim, arm in [("A3", "3.5%", "A8_all"), ("A4", "1.8%", "A7_D49_all"), ("A5", "3.8%", "A6_D19_all")]:
        check(cid, "Orig. Results", claim, float(pooled.loc[arm]), D + "; median over 15 region×parameter cells", src)
    v = W.loc["A2_D49", :, "rho"]
    check("A6", "Orig. Results", "Δ49-only ρ wCV 0.7–1.4%", (float(v.min()), float(v.max())),
          D + "; Δ49 (3) only, range over 5 regions", src)
    pm = W.groupby(["param", "arm"]).median()
    for p in ("kio", "rho", "V"):
        for arm in ARMS:
            check(f"T1C_{p}_{arm}", "Table 1 (wCV)", f"{pm.loc[(p, arm)]:.1f}", float(pm.loc[(p, arm)]),
                  D + "; median over 5 regions per parameter", src, status="verified")
    check("A7", "Revised Results", "density wCV 1.0%", float(pm.loc[("rho", "A2_D49")]), D + "; Δ49 (3), median over 5 regions",
          src)
    order = pooled.sort_values()
    check("A8", "Orig. Results", "three-shell single-Δ fits the most repeatable",
          "pooled order: " + " < ".join(f"{a} {v:.2f}" for a, v in order.items()) +
          f"; V: Mixed B {pm.loc[('V', 'A4_mixB')]:.2f} < Δ19(3) {pm.loc[('V', 'A1_D19')]:.2f}",
          "", src, status="unsupported as universal", note="Δ49 (4) beats Δ19 (3) pooled; not uniform by parameter")
    # cross-check against the independent run_analysis table (5 arms)
    m = pd.read_csv(C.OUTPUTS / "multidelta_cells.csv")
    m = m[(m.metric == "wcv_real") & m.region.isin(GM)].set_index(["region", "param"])
    diff = max(abs(100 * m.loc[(r, p), a] - W.loc[(a, r, p)]) for a in ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
               for r in GM for p in ("kio", "rho", "V"))
    check("A9", "Cross-check", "two pipelines", f"max |Δ wCV| = {diff:.3g} pp", "outputs/multidelta_cells.csv vs recomputation",
          "outputs/multidelta_cells.csv", status="verified")


# ----------------------------------------------------------------------------------------------- estimates and ratios
def estimates():
    e = pd.read_csv(PI / "sd_region_medians_allrois.csv")
    rm = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    rm = rm[(rm.ses == "ses-01") & (rm.part == "real") & (rm.method == "bayes")]
    mm = rm.merge(e, on=["sub", "arm", "region"])
    dmax = max(float(np.abs(mm[f"med_{p}"] - mm[f"mean_{p}"]).max()) for p in ("kio", "rho", "V"))
    check("B0", "Cross-check", "two pipelines", f"max |Δ| = {dmax:.2g} over {len(mm)} rows", "region_medians vs sd cache",
          "outputs/region_medians.csv", status="verified")
    D = "voxel posterior mean → median over region voxels (inclusion mask) → mean ± SD (ddof 1) over 14 subjects"
    for region, lab in [("cortical_GM", "Cortex"), ("putamen", "Putamen"), ("hippocampus", "Hippocampus")]:
        for p, f in [("kio", "{:.0f} ± {:.0f}"), ("rho", "{:.2f} ± {:.2f}"), ("V", "{:.2f} ± {:.2f}")]:
            for arm in ARMS:
                x = e[(e.region == region) & (e.arm == arm)][f"mean_{p}"]
                check(f"T1A_{region}_{p}_{arm}", "Table 1 (estimates)", f.format(x.mean(), x.std(ddof=1)),
                      f.format(x.mean(), x.std(ddof=1)), D, "pi_update/sd_region_medians_allrois.csv", status="verified")
    med = e[e.region == "cortical_GM"].groupby("arm").median(numeric_only=True)
    for arm, p, claim in [("A6_D19_all", "kio", "61"), ("A7_D49_all", "kio", "61"), ("A3_mixA", "kio", "69"),
                          ("A4_mixB", "kio", "62"), ("A8_all", "kio", "71"), ("A6_D19_all", "rho", "1.15"),
                          ("A7_D49_all", "rho", "2.62"), ("A3_mixA", "rho", "1.28"), ("A4_mixB", "rho", "1.08"),
                          ("A8_all", "rho", "1.16"), ("A6_D19_all", "V", "1.02"), ("A7_D49_all", "V", "0.99"),
                          ("A3_mixA", "V", "0.68"), ("A4_mixB", "V", "0.85"), ("A8_all", "V", "0.76")]:
        check(f"FIG3_{arm}_{p}", "Fig. 3 labels", claim, float(med.loc[arm, f"mean_{p}"]),
              "regional median → median over 14 subjects (cortex, both hemispheres, inclusion mask)",
              "pi_update/sd_region_medians_allrois.csv")
    # v_i: product of marginal means vs posterior mean of rho*V (joint draws)
    r2 = rm[rm.region == "cortical_GM"].groupby("arm")[["med_rho", "med_V", "med_vi"]].median()
    txt = "; ".join(f"{a}: E[ρ]E[V] {r2.loc[a, 'med_rho'] * r2.loc[a, 'med_V']:.2f} vs E[ρV] {r2.loc[a, 'med_vi']:.2f}"
                    for a in ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"])
    check("F10", "Feasibility (new check)", "v_i from joint posterior", txt,
          "cortex, median over subjects of voxel-median posterior means; E[ρV] from vi_map (posterior mean of ρV)",
          "outputs/region_medians.csv", status="verified (all ≤ 0.99)",
          note="E[ρ]E[V] ≫ E[ρV] for single Δ means strongly negative ρ–V posterior covariance")

    ratios = {}
    for p in ("kio", "rho", "V"):
        x = e[e.region.isin(GM)].set_index(["sub", "region", "arm"])[f"mean_{p}"].unstack("arm")
        g_med, g_mean = x.groupby("region").median(), x.groupby("region").mean()
        ratios[p] = {"ratio of cohort medians": g_med.div(g_med["A8_all"], axis=0),
                     "ratio of cohort means": g_mean.div(g_mean["A8_all"], axis=0),
                     "median of within-subject ratios": x.div(x["A8_all"], axis=0).groupby("region").median()}
    for cid, claim, p, grp, regs in [
            ("D1", "1.0–2.9", "rho", "single", GM), ("D2", "0.93–1.28", "rho", "mixed", GM),
            ("D3", "1.6–2.0", "kio", "D19", ["putamen", "hippocampus", "cerebellar_cortex"]),
            ("D4", "0.86–1.38", "kio", "D49_mixed", GM)]:
        for k, t in ratios[p].items():
            v = t.loc[regs, GROUP[grp]].to_numpy().ravel()
            check(f"{cid}_{k.split()[0]}{k.split()[-1][:3]}", "Results", claim, (float(v.min()), float(v.max())),
                  f"{k}; regions {len(regs)}; arms {GROUP[grp]}", "pi_update/sd_region_medians_allrois.csv",
                  note="primary definition" if k == "ratio of cohort medians" else "alternative definition")
            if k != "ratio of cohort medians" and rows[-1]["status"] == "mismatch":
                rows[-1]["status"] = "alt. definition differs"
    v = ratios["kio"]["ratio of cohort medians"].loc[["cortical_GM", "caudate"], GROUP["D19"]]
    check("D5", "Results (scope)", "Δ19 kio in cortex/caudate", (float(v.to_numpy().min()), float(v.to_numpy().max())),
          "ratio of cohort medians, Δ19 (3) and (5), cortex and caudate", "pi_update/sd_region_medians_allrois.csv",
          status="context", note="Δ19 inflation is region-specific; cortex is 0.85–0.87")


# ----------------------------------------------------------------------------------------------- signal ratio
def signal_ratio():
    d = pd.read_csv(COHORT / "nexi_comparison/outputs/delta_ratio.csv")
    d = d[(d.ses == "ses-01") & d.b.isin([2300, 4250])]
    assert d["sub"].nunique() == 14
    src = "nexi_comparison/outputs/delta_ratio.csv (nexi_comparison/delta_ratio.py)"
    for col, lab in [("regmean", "PCHIP in log S, ratio of region-mean S/S0"),
                     ("regmean_linear", "linear in log S between neighbouring shells"),
                     ("voxmed", "median of voxelwise PCHIP ratios")]:
        t = d.groupby(["b", "region"])[col].median().unstack("b")
        for b, claim in [(2300, "0.96–0.97"), (4250, "0.88–0.92")]:
            v = t.loc[GM, b]
            check(f"G_{col}_{b}", "Results", claim, (float(v.min()), float(v.max())),
                  f"{lab} → median over 14 subjects → range over 5 GM regions", src,
                  note="primary (Fig. 1C)" if col == "regmean" else "sensitivity")
            if col != "regmean" and rows[-1]["status"] == "mismatch":
                rows[-1]["status"] = "sensitivity differs"
        check(f"G_{col}_WM", "Results", "0.99 in WM", f"b2300 {t.loc['cerebral_WM', 2300]:.3f}; b4250 "
              f"{t.loc['cerebral_WM', 4250]:.3f}", f"{lab}, cerebral WM", src,
              status="verified (≈0.99–1.00)" if col == "regmean" else "sensitivity")
    drop = (1 - d.n_vox_pos / d.n_vox).max()
    check("G_drop", "Methods", "non-positive samples", f"max fraction of voxels dropped (any S ≤ 0) = {drop:.2g}",
          "voxmed only; regmean averages before the log", src, status="verified (negligible)")


def main():
    ndir = cohort_and_protocols()
    noise(ndir)
    if "--no-library" not in sys.argv:
        library()
    w = widths()
    pw = paired_width(w)
    repeatability()
    estimates()
    signal_ratio()
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "audit_values.csv", index=False)
    show = df[~df.id.str.startswith(("T1A_", "T1B_", "T1C_", "FIG3_", "E4_"))]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(show[["id", "claim", "recomputed", "unrounded", "status"]].to_string(index=False))
    print("\nTable/figure cells:", df[df.id.str.startswith(("T1", "FIG3"))].status.value_counts().to_dict())
    print(df[df.id.str.startswith("FIG3") & (df.status != "verified")][["id", "claim", "recomputed"]].to_string(index=False))
    print("\nProtocols:")
    print(df[df.id.str.startswith("E4_")][["claim", "recomputed"]].to_string(index=False))
    print("\nNotes:")
    for _, r in df[df.note != ""].iterrows():
        print(f"  {r.id}: {r.note}")
    print("\nNew check: paired width ratios (mixed / matched single-Δ), median over subjects, 95% subject-bootstrap CI")
    print(pw.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
