"""Table 1 of the grey-matter abstract: estimates, posterior width and repeatability for the seven protocols.

Section A  regional posterior means (median over the region's voxels), mean +- SD over 14 subjects (ses-01, part-real)
           for cortex, putamen and hippocampus
Section B  posterior 90% interval / prior 90% interval (log10 scale for rho and V, linear for k_io), median over five GM
           regions x 14 subjects (pi_update/posterior_width.csv); 1 = no narrowing of the prior
Section C  test-retest within-subject CV of the regional medians, 7 same-day pairs, median over five GM regions
           (common.wcv_pairs, as outputs/multidelta_cells.csv)

Writes abstract/figures_v3/table1.png and abstract/table1.csv. With --relsd, section B is replaced by the posterior
SD / posterior mean (voxel ratio -> median over the region's voxels -> median over 14 subjects x 5 GM regions;
pi_update/sd_region_medians_allrois.csv) and the outputs are table1_relsd.png / table1_relsd.csv.
With --relsd --fine, sections A-C come from the 2x rho/V refit (pi_update/sd_region_medians_allrois_rhoV2x.csv and
abstract/table1_retest_medians_rhoV2x.csv, made by finegrid/aggregate.py) and the outputs are table1_relsd_rhoV2x.png /
.csv. --fine alone exits: the interval widths of section B were not recomputed with the new library.
With --relsd --fine --unc, each section-B cell is "SD/mean (uncertainty | ambiguity)", all in %: the muGUIDE measures
(Jallais & Palombo 2024, eLife; posterior interquartile range / prior range and posterior FWHM / prior range, k_io linear,
rho and V log10; finegrid/fit_gm_widths.py -> pi_update/unc_amb_region_medians_rhoV2x.csv), pooled like SD/mean; outputs
table1_relsd_unc_amb_rhoV2x.png / .csv.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_table1.py [--relsd [--fine [--unc]]]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PI = HERE.parent / "pi_update"
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

ARMS = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
HEAD = {"A1_D19": "Δ19\n(3)", "A6_D19_all": "Δ19\n(5)", "A2_D49": "Δ49\n(3)", "A7_D49_all": "Δ49\n(4)",
        "A3_mixA": "Mixed A\n(3)", "A4_mixB": "Mixed B\n(3)", "A8_all": "All 9"}
COLOR = {"A1_D19": "#0072B2", "A6_D19_all": "#5b2a86", "A2_D49": "#56B4E9", "A7_D49_all": "#b48fd0",
         "A3_mixA": "#D55E00", "A4_mixB": "#E69F00", "A8_all": "#333333"}
GM = ["cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex"]
SHOW = [("cortical_GM", "Cortex"), ("putamen", "Putamen"), ("hippocampus", "Hippocampus")]
PAR = [("kio", "k$_{io}$ (s$^{-1}$)", "{:.0f} ± {:.0f}", 1.0),
       ("rho", "ρ (10$^6$/µL)", "{:.2f} ± {:.2f}", 1.0),
       ("V", "V (pL)", "{:.2f} ± {:.2f}", 1.0)]
PAR_SHORT = {"kio": "k$_{io}$", "rho": "ρ", "V": "V"}
CACHE_RETEST = HERE / "table1_retest_medians.csv"
# the prior's own SD/mean (uncertainty | ambiguity), %, 2x rho/V library (quadrature weights, v_i 0.40-0.99)
PRIOR_UNC = {"kio": "58 (50 | 100)", "rho": "157 (50 | 99)", "V": "164 (44 | 87)"}


def retest_medians(fine=False) -> pd.DataFrame:
    """Regional medians of the posterior means for the 7 rescanned subjects, both sessions, all seven arms."""
    if fine:
        return pd.read_csv(HERE / "table1_retest_medians_rhoV2x.csv")
    if CACHE_RETEST.is_file():
        return pd.read_csv(CACHE_RETEST)
    rows = []
    for n in range(1, 8):
        sub = f"sub-{n:03d}"
        for ses in ("ses-01", "ses-02"):
            idx = C.get_geom(sub, ses, "real").region_idx()
            for arm in ARMS:
                f = C.fit_folder(sub, ses, "real", arm, "bayes")
                assert C.fit_ok(f), f"missing fit {f}"
                maps = {p: C.load_ras(f / f"{p}_mean.nii.gz")[0].ravel() for p, *_ in PAR}
                for region in GM:
                    rec = dict(sub=sub, ses=ses, arm=arm, region=region)
                    for p, v in maps.items():
                        x = v[idx[region]].astype(float)
                        rec[p] = float(np.median(x[np.isfinite(x)])) / (1e6 if p == "rho" else 1.0)
                    rows.append(rec)
        print("  retest", sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CACHE_RETEST, index=False, float_format="%.6g")
    return df


def build(relsd=False, fine=False, unc=False):
    est = pd.read_csv(PI / ("sd_region_medians_allrois_rhoV2x.csv" if fine else "sd_region_medians_allrois.csv"))
    wid = pd.read_csv(PI / "posterior_width.csv")
    rt = retest_medians(fine)
    ua = pd.read_csv(PI / "unc_amb_region_medians_rhoV2x.csv") if unc else None
    rows = []          # (section, label, {arm: text})
    for region, rlab in SHOW:
        for p, plab, fmt, sc in PAR:
            cells = {}
            for arm in ARMS:
                x = est[(est.region == region) & (est.arm == arm)][f"mean_{p}"].to_numpy(float) * sc
                cells[arm] = fmt.format(x.mean(), x.std(ddof=1))
            rows.append(("A", f"{rlab}  {plab}", cells))
    for p, *_ in PAR:
        if relsd:
            cells = {arm: "{:.0f}".format(100 * np.median(est[(est.arm == arm) & est.region.isin(GM)][f"relsd_{p}"]))
                     for arm in ARMS}
            if unc:
                for arm in ARMS:
                    u = ua[(ua.arm == arm) & ua.region.isin(GM)]
                    check = 100 * np.median(u[f"relsd_{p}"])          # recomputed in fit_gm_widths.py
                    assert f"{check:.0f}" == cells[arm], (p, arm, check, cells[arm])
                    cells[arm] += " ({:.0f} | {:.0f})".format(100 * np.median(u[f"unc_{p}"]),
                                                              100 * np.median(u[f"amb_{p}"]))
        else:
            cells = {arm: "{:.2f}".format(np.median(wid[(wid.arm == arm) & wid.region.isin(GM)][f"width_{p}"]))
                     for arm in ARMS}
        rows.append(("B", PAR_SHORT[p] + (f"   prior: {PRIOR_UNC[p]}" if unc else ""), cells))
    for p, *_ in PAR:
        cells = {}
        for arm in ARMS:
            w = []
            for region in GM:
                q = rt[(rt.arm == arm) & (rt.region == region)].pivot(index="sub", columns="ses", values=p)
                w.append(float(C.wcv_pairs(q["ses-01"].to_numpy(), q["ses-02"].to_numpy())))
            cells[arm] = "{:.1f}".format(100 * np.median(w))
        rows.append(("C", PAR_SHORT[p], cells))
    return rows


SECTION_TITLE = {"A": "Regional estimate, mean ± SD over 14 subjects",
                 "B": "Posterior 90% interval / prior 90% interval (median over 14 subjects × 5 GM regions; "
                      "1 = equal widths)",
                 "C": "Test-retest wCV, % (7 pairs; median over 5 GM regions)"}
SECTION_TITLE_RELSD = "Posterior SD / posterior mean, % (median over 14 subjects × 5 GM regions)"
SECTION_TITLE_UNC = "Posterior SD / mean (uncertainty | ambiguity), % (median over 14 subjects × 5 GM regions)"


def render(rows, relsd=False, fine=False, unc=False):
    ncol = len(ARMS) + 1
    nrow = len(rows) + 3 + 1
    fig = plt.figure(figsize=(11.6, 0.3 * nrow + 0.6))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, ncol)
    ax.set_ylim(nrow, 0)
    ax.axis("off")
    x_lab = 0.08
    colx = lambda j: 2.2 + j * ((ncol - 2.2) / len(ARMS)) + ((ncol - 2.2) / len(ARMS)) / 2   # noqa: E731
    # header
    for j, arm in enumerate(ARMS):
        ax.text(colx(j), 0.62, HEAD[arm], ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=COLOR[arm], linespacing=1.05)
    ax.plot([0, ncol], [1.25, 1.25], color="#222222", lw=1.2)
    y = 1.25
    sec = None
    for s, lab, cells in rows:
        if s != sec:
            sec = s
            y += 0.62
            title = (SECTION_TITLE_UNC if unc else SECTION_TITLE_RELSD) if (relsd and s == "B") else SECTION_TITLE[s]
            ax.text(x_lab, y, title, ha="left", va="center", fontsize=9, fontweight="bold", color="#222222")
            y += 0.12
        y += 0.5
        if s == "A" and lab.startswith(("Putamen", "Hippocampus")) and "k$_{io}$" in lab:
            ax.plot([0.05, ncol], [y - 0.27, y - 0.27], color="#dddddd", lw=0.6)
        ax.text(x_lab + 0.08, y, lab, ha="left", va="center", fontsize=9, color="#222222")
        for j, arm in enumerate(ARMS):
            ax.text(colx(j), y, cells[arm], ha="center", va="center", fontsize=8.3 if (unc and s == "B") else 9,
                    color="#222222", fontweight="bold" if arm == "A8_all" else "normal")
    ax.plot([0, ncol], [y + 0.35, y + 0.35], color="#222222", lw=1.2)
    for j in (4, 6):   # separate single-Delta | mixed | all 9 (column j spans j..j+1)
        xv = 2.2 + j * ((ncol - 2.2) / len(ARMS))
        ax.plot([xv, xv], [0.15, y + 0.35], color="#e0e0e0", lw=0.8, zorder=0)
    ax.set_ylim(y + 0.5, 0)
    out = HERE / "figures_v3" / (("table1_relsd" + ("_unc_amb" if unc else "") + ("_rhoV2x" if fine else "") + ".png")
                                 if relsd else "table1.png")
    fig.savefig(out, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", out)


def main(relsd=False, fine=False, unc=False):
    if unc and not (relsd and fine):
        sys.exit("--unc needs --relsd --fine (the muGUIDE measures exist only for the 2x rho/V refit)")
    if fine and not relsd:
        sys.exit("--fine needs --relsd: the posterior interval widths (section B) were not recomputed with the 2x "
                 "rho/V library; use  make_table1.py --relsd --fine")
    rows = build(relsd, fine, unc)
    csv = ("table1_relsd" + ("_unc_amb" if unc else "") + ("_rhoV2x" if fine else "") + ".csv") if relsd else "table1.csv"
    pd.DataFrame([dict(section=s, row=lab.replace("$", ""), **{HEAD[a].replace("\n", " "): c[a] for a in ARMS})
                  for s, lab, c in rows]).to_csv(HERE / csv, index=False)
    for s, lab, c in rows:
        print(s, f"{lab:28s}", " | ".join(c[a] for a in ARMS))
    render(rows, relsd, fine, unc)


if __name__ == "__main__":
    main(relsd="--relsd" in sys.argv, fine="--fine" in sys.argv, unc="--unc" in sys.argv)
