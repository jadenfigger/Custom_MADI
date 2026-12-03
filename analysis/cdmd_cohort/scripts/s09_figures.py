"""Step 9: figures (PNG, 220 dpi) from outputs/*.csv and the fits.

cohort_boxstrip_<param>.png, test_retest_scatter.png, test_retest_bland_altman.png, multidelta_reproducibility.png,
map_grid_representative.png (+ outputs/representative_subject.json).  Each figure is skipped with a note if its inputs are
missing.  Colours: single-Delta arms blue (A1 dark, A2 light), mixed-Delta arms orange/vermillion (A3, A4), A8 dark grey.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import s02_regional_stats as S2

DPI = 220
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
ARMS = C.BAYES_ARMS


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure {name}")


# ------------------------------------------------------------------------------------------- box + strip
def fig_boxstrip(L):
    """Boxes/circles: part-real subjects (sub-001..014, ses-01). Grey triangles beside each box: magnitude-only subjects
    (sub-015..026), overlaid and NOT part of the box (magnitude is biased relative to part-real)."""
    d = C.subset_set(L, "main")
    d = d[d.method == "bayes"]
    if not len(d):
        C.note("boxstrip: no Bayes fits in the main set yet")
        return
    rng = np.random.default_rng(1)
    OFF_BOX, OFF_MAG = -0.14, 0.26
    for p in C.PARAM_KEYS:
        dp = d[d.param == p]
        if dp.empty:
            continue
        fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.2), sharex=True)
        for ax, region in zip(axs.ravel(), C.REGION_NAMES):
            dr = dp[dp.region == region]
            for i, arm in enumerate(ARMS):
                v = dr[dr.arm == arm]
                if v.empty:
                    continue
                col = C.ARM_COLOR[arm]
                yr = v[v.part == "real"].value.to_numpy(float)
                ym = v[v.part == "mag"].value.to_numpy(float)
                if len(yr) >= 2:
                    ax.boxplot(yr, positions=[i + OFF_BOX], widths=0.34, showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col), medianprops=dict(color=col, lw=1.5),
                               whiskerprops=dict(color=col), capprops=dict(color=col))
                ax.scatter(i + OFF_BOX + rng.uniform(-0.09, 0.09, len(yr)), yr, s=14, color=col, marker="o", edgecolor="white",
                           lw=0.4, zorder=3)
                ax.scatter(i + OFF_MAG + rng.uniform(-0.06, 0.06, len(ym)), ym, s=18, color="0.55", marker="^", edgecolor="white",
                           lw=0.3, zorder=3, alpha=0.9)
            ax.set_title(C.REGION_PRETTY[region], pad=3)
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels([C.ARM_SHORT[a] for a in ARMS])
            ax.set_xlim(-0.6, len(ARMS) - 0.4)
            ax.grid(axis="y", lw=0.3, alpha=0.5)
        for ax in axs[:, 0]:
            ax.set_ylabel(C.PARAM_LABEL[p])
        g = dp[dp.region == "cortical_GM"].drop_duplicates("sub")
        n_r, n_m = int(g.part.eq("real").sum()), int(g.part.eq("mag").sum())
        h = [Line2D([], [], marker="o", ls="", color="0.3", label=f"part-real subject (sub-001..014); box = these only, n = {n_r}"),
             Line2D([], [], marker="^", ls="", color="0.55", label=f"magnitude-only subject (sub-015..026), not in box, n = {n_m}")]
        fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.suptitle(f"{C.PARAM_LABEL[p]}: regional medians, ses-01, Bayes (global σ_m = 0.010934); A1/A2 single-Δ, A3/A4 mixed-Δ, "
                     "A8 all 9 shells. Boxes: part-real subjects only; grey triangles: magnitude-only subjects (biased vs part-real)",
                     fontsize=8.5)
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        _save(fig, f"cohort_boxstrip_{p}.png")


# ------------------------------------------------------------------------------------------- test-retest
def _pairs(L, part):
    P = S2.retest_pairs(L)
    if not len(P):
        return P
    P = P[(P.method == "bayes") & (P.part == part)].copy()
    return P


def fig_retest(L):
    Pr, Pm = _pairs(L, "real"), _pairs(L, "mag")
    if (len(Pr) == 0 or Pr.groupby(["arm", "region", "param"]).size().max() < 2) and \
            (len(Pm) == 0 or Pm.groupby(["arm", "region", "param"]).size().max() < 2):
        C.note("test-retest figures: fewer than 2 pairs with Bayes fits in both sessions, skipped")
        return
    for kind in ("scatter", "ba"):
        fig, axs = plt.subplots(4, 5, figsize=(12.5, 10.2))
        for i, p in enumerate(C.PARAM_KEYS):
            for j, arm in enumerate(ARMS):
                ax = axs[i, j]
                # axis range per panel (arms differ several-fold in rho and k_io), so each panel is readable
                allv = np.concatenate([P[(P.param == p) & (P.arm == arm)][["ses-01", "ses-02"]].to_numpy().ravel()
                                       for P in (Pr, Pm) if len(P)] + [np.array([np.nan])])
                lo, hi = np.nanmin(allv), np.nanmax(allv)
                pad = 0.05 * (hi - lo)
                for P, mk, filled in ((Pm, "^", False), (Pr, "o", True)):
                    q = P[(P.param == p) & (P.arm == arm)] if len(P) else P
                    if not len(q):
                        continue
                    x1, x2 = q["ses-01"].to_numpy(float), q["ses-02"].to_numpy(float)
                    col = [C.REGION_COLOR[r] for r in q.region]
                    if kind == "scatter":
                        xx, yy = x1, x2
                    else:
                        xx, yy = (x1 + x2) / 2, np.where((x1 + x2) > 0, (x2 - x1) / ((x1 + x2) / 2), np.nan)
                    ax.scatter(xx, yy, s=16 if filled else 20, c=col if filled else "none", marker=mk,
                               edgecolors="white" if filled else col, linewidths=0.4 if filled else 0.9, zorder=3, alpha=0.95)
                    if kind == "ba" and filled:
                        ok = np.isfinite(yy)
                        b, s = yy[ok].mean(), yy[ok].std(ddof=1) if ok.sum() > 1 else np.nan
                        ax.axhline(b, color="k", lw=0.8)
                        for lv in (b - 1.96 * s, b + 1.96 * s):
                            ax.axhline(lv, color="k", lw=0.7, ls="--")
                        ax.text(0.97, 0.03, f"bias {100 * b:+.1f}%\nLoA ±{196 * s:.0f}%", transform=ax.transAxes, ha="right",
                                va="bottom", fontsize=6.5)
                if kind == "scatter":
                    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.5", lw=0.8, ls="-", zorder=1)
                    ax.set_xlim(lo - pad, hi + pad)
                    ax.set_ylim(lo - pad, hi + pad)
                    ax.set_aspect("equal")
                else:
                    ax.axhline(0, color="0.6", lw=0.6, zorder=1)
                    ax.set_xlim(lo - pad, hi + pad)
                    ax.set_ylim(-0.8, 0.8)
                    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
                if i == 0:
                    ax.set_title(C.ARM_LABEL[arm], color=C.ARM_COLOR[arm], pad=3)
                ax.grid(lw=0.3, alpha=0.5)
                if kind == "scatter":
                    ax.set_xlabel(f"ses-01 {C.PARAM_LABEL[p]}" if i == 3 else "")
                    if j == 0:
                        ax.set_ylabel(f"ses-02 {C.PARAM_LABEL[p]}")
                else:
                    ax.set_xlabel(f"mean of sessions, {C.PARAM_LABEL[p]}" if i == 3 else "")
                    if j == 0:
                        ax.set_ylabel(f"{C.PARAM_PLAIN[p]}: (ses-02 − ses-01)/mean")
        h = [Line2D([], [], marker="o", ls="", color=C.REGION_COLOR[r], label=C.REGION_PRETTY[r]) for r in C.REGION_NAMES]
        h += [Line2D([], [], marker="o", ls="", color="0.3", label="part-real (filled)"),
              Line2D([], [], marker="^", ls="", mfc="none", color="0.3", label="magnitude (open)")]
        fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.005))
        n = int(Pr["sub"].nunique()) if len(Pr) else 0
        title = ("Test-retest of regional medians (ses-01 vs ses-02 same-day rescan), Bayes fits; axis range differs per panel" if kind == "scatter" else
                 "Bland-Altman of regional medians (relative difference vs mean), Bayes fits; bias/LoA over region × pair points of "
                 "part-real (not independent)")
        fig.suptitle(f"{title}; {n} part-real pairs", fontsize=9)
        fig.tight_layout(rect=[0, 0.045, 1, 0.97])
        _save(fig, "test_retest_scatter.png" if kind == "scatter" else "test_retest_bland_altman.png")


# ------------------------------------------------------------------------------------------- multi-delta
def fig_multidelta():
    cf = C.OUTPUTS / "multidelta_cells.csv"
    if not cf.exists():
        C.note("multidelta figure: multidelta_cells.csv missing, skipped")
        return
    cells = pd.read_csv(cf)
    rows = [("wcv_real", "test-retest wCV (part-real)"), ("icc_real", "test-retest ICC(3,1) (part-real)"),
            ("bcv_real_only", "between-subject CV (part-real, n=14)")]
    rows = [r for r in rows if (cells.metric == r[0]).any()]
    if not rows:
        C.note("multidelta figure: none of wCV / ICC / between-subject CV available yet, skipped")
        return
    fig, axs = plt.subplots(len(rows), 4, figsize=(11, 2.9 * len(rows)), squeeze=False)
    for i, (m, lab) in enumerate(rows):
        for j, p in enumerate(C.PARAM_KEYS):
            ax = axs[i, j]
            q = cells[(cells.metric == m) & (cells.param == p)]
            X = q[ARMS].to_numpy(float)
            for row in X:
                ax.plot(range(len(ARMS)), row, color="0.75", lw=0.7, zorder=1)
            for k, arm in enumerate(ARMS):
                ax.scatter(np.full(len(X), k) + np.linspace(-0.12, 0.12, len(X)), X[:, k], s=14, color=C.ARM_COLOR[arm],
                           edgecolor="white", lw=0.3, zorder=3)
                if np.isfinite(X[:, k]).any():
                    ax.hlines(np.nanmedian(X[:, k]), k - 0.3, k + 0.3, color="k", lw=2, zorder=4)
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels([C.ARM_SHORT[a] for a in ARMS])
            ax.set_xlim(-0.6, len(ARMS) - 0.4)
            ax.grid(axis="y", lw=0.3, alpha=0.5)
            if i == 0:
                ax.set_title(C.PARAM_LABEL[p])
            if j == 0:
                ax.set_ylabel(lab)
    fig.suptitle("Single-Δ (A1, A2: blues) vs mixed-Δ (A3, A4: orange) vs all shells (A8) at matched shell count (3). "
                 "Dots = regions (grey lines join one region), black bar = median across regions", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "multidelta_reproducibility.png")



# ------------------------------------------------------------------------------------------- information figure
def fig_information():
    f_ps, f_ag, f_tr = C.OUTPUTS / "prior_shrinkage.csv", C.OUTPUTS / "agreement_with_A8.csv", C.OUTPUTS / "test_retest_regional.csv"
    if not (f_ps.exists() and f_tr.exists()):
        C.note("information figure: prior_shrinkage.csv or test_retest_regional.csv missing, skipped")
        return
    ps = pd.read_csv(f_ps)
    ps = ps[(ps.part == "real") & (ps.ses == "ses-01")]
    tr = pd.read_csv(f_tr)
    tr = tr[(tr.part == "real") & (tr.method == "bayes")]
    ag = pd.read_csv(f_ag) if f_ag.exists() else pd.DataFrame()
    ag = ag[ag.level == "subject"] if len(ag) else ag
    # posterior/prior spread in the coordinate where the prior is flat (s03b_logspace): log for rho and V
    # (log-uniform marginals), linear for k_io and v_i; falls back to the linear production ratio if missing
    f_log = C.OUTPUTS / "prior_shrinkage_log.csv"
    sd_lab = "posterior SD / prior SD\n(1 = no information)"
    if f_log.exists():
        pl = pd.read_csv(f_log)
        pl = pl[(pl.part == "real") & (pl.ses == "ses-01")]
        sp = pl[["sub", "ses", "arm", "region"]].copy()
        sp["sdratio_rho"], sp["sdratio_V"] = pl.sdratio_log_rho.to_numpy(), pl.sdratio_log_V.to_numpy()
        sp["sdratio_kio"], sp["sdratio_vi"] = pl.sdratio_kio.to_numpy(), pl.sdratio_vi.to_numpy()
        ps = ps.drop(columns=[c for c in ps.columns if c.startswith("sdratio_")]).merge(
            sp, on=["sub", "ses", "arm", "region"], how="left")
        sd_lab = "posterior / prior spread\n(ρ, V: SD of log; k_io, v_i: SD)"
    rows = [("sdratio", sd_lab, True),
            ("absdev", "|posterior mean − prior mean|\n(prior SDs)", False),
            ("wcv", "test-retest wCV\n(part-real)", False),
            ("agree", "|arm/A8 ratio − 1|\n(regional medians)", False)]
    fig, axs = plt.subplots(len(rows), 4, figsize=(11.5, 2.7 * len(rows)), squeeze=False)
    for i, (key, lab, logy) in enumerate(rows):
        for j, p in enumerate(C.PARAM_KEYS):
            ax = axs[i, j]
            vals = {}
            for arm in ARMS:
                if key in ("sdratio", "absdev"):
                    g = ps[ps.arm == arm].groupby("region")[f"{key}_{p}"].median()
                elif key == "wcv":
                    g = tr[(tr.arm == arm) & (tr.param == p)].set_index("region").wcv
                else:
                    if arm == "A8_all" or ag.empty:
                        g = pd.Series(dtype=float)
                    else:
                        q = ag[(ag.arm == arm) & (ag.param == p)].set_index("region").ratio_mean
                        g = (q - 1).abs()
                vals[arm] = g.reindex(C.REGION_NAMES)
            M = pd.DataFrame(vals)
            if M.notna().to_numpy().sum() == 0:
                ax.text(0.5, 0.5, "n/a (v_i posterior SD\nis not saved)", ha="center", va="center", transform=ax.transAxes, fontsize=7)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                for _, row in M.iterrows():
                    ax.plot(range(len(ARMS)), row.to_numpy(float), color="0.78", lw=0.7, zorder=1)
                for k, arm in enumerate(ARMS):
                    y = M[arm].to_numpy(float)
                    ax.scatter(np.full(len(y), k) + np.linspace(-0.12, 0.12, len(y)), y, s=13, color=C.ARM_COLOR[arm],
                               edgecolor="white", lw=0.3, zorder=3)
                    if np.isfinite(y).any():
                        ax.hlines(np.nanmedian(y), k - 0.3, k + 0.3, color="k", lw=2, zorder=4)
                ax.set_xticks(range(len(ARMS)))
                ax.set_xticklabels([C.ARM_SHORT[a] for a in ARMS])
                ax.set_xlim(-0.6, len(ARMS) - 0.4)
                ax.grid(axis="y", lw=0.3, alpha=0.5)
                if logy:
                    ax.set_yscale("log")
                    ax.axhline(1.0, color="0.4", lw=0.8, ls="--")
            if i == 0:
                ax.set_title(C.PARAM_LABEL[p])
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
    fig.suptitle("What the multi-Δ arms add beyond repeatability. Dots = regions, black bar = median over regions. Rows: shrinkage toward "
                 "the library prior (top two), repeatability (3rd), agreement with the 9-shell A8 fit (bottom; A8 = reference, not shown)",
                 fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "multidelta_information.png")


# ------------------------------------------------------------------------------------------- map grid
def choose_representative(L, allow=None):
    """ses-01 part-real session (not sub-001) whose A8 GM and WM medians are closest to the cohort medians."""
    d = L[(L.method == "bayes") & (L.arm == "A8_all") & (L.part == "real") & (L.ses == "ses-01")
          & L.region.isin(["cortical_GM", "cerebral_WM"])]
    if d.empty:
        return None
    piv = d.pivot_table(index="sub", columns=["region", "param"], values="value")
    piv = piv.dropna()
    if piv.empty:
        return None
    med = piv.median()
    dev = (piv / med - 1.0)
    score = np.sqrt((dev ** 2).sum(axis=1))
    cand = [s for s in score.index if s != "sub-001" and all(
        C.fit_ok(C.fit_folder(s, "ses-01", "real", a, "bayes")) for a in ARMS)]
    if allow:
        cand = [allow] if allow in score.index else []
    if not cand:
        return {"subject": None, "note": "no eligible ses-01 part-real session (excluding sub-001) with all five Bayes arms yet",
                "n_cohort": int(len(piv))}
    best = min(cand, key=lambda s: score[s])
    return {"subject": best, "score_root_sum_sq_rel_dev": float(score[best]), "n_cohort": int(len(piv)),
            "cohort_median_A8": {f"{r}_{p}": float(v) for (r, p), v in med.items()},
            "subject_A8": {f"{r}_{p}": float(piv.loc[best, (r, p)]) for (r, p) in piv.columns},
            "all_scores": {s: float(score[s]) for s in score.index}, "criterion":
                "root-sum-square over 8 values (k_io, rho, V, v_i in cortical GM and cerebral WM) of relative deviation "
                "of the subject's A8 Bayes median from the cohort median (all ses-01 part-real sessions with A8 Bayes)"}


def best_slice(m, axis):
    other = tuple(a for a in range(3) if a != axis)
    return int(np.argmax(m.sum(axis=other)))


def fig_map_grid(L, subject=None, out_name="map_grid_representative.png"):
    sel = choose_representative(L, subject)
    if sel is None or sel.get("subject") is None:
        C.note("map grid: " + (sel["note"] if sel else "no A8 Bayes fit"))
        if sel is not None:
            (C.OUTPUTS / "representative_subject.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
        return None
    sub = sel["subject"]
    if subject is None:
        (C.OUTPUTS / "representative_subject.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    g = C.get_geom(sub, "ses-01", "real")
    lim = json.loads(C.LIMITS_JSON.read_text())["limits"]
    stems = {"kio": "kio_mean", "rho": "rho_mean", "V": "V_mean", "vi": "vi_map"}
    maps = {}
    for arm in ARMS:
        f = C.fit_folder(sub, "ses-01", "real", arm, "bayes")
        for p in C.PARAM_KEYS:
            a = C.load_ras(f / f"{stems[p]}.nii.gz")[0].astype(np.float64)
            maps[(arm, p)] = a / (C.RHO_SCALE if p == "rho" else 1.0)
    z = best_slice(np.isin(g.seg, [10, 49]), 2)
    vox = g.zooms
    sm = g.mask[:, :, z]
    xs, ys = np.where(sm.any(axis=1))[0], np.where(sm.any(axis=0))[0]
    mg = int(round(4.0 / vox[0]))
    x0, x1 = max(xs.min() - mg, 0), min(xs.max() + 1 + mg, g.shape[0])
    y0, y1 = max(ys.min() - mg, 0), min(ys.max() + 1 + mg, g.shape[1])
    show = g.tissue_show[x0:x1, y0:y1, z].T
    ASPECT = vox[1] / vox[0]
    pw_mm, ph_mm = (x1 - x0) * vox[0], (y1 - y0) * vox[1]
    FG = "white"
    PW = 1.45
    PH = PW * ph_mm / pw_mm
    GAP, GAPV, LM, TM, BM = 0.05, 0.24, 0.42, 0.45, 0.62
    CB_GAP, CB_W, CB_TXT = 0.10, 0.11, 1.05
    nrow, ncol = 4, len(ARMS)
    FW = LM + ncol * PW + (ncol - 1) * GAP + CB_GAP + CB_W + CB_TXT
    FH = TM + nrow * PH + (nrow - 1) * GAPV + BM
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "text.color": FG, "figure.facecolor": "black",
                         "savefig.facecolor": "black", "axes.facecolor": "black", "mathtext.default": "regular"}):
        fig = plt.figure(figsize=(FW, FH))
        add = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
        titles = {"A1_D19": "Δ = 19 ms (3 shells)", "A2_D49": "Δ = 49 ms (3 shells)", "A3_mixA": "Mixed Δ, A (3 shells)",
                  "A4_mixB": "Mixed Δ, B (3 shells)", "A8_all": "Both Δ, all shells (9)"}
        for r, (p, lab, unit, _) in enumerate(C.PARAMS):
            vmin, vmax = lim[p]
            y = BM + (nrow - 1 - r) * (PH + GAPV)
            for c, arm in enumerate(ARMS):
                ax = add(LM + c * (PW + GAP), y, PW, PH)
                im = maps[(arm, p)][x0:x1, y0:y1, z].T
                im = np.where(show & np.isfinite(im), im, vmin)
                ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect=ASPECT, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(titles[arm], fontsize=7.5, pad=3, color=FG)
                if c == 0:
                    ax.set_ylabel(lab, fontsize=11, rotation=0, labelpad=10, va="center", color=FG)
            cax = add(LM + ncol * PW + (ncol - 1) * GAP + CB_GAP, y, CB_W, PH)
            cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, vmin, vmax])
            cax.set_xticks([]); cax.yaxis.tick_right(); cax.yaxis.set_label_position("right")
            cax.yaxis.set_major_locator(plt.MaxNLocator(5))
            cax.set_ylabel(f"{lab} ({unit})" if unit != "unitless" else f"{lab} (unitless)", fontsize=8, labelpad=4, color=FG)
            cax.tick_params(length=2.5, width=0.6, labelsize=7, colors=FG)
            for sp in cax.spines.values():
                sp.set_edgecolor(FG); sp.set_linewidth(0.6)
        fig.text(LM / FW, 0.08 / FH,
                 f"{sub} ses-01 (part-real). Bayes posterior means, σ_m = 0.010934 (all arms). Axial slice z = {z} (most thalamus voxels), "
                 "RAS-reoriented (L on image left, A up).\nTissue-only mask: CSF/ventricle labels, unlabelled voxels, b0 ≤ 0 and ADC > "
                 "1.5e-3 mm²/s are black.\nDisplay limits fixed across arms and subjects "
                 "(fig_maps_bayes_grid_sigopt_limits.json); values outside are clipped.",
                 fontsize=5.8, color="#bbbbbb", ha="left", va="bottom")
        C.FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.FIGURES / out_name, dpi=300)
        plt.close(fig)
    print(f"  figure {out_name} ({sub}, z={z})")
    return sel


def run(region_medians=None):
    df = C.load_region_medians(region_medians)
    L = C.long_params(df)
    fig_boxstrip(L)
    fig_retest(L)
    fig_multidelta()
    fig_information()
    fig_map_grid(L)


if __name__ == "__main__":
    run()
