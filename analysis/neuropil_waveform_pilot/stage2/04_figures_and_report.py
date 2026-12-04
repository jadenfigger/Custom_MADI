"""Stage 2.4: figures, CSV tables, verified metrics and the decision report.

Reads only the outputs of 01-03 and the merged Stage-1 data (no fitting, no simulation).
Writes:
  figures/fig1_waveform_physics.png, fig2_crlb_landscapes.png, fig3_archetype_posteriors_and_specificity.png,
  fig4_t2_and_explicit3d_sensitivity.png, figS1_surrogate_noise_jacobian.png
  outputs/stage2/tables/*.csv
  verified_pilot_metrics.json
  PILOT_DECISION_REPORT.md (only if stage2/report_template.md exists)

Run from the repo root:  python -m analysis.neuropil_waveform_pilot.stage2.04_figures_and_report
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet, reconstruct_waveform  # noqa: E402

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
OUT = PILOT / "outputs" / "stage2"
TAB = OUT / "tables"
FIG = PILOT / "figures"
TEMPLATE = HERE / "report_template.md"
REPORT = PILOT / "PILOT_DECISION_REPORT.md"
METRICS = PILOT / "verified_pilot_metrics.json"

PROTOCOLS = ("Connectome_PGSE_A8", "Clinical80_PGSE", "Clinical80_LTE_STE_FEXI", "Clinical80_Optimized")
PSHORT = {"Connectome_PGSE_A8": "Connectome A8", "Clinical80_PGSE": "Clinical PGSE",
          "Clinical80_LTE_STE_FEXI": "LTE/STE/FEXI", "Clinical80_Optimized": "Optimized"}
PARAMS = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i")
PRIOR_SPAN = dict(zip(PARAMS, (0.43, 1.0, 7.0, 0.06, 1.5)))  # = common.HI - common.LO
ARCH = ("cortical_GM", "deep_WM", "glioma_core", "infiltrated_edema")
POINT = {"cortical_GM": 1064, "deep_WM": 1065, "glioma_core": 1066, "infiltrated_edema": 1067}
POINT_K0 = {"cortical_GM": 1068, "deep_WM": 1072, "glioma_core": 1076, "infiltrated_edema": 1080}
N_SOBOL = 1024
K_TO_NE = 4000.0          # k_ne [1/s] = 4000 * kappa_m
K_FP_NE = 45.0            # false-positive threshold on k_ne [1/s]
DT_MS = 0.5               # gradient grid
PARAM_UNITS = {"v_i": "[-]", "phi_soma": "[-]", "R_s": "[um]", "kappa_m": "[-]", "D_i": "[um^2/ms]"}
PSHORT_ARCH = {"cortical_GM": "cortical GM", "deep_WM": "deep WM", "glioma_core": "glioma core",
               "infiltrated_edema": "infiltrated edema"}
PCOL = {"Connectome_PGSE_A8": "C0", "Clinical80_PGSE": "C1", "Clinical80_LTE_STE_FEXI": "C2",
        "Clinical80_Optimized": "C3"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7, "figure.dpi": 100})


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def load_json(path):
    with open(path) as f:
        return json.load(f)


def g(d, *keys, default=None):
    """Nested .get; returns default for any missing key (used for keys that may be added later)."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def fmt3(s):
    """3-significant-figure text for a numeric cell; non-numeric text passes through."""
    if s is None or s == "":
        return ""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return str(s)
    if v == 0 or not math.isfinite(v):
        return "0" if v == 0 else str(s)
    vr = float(f"{v:.3g}")
    a = abs(vr)
    if a >= 1e4 or a < 1e-3:
        return f"{vr:.2e}"
    e = math.floor(math.log10(a))
    return f"{vr:.{max(0, 2 - e)}f}"


def box(ax, data, pos, color, width=0.6):
    bp = ax.boxplot(data, positions=pos, widths=width, patch_artist=True, manage_ticks=False,
                    flierprops=dict(markersize=2))
    for b in bp["boxes"]:
        b.set(facecolor=color, alpha=0.5)
    for ln in bp["medians"]:
        ln.set(color="k")
    return bp


def write_csv(name, header, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            out = []
            for v in r:
                if v is None or (isinstance(v, float) and not math.isfinite(v)):
                    out.append("")
                elif isinstance(v, float):
                    out.append(f"{v:.10g}")
                else:
                    out.append(v)
            w.writerow(out)


# ----------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------
def load_inputs():
    d = {}
    d["val"] = load_json(OUT / "01_validation.json")
    d["fisher"] = load_json(OUT / "02_fisher.json")
    d["rec"] = load_json(OUT / "03_recovery.json")
    d["protocols"] = load_json(OUT / "protocols.json")
    d["fp"] = np.load(OUT / "02_fisher_points.npz", allow_pickle=True)
    d["cv"] = np.load(OUT / "cv_predictions.npz", allow_pickle=True)
    d["dr"] = np.load(OUT / "03_recovery_draws.npz", allow_pickle=True)
    d["m"] = np.load(PILOT / "data" / "neuropil_pilot_merged.npz", allow_pickle=True)
    enc_json = load_json(PILOT / "sim" / "encodings" / "encodings.json")
    d["cols"] = enc_json["columns"]
    d["labels"] = [str(x) for x in d["m"]["column_labels"]]
    assert d["labels"] == [c["label"] for c in d["cols"]], "merged column labels != encodings.json labels"
    d["idx"] = {l: i for i, l in enumerate(d["labels"])}
    d["enc"] = EncodingSet.from_npz(PILOT / "sim" / "encodings" / "encodings.npz")
    return d


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def fig1(d):
    m, idx, cols = d["m"], d["idx"], d["cols"]
    S, Se = m["S_mean"], m["S_se"]
    bt = np.array([c["b_total"] for c in cols], float)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    # (a) effective gradient magnitudes (|g| per axis, mT/m)
    ax = axs[0, 0]
    comp = ("x", "y", "z")
    ccol = ("C0", "C1", "C2")
    for lab, ls in (("LTE_TE88_b2500", "-"), ("STE_TE88_b2500", "--"),
                    ("FEXI_bf2000_br1000_tm50_orth", ":")):
        gw = reconstruct_waveform(d["enc"], idx[lab])          # (ngroups, N, 3) [T/m]
        print(f"[fig1a] {lab}: ngroups={gw.shape[0]}, samples={gw.shape[1]}")
        gt = gw.sum(axis=0)                                    # FEXI: sum of its 2 phase groups
        t = np.arange(gt.shape[0]) * DT_MS
        for k in range(3):
            ax.plot(t, 1e3 * np.abs(gt[:, k]), ls, color=ccol[k], lw=1.0, label=f"{lab} |g_{comp[k]}|")
    ax.set_xlim(0, 150)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("|g| per axis [mT/m]")
    ax.set_title("(a) gradient waveforms (80 mT/m pool)")
    ax.legend(ncol=1, loc="upper right")

    # (b) LTE vs STE MC signal vs b for cortical GM and glioma core
    ax = axs[0, 1]
    lte = sorted([l for l in d["labels"] if l.startswith("LTE_TE88_b")], key=lambda l: bt[idx[l]])
    ste = sorted([l for l in d["labels"] if l.startswith("STE_TE88_b")], key=lambda l: bt[idx[l]])
    for a, c in (("cortical_GM", "C0"), ("glioma_core", "C3")):
        p = POINT[a]
        for names, ls, mk, tag in ((lte, "-", "o", "LTE"), (ste, "--", "s", "STE")):
            ci = [idx[l] for l in names]
            ax.errorbar(bt[ci], S[p, ci], yerr=Se[p, ci], ls=ls, marker=mk, ms=4, capsize=2, color=c,
                        label=f"{a} ({p}) {tag}")
    ax.set_xlabel("b [s/mm$^2$]")
    ax.set_ylabel("MC signal S(b) [a.u.]")
    ax.set_title("(b) LTE vs STE, TE 88 ms (MC, +/- S_se)")
    ax.legend()

    # (c) clinical PGSE signal vs b for each (delta, Delta) shell, cortical GM
    ax = axs[1, 0]
    shells = {}
    for l in d["labels"]:
        mo = re.fullmatch(r"clin_d(\d+)_D(\d+)_b(\d+)", l)
        if mo:
            shells.setdefault((int(mo.group(1)), int(mo.group(2))), []).append(l)
    cmap = plt.get_cmap("viridis")
    for j, key in enumerate(sorted(shells)):
        names = sorted(shells[key], key=lambda l: bt[idx[l]])
        ci = [idx[l] for l in names]
        ax.errorbar(bt[ci], S[POINT["cortical_GM"], ci], yerr=Se[POINT["cortical_GM"], ci], marker="o", ms=3,
                    capsize=2, color=cmap(j / max(1, len(shells) - 1)),
                    label=f"delta={key[0]} ms, Delta={key[1]} ms")
    ax.set_xlabel("b [s/mm$^2$]")
    ax.set_ylabel("MC signal S(b) [a.u.]")
    ax.set_title(f"(c) clinical PGSE shells, cortical GM (point {POINT['cortical_GM']})")
    ax.legend(ncol=2)

    # (d) FEXI ratio vs mixing time
    ax = axs[1, 1]
    ts = [15, 50, 120, 250]
    ib0 = idx["FEXI_bf0_br1000"]
    for a in ARCH:
        c = {"cortical_GM": "C0", "deep_WM": "C1", "glioma_core": "C3", "infiltrated_edema": "C2"}[a]
        for pt, ls, tag in ((POINT[a], "-", "solid"), (POINT_K0[a], "--", "kappa0")):
            r = [S[pt, idx[f"FEXI_bf2000_br1000_tm{t}_par"]] / S[pt, ib0] for t in ts]
            ax.plot(ts, r, ls, marker="o", ms=4, color=c, label=f"{PSHORT_ARCH[a]} ({tag})")
    ax.set_xlabel("mixing time t_m [ms]")
    ax.set_ylabel("S(FEXI b_f=2000, par) / S(FEXI b_f=0)")
    ax.set_title("(d) FEXI filtered/reference ratio, 4 archetypes")
    ax.set_xticks(ts)
    ax.legend(ncol=2)

    fig.tight_layout()
    fig.savefig(FIG / "fig1_waveform_physics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig2(d):
    fp, fisher = d["fp"], d["fisher"]
    th = fp["theta"]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey=True)
    rows = [(3, "kappa_m"), (1, "phi_soma")]
    sc = None
    for r, (i, pn) in enumerate(rows):
        for c, P in enumerate(PROTOCOLS):
            ax = axs[r, c]
            rel = fp[f"rel_{P}"][:, i]
            lv = np.clip(np.log10(np.maximum(rel[:N_SOBOL], 1e-12)), 1, 3)
            sc = ax.scatter(th[:N_SOBOL, 1], th[:N_SOBOL, 3], c=lv, s=6, cmap="viridis", vmin=1, vmax=3)
            for j, a in enumerate(ARCH):
                ax.scatter(th[N_SOBOL + j, 1], th[N_SOBOL + j, 3], c="k", marker="X", s=45, zorder=5)
                ax.annotate(PSHORT_ARCH[a], (th[N_SOBOL + j, 1], th[N_SOBOL + j, 3]), xytext=(4, 4),
                            textcoords="offset points", fontsize=6.5)
            med = fisher["protocols"][P]["by_snr"]["50"]["median_relCRLB_pct"][pn]
            ax.set_title(f"{P}\nmedian {pn} relCRLB = {med:.0f} %", fontsize=8)
            if r == 1:
                ax.set_xlabel("phi_soma [-]")
            if c == 0:
                ax.set_ylabel(f"kappa_m [-]\n(row: {pn} CRLB)")
    cb = fig.colorbar(sc, ax=axs, ticks=[1, 2, 3], fraction=0.02, pad=0.02)
    cb.ax.set_yticklabels(["10", "100", "1000"])
    cb.set_label("relCRLB % (SNR 50), clipped to [10, 1000]")
    fig.savefig(FIG / "fig2_crlb_landscapes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig3(d):
    dr, rec = d["dr"], d["rec"]
    fig, axs = plt.subplots(3, 4, figsize=(16, 12))
    short = [PSHORT[P] for P in PROTOCOLS]
    pos = np.arange(1, len(PROTOCOLS) + 1)
    for c, a in enumerate(ARCH):
        for r, (pi, pn) in enumerate(((3, "kappa_m"), (1, "phi_soma"))):
            ax = axs[r, c]
            data = [dr[f"{P}__{a}__mean"][:, pi] for P in PROTOCOLS]
            box(ax, data, pos, "C0")
            truth = rec["recovery"]["Clinical80_PGSE"][a][pn]["truth"]
            ax.axhline(truth, color="k", ls="--", lw=1, label=f"truth = {truth:g}")
            ax.set_xticks(pos)
            ax.set_xticklabels(short, rotation=20, ha="right")
            ax.set_ylabel(f"posterior mean {pn} {PARAM_UNITS[pn]}")
            ax.set_title(f"{PSHORT_ARCH[a]}: {pn}", fontsize=9)
            ax.legend(loc="upper right")
        ax = axs[2, c]
        pos2c = pos - 0.18
        pos2t = pos + 0.18
        clean = [K_TO_NE * dr[f"{P}__{a}_kappa0__mean"][:, 3] for P in PROTOCOLS]
        t2 = [K_TO_NE * dr[f"{P}__{a}_kappa0__t2mean"][:, 3] for P in PROTOCOLS]
        bc = box(ax, clean, pos2c, "C0", width=0.32)
        bt_ = box(ax, t2, pos2t, "C3", width=0.32)
        ax.axhline(K_FP_NE, color="r", ls="--", lw=1, label="45 s$^{-1}$ false-positive threshold")
        ax.set_xticks(pos)
        ax.set_xticklabels(short, rotation=20, ha="right")
        ax.set_ylabel("posterior mean k_ne [1/s]")
        ax.set_title(f"{PSHORT_ARCH[a]} (kappa0 truth): specificity", fontsize=9)
        ax.legend([bc["boxes"][0], bt_["boxes"][0], plt.Line2D([], [], color="r", ls="--")],
                  ["clean", "T2-corrupted", "45 s$^{-1}$"], loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_archetype_posteriors_and_specificity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig4(d):
    rec, dr, m, cols = d["rec"], d["dr"], d["m"], d["cols"]
    sig = d["cv"]["sigma_vol"]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.5))

    # (a) T2 relative shift heatmap
    ax = axs[0]
    rows_lab = [f"{PSHORT[P]} | {PSHORT_ARCH[a]}" for P in PROTOCOLS for a in ARCH]
    M = np.full((len(rows_lab), len(PARAMS)), np.nan)
    k = 0
    for P in PROTOCOLS:
        for a in ARCH:
            for j, p in enumerate(PARAMS):
                v = g(rec, "t2_bias", P, a, p, "shift_post_mean")
                M[k, j] = np.nan if v is None else 100.0 * float(v) / PRIOR_SPAN[p]
            k += 1
    vmax = np.nanmax(np.abs(M)) if np.any(np.isfinite(M)) else 1.0
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(PARAMS)))
    ax.set_xticklabels(PARAMS)
    ax.set_yticks(range(len(rows_lab)))
    ax.set_yticklabels(rows_lab, fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("T2-induced shift of post. mean [% of prior range]")
    ax.set_title("(a) compartment-T2 bias, % of prior range")

    # (b) explicit-3D vs boundary-hit twin, per family
    ax = axs[1]
    diff = (m["x3d_S_mean"] - m["twin_S_mean"]) / sig[None, :]          # (16, 152)
    fams = []
    for c in cols:
        if c["family"] != "B0" and c["family"] not in fams:
            fams.append(c["family"])
    fam_arr = np.array([c["family"] for c in cols])
    data = [diff[:, fam_arr == f].mean(axis=1) for f in fams]
    box(ax, data, np.arange(1, len(fams) + 1), "C2", width=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(1, len(fams) + 1))
    ax.set_xticklabels(fams, rotation=20, ha="right")
    ax.set_ylabel("mean over family of (S_x3d - S_twin) / sigma_vol [-]")
    ax.set_title("(b) explicit-3D vs boundary-hit twin (16 entries)")

    # (c) explicit-3D parameter shift relative to realised geometry, per param per protocol
    ax = axs[2]
    th_r = m["x3d_theta_realised"]
    width = 0.2
    for pi, P in enumerate(PROTOCOLS):
        shift = dr[f"{P}__x3d__shift"]
        for j, p in enumerate(PARAMS):
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = 100.0 * shift[:, j] / np.where(th_r[:, j] != 0, th_r[:, j], np.nan)
            vals = rel[np.isfinite(rel)]
            box(ax, [vals], [j + 1 + (pi - 1.5) * width], PCOL[P], width=width * 0.9)
    for pi, P in enumerate(PROTOCOLS):
        ax.plot([], [], color=PCOL[P], label=PSHORT[P], lw=6, alpha=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(1, len(PARAMS) + 1))
    ax.set_xticklabels(PARAMS)
    ax.set_ylabel("explicit-3D shift vs realised parameter [%]")
    ax.set_title("(c) MAP shift from explicit-3D geometry (finite entries)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig4_t2_and_explicit3d_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figS1(d):
    val, cv, fisher, protos = d["val"], d["cv"], d["fisher"], d["protocols"]
    sig = cv["sigma_vol"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    # (a) PCA spectrum
    ax = axs[0, 0]
    n = min(60, len(cv["lam"]))
    idxs = np.arange(1, n + 1)
    ax.semilogy(idxs, np.maximum(cv["lam"][:n], 1e-30), "o-", ms=3, label="lambda (whitened spectrum)")
    ax.semilogy(idxs, np.maximum(cv["nu_ens"][:n], 1e-30), "s-", ms=3, label="nu_ens (ensemble noise)")
    ax.semilogy(idxs, np.maximum(cv["nu_rep"][:n], 1e-30), "^-", ms=3, label="nu_rep (replicate noise)")
    ax.axvline(int(cv["rank"]), color="k", ls="--", label=f"rank = {int(cv['rank'])}")
    ax.set_xlabel("component index")
    ax.set_ylabel("variance [log]")
    ax.set_title("(a) PCA spectrum, first 60 components")
    ax.legend()

    # (b) 5-fold CV error histogram
    ax = axs[0, 1]
    z = (np.abs(cv["S_cv"] - cv["S_mc"])[:, 1:] / sig[None, 1:]).ravel()
    zp = z[z > 0]
    bins = np.logspace(np.log10(zp.min()), np.log10(zp.max()), 80)
    ax.hist(zp, bins=bins, color="C0", alpha=0.8)
    med, p95 = float(np.median(z)), float(np.percentile(z, 95))
    ax.axvline(med, color="k", ls="--", label=f"median = {med:.3g}")
    ax.axvline(p95, color="r", ls=":", label=f"p95 = {p95:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("|S_cv - S_mc| / sigma_vol [-]")
    ax.set_ylabel("count")
    ax.set_title("(b) 5-fold CV surrogate error (columns 1..151)")
    ax.legend()

    # (c) surrogate dS/dkappa vs score estimate
    ax = axs[1, 0]
    jk = (cv["Jk"][:, 1:] / sig[None, 1:]).ravel()
    sc = (cv["score"][:, 1:] / sig[None, 1:]).ravel()
    rng = np.random.default_rng(20261204)
    sel = rng.choice(jk.size, size=min(20000, jk.size), replace=False)
    ax.scatter(jk[sel], sc[sel], s=2, alpha=0.3, color="C0")
    lim = float(np.percentile(np.abs(np.concatenate([jk[sel], sc[sel]])), 99.5))
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1, label="y = x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("surrogate dS/dkappa_m / sigma_vol [-]")
    ax.set_ylabel("score estimate / sigma_vol [-]")
    ax.set_title(f"(c) Jacobian vs score ({sel.size} random points)")
    ax.legend()

    # (d) Clinical80_Optimized volumes per row family
    ax = axs[1, 1]

    def fam_of(tag):
        if tag.startswith("b0"):
            return "b0"
        if tag.startswith("clin"):
            return "PGSE_Clinical80"
        if tag.startswith("LTE"):
            return "LTE"
        if tag.startswith("STE"):
            return "STE"
        if tag.startswith("FEXI_bf0"):
            return "FEXI b_f=0"
        if tag.startswith("FEXI"):
            return "FEXI filtered"
        return "other"

    order = ["b0", "PGSE_Clinical80", "LTE", "STE", "FEXI b_f=0", "FEXI filtered", "other"]
    vols = {k: 0.0 for k in order}
    for r in protos["Clinical80_Optimized"]["rows"]:
        vols[fam_of(r["tag"])] += float(r["volumes"])
    labels = [k for k in order if vols[k] > 0]
    ax.bar(labels, [vols[k] for k in labels], color="C3", alpha=0.75)
    for i, k in enumerate(labels):
        ax.text(i, vols[k], f"{vols[k]:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("volumes [count]")
    ax.set_title(f"(d) Clinical80_Optimized allocation, total = {sum(vols.values()):.0f} volumes")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG / "figS1_surrogate_noise_jacobian.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------
def tables(d):
    fisher, rec, val = d["fisher"], d["rec"], d["val"]
    rows = []
    for P in PROTOCOLS:
        for snr in ("30", "50", "80"):
            b = fisher["protocols"][P]["by_snr"][snr]
            for p in PARAMS:
                rows.append([P, int(snr), p, b["median_relCRLB_pct"][p], b["median_relCRLB_pct_relevant"][p],
                             b["median_relCRLB_pct_heldout"][p]])
    write_csv("crlb_summary.csv", ["protocol", "snr", "param", "median_all", "median_relevant", "median_heldout"], rows)

    rows = []
    for P in PROTOCOLS:
        arch = fisher["protocols"][P]["by_snr"]["50"]["archetypes"]
        for a in ARCH:
            for p in PARAMS:
                rows.append([P, a, p, arch[a][p]])
    write_csv("crlb_archetypes.csv", ["protocol", "archetype", "param", "relCRLB_pct_snr50"], rows)

    rows = []
    for P in PROTOCOLS:
        for a in ARCH:
            ra = rec["recovery"][P][a]
            for p in PARAMS:
                x = ra[p]
                rows.append([P, a, p, x["truth"], x["median_post_mean"], x["bias_post_mean"], x["rmse_post_mean"],
                             x["coverage_90"], x["median_ci90_width"], ra.get("n_eff_median")])
    write_csv("recovery_summary.csv", ["protocol", "archetype", "param", "truth", "median_post_mean", "bias_post_mean",
                                       "rmse_post_mean", "coverage_90", "median_ci90_width", "n_eff_median"], rows)

    rows = []
    for P in PROTOCOLS:
        for a in ARCH:
            for variant, key, rkey in (("clean", "specificity", "post_mean_kappa_ratio"),
                                       ("T2", "specificity_t2", "post_mean_kappa_ratio_t2")):
                s = rec[key][P][a]
                ratio = g(rec, "suppression_vs_clinical_pgse", P, a, rkey)
                rows.append([P, a, variant, s["median_post_mean_kappa"], s["median_post_mean_k_ne_per_s"],
                             s["median_map_kappa"], s["fp_rate_post_median_gt_45"], s["fp_rate_ci_excludes_detect"],
                             s.get("n_eff_median"), ratio])
    write_csv("specificity.csv", ["protocol", "archetype", "variant", "median_post_mean_kappa",
                                  "median_post_mean_k_ne_per_s", "median_map_kappa", "fp_rate_post_median_gt_45",
                                  "fp_rate_ci_excludes_detect", "n_eff_median",
                                  "suppression_ratio_vs_clinical_pgse"], rows)

    rows = []
    for P in PROTOCOLS:
        for a in ARCH:
            for p in PARAMS:
                x = rec["t2_bias"][P][a][p]
                rows.append([P, a, p, x["truth"], x["shift_post_mean"], 100.0 * x["shift_post_mean"] / PRIOR_SPAN[p],
                             x["rel_shift_post_mean_pct"], rec["recovery"][P][a][p]["coverage_90"], x["coverage_90_t2"]])
    write_csv("t2_bias.csv", ["protocol", "archetype", "param", "truth", "shift_post_mean", "shift_pct_of_prior_range",
                              "rel_shift_post_mean_pct", "coverage_90_clean", "coverage_90_t2"], rows)

    rows = []
    for P in PROTOCOLS:
        for p in PARAMS:
            x = rec["explicit3d_bias"][P][p]
            rows.append([P, p, x["median_shift"], x["median_rel_shift_pct"]])
    write_csv("explicit3d_bias.csv", ["protocol", "param", "median_shift", "median_rel_shift_pct"], rows)

    rows = []
    for sec, sub in (("surrogate_cv", val["surrogate_cv"]), ("surrogate_benchmarks", val["surrogate_benchmarks"])):
        for k, v in sub.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                rows.append([f"{sec}.{k}", float(v)])
    rows.append(["explicit3d_vs_bh.overall_max_abs_dS_over_sigma_vol",
                 float(val["explicit3d_vs_bh"]["overall_max_abs_dS_over_sigma_vol"])])
    rows.append(["explicit3d_vs_bh.overall_median_mean_abs_dS_over_sigma_vol",
                 float(val["explicit3d_vs_bh"]["overall_median_mean_abs_dS_over_sigma_vol"])])
    rows.append(["pca_noise.rank", float(val["pca_noise"]["rank"])])
    rows.append(["pca_noise.replicate_over_ensemble_ratio_mean_all",
                 float(val["pca_noise"]["replicate_over_ensemble_ratio_mean_all"])])
    rows.append(["audit.qc_status", val["audit"]["qc_status"]])
    write_csv("surrogate_validation.csv", ["metric", "value"], rows)
    print(f"[tables] wrote {len(list(TAB.glob('*.csv')))} CSV files to {TAB}")


# ----------------------------------------------------------------------------------------------
# criteria and verified metrics
# ----------------------------------------------------------------------------------------------
def criteria(fisher, rec):
    f50 = {P: fisher["protocols"][P]["by_snr"]["50"]["median_relCRLB_pct"] for P in PROTOCOLS}

    def cval(P):
        return max(f50[P]["kappa_m"], f50[P]["phi_soma"])

    P1 = ("Clinical80_LTE_STE_FEXI", "Clinical80_Optimized")
    ref = cval("Clinical80_PGSE")
    ref_fails = bool(ref >= 60)
    v1 = {P: cval(P) for P in P1}
    pass1 = {P: bool(v1[P] <= 30) for P in P1}
    c1 = dict(rule="max(median relCRLB % kappa_m, phi_soma) at SNR 50 <= 30 (pass); reference Clinical80_PGSE >= 60 (fails)",
              value_by_protocol=v1, pass_by_protocol=pass1, ref=ref, ref_fails=ref_fails,
              pass_by_protocol_incl_ref=({P: bool(ref_fails and pass1[P]) for P in P1}),
              **{"pass": bool(ref_fails and any(pass1.values()))})

    supp = rec["suppression_vs_clinical_pgse"]
    rc = {P: float(np.median([supp[P][a]["post_mean_kappa_ratio"] for a in ARCH])) for P in P1}
    rt = {P: float(np.median([supp[P][a]["post_mean_kappa_ratio_t2"] for a in ARCH])) for P in P1}
    pass2 = {P: bool(rc[P] >= 3 and rt[P] >= 3) for P in P1}
    c2 = dict(rule="median over 4 archetypes of suppression ratio vs Clinical80_PGSE >= 3, clean and T2",
              ratio_clean_by_protocol=rc, ratio_t2_by_protocol=rt, pass_by_protocol=pass2,
              **{"pass": bool(any(pass2.values()))})

    both = [P for P in P1 if pass1[P] and ref_fails and pass2[P]]
    if both:
        overall = "GO"
    elif c1["pass"] or c2["pass"]:
        overall = "CONDITIONAL"
    else:
        overall = "NO-GO"
    return dict(C1=c1, C2=c2, overall=overall,
                overall_rule="GO if one protocol passes C1 (with the reference failing) and C2; "
                             "CONDITIONAL if C1.pass or C2.pass only; else NO-GO",
                protocols_passing_both=both)


def build_metrics(d):
    val, rec, fisher, m = d["val"], d["rec"], d["fisher"], d["m"]
    crit = criteria(fisher, rec)
    data = dict(n_points=int(m["theta"].shape[0]), n_sobol_points=N_SOBOL,
                n_columns=len(d["labels"]), n_volumes_per_protocol=fisher["noise_model"]["total_volumes"],
                encoding_sha256=str(m["encoding_sha256"]), noise_model=fisher["noise_model"],
                design_d_family_volumes=fisher["design_d"]["family_volumes"],
                recovery_settings=rec["settings"])
    surrogate = dict(cv=val["surrogate_cv"], benchmarks={k: v for k, v in val["surrogate_benchmarks"].items()
                                                          if k != "per_label"},
                     pca_rank=val["pca_noise"]["rank"],
                     replicate_over_ensemble_ratio_mean_all=val["pca_noise"]["replicate_over_ensemble_ratio_mean_all"],
                     qc_status=val["audit"]["qc_status"],
                     pca={k: v for k, v in val["pca_noise"].items() if "first_60" not in k},
                     jacobian=dict(own_fd=val["jacobian"]["surrogate_vs_own_fd"],
                                   vs_score={k: v for k, v in val["jacobian"]["surrogate_vs_score"].items()
                                             if k != "per_family"},
                                   crn_stencil={k: v for k, v in val["jacobian"]["crn_stencil"].items()
                                                if k != "per_point"}),
                     audit={k: val["audit"][k] for k in ("equilibrium_binomial", "mc_se", "replicate_qc",
                                                         "reference_match", "runtime_gpu_hours")})
    explicit3d = dict(bias=rec["explicit3d_bias"], vs_boundary_hit_twin=val["explicit3d_vs_bh"]["summary"],
                      overall_max_abs_dS_over_sigma_vol=val["explicit3d_vs_bh"]["overall_max_abs_dS_over_sigma_vol"],
                      note="median_rel_shift_pct is null where a realised parameter is exactly 0 (undefined entry)")
    crlb = {P: {k: v for k, v in fisher["protocols"][P].items() if k != "rows"} for P in PROTOCOLS}
    recovery = dict(by_protocol=rec["recovery"])
    specificity = dict(clean=rec["specificity"], T2=rec["specificity_t2"],
                       suppression_vs_clinical_pgse=rec["suppression_vs_clinical_pgse"])
    t2 = dict(bias=rec["t2_bias"])
    return dict(data=data, surrogate=surrogate, explicit3d=explicit3d, crlb=crlb, recovery=recovery,
                specificity=specificity, t2=t2, criteria=crit)


# ----------------------------------------------------------------------------------------------
# decision report from template
# ----------------------------------------------------------------------------------------------
def md_table_from_csv(name, snr50_only=False):
    if name == "crlb_summary_all":
        name, snr50_only = "crlb_summary", False
    elif name == "crlb_summary":
        snr50_only = True
    path = TAB / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"table CSV missing: {path}")
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    if snr50_only:
        body = [r for r in body if r[header.index("snr")] == "50"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in body:
        lines.append("| " + " | ".join(fmt3(c) if c != "" else "" for c in r) + " |")
    return "\n".join(lines)


def metric_value(metrics, path):
    cur = metrics
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"metric path not found: {path}")
        cur = cur[k]
    return cur


def render_template(text, metrics):
    unknown = []

    def repl(mo):
        kind, body = mo.group(1), mo.group(2)
        if kind == "TABLE":
            try:
                return md_table_from_csv(body.strip())
            except FileNotFoundError:
                unknown.append(f"{{{{TABLE:{body}}}}}")
                return mo.group(0)
        path, _, spec = body.partition(":")
        try:
            v = metric_value(metrics, path.strip())
        except KeyError:
            unknown.append(mo.group(0))
            return mo.group(0)
        if v is None:
            return "n/a"
        return format(v, spec) if spec else str(v)

    out = re.sub(r"\{\{(TABLE|M):([^}]+)\}\}", repl, text)
    if unknown or "{{" in out:
        raise ValueError(f"unknown or unresolved placeholders: {unknown or out[out.find('{{'):][:80]}")
    return out


def write_report(metrics):
    if not TEMPLATE.exists():
        print(f"[report] {TEMPLATE} not found; skipping PILOT_DECISION_REPORT.md (lead writes the template later)")
        return False
    text = TEMPLATE.read_text(encoding="utf-8")
    REPORT.write_text(render_template(text, metrics), encoding="utf-8")
    print(f"[report] wrote {REPORT}")
    return True


# ----------------------------------------------------------------------------------------------
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    d = load_inputs()

    # sanity: the four archetype points match the recovery truths
    for a in ARCH:
        truth = np.array([d["rec"]["recovery"]["Clinical80_PGSE"][a][p]["truth"] for p in PARAMS])
        assert np.allclose(d["m"]["theta"][POINT[a]], truth), f"point {POINT[a]} != {a} truth"
        assert np.allclose(d["m"]["theta"][POINT_K0[a]][[0, 1, 2, 4]], truth[[0, 1, 2, 4]]), a

    fig1(d)
    fig2(d)
    fig3(d)
    fig4(d)
    figS1(d)
    print(f"[figures] wrote 5 PNG files to {FIG}")
    tables(d)

    metrics = build_metrics(d)
    with open(METRICS, "w") as f:
        json.dump(jsonable(metrics), f, indent=2, allow_nan=False)
    c = metrics["criteria"]
    print(f"[criteria] C1 ref={c['C1']['ref']:.1f} values={ {k: round(v, 1) for k, v in c['C1']['value_by_protocol'].items()} } "
          f"pass={c['C1']['pass']}")
    print(f"[criteria] C2 clean={ {k: round(v, 2) for k, v in c['C2']['ratio_clean_by_protocol'].items()} } "
          f"t2={ {k: round(v, 2) for k, v in c['C2']['ratio_t2_by_protocol'].items()} } pass={c['C2']['pass']}")
    print(f"[criteria] overall = {c['overall']}")
    print(f"[metrics] wrote {METRICS}")
    write_report(json.loads(METRICS.read_text()))


if __name__ == "__main__":
    main()
