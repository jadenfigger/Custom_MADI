"""Extended box/strip figures: MADI arms + MADI II + three other exchange models (part-real, n = 14).

Extends pi_update/figure_1..4 (made by ../scripts/fig_boxstrip_refs.py) with the region-mean model fits from
../sphere_exchange_comparison/outputs/regional_fits.csv (14 part-real ses-01 sessions, the same 9 shells and S/S0
normalisation as MADI A8):

  Sphere + exchange (variant "sx"): analytic Kaerger sphere + extracellular exchange, MADI's parameter definitions.
      k_io = 1/tau_in, V = pi d^3 / 6, v_i = v_in, rho = v_in / V.
  NEXI / SMEX (variant "smex"): sticks <-> extra-neurite exchange.
      rate = (1 - f) / t_ex (neurite efflux); "v_i" panel shows f (neurite signal fraction). No V or rho.
  SANDIX (variant "sandix"): impermeable soma + SMEX.
      rate = (1 - f) / t_ex; "v_i" panel shows the non-extracellular signal fraction f_s + (1 - f_s) f;
      V panel shows the soma volume 4/3 pi r_s^3; rho panel shows the apparent soma density f_s / V_s.

Not every model has an analogue of every MADI parameter; the analogues above differ in meaning (e.g. NEXI f is a
neurite signal fraction, SANDIX V is a soma, not a cell) and are labelled as such.

Sessions whose fit sits at a parameter bound are drawn as limits, not values:
  NEXI   t_ex at the 150 ms upper bound            -> rate is an upper limit  (down triangle)
  SANDIX t_ex at the 1 ms lower bound               -> rate is a lower limit   (up triangle)
  SANDIX r_s at the 1 um lower bound                -> soma V upper limit, soma density lower limit
  SANDIX r_s at the 12 um upper bound               -> soma V lower limit, soma density upper limit
A box (over the in-range values only) is drawn only when fewer than half of the 14 sessions are at a bound.

Writes pi_update/figure_{1,2,3,4}_models.png (k_io, v_i, V, rho; same order as figure_1..4).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_model_boxstrips.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
ARM_TICK = {"A1_D19": "Δ19", "A2_D49": "Δ49", "A3_mixA": "Mix A", "A4_mixB": "Mix B", "A8_all": "All 9"}
MODELS = ["sx", "smex", "sandix"]
MODEL_TICK = {"sx": "Sphere+exch.", "smex": "NEXI", "sandix": "SANDIX"}
MODEL_COLOR = {"sx": "#009E73", "smex": "#CC79A7", "sandix": "#7A3D8F"}

# Springer MADI II Table 2 (rho in 10^6 cells/uL); v_i derived as rho * V; caudate rho / v_i omitted (inconsistent row)
SPRINGER = {
    "cortical_GM": dict(kio=6.6, rho=0.11, V=6.0),
    "cerebral_WM": dict(kio=22.0, rho=0.69, V=0.91),
    "thalamus": dict(kio=22.0, rho=0.62, V=1.2),
    "putamen": dict(kio=17.0, rho=0.29, V=2.6),
    "caudate": dict(kio=40.0, V=0.72),
}
for v in SPRINGER.values():
    if "rho" in v:
        v["vi"] = v["rho"] * v["V"]

# key: (out index, axis label, MADI column, log axis, y-limits, y ticks)
PARAMS = {
    "kio": (1, r"$k_{io}$ or exchange rate (s$^{-1}$)", "med_kio", True, (1.0, 700), [1, 2, 5, 10, 20, 50, 100, 200, 500]),
    "vi": (2, r"$v_i$ or intracellular fraction", "med_vi", False, (0.0, 1.0), [0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    "V": (3, r"$V$ (pL)", "med_V", True, (0.003, 12), [0.01, 0.03, 0.1, 0.3, 1, 3, 10]),
    "rho": (4, r"$\rho$ (10$^6$ cells/µL)", "med_rho", True, (0.01, 40), [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]),
}

INK, MUTED = "#222222", "#6b6b6b"


def model_values() -> pd.DataFrame:
    """Per-session model analogues of k_io, v_i, V, rho with a limit flag per value (0 value, -1 upper, +1 lower)."""
    d = pd.read_csv(C.COHORT_DIR / "sphere_exchange_comparison/outputs/regional_fits.csv")
    d = d[(d.ses == "ses-01") & d.variant.isin(MODELS)].copy()
    ab = d.at_bound.fillna("")
    rows = []
    for _, r in d.iterrows():
        bnd = ab.loc[_]
        rec = dict(sub=r["sub"], region=r.region, model=r.variant)
        if r.variant == "sx":
            rec.update(kio=r.kio, vi=r.vin, V=r.V_pL, rho=r.vin / r.V_pL, lim_kio=0, lim_vi=0, lim_V=0, lim_rho=0)
        elif r.variant == "smex":
            rec.update(kio=r.rie, vi=r.f, V=np.nan, rho=np.nan,
                       lim_kio=-1 if bool(r.tex_at_upper) else 0, lim_vi=0, lim_V=0, lim_rho=0)
        else:  # sandix
            v_soma = 4.0 / 3.0 * np.pi * r.rs ** 3 / 1000.0  # um^3 = fL -> pL
            rs_lo, rs_hi = "rs:lo" in bnd, "rs:hi" in bnd
            rec.update(kio=r.rie, vi=r.fs + (1.0 - r.fs) * r.f, V=v_soma, rho=r.fs / v_soma,
                       lim_kio=+1 if "tex:lo" in bnd else (-1 if "tex:hi" in bnd else 0), lim_vi=0,
                       lim_V=-1 if rs_lo else (+1 if rs_hi else 0),
                       lim_rho=+1 if rs_lo else (-1 if rs_hi else 0))
        rows.append(rec)
    return pd.DataFrame(rows)


def draw_group(ax, x, y, lim, color, rng, box_ok=True):
    """Box + strip; limit values as triangles (down = upper limit, up = lower limit), open markers."""
    y, lim = np.asarray(y, float), np.asarray(lim, int)
    ok = np.isfinite(y)
    y, lim = y[ok], lim[ok]
    if y.size == 0:
        return
    frac_lim = np.mean(lim != 0)
    if box_ok and frac_lim < 0.5:  # box over the in-range values only
        ax.boxplot(y[lim == 0], positions=[x], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.18, edgecolor=color, lw=1),
                   medianprops=dict(color=color, lw=2), whiskerprops=dict(color=color, lw=1),
                   capprops=dict(color=color, lw=1))
    jit = x + rng.uniform(-0.12, 0.12, y.size)
    val = lim == 0
    ax.scatter(jit[val], y[val], s=12, color=color, edgecolor="white", lw=0.4, zorder=3)
    for code, marker in ((-1, "v"), (+1, "^")):
        m = lim == code
        if m.any():
            ax.scatter(jit[m], y[m], s=22, marker=marker, facecolor="white", edgecolor=color, lw=1.1, zorder=3)


def main():
    L = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    L = L[(L.part == "real") & (L.ses == "ses-01") & (L.method == "bayes") & L.arm.isin(ARMS)]
    M = model_values()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

    for key, (idx, ylab, col, logy, ylim, yticks) in PARAMS.items():
        rng = np.random.default_rng(1)
        models = [m for m in MODELS if M.loc[M.model == m, key].notna().any()]
        x_sp = len(ARMS) + 0.4
        x_mod = [x_sp + 1.4 + j for j in range(len(models))]
        ticks = list(range(len(ARMS))) + [x_sp] + x_mod
        labels = [ARM_TICK[a] for a in ARMS] + ["MADI II"] + [MODEL_TICK[m] for m in models]
        fig, axs = plt.subplots(3, 3, figsize=(10.8, 7.9), sharex=True, sharey=True)
        for ax, region in zip(axs.ravel(), C.REGION_NAMES):
            dr = L[L.region == region]
            for i, arm in enumerate(ARMS):
                draw_group(ax, i, dr.loc[dr.arm == arm, col], np.zeros((dr.arm == arm).sum()), C.ARM_COLOR[arm], rng)
            sp = SPRINGER.get(region, {}).get(key)
            if sp is not None:
                ax.scatter(x_sp, sp, s=55, marker="D", color=INK, edgecolor="white", lw=0.8, zorder=4)
            mr = M[M.region == region]
            for x, m in zip(x_mod, models):
                g = mr[mr.model == m]
                draw_group(ax, x, g[key], g[f"lim_{key}"], MODEL_COLOR[m], rng)
            for xv in (len(ARMS) - 0.3, x_sp + 0.7):
                ax.axvline(xv, color="#d9d9d9", lw=0.8, zorder=0)
            ax.set_title(C.REGION_PRETTY[region], fontsize=9.5, pad=4)
            ax.grid(axis="y", color="#ececec", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(length=2)
        for ax in axs[-1]:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, ticks[-1] + 0.6)
        if logy:
            ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{t:g}" for t in yticks])
        for ax in axs[:, 0]:
            ax.set_ylabel(ylab)

        keys = [Line2D([], [], marker="D", ls="", color=INK, mec="white", ms=7, label="MADI II (Springer 2023)")]
        for m in models:
            keys.append(Line2D([], [], marker="o", ls="", color=MODEL_COLOR[m], mec="white", ms=6,
                               label={"sx": "Sphere + exchange", "smex": "NEXI", "sandix": "SANDIX"}[m]))
        keys += [Line2D([], [], marker="v", ls="", mfc="white", mec=MUTED, mew=1.1, ms=6, label="upper limit (at fit bound)"),
                 Line2D([], [], marker="^", ls="", mfc="white", mec=MUTED, mew=1.1, ms=6, label="lower limit (at fit bound)")]
        fig.legend(handles=keys, loc="lower center", ncol=len(keys), frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 0.0), labelcolor=MUTED, handletextpad=0.3, columnspacing=1.2)
        notes = {
            "kio": "MADI and sphere + exchange: k_io = 1/τ_in.  NEXI and SANDIX: neurite efflux rate (1−f)/t_ex.",
            "vi": "Sphere + exchange: v_in.  NEXI: neurite signal fraction f.  SANDIX: non-extracellular signal fraction f_s + f_n.",
            "V": "Sphere + exchange: cell volume πd³/6.  SANDIX: soma volume (4/3)πr_s³.  NEXI has no volume.",
            "rho": "Sphere + exchange: v_in / V.  SANDIX: apparent soma density f_s / V_s.  NEXI has no density.",
        }
        fig.text(0.5, 0.032, notes[key] + "  Region-mean fits, 14 part-real subjects (ses-01).",
                 ha="center", fontsize=7.5, color=MUTED)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        out = HERE / f"figure_{idx}_models.png"
        fig.savefig(out, dpi=220, facecolor="white")
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
