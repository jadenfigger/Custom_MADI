"""Lab meeting 2026-12-11 figures. Reads saved tables/signals only (no new Monte Carlo).
Run from the Custom_MADI root:  PYTHONUTF8=1 python -B analysis/lab_meeting_2026-12-11/make_figures.py
Style follows analysis/independent_review_2026_12_06/connected_results/length_series.png."""
from pathlib import Path
import os, sys, shutil, json
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
CD, C2, K, GREY = "#176895", "#bf572a", "black", "#8a8a8a"
HUM = "#d9d9d9"
mpl.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white"})
NUM = {}  # numbers quoted in chat, saved to numbers.json


def save(fig, name, note=None):
    if note:
        fig.text(0.07, 0.015, note, fontsize=9, color="#333333")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", name)


def legend_top(fig, ax, ncol=4, y=1.0):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=10.5)


# ------------------------------------------------------------------ human reference values
# CDMD cortex nine-shell (A8) medians over 14 first scans; C2 cortex from the two-subject window test.
cohort = pd.read_csv(A / "cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv")
a8 = cohort[(cohort.arm == "A8_all") & (cohort.region == "cortical_GM")]
hum_cd = dict(V=a8.mean_V.median(), k=a8.mean_kio.median())
hb = pd.read_csv(A / "post_abstract_strategy/neuropil_phantom_validation/tables/human_b2_comparison.csv")
hb = hb[hb["mode"] == "a_fixed"]
hum_c2 = dict(V=hb.postV_C2.median(), k=hb.postkio_C2.median(), Vratio=(hb.postV_ratio.min(), hb.postV_ratio.max()))
NUM["human_CDMD_A8_cortex_median"] = hum_cd
NUM["human_C2_cortex_median(window test)"] = dict(V=hum_c2["V"], k=hum_c2["k"], Vratio=hum_c2["Vratio"])


# ================================================================== 0. cortex posteriors, clean (CDMD real-valued sub-002 vs C2 preprocessed sub-01)
pc = pd.read_csv(A / "post_abstract_strategy/prior_free_figures/prior_free_curves.csv")
pc = pc[(pc.figure == "fig1_cortex") & (pc.curve == "equal_weight_density")]
fig, ax = plt.subplots(2, 3, figsize=(11, 5.6))
fig.subplots_adjust(wspace=0.25, hspace=0.55, left=0.1, right=0.98, bottom=0.1, top=0.86)
for i, (prot, rl) in enumerate([("short", "Short Δ only"), ("all9", "Both Δ (9 shells)")]):
    for j, (par, tl) in enumerate([("kio", "Efflux rate (s⁻¹)"), ("rho", "Density (million cells/µL)"), ("V", "Volume (pL)")]):
        x = ax[i, j]
        for ds, c in (("CDMD", CD), ("C2", C2)):
            d = pc[(pc.dataset == ds) & (pc.protocol == prot) & (pc.parameter == par)]
            y = d.y.values / d.y.max()
            x.fill_between(d.x, y, color=c, alpha=0.18, lw=0, step=None)
            x.plot(d.x, y, color=c, lw=1.7, label=f"{ds} timing")
        if par != "kio":
            x.set_xscale("log"); x.set_xticks([0.1, 1, 10], ["0.1", "1", "10"]); x.minorticks_off()
        x.set_xlim(*{"kio": (0, 130), "rho": (0.1, 10), "V": (0.05, 10)}[par])
        x.set_yticks([]); x.spines["left"].set_visible(False); x.set_ylim(0, 1.08)
        if i == 0: x.set_title(tl, fontsize=12, pad=8)
        if j == 0: x.set_ylabel(rl, fontsize=11.5)
legend_top(fig, ax[0, 0], ncol=2)
save(fig, "02_cortex_posteriors_cdmd_vs_c2", "Cortex, one subject per scanner. CDMD real-valued, C2 preprocessed magnitude. Equal-weight posterior density.")

# ================================================================== 1. impermeable sticks -> MADI
pf = pd.read_csv(A / "post_abstract_strategy/alternative_substrate_comparison/tables/primary_fits.csv")
pf = pf[pf.amp_mode == "a_fixed"]
st = pf[pf.tex == 1e6]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7))
fig.subplots_adjust(wspace=0.38, left=0.09, right=0.98, bottom=0.2, top=0.8)
fs = np.array(sorted(st.f.unique()))
for j, (col, hk, title) in enumerate([("post_V_mean", "V", "Fitted cell volume (pL)"),
                                      ("post_kio_mean", "k", "Fitted efflux rate (s⁻¹)")]):
    x = ax[j]
    for pr, c, m, off, hum in [("CDMD", CD, "o", -0.008, hum_cd), ("C2", C2, "s", 0.008, hum_c2)]:
        d = st[st.protocol == pr]
        med = d.groupby("f")[col].median().reindex(fs)
        x.scatter(d.f + off, d[col], s=14, color=c, alpha=0.35, lw=0)
        x.plot(fs + off, med, m + "-", color=c, ms=5.5, lw=1.8, label=f"{pr} timing")
        x.axhline(hum[hk], color=c, lw=1.2, ls=":", alpha=0.9)
    if j == 1:
        x.axhline(0, color=K, ls="--", lw=1.6, label="True membrane exchange")
        x.set_ylim(-4, 105)
    else:
        x.set_ylim(0, 0.9)
    x.set_xticks(fs, [f"{v:.1f}" for v in fs])
    x.set_xlabel("Stick (neurite) water fraction")
    x.set_title(title, fontsize=12, pad=8)
x0 = ax[0]
x0.plot([], [], ls=":", color=GREY, label="Human cortex fit")
h1, l1 = ax[1].get_legend_handles_labels(); h0, l0 = x0.get_legend_handles_labels()
fig.legend(h1[:2] + [h1[2]] + [h0[-1]], l1[:2] + [l1[2]] + [l0[-1]], loc="upper center", ncol=4,
           bbox_to_anchor=(0.53, 1.0), fontsize=10)
save(fig, "03_sticks_to_madi", "Sticks + free water, no exchange, no cell bodies. Lines: median over stick/extra-neurite diffusivities (dots).")
NUM["sticks_noexchange"] = {f"{a}|{b}": v for (a, b), v in st.groupby(["protocol"])[["post_V_mean", "post_kio_mean"]].agg(["min", "median", "max"]).round(3).to_dict().items()}

# ================================================================== 2. sticks with exchange: fitted vs true
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7))
fig.subplots_adjust(wspace=0.38, left=0.09, right=0.98, bottom=0.2, top=0.8)
texs = [1e6, 70.0, 30.0, 10.0]
xl = ["none", "70", "30", "10"]
x = ax[0]
for pr, c, m, off in [("CDMD", CD, "o", -0.12), ("C2", C2, "s", 0.12)]:
    d = pf[pf.protocol == pr]
    med = [d[d.tex == t].post_kio_mean.median() for t in texs]
    for i, t in enumerate(texs):
        x.scatter(np.full((d.tex == t).sum(), i + off), d[d.tex == t].post_kio_mean, s=12, color=c, alpha=0.3, lw=0)
    x.plot(np.arange(4) + off, med, m + "-", color=c, ms=5.5, lw=1.8, label=f"{pr} timing")
tr = [pf[pf.tex == t].r_ie_s.median() for t in texs]
x.plot(np.arange(4), tr, "k--", lw=1.6, label="True outward rate")
x.set_xticks(range(4), xl); x.set_xlabel("True exchange time (ms)")
x.set_title("Efflux rate (s⁻¹)", fontsize=12, pad=8)
x = ax[1]
pp = pd.read_csv(A / "post_abstract_strategy/alternative_substrate_comparison/tables/primary_pairs.csv")
pp = pp[pp.amp_mode == "a_fixed"]
x.axhspan(*hum_c2["Vratio"], color=HUM, lw=0, label="Human cortex")
x.axhline(1, color=K, ls=":", lw=1.6, label="No shift")
for i, t in enumerate(texs):
    v = pp[pp.tex == t].postV_ratio
    x.scatter(np.full(len(v), i) + np.linspace(-.15, .15, len(v)), v, s=14, color="#555555", alpha=0.6, lw=0)
    x.plot([i - .22, i + .22], [v.median()] * 2, color=K, lw=2)
x.set_xticks(range(4), xl); x.set_xlabel("True exchange time (ms)"); x.set_ylim(0, 1.6)
x.set_title("Fitted volume, C2 ÷ CDMD", fontsize=12, pad=8)
h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0), fontsize=9.5)
save(fig, "04_sticks_exchange_and_window", "Same stick tissues on both scanners' timings; the tissue never changes, only the gradient timing.")
NUM["sticks_postV_ratio_by_tex"] = {str(t): float(pp[pp.tex == t].postV_ratio.median()) for t in texs}
NUM["sticks_postkio_by_tex"] = {f"{pr}_{t}": float(pf[(pf.protocol == pr) & (pf.tex == t)].post_kio_mean.median()) for pr in ("CDMD", "C2") for t in texs}

# ================================================================== 3. neuropil phantoms: soma fraction sweep
sp = pd.read_csv(A / "post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv")
sp = sp[sp["mode"] == "a_fixed"].copy()
bins = np.linspace(0, 1, 11); mid = (bins[:-1] + bins[1:]) / 2
sp["bin"] = pd.cut(sp.phi_soma, bins, labels=mid)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7))
fig.subplots_adjust(wspace=0.38, left=0.09, right=0.98, bottom=0.2, top=0.8)
x = ax[0]
x.axhspan(*hum_c2["Vratio"], color=HUM, lw=0, label="Human cortex")
x.scatter(sp.phi_soma, sp.post_V_ratio, s=5, color="#555555", alpha=0.18, lw=0)
g = sp.groupby("bin", observed=True).post_V_ratio
x.plot(mid, g.median().values, "o-", color=K, ms=4.5, lw=1.8, label="Median")
x.fill_between(mid, g.quantile(.25).values, g.quantile(.75).values, color=K, alpha=0.12, lw=0)
x.axhline(1, color=K, ls="--", lw=1.2)
x.set_ylim(0, 1.8); x.set_xlabel("Soma share of intracellular water")
x.set_title("Fitted volume, C2 ÷ CDMD", fontsize=12, pad=8)
x = ax[1]
lo = sp[sp.kappa_m_um_ms <= 0.005]
for pr, c, m, col in [("CDMD", CD, "o", "post_kio_CDMD"), ("C2", C2, "s", "post_kio_C2")]:
    g = lo.groupby("bin", observed=True)[col]
    x.scatter(lo.phi_soma, lo[col], s=8, color=c, alpha=0.25, lw=0)
    x.plot(g.median().index.astype(float), g.median().values, m + "-", color=c, ms=5, lw=1.8, label=f"{pr} timing")
x.axhline(0, color=K, ls="--", lw=1.6, label="True exchange ≈ 0")
x.set_xlabel("Soma share of intracellular water"); x.set_ylim(-3, 70)
x.set_title("Fitted efflux, near-impermeable (s⁻¹)", fontsize=12, pad=8)
h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0), fontsize=10)
save(fig, "05_soma_fraction_sweep", "1,024 simulated soma + neurite + extracellular tissues. Right: membrane permeability ≤ 0.005 µm/ms.")
NUM["neuropil_postVratio_median_by_phisoma_bin"] = {f"{k:.2f}": v for k, v in sp.groupby("bin", observed=True).post_V_ratio.median().round(3).items()}
NUM["neuropil_lowkappa_n"] = int(len(lo))

# ================================================================== 4. connected cells: MADI parameters vs truth
sys.path.insert(0, str(A / "connected_cell_validation/stage2"))
sys.path.insert(0, str(A / "connected_cell_validation"))
rs = pd.read_csv(A / "independent_review_2026_12_06/connected_results/rescore.csv")
rs["L"] = rs.cell.str.extract(r"rad_thick_l(\d+)$")[0].astype(float)
ls_ = rs.dropna(subset=["L"]).sort_values(["timing", "L"])
Ls = np.array(sorted(ls_.L.unique()))
fig, ax = plt.subplots(1, 4, figsize=(14.2, 3.7))
fig.subplots_adjust(wspace=0.42, left=0.05, right=0.99, bottom=0.2, top=0.8)
a0 = ls_[ls_.timing == "CDMD"]
truth = [a0.V_total_pl.values, 0.8 / a0.V_total_pl.values, np.zeros(len(a0)), np.full(len(a0), 0.8)]
specs = [("V_mean", "Volume (pL)"), ("rho_mean_million_per_ul", "Density (million cells/µL)"),
         ("k_mean", "Efflux rate (s⁻¹)"), ("vi_mean", "Intracellular fraction")]
for j, (col, title) in enumerate(specs):
    x = ax[j]
    x.plot(Ls, truth[j], "k--", lw=1.8, label="Simulated truth")
    for pr, c, m in [("CDMD", CD, "o"), ("C2", C2, "s")]:
        d = ls_[ls_.timing == pr]
        x.plot(d.L, d[col], m + "-", color=c, ms=4.5, lw=1.6, label=f"{pr} timing")
    x.set_xscale("log", base=2); x.set_xticks(Ls, [f"{int(v)}" for v in Ls]); x.minorticks_off()
    x.set_xlabel("Process length (µm)"); x.set_title(title, fontsize=12, pad=8)
ax[3].set_ylim(0.4, 1.0); ax[0].set_ylim(0, 4.2)
legend_top(fig, ax[0], ncol=3)
save(fig, "06_process_length_madi", "Soma (r = 6 µm) + six impermeable processes, 80% intracellular. MADI posterior means.")

# ================================================================== 5. connected cells: neuropil-model fit vs truth
import fitlib as F
SIG9 = F.shell_sigma()
nb = np.load(A / "neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_2p19.npz")
TH = nb["theta"].astype(float)
SB = {"CDMD": nb["S_cdmd"].astype(np.float32), "C2": nb["S_c2"].astype(np.float32)}
fitdir = A / "connected_cell_validation/stage2/out/fits"
rows = []
cells = ["sph_match", "rad_thick_l10", "rad_thick_l20", "rad_thick_l40", "rad_thick_l80", "rad_thick_l160",
         "rad_thin", "branched", "small_soma", "cap_thick_l40", "cap_thin"]
for cell in cells:
    for pr in ("CDMD", "C2"):
        y = np.load(fitdir / f"vox_{cell}_D3__{pr}__{pr}__primary.npz")["signal"][0].astype(np.float32)
        Lq = (((SB[pr] - y[None]) / SIG9.astype(np.float32)) ** 2).sum(1).astype(float)
        w = np.exp(-0.5 * (Lq - Lq.min())); w /= w.sum()
        mean = w @ TH
        q = []
        for p in range(5):
            o = np.argsort(TH[:, p]); c = np.cumsum(w[o])
            q.append((TH[o[np.searchsorted(c, .025)], p], TH[o[np.searchsorted(c, .975)], p]))
        rows.append(dict(cell=cell, timing=pr, chi2_min=Lq.min(), **{f"np_{n}": mean[i] for i, n in enumerate(["vi", "phi", "Rs", "kappa", "Di"])},
                         **{f"np_{n}_lo": q[i][0] for i, n in enumerate(["vi", "phi", "Rs", "kappa", "Di"])},
                         **{f"np_{n}_hi": q[i][1] for i, n in enumerate(["vi", "phi", "Rs", "kappa", "Di"])}))
npf = pd.DataFrame(rows)
cel = pd.read_csv(A / "connected_cell_validation/stage2/out/tables/cells_primary_D3_CDMD.csv").set_index("morph")
npf["phi_true"] = npf.cell.map(lambda c: cel.loc[c, "V_soma_pL"] / cel.loc[c, "V_cell_pL"])
npf["Rs_true"] = npf.cell.map(lambda c: (3 * cel.loc[c, "V_soma_pL"] * 1e3 / (4 * np.pi)) ** (1 / 3))
npf.to_csv(HERE / "connected_cells_neuropil_fit.csv", index=False)
nl = npf[npf.cell.str.startswith("rad_thick_l")].copy()
nl["L"] = nl.cell.str.extract(r"l(\d+)$")[0].astype(float)
nl = nl.sort_values(["timing", "L"])
fig, ax = plt.subplots(1, 4, figsize=(14.2, 3.7))
fig.subplots_adjust(wspace=0.42, left=0.05, right=0.99, bottom=0.2, top=0.8)
t0 = nl[nl.timing == "CDMD"]
specs = [("phi", t0.phi_true.values, "Soma water fraction", (0, 1)), ("Rs", t0.Rs_true.values, "Soma radius (µm)", (0, 10)),
         ("kappa", np.zeros(len(t0)), "Membrane permeability (µm/ms)", (-0.002, 0.03)),
         ("vi", np.full(len(t0), 0.8), "Intracellular fraction", (0.4, 1.0))]
for j, (p, tv, title, yl) in enumerate(specs):
    x = ax[j]
    x.plot(Ls, tv, "k--", lw=1.8, label="Simulated truth")
    for pr, c, m, off in [("CDMD", CD, "o", 0.96), ("C2", C2, "s", 1.04)]:
        d = nl[nl.timing == pr]
        x.errorbar(d.L * off, d[f"np_{p}"], yerr=[d[f"np_{p}"] - d[f"np_{p}_lo"], d[f"np_{p}_hi"] - d[f"np_{p}"]],
                   fmt=m + "-", color=c, ms=4.5, lw=1.6, elinewidth=0.9, capsize=0, label=f"{pr} timing")
    x.set_xscale("log", base=2); x.set_xticks(Ls, [f"{int(v)}" for v in Ls]); x.minorticks_off()
    x.set_ylim(*yl); x.set_xlabel("Process length (µm)"); x.set_title(title, fontsize=12, pad=8)
legend_top(fig, ax[0], ncol=3)
save(fig, "07_process_length_neuropil", "Same simulated cells fitted with the soma + neurite (neuropil) bank. Posterior means, 95% intervals.")
NUM["neuropil_fit_connected"] = npf[["cell", "timing", "np_phi", "phi_true", "np_Rs", "Rs_true", "np_kappa", "np_Di", "np_vi", "chi2_min"]].round(3).to_dict("records")

# ================================================================== 6. same true volume, different shapes
order = [("sph_match", "Sphere"), ("rad_thick_l40", "Soma + 6 thick"), ("rad_thin", "Soma + 6 thin"),
         ("branched", "Branched"), ("small_soma", "Small soma"), ("cap_thick_l40", "Thick, capped"), ("cap_thin", "Thin, capped")]
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
fig.subplots_adjust(wspace=0.12, left=0.17, right=0.98, bottom=0.17, top=0.8)
yy = np.arange(len(order))[::-1]
for pr, c, m, off in [("CDMD", CD, "o", 0.12), ("C2", C2, "s", -0.12)]:
    d = rs[rs.timing == pr].set_index("cell")
    ax[0].plot([d.loc[k, "V_mean"] for k, _ in order], yy + off, m, color=c, ms=6.5, label=f"{pr} timing")
    sm = npf[npf.timing == pr].set_index("cell")
    ax[1].plot([sm.loc[k, "np_phi"] for k, _ in order], yy + off, m, color=c, ms=6.5)
ax[0].axvline(1.672, color=K, ls="--", lw=1.6, label="Simulated truth")
ax[1].plot([cel.loc[k, "V_soma_pL"] / cel.loc[k, "V_cell_pL"] for k, _ in order], yy, "|", color=K, ms=16, mew=2)
ax[0].set_yticks(yy, [l for _, l in order]); ax[0].set_xlim(0, 2)
ax[0].set_xlabel("pL"); ax[0].set_title("MADI fitted volume", fontsize=12, pad=8)
ax[1].set_xlim(0, 1.05); ax[1].set_xlabel("fraction"); ax[1].set_title("Neuropil fitted soma fraction", fontsize=12, pad=8)
legend_top(fig, ax[0], ncol=3)
save(fig, "08_same_volume_shapes", "Every cell has the same total volume (1.67 pL). Black ticks: true soma fraction. Capped = processes sealed off as separate compartments.")

# ================================================================== 7. restriction offset (clean) + 8. timing-ratio ladder
def lib_ratio_curve(libfile, Dshort, Dlong, b, node_rhoV):
    z = np.load(A / "post_abstract_strategy/work" / libfile)
    ok = (~z["is_free_water"]) & (z["vis"] >= 0.40) & (z["vis"] <= 0.99)
    bg = z["b_values"].astype(float); nbv = int(z["n_b"]); pD = z["pair_Deltas"]
    vec = z["vectors"][ok].reshape(-1, len(pD), nbv)
    kio, rho, V, vi = z["kios"][ok], z["rhos"][ok] / 1e6, z["Vs"][ok], z["vis"][ok]
    S = lambda D: np.exp(PchipInterpolator(bg, np.log(np.clip(vec[:, int(np.argmin(abs(pD - D))), :], 1e-12, None)), axis=1)(b))
    r = S(Dlong) / S(Dshort)
    d = np.log(rho / node_rhoV[0]) ** 2 + np.log(V / node_rhoV[1]) ** 2
    node = np.flatnonzero(np.isclose(d, d.min()))
    o = node[np.argsort(kio[node])]
    return kio[o], r[o], dict(rho=float(rho[o][0]), V=float(V[o][0]), vi=float(vi[o][0]))

hc = pd.read_csv(A / "cdmd_cohort/nexi_comparison/outputs/delta_ratio.csv")
hc = hc[(hc.region == "cortical_GM") & (hc.b == 4250) & (hc.ses == "ses-01")].regmean.values
kk, rr, node_cd = lib_ratio_curve("lib_d8_D19-49_allb.npz", 19., 49., 4250., (a8.mean_rho.median(), hum_cd["V"]))
k50 = float(np.interp(1.0, rr[::-1], kk[::-1])); k90 = float(np.interp(np.median(hc), rr[::-1], kk[::-1]))
NUM["restriction_curve"] = dict(node=node_cd, ratio_k0=float(rr[0]), k_to_1=k50, k_to_human=k90, human_median=float(np.median(hc)),
                                human_range=(float(hc.min()), float(hc.max())))
fig, ax = plt.subplots(figsize=(6.4, 3.9))
fig.subplots_adjust(left=0.13, right=0.97, bottom=0.17, top=0.86)
ax.axhspan(hc.min(), hc.max(), color=HUM, lw=0, label="Human cortex (14 subjects)")
ax.axhline(1, color=K, ls="--", lw=1.4, label="No change with Δ")
ax.plot(kk, rr, "o-", color=CD, ms=3.5, lw=1.8, label="Closed-cell model")
ax.plot([k90], [np.median(hc)], "o", ms=9, mfc="none", mec=K, mew=1.6)
ax.annotate(f"≈{k90:.0f} s⁻¹", (k90, np.median(hc)), xytext=(k90 + 12, np.median(hc) + 0.35), fontsize=10.5,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9))
ax.set_xlabel("Efflux rate given to the model (s⁻¹)"); ax.set_ylabel("Signal ratio  S(Δ49) ÷ S(Δ19)")
ax.set_xlim(-3, 133)
legend_top(fig, ax, ncol=3, y=1.02)
save(fig, "09_restriction_offset", f"b = 4250 s/mm², CDMD timing; model geometry fixed at the human cortex fit (V = {node_cd['V']:.2f} pL).")

# ladder: S(Δlong)/S(Δshort) at b = 4250, CDMD timings, for every substrate
z = np.load(A / "connected_cell_validation/sol_returns/unpacked/out/ccv_v1_merged.npz")
import ccv.units as U
jb = U.b_col(4250.0)
def vox_ratio(cell, pr_short=0, pr_long=1):
    arr = z[f"vox_{cell}_D3__S_powder"]
    ec = 0.2 * np.exp(-3 * 4250 / 1000)
    return float((0.8 * arr[:, pr_long, jb].mean() + ec) / (0.8 * arr[:, pr_short, jb].mean() + ec))
def stick_ratio(tex, Di, De, f):
    s = []
    for D in (19.0, 49.0):
        import nexi_model as nm  # noqa
        xi, w = nm.legendre01(64)
        s.append(nm.smex_signal(float(tex), Di, De, f, np.array([4.25]), np.array([D]), 8.0, xi, w, 16)[0])
    return s[1] / s[0]
sys.path.insert(0, str(A / "cdmd_cohort/nexi_comparison"))
groups = []
groups.append(("Closed cells,\nno exchange", [rr[0]] + [vox_ratio(c) for c in ("sph_R4", "sph_R5", "sph_R6", "sph_R8", "sph_match")], CD))
groups.append(("Soma + processes,\nimpermeable", [vox_ratio(c) for c in ("rad_thick_l10", "rad_thick_l20", "rad_thick_l40", "rad_thick_l80",
                                                                       "rad_thick_l160", "rad_thin", "branched", "small_soma", "cap_thick_l40", "cap_thin")], CD))
grid = [(f, Di, De) for f in (0.3, 0.4, 0.5) for Di in (1.5, 2.0, 2.5) for De in (0.6, 1.0)]
groups.append(("Sticks,\nno exchange", [stick_ratio(1e6, g[1], g[2], g[0]) for g in grid], GREY))
groups.append(("Sticks,\nτ = 30 ms", [stick_ratio(30.0, g[1], g[2], g[0]) for g in grid], GREY))
groups.append(("Sticks,\nτ = 10 ms", [stick_ratio(10.0, g[1], g[2], g[0]) for g in grid], GREY))
groups.append(("Human\ncortex", list(hc), K))
NUM["ladder"] = {g[0].replace("\n", " "): (float(np.min(g[1])), float(np.median(g[1])), float(np.max(g[1]))) for g in groups}
fig, ax = plt.subplots(figsize=(8.2, 3.9))
fig.subplots_adjust(left=0.1, right=0.98, bottom=0.25, top=0.95)
ax.axhline(1, color=K, ls="--", lw=1.4)
ax.axhspan(-1, 1, color="#eef3f7", lw=0, zorder=0)
for i, (lab, v, c) in enumerate(groups):
    v = np.asarray(v)
    ax.scatter(i + np.linspace(-.18, .18, len(v)), v, s=22, color=c, alpha=0.75, lw=0, zorder=3)
    ax.plot([i - .26, i + .26], [np.median(v)] * 2, color=c, lw=2.2, zorder=3)
ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=10)
ax.set_ylabel("S(Δ49) ÷ S(Δ19)  at b = 4250"); ax.set_yscale("log"); ax.set_ylim(0.6, 5.2)
ax.set_yticks([0.6, 0.8, 1, 1.5, 2, 3, 5], ["0.6", "0.8", "1", "1.5", "2", "3", "5"]); ax.minorticks_off()
ax.text(len(groups) - .5, 0.66, "signal falls with Δ", ha="right", fontsize=9.5, color="#4d6a80")
ax.text(len(groups) - .5, 4.6, "signal rises with Δ", ha="right", fontsize=9.5, color="#555555")
save(fig, "10_timing_ratio_ladder", None)

# ================================================================== 9. rank inversion
c = cohort[cohort.region == "cortical_GM"].pivot(index="sub", columns="arm", values="mean_kio")
rt = pd.read_csv(A / "cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv")
rt = rt[(rt.region == "cortical_GM")].pivot_table(index="sub", columns=["arm", "ses"], values="kio")
from scipy.stats import pearsonr, spearmanr
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.9))
fig.subplots_adjust(wspace=0.38, left=0.1, right=0.98, bottom=0.17, top=0.85)
x = ax[0]
x.plot(rt[("A1_D19", "ses-01")], rt[("A1_D19", "ses-02")], "o", color=CD, ms=6.5)
lim = [rt[("A1_D19", "ses-01")].min() - 1, rt[("A1_D19", "ses-01")].max() + 1]
x.plot(lim, lim, "k--", lw=1.2)
x.set_xlabel("Scan 1"); x.set_ylabel("Scan 2"); x.set_title("Short-Δ efflux (s⁻¹): rescan", fontsize=12, pad=8)
x = ax[1]
x.plot(c["A8_all"], c["A1_D19"], "o", color=CD, ms=6.5)
x.set_xlabel("All nine shells"); x.set_ylabel("Short Δ only (3 shells)"); x.set_title("Same scan, two protocols (s⁻¹)", fontsize=12, pad=8)
r1 = pearsonr(rt[("A1_D19", "ses-01")], rt[("A1_D19", "ses-02")])[0]
r2, s2 = pearsonr(c["A8_all"], c["A1_D19"])[0], spearmanr(c["A8_all"], c["A1_D19"])[0]
ax[0].text(0.04, 0.92, f"r = {r1:+.2f}  (n = {len(rt)})", transform=ax[0].transAxes, fontsize=10.5)
ax[1].text(0.96, 0.92, f"r = {r2:+.2f}  (n = {len(c)})", transform=ax[1].transAxes, fontsize=10.5, ha="right")
save(fig, "11_rank_inversion", "Cortical gray matter, CDMD, posterior-mean efflux per subject (regional median of voxels).")
NUM["rank"] = dict(retest_r=r1, A1_vs_A8_pearson=r2, A1_vs_A8_spearman=s2)

# ================================================================== reused figures
# 01: CDMD real-valued (phase-corrected) vs C2 preprocessed magnitude maps, rendered from the Nov-20 PDF.
import pymupdf
pymupdf.open(A / "post_abstract_strategy/lab_meeting_2026-11-20/madi_map_comparison.pdf")[0].get_pixmap(dpi=200).save(OUT / "01_maps_cdmd_vs_c2.png")
json.dump(NUM, open(HERE / "numbers.json", "w"), indent=1, default=float)
print(json.dumps(NUM, indent=1, default=float)[:6000])
