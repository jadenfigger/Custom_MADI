"""Shared loading, definitions and style. Reads executed tables only; no participant images."""
import os, json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parents[1]; FIG = HERE / "figures"
C1 = ROOT / "analysis/2026-12-22_C1_cdmd_cortical_timing"; C2 = ROOT / "analysis/2026-12-22_C2_connectome_cortical_timing"; C3 = ROOT / "analysis/2026-12-22_C3_cortical_biology"

# ---- definitions (final_reconciliation.md section 3; not re-selected here)
PROXY = {"V1": "pericalcarine", "S1": "postcentral", "M1": "precentral"}
VISUAL = ["pericalcarine", "cuneus", "lingual", "lateraloccipital"]
SENSORIMOTOR = ["precentral", "postcentral", "paracentral"]
VULNERABLE = json.load(open(C2 / "config.json"))["vulnerable_parcels"]
START = {1000: 12, 2500: 12, 5000: 15}          # earliest acquired pulse separation (ms) at each matched b

# ---- style
COL = {"V1": "#1b64be", "S1": "#f47230", "M1": "#9c2a4a"}      # colour-vision-checked, all pairs
VIS, SMC, OTH = "#1b64be", "#d9541e", "#a9a9a9"; INK, MUT, GRID = "#191919", "#666666", "#e7e7e7"; MM = 1 / 25.4
LABEL = {"V1": "Visual (V1 proxy)", "S1": "Somatosensory (S1 proxy)", "M1": "Motor (M1 proxy)"}
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#444444", "ytick.color": "#444444",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "cortical-timing", "axes.unicode_minus": True, "legend.frameon": False, "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})

def letter(fig, x, y, s): fig.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")
def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for e, kw in (("png", {"dpi": 600}), ("pdf", {"dpi": 600, "metadata": {"CreationDate": None}}), ("svg", {"dpi": 600, "metadata": {"Date": None}})): fig.savefig(FIG / f"{name}.{e}", **kw)
    plt.close(fig)

# ---- Connectome 2.0 (C2), sub-01..07, two visits
def c2_signal():
    """ln E (parcel median over voxels of ln S/S0) indexed subject, session, hemisphere, parcel; columns (b, delta)."""
    d = pd.read_csv(C2 / "outputs/parcel_signal_long.csv"); d = d[d.subject < 8]
    return d.pivot_table(index=["subject", "session", "hemisphere", "parcel"], columns=["b", "delta_ms"], values="lnE_median")
def bilateral(L): return L.groupby(level=["subject", "session", "parcel"]).mean()
def losses(B, b):
    """Early, late log-signal loss (positive = signal falls) between acquired separations; difference of parcel medians."""
    return B[(b, START[b])] - B[(b, 27)], B[(b, 27)] - B[(b, 45)]
def c2_timing():
    d = pd.read_csv(C2 / "outputs/parcel_timing_long.csv"); return d[d.subject < 8]
def c2_results(): return json.load(open(C2 / "outputs/results.json"))

def c2_series_b0():
    """Parcel median ln S0(series)/S0(45 ms series), bilateral; derived parcel files of C2 (not images)."""
    codes = c2_timing().groupby("dkt_label").parcel.first(); codes = codes[codes.index < 2000]; out = []
    for s in range(1, 8):
        for e in (1, 2):
            z = np.load(C2 / f"work/sub-{s:02d}_ses-{e:02d}_parcels.npz"); x = np.log(z["b0rel"]).reshape(2, 31, 5).mean(0)
            out.append(pd.DataFrame(x, index=pd.MultiIndex.from_product([[s], [e], codes.values], names=["subject", "session", "parcel"]), columns=[12, 15, 20, 27, 45]))
    return pd.concat(out)
def pooled_b0(B, b):
    """Approximate removal of series-specific b = 0 normalisation (adds parcel median log b0 ratio back)."""
    r = c2_series_b0().reindex(B.index); X = {d: B[(b, d)] + r[d] for d in (START[b], 27, 45)}
    return X[START[b]] - X[27], X[27] - X[45]

def floor_subtracted(B, b):
    """Approximate removal of a uniform noise floor: C2's eroded-ventricle signal (per shell and visit) over parcel median S0."""
    codes = c2_timing().groupby("dkt_label").parcel.first(); codes = list(codes[codes.index < 2000]); F = {}
    for s in range(1, 8):
        for e in (1, 2):
            z = np.load(C2 / f"work/sub-{s:02d}_ses-{e:02d}_parcels.npz"); s0 = z["s0"].reshape(2, 31).mean(0); fl = {(int(k[1]), int(k[0])): v for k, v in zip(z["keys"], z["floor"])}
            for p, q in zip(codes, s0): F[s, e, p] = {d: fl[b, d]/q for d in (START[b], 27, 45)}
    F = pd.DataFrame(F).T.reindex(B.index); X = {d: np.log(np.exp(B[(b, d)]) - F[d]) for d in (START[b], 27, 45)}
    return X[START[b]] - X[27], X[27] - X[45]

# ---- CDMD (C1), real-valued data, eligible parcels
def c1_T(col="T"):
    d = pd.read_csv(C1 / "tables/parcel_session_T.csv"); d = d[(d.part == "real") & d.eligible]
    return d.pivot_table(index=["participant", "session"], columns=["b_s_mm2", "hemi", "parcel"], values=col)
def c1_eligibility():
    d = pd.read_csv(C1 / "tables/parcel_definition.csv"); return {(h, p): bool(e) for h, p, e in zip(d.hemi, d.parcel, d.eligible)}
def c1_results(): return json.load(open(C1 / "tables/results.json"))

def set_contrast(W):
    """W: people x (hemi, parcel). Each hemisphere parcel weighted equally. Reference excludes BOTH sets."""
    p = W.columns.get_level_values(-1); ref = W.loc[:, ~p.isin(VISUAL + SENSORIMOTOR)].mean(axis=1)
    return W.loc[:, p.isin(VISUAL)].mean(axis=1) - ref, W.loc[:, p.isin(SENSORIMOTOR)].mean(axis=1) - ref
def c2_T(L, b, a, z):
    """Person x (hemi, parcel) mean over visits of ln E(z) - ln E(a)."""
    return (L[(b, z)] - L[(b, a)]).unstack(["hemisphere", "parcel"]).groupby(level="subject").mean()

def tci(x, level=.975):
    """t interval over participants; 97.5% matches C2's frozen reporting convention."""
    x = np.asarray(x, float); return stats.t.ppf(.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
