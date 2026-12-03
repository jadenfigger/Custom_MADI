"""Residual noise floor of the phase-corrected ('real-valued') CDMD data, measured against the magnitude data of the same voxels.
For each tissue and shell (b >= 1500): the true mean signal S is obtained by inverting the Rician mean of the magnitude data
(per-volume sigma known); bias = real-valued mean - S.  If the real data were floor-free, bias = 0 at every S/sigma.
sigma per tissue: from the odd/even split of the real-valued b = 50 shell (high SNR, negligible anisotropy); for CSF, from the
magnitude floor itself (pure noise at b >= 2400)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ive
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
SUB = sys.argv[1] if len(sys.argv) > 1 else "sub-002"
R = np.load(pas.WORK / f"cdmd_{SUB}_ses-01_real.npz", allow_pickle=True); M = np.load(pas.WORK / f"cdmd_{SUB}_ses-01_mag.npz", allow_pickle=True)
sh = [tuple(s) for s in R["shells"]]; key = {s: i for i, s in enumerate(sh)}; T = list(R["tissues"]); t = R["tissue"]
pd.set_option("display.width", 250)
def rice_mean(nu):            # E[M]/sigma for S/sigma = nu
    x = -nu ** 2 / 2
    return np.sqrt(np.pi / 2) * ((1 - x) * ive(0, -x / 2) - x * ive(1, -x / 2))
NU = np.linspace(0, 40, 40001); RM = rice_mean(NU)
def invert(mean_over_sigma): return np.interp(mean_over_sigma, RM, NU)
def sig_v(s, m):
    d = (R["half"][key[s], 0] - R["half"][key[s], 1])[m]; n = R["n_dirs"][key[s]].sum()
    return 1.4826 * np.median(np.abs(d - np.median(d))) / 2 * np.sqrt(n)
rows = []
for i, tn in enumerate(T):
    m = t == i
    if tn == "CSF":
        sig = float(np.median(np.concatenate([M["full"][key[s]][m] for s in sh if s[1] >= 2400])) / np.sqrt(np.pi / 2))
    else:
        sig = sig_v((19., 50.), m)
    for (D, b) in sh:
        if b < 1500: continue
        k = key[(D, b)]
        mag = float(np.median(M["full"][k][m])); real = float(np.median(R["full"][k][m])); n = R["n_dirs"][k].sum()
        S = float(invert(mag / sig)) * sig
        rows.append(dict(tissue=tn, Delta=D, b=b, sigma=sig, mag=mag, real=real, S_from_mag=S, S_over_sigma=S / sig, bias=real - S, bias_over_sigma=(real - S) / sig,
                         bias_in_shell_sd=(real - S) / (sig / np.sqrt(n)), bias_pct_of_real=100 * (real - S) / real))
df = pd.DataFrame(rows); df.to_csv(pas.WORK / "one_subject" / f"floor_bias_{SUB}.csv", index=False)
print("sigma per tissue:", df.groupby("tissue").sigma.first().round(4).to_dict())
for tn in ["CSF", "cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex", "thalamus", "cerebral_WM"]:
    print(f"\n--- {tn} ---"); print(df[df.tissue == tn].drop(columns=["tissue", "sigma"]).round(4).to_string(index=False))
g = df[df.tissue != "CSF"].copy(); g["bin"] = pd.cut(g.S_over_sigma, [0, 1, 1.5, 2, 3, 4, 6, 10, 40])
print("\n=== bias of the real-valued mean versus S/sigma, pooled over tissue x shell (excluding CSF) ===")
print(g.groupby("bin", observed=True).agg(n=("bias", "size"), S_over_sigma=("S_over_sigma", "median"), bias_over_sigma=("bias_over_sigma", "median"),
                                           lo=("bias_over_sigma", "min"), hi=("bias_over_sigma", "max")).round(3).to_string())
print("CSF (S = 0): bias/sigma =", df[(df.tissue == "CSF") & (df.b >= 2400)].bias_over_sigma.round(3).tolist())
