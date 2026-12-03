"""Is the 'real-valued' CDMD signal free of a noise floor at high b?  One subject, voxel sample with CSF and WM controls.
Per tissue and shell: (1) real-valued direction mean; (2) magnitude direction mean; (3) floor-free magnitude estimate
sqrt(<M^2> - 2 sigma^2); (4) second-moment estimate from the real data sqrt(<x^2> - sigma^2).  sigma (per volume, relative to the
voxel's b0) comes from the odd/even split of the b = 50 shell of the real data, where signal differences between directions are
negligible.  If the real data were unbiased, (1) would agree with (3)/(4) up to anisotropy (which makes (3),(4) >= (1)), and CSF
would be ~0 for b >= 1500."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
SUB = sys.argv[1] if len(sys.argv) > 1 else "sub-002"
R = np.load(pas.WORK / f"cdmd_{SUB}_ses-01_real.npz", allow_pickle=True); M = np.load(pas.WORK / f"cdmd_{SUB}_ses-01_mag.npz", allow_pickle=True)
sh = [tuple(s) for s in R["shells"]]; key = {s: i for i, s in enumerate(sh)}; T = list(R["tissues"]); t = R["tissue"]
pd.set_option("display.width", 250)
def sig_v(z, s, m):
    d = (z["half"][key[s], 0] - z["half"][key[s], 1])[m]; n = z["n_dirs"][key[s]].sum()
    return 1.4826 * np.median(np.abs(d - np.median(d))) / 2 * np.sqrt(n)
print("per-volume noise sigma (relative to voxel b0) from odd/even halves of the REAL data, by shell (anisotropy inflates all but the lowest b):")
rows = []
for i, tn in enumerate(T):
    m = t == i
    rows.append(dict(tissue=tn, **{f"D{int(D)}b{int(b)}": sig_v(R, (D, b), m) for D, b in [(19., 50.), (49., 200.), (19., 350.), (19., 1500.), (19., 6000.), (49., 9850.), (49., 17800.)]},
                     b0_temporal_sd=float(np.median((R["b0_sd"] / R["b0_mean"])[m]))))
print(pd.DataFrame(rows).round(4).to_string(index=False))
SIG = {tn: 0.5 * (sig_v(R, (19., 50.), t == i) + sig_v(R, (49., 17800.), t == i)) for i, tn in enumerate(T)}
print("\nsigma used (mean of the b=50 and b=17800 estimates):", {k: round(v, 4) for k, v in SIG.items()})
out = []
for i, tn in enumerate(T):
    m = t == i; s2 = SIG[tn] ** 2
    for (D, b) in sh:
        if b < 1500: continue
        k = key[(D, b)]
        real = R["full"][k][m].mean(); mag = M["full"][k][m].mean()
        magc = np.sqrt(max(M["msq"][k][m].mean() - 2 * s2, 0)); realc = np.sqrt(max(R["msq"][k][m].mean() - s2, 0))
        out.append(dict(tissue=tn, Delta=D, b=b, real_mean=real, mag_mean=mag, mag_floorfree=magc, real_2nd_moment=realc, real_minus_floorfree=real - magc,
                        excess_over_sigma=(real - magc) / SIG[tn]))
df = pd.DataFrame(out); df.to_csv(pas.WORK / "one_subject" / f"floor_check_{SUB}.csv", index=False)
for tn in ["CSF", "cortical_GM", "caudate", "putamen", "hippocampus", "cerebellar_cortex", "thalamus", "cerebral_WM"]:
    print(f"\n--- {tn} (per-volume sigma {SIG[tn]:.4f}; magnitude floor sigma*sqrt(pi/2) = {SIG[tn]*1.2533:.4f}) ---")
    print(df[df.tissue == tn].drop(columns="tissue").round(4).to_string(index=False))
