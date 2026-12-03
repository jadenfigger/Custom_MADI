"""Between-subject spread of the class-median nine-shell signal and of the class-median fit in CDMD (14 subjects, real-valued),
from the shell extractions made on 2 Nov (analysis/two_delta_hypotheses/outputs/shells_*.npz; no fits are re-run on images).
Purpose: is the Connectome 2.0 versus CDMD difference large compared with subject-to-subject variation within CDMD?"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
from window_test import class_rule
pd.set_option("display.width", 250)
lib = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz")
BS = [1500., 2400., 3450., 4750., 6000.]; BL = [2300., 4250., 6750., 9850.]; sh = [(19., b) for b in BS] + [(49., b) for b in BL]
L = lib.signals(sh); rows = []; sigs = []
for n in range(1, 15):
    f = pas.REPO / f"analysis/two_delta_hypotheses/outputs/shells_sub-{n:03d}_ses-01.npz"
    if not f.is_file(): continue
    z = np.load(f); key = {(float(d), float(b)): i for i, (d, b) in enumerate(z["shells"])}
    x = z["full"][[key[s] for s in sh]]; r = class_rule(x[0], x[3]); m = np.median(x[:, r], 1); sigs.append(m)
    for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
        c, i, a = pas.profile_chi2(m[None, :], L, np.full(9, pas.SIGMA_M), amp)
        rows.append(dict(sub=f"sub-{n:03d}", mode=mode, n_vox=int(r.sum()), kio=lib.kio[i[0]], rho=lib.rho[i[0]], V=lib.V[i[0]], vi=lib.vi[i[0]], amp=a[0], chi2=c[0]))
d = pd.DataFrame(rows); d.to_csv(pas.WORK / "cdmd_between_subject_spread.csv", index=False)
for mode in ("a=1", "a free"):
    e = d[d["mode"] == mode]; print(f"\n--- {mode} ---"); print(e.round(3).to_string(index=False))
    print("   mean +- SD over subjects:", {k: f"{e[k].mean():.3f} +- {e[k].std():.3f}" for k in ("kio", "rho", "V", "vi")}, "| range V", e.V.min().round(3), "-", e.V.max().round(3), "| range k", e.kio.min(), "-", e.kio.max())
s = np.array(sigs); print("\nclass-median signal per shell, mean and between-subject CV% (", len(s), "subjects):")
print(pd.DataFrame({"shell": [f"D{int(D)} b{int(b)}" for D, b in sh], "mean": s.mean(0), "cv_pct": 100 * s.std(0) / s.mean(0), "min": s.min(0), "max": s.max(0)}).round(4).to_string(index=False))
