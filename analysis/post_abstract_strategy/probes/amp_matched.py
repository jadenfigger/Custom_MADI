"""Matched-shell-count protocol comparison with the amplitude fixed vs marginalised (sigma_m likelihood, as in the abstract)."""
import contextlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(r"C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI")
sys.path.insert(0, str(REPO / "analysis/two_delta_hypotheses"))
import core as K, s3_calibration as A3
OUT = Path(sys.argv[1])
SUBS = ["sub-001", "sub-005", "sub-010"]
ARMS = {"D19x3 (A1)": [1, 3, 4], "D49x3 (A2)": [5, 6, 7], "mixA x3": [1, 4, 6], "mixB x3": [5, 7, 3],
        "D19x4": [1, 2, 3, 4], "D49x4 (A7)": [5, 6, 7, 8], "mix4a": [1, 4, 6, 8], "mix4b": [0, 3, 5, 7],
        "D19x5 (A6)": [0, 1, 2, 3, 4], "mix5a": [0, 2, 4, 6, 8], "mix5b": [1, 3, 5, 7, 8], "all9 (A8)": list(range(9))}
PRI = {"fix": np.array([1.0]), "tight[0.9,1.1]": np.linspace(0.9, 1.1, 11), "wide[0.6,1.2]": np.linspace(0.6, 1.2, 25)}
with contextlib.redirect_stdout(io.StringIO()):
    L8, q, P, trip = K.candidates("A8_all")
print("A8 shells:", [(D, b) for _, D, b in trip])
rows = []
for sub in SUBS:
    z, key = A3.load_shells(sub)
    cols = A3.arm_cols("A8_all", key)
    sel = np.concatenate([np.flatnonzero(z["region"] == r)[:40] for r in range(5)])
    M8 = z["full"][cols].T[sel]
    for arm, ix in ARMS.items():
        L = L8[:, ix]; M = M8[:, ix]
        d = P["logrho"] - P["logV"]
        for c0 in range(0, len(M), 50):
            m = M[c0:c0 + 50]
            XX = (m ** 2).sum(1)[:, None]; YY = (L ** 2).sum(1)[None, :]; XY = m @ L.T
            for tag, AG in PRI.items():
                ll = None
                for a in AG:
                    t = -(XX - 2 * a * XY + a * a * YY) / (2 * K.SIGMA_M ** 2)
                    ll = t if ll is None else np.logaddexp(ll, t)
                lw = np.log(q)[None, :] + ll; lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
                def mom(x):
                    mu = w @ x; return mu, np.sqrt(np.clip(w @ (x * x) - mu * mu, 0, None))
                mr, sr = mom(P["rho"]); mv, sv = mom(P["V"]); mk, sk = mom(P["kio"]); _, sd = mom(d)
                for j in range(len(m)):
                    rows.append(dict(sub=sub, arm=arm, n=len(ix), prior=tag, region=K.GM[int(z["region"][sel[c0 + j]])],
                                     rho_cv=sr[j] / mr[j], V_cv=sv[j] / mv[j], kio_cv=sk[j] / mk[j], sd_ln_rhoV=sd[j]))
    print(sub, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "amp_matched_voxels.csv", index=False)
pd.set_option("display.width", 250)
for col in ("rho_cv", "V_cv", "kio_cv", "sd_ln_rhoV"):
    t = df.groupby(["arm", "prior"])[col].median().unstack("prior").loc[list(ARMS)][list(PRI)]
    print(f"\n=== median {col} (3 subjects x 200 GM voxels) ==="); print(t.round(3).to_string())
t = df[df.region == "cortical_GM"].groupby(["arm", "prior"]).rho_cv.median().unstack("prior").loc[list(ARMS)][list(PRI)]
print("\n=== cortex only: rho_cv ==="); print(t.round(3).to_string())
