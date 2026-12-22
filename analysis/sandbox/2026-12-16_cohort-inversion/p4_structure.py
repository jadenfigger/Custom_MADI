"""P4: noiseless posterior-mean map over the 369 original geometries at k=60 (and 50/70) per arm, and how it
explains L2: Spearman of node K vs ln V and v_i; L2 person-level K vs realized median ln V (from p1_main_K.npz).
Writes out/p4_structure.json."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "6"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import coh as C

arms = {n: C.Arm(n) for n in C.ARMS}
out = {}
for an, A in arms.items():
    for k in (50.0, 60.0, 70.0):
        sel = np.flatnonzero(A.k == k)
        K = A.fit(A.L[sel])
        lnV, vi = np.log(A.V[sel]), A.vi[sel]
        band = (vi > 0.6) & (vi < 0.8)
        out[f"{an}_k{int(k)}"] = dict(n=len(sel), K_q=np.quantile(K, [0.1, 0.5, 0.9]).tolist(),
                                     sp_K_lnV=C.spearman(K, lnV), sp_K_vi=C.spearman(K, vi),
                                     sp_K_lnV_vi060_080=C.spearman(K[band], lnV[band]),
                                     K_by_lnV_tercile_vi060_080=[float(np.median(K[band][t])) for t in np.array_split(np.argsort(lnV[band]), 3)])
    # node-level dK/dk (step 60->70) across geometries
    s60 = A.fit(A.L[A.k == 60.0]); s70 = A.fit(A.L[A.k == 70.0])
    out[f"{an}_step60_70"] = dict(median=float(np.median(s70 - s60)), q10=float(np.quantile(s70 - s60, .1)),
                                  q90=float(np.quantile(s70 - s60, .9)))
# L2 person level from p1
Z = np.load(C.HERE / "out/p1_main_K.npz")
NP, NR = 14, 7
rs = {"A1": [], "A2": []}
for c in range(8):
    v = Z[f"L2_{c}_N0"]
    k1a1, k1a2 = v[:NP], v[NP:2 * NP]; lnV = v[2 * NP + 2 * NR + 2 * NP: 2 * NP + 2 * NR + 3 * NP]
    rs["A1"].append(C.spearman(k1a1, lnV)); rs["A2"].append(C.spearman(k1a2, lnV))
out["L2_N0_person_sp_K_lnV"] = rs
C.dump(out, C.HERE / "out/p4_structure.json")
import json; print(json.dumps(out, indent=1, default=float))
