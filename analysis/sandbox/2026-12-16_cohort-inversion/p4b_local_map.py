"""P4b: local node map at k=60 over the L2 population support (ln V in ln2±2, v_i 0.5-0.9), binned by ln V; and
fraction of voxels per L2 person whose node K falls below/above 60. Writes out/p4b_local_map.json."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import coh as C
out = {}
for an in C.ARMS:
    A = C.Arm(an); sel = np.flatnonzero(A.k == 60.0); K = A.fit(A.L[sel]); lnV = np.log(A.V[sel]); vi = A.vi[sel]
    m = (vi > 0.5) & (vi < 0.9) & (np.abs(lnV - np.log(2)) < 2.0)
    edges = np.log(2) + np.array([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = m & (lnV >= lo) & (lnV < hi)
        rows.append(dict(lnV_mid=float((lo + hi) / 2), V_pL=float(np.exp((lo + hi) / 2)), n=int(b.sum()),
                         K_med=float(np.median(K[b])) if b.any() else None,
                         K_min=float(K[b].min()) if b.any() else None, K_max=float(K[b].max()) if b.any() else None))
    out[an] = rows
C.dump(out, C.HERE / "out/p4b_local_map.json")
for an in out:
    print(an); [print(r) for r in out[an]]
