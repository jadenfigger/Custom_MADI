"""Long parcel tables for C3 and the verifier. Usage: python -B export_tables.py <study>"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
from common import *
st = sys.argv[1]; B = (1000, 2500, 5000, 7500, 10000); a, b_ = [], []
for s, e in VISITS + [(8, 1)]:
    p = f"{st}/work/{tag(s,e)}_parcels.npz"
    if not os.path.exists(p): continue
    Z = np.load(p); src = label_path(s, e, "dwi")[1]; keys = [tuple(int(x) for x in k) for k in Z["keys"]]
    for j in range(2 * len(CODES)):
        h, c = "LR"[j // len(CODES)], CODES[j % len(CODES)]; base = dict(subject=s, session=e, hemisphere=h, dkt_label=(1000 if h == "L" else 2000) + c, parcel=DKT[c])
        r = dict(base, label_source=src, n_voxels=int(Z["n"][j]), n_voxels_pure=int(Z["n_pure"][j]))
        for bi, b in enumerate(B):
            r[f"T_b{b}"] = Z["T_base"][j, bi]
        for v, nm in (("C4", "T_sh"), ("C6", "T_pure"), ("C1", "T_rel1000")):
            for bi, b in enumerate(B): r[f"{nm}_b{b}"] = Z["T_base"][j, bi] - Z["T_base"][j, 0] if v == "C1" else Z[f"T_{v}"][j, bi]
        r.update(gm_fraction=Z["gm"][j], wm_fraction=Z["wm"][j], csf_fraction=Z["csf"][j], thickness_proxy_mm=Z["thick"][j], adc_b1000_um2_per_ms=Z["adc"][j], centroid_x=Z["cen"][j, 0], centroid_y=Z["cen"][j, 1], centroid_z=Z["cen"][j, 2]); a.append(r)
        for i, (D, b) in enumerate(keys): b_.append(dict(base, delta_ms=D, b=b, lnE_median=Z["L"][j, i], anisotropy_power_l2=Z["R2"][j, i], frac_voxels_nonpositive=Z["npos"][j, i]))
pd.DataFrame(a).to_csv(f"{st}/outputs/parcel_timing_long.csv", index=False, float_format="%.6g"); pd.DataFrame(b_).to_csv(f"{st}/outputs/parcel_signal_long.csv", index=False, float_format="%.6g"); print(len(a), len(b_))
