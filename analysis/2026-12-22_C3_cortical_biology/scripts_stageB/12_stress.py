"""Exploratory stress tests (AMENDMENTS A1, A2). argv: C1|C2 b"""
import sys; from pathlib import Path; S = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(S / "scripts")); from engine import *
k, b = sys.argv[1], sys.argv[2]; B = STUDY / "stageB"; parc = "DK" if k == "C1" else "DKT"; N = 5000
VUL = ["entorhinal", "fusiform", "inferiortemporal", "lateralorbitofrontal", "medialorbitofrontal", "parahippocampal", "rostralanteriorcingulate"]
if b == "early":
    sg = pd.read_csv(ROOT / "analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv").query("subject<8 and b==2500").pivot_table(index=["subject", "session", "hemisphere", "parcel"], columns="delta_ms", values="lnE_median")
    d = pd.read_csv(B / "input_C2_b2500.csv").merge((sg[27] - sg[12]).rename("early").reset_index()).merge(sg[12].rename("static").reset_index()); d["timing"] = -d.early; tc = None
else: d = pd.read_csv(B / f"input_{k}_b{b}.csv")
if k == "C1": d = d.rename(columns={"T_pv_corrected": "tcorr", "wm_frac": "wm", "csf_frac": "csf", "thickness_proxy_mm": "thk", "ADC19_um2_ms": "adc"}); d["static"] = np.log(d.S19); d["timing"] = -d["T"]; d["part_"] = d.participant
else:
    d = d.rename(columns={"hemisphere": "hemi", "wm_fraction": "wm", "csf_fraction": "csf", "thickness_proxy_mm": "thk", "adc_b1000_um2_per_ms": "adc", "subject": "participant"})
    if b != "early": d["timing"] = -d[f"T_b{b}"]; d["static"] = d.lnE_median; d["tcorr"] = d[f"T_pure_b{b}"]
d["region"] = d.parcel; cols = ["timing", "wm", "csf", "thk", "adc", "static"] + (["tcorr"] if "tcorr" in d else [])
d = d.groupby(["participant", "hemi", "region"], as_index=False)[cols].mean()
def run(name, dd, own=(), ref=True, pos=False, drop=(), y="timing"):
    e = dd[["participant", "hemi", "region"]].assign(timing=dd[y] * (-1 if y == "tcorr" else 1), **{"conv_" + c: dd[c] for c in own}); r, Y, C = prep(e, parc, drop)
    T = rk(group_map(Y)); Z = ([rk(r[g]) for g in GEOM] if ref else []) + [rk(v) for v in C.values()]
    if pos: m = r[["mid_x", "mid_y", "mid_z"]].to_numpy().copy(); m[:, 0] = np.abs(m[:, 0]); Z += list(z(m).T)
    Z = np.column_stack(Z) if Z else None; X = np.column_stack([rk(r[c]) for c in MAPS]); P = spin_perms(r[["sph_x", "sph_y", "sph_z"]].to_numpy(), r.hemi.to_numpy(), N, 9); V = moran_basis(r[["mid_x", "mid_y", "mid_z"]].to_numpy(), r.hemi.to_numpy())
    o, p, _ = null_test(T, X, Z, P); _, pm, _ = null_test(T, X, Z, P, V, 9); q = pcorr(np.stack([rk(v) for v in Y]), X[:, 2], Z)
    rows = [dict(data=k, b=b, test=name, var=HYP[c], r=o[i], p_spin=p[i], p_moran=pm[i], n_parcels=len(T), n_part=len(Y), H2_part_negative=int((q < 0).sum())) for i, c in enumerate(MAPS)]
    if name == "own tissue":   # A2: thickness given T1w/T2w and vice versa
        for lab, xx, zz in (("own thickness, unadjusted", C["conv_thk"], None), ("own thickness | T1w/T2w", C["conv_thk"], rk(r.t1wt2w)[:, None]), ("T1w/T2w | own thickness", r.t1wt2w, rk(C["conv_thk"])[:, None])):
            o, p, _ = null_test(T, rk(xx)[:, None], zz, P); _, pm, _ = null_test(T, rk(xx)[:, None], zz, P, V, 9); rows.append(dict(data=k, b=b, test="A2", var=lab, r=o[0], p_spin=p[0], p_moran=pm[0], n_parcels=len(T), n_part=len(Y)))
    return rows
T3 = ["thk", "wm", "csf"]; R = run("frozen geometry", d) + run("own tissue", d, T3) + run("own tissue + position", d, T3, pos=True) + run("own tissue + ADC + single-time signal", d, T3 + ["adc", "static"])
R += run("no susceptibility parcels", d, drop=VUL) + run("no susceptibility parcels + own tissue", d, T3, drop=VUL) + run("no V1 + own tissue", d, T3, drop=[V1])
if "tcorr" in d: R += run("tissue-corrected T + own tissue", d, T3, y="tcorr")
if k == "C2": R += run("released labels only (n=5) + own tissue", d[d.participant > 2], T3)
pd.DataFrame(R).to_csv(B / f"stress_{k}_{b}.csv", index=False)
