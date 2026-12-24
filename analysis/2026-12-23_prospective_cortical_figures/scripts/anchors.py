"""Empirical anchors. Reads ONLY saved C1/C2 derived tables (no images, no fitting) and writes outputs/anchors.json.

E = exp(mean over hemispheres of the parcel's median voxel ln E), visits averaged within person. Because the saved tables
hold medians of logs, these linear signals approximate, and are not identical to, a linear parcel average."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parents[1]; A = H.parent; C1 = A / "2026-12-22_C1_cdmd_cortical_timing"; C2 = A / "2026-12-22_C2_connectome_cortical_timing"
REG = {"V1": "pericalcarine", "S1": "postcentral", "M1": "precentral"}; out = {}

g = pd.read_csv(C2 / "outputs/parcel_signal_long.csv"); g = g[g.subject < 8]
L = g.groupby(["parcel", "subject", "session", "b", "delta_ms"]).lnE_median.mean()          # hemispheres averaged
sl = json.load(open(C2 / "outputs/results.json"))
def dig(o):                                                     # find the saved b = 2500 regional slopes behind the reconciliation table
    if isinstance(o, dict):
        if "regions" in o and "V1" in o["regions"] and "early" in o["regions"]["V1"] and abs(o["regions"]["V1"]["early"]["mean"] + 1.5662490366597506) < 1e-9: return o["regions"]
        for v in o.values():
            r = dig(v)
            if r: return r
S = dig(sl); out["reconciliation_table"] = {}
for r in REG:
    Le, Ll = -S[r]["early"]["mean"] * .015, -S[r]["late"]["mean"] * .018
    m = L.loc[REG[r]].xs(2500, level="b").groupby(["subject", "delta_ms"]).mean().groupby("delta_ms").mean()
    assert abs((m[12] - m[27]) - Le) < 1e-6 and abs((m[27] - m[45]) - Ll) < 1e-6          # independent route from the signal table
    out["reconciliation_table"][r] = dict(L_early=Le, L_late=Ll, drop_early_pct=100 * (1 - np.exp(-Le)), drop_late_pct=100 * (1 - np.exp(-Ll)), early_share=Le / (Le + Ll))

out["C2"] = {}; vis = {}
for r, p in REG.items():
    E = np.exp(L.loc[p]); d = {}
    for b in (1000, 2500, 5000, 7500, 10000):
        x = E.xs(b, level="b").groupby(["subject", "delta_ms"]).mean().unstack()
        d[b] = {int(t): dict(mean=float(x[t].mean()), sd_people=float(x[t].std()), se=float(x[t].std() / 7 ** .5)) for t in x}
        ts = list(x)
        d[b]["increments"] = {f"{int(i)}-{int(j)}": dict(mean=float((x[i] - x[j]).mean()), sd_people=float((x[i] - x[j]).std()), se=float((x[i] - x[j]).std() / 7 ** .5)) for i, j in zip(ts, ts[1:])}
    out["C2"][r] = d
    y = E.xs(2500, level="b").unstack("delta_ms"); u, v = y[12] - y[27], y[27] - y[45]; k = lambda z: (z.unstack()[1] - z.unstack()[2]) / 2 ** .5
    vis[r] = (k(u), k(v)); um, vm = u.groupby("subject").mean(), v.groupby("subject").mean()
    d["visit_error"] = dict(sd_u=float((k(u) ** 2).mean() ** .5), sd_v=float((k(v) ** 2).mean() ** .5), corr_uv=float(np.corrcoef(k(u), k(v))[0, 1]), sd_lnE=float((k(np.log(y[27])) ** 2).mean() ** .5))
    d["angle_deg"] = float(np.degrees(np.arctan2(vm.mean(), um.mean()))); d["corr_uv_people"] = float(np.corrcoef(um, vm)[0, 1])
rms = lambda x: float(np.mean(np.square(x)) ** .5)
out["pooled_noise"] = dict(sd_u=rms([out["C2"][r]["visit_error"]["sd_u"] for r in REG]), sd_v=rms([out["C2"][r]["visit_error"]["sd_v"] for r in REG]),
    people_u=rms([out["C2"][r][2500]["increments"]["12-27"]["sd_people"] for r in REG]), people_v=rms([out["C2"][r][2500]["increments"]["27-45"]["sd_people"] for r in REG]))

t = pd.read_csv(C2 / "outputs/parcel_timing_long.csv"); t = t[t.subject < 8].groupby("parcel")[["gm_fraction", "wm_fraction", "csf_fraction", "n_voxels"]].mean()
out["C2_mask_fractions"] = {r: {k: float(t.loc[p, k]) for k in t} for r, p in REG.items()}
c = pd.read_csv(C1 / "tables/parcel_session_T.csv"); c = c[(c.part == "real") & (c.session == "ses-01")]
out["C1_thickness_label_mm"] = {r: float(c[c.parcel == p].thickness_proxy_mm.mean()) for r, p in REG.items()}
out["C1_S19_b2500"] = {r: float(c[(c.parcel == p) & (c.b_s_mm2 == 2500)].S19.mean()) for r, p in REG.items()}
z = np.array([np.load(f)["tis"][0] for f in sorted(glob.glob(str(C1 / "work/pvnull_*_ses-01.npz")))]).mean(0)      # tissue, shell (b0 then 8x19 ms, 8x49 ms), saved by C1
b19 = [50, 350, 800, 1500, 2400, 3450, 4750, 6000]; b49 = [200, 950, 2300, 4250, 6750, 9850, 13500, 17800]
out["C1_tissue_signal"] = {n: dict(b2500_19ms=float(np.exp(np.interp(2500, b19, np.log(z[i, 1:9])))), b7500_49ms=float(np.exp(np.interp(7500, b49, np.log(z[i, 9:])))), b10000_49ms=float(np.exp(np.interp(10000, b49, np.log(z[i, 9:]))))) for i, n in enumerate(("GM", "WM", "CSF"))}
out["C1_deepWM_T_19to49_b2500"] = float(json.load(open(C1 / "tables/amendments.json"))["A8_tissue"]["deepWM_T"][0])
(H / "outputs").mkdir(exist_ok=True); json.dump(out, open(H / "outputs/anchors.json", "w"), indent=1)
if __name__ == "__main__":
    print(json.dumps({k: v for k, v in out.items() if k != "C2"}, indent=1)); print({r: (out["C2"][r]["visit_error"], round(out["C2"][r]["angle_deg"], 1), round(out["C2"][r]["corr_uv_people"], 2)) for r in REG})
