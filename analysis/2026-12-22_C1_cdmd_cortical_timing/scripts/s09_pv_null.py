"""EXPLORATORY. Null images: all cortical parcels share one GM signal, one WM and one CSF signal; only anatomy, scan geometry and blur differ. The unmodified parcel
pipeline is applied. Also PV correction of the real data with blurred fractions, and the size of the reproducible half-split map. usage: s09_pv_null.py [part k n | merge]"""
import sys, json, numpy as np
from scipy.ndimage import gaussian_filter
from c1common import *
from s03_parcels import fast_spline
FW = (0., 2., 3., 4.)
def one(s, e):
    d = np.load(WORK/f"sig_{s}_{e}_real.npz"); a = np.load(WORK/f"anat_{s}_{e}.npz"); vox, pm = d["vox"], d["pm"]; shp = tuple(a["real_shape"]); n = d["n"]
    F = (d["half"].astype(float)*n[:, :, None]).sum(0)/n.sum(0)[:, None]
    fr = {k: a["real_"+k].reshape(shp).astype(float) for k in ("fg", "fw", "fc", "fo")}; X = np.stack([fr["fg"]+fr["fo"], fr["fw"], fr["fc"]], -1)
    ctx = a["real_fg"][vox] > 0; use = np.flatnonzero(ctx & (a["real_fo"][vox] <= .1)); dom, fd = a["real_dom"][vox], a["real_fd"][vox]; x0 = np.unravel_index(vox, shp)[0]; slab = (x0 < 2) | (x0 >= shp[0]-2)
    sim = np.full((4, 2, NP, 2), np.nan); pvc = np.full((4, NP, 2), np.nan); tis = []
    for j, f in enumerate(FW):
        sg = f/2.3548/np.array([2., 2.037, 2.037]); Xb = np.stack([gaussian_filter(X[..., q], sg) if f else X[..., q] for q in range(3)], -1).reshape(-1, 3)[vox]
        G = np.linalg.lstsq(Xb[use], F[:, use].T, rcond=None)[0]; tis.append(G/G[:, :1]); Y = (Xb @ G).T                    # (17,vox): one signal per tissue, whole brain
        m = np.stack([Y[:, pm == p+1].mean(1) if (pm == p+1).any() else np.full(17, np.nan) for p in range(NP)]); l = fast_spline(m/m[:, :1]); sim[j, 0] = l[:, 2:]-l[:, :2]
        for p in range(NP):
            c = np.flatnonzero((dom == p+1) & (fd >= .1) & (a["real_fo"][vox] <= .1) & ~slab); pi = np.linalg.pinv(Xb[c])[0]; z = F[:, c] @ pi; l = fast_spline((z/z[0])[None])[0]; pvc[j, p] = l[2:]-l[:2]
    np.savez(WORK/f"pvnull_{s}_{e}.npz", sim=sim, pvc=pvc, tis=np.array(tis)); print(s, e, flush=True)
if sys.argv[1] == "part":
    for s, e in SESSIONS[int(sys.argv[2])::int(sys.argv[3])]: one(s, e)
else:
    import s04_analysis as q; from s04_analysis import *
    z = [np.load(WORK/f"pvnull_{t}.npz") for t in TT]; sim = np.stack([x["sim"][:, 0] for x in z]); pv = np.stack([x["pvc"] for x in z]); tis = np.stack([x["tis"] for x in z]); th = R["thick"][BASE].mean(0); out = {}
    for j, f in enumerate(FW):
        o = {}
        for k, b in enumerate((2500, 5000)):
            m = cen(sim[BASE, j]).mean(0)[E, k]; g0 = gm[E, k]; pm_ = cen(pv[BASE, j]).mean(0)[E, k]; Z = cen(pv[:, j])
            le = np.array([np.corrcoef(Z[i, E, k], np.delete(Z[:14], i, 0).mean(0)[E, k])[0, 1] for i in range(14)]); rs_ = [np.corrcoef(Z[i, E, k], Z[i+14, E, k])[0, 1] for i in range(7)]
            hx = lambda M_: spin_r((M_[Lp, k]+M_[Rp, k])/2, (th[Lp]+th[Rp])/2, spL); lr = spin_r(cen(pv[BASE, j]).mean(0)[Lp, k], cen(pv[BASE, j]).mean(0)[Rp, k], spR)
            o[b] = dict(null_map_sd=float(m.std()), observed_map_sd=float(g0.std()), r_null_observed=float(np.corrcoef(m, g0)[0, 1]), r_null_thickness=float(np.corrcoef(m, th[E])[0, 1]), null_slope_per_mm=float(np.polyfit(th[E], m, 1)[0]), observed_slope_per_mm=float(np.polyfit(th[E], g0, 1)[0]),
              pvc_map_sd=float(pm_.std()), pvc_slope_per_mm=float(np.polyfit(th[E], pm_, 1)[0]), pvc_r_thickness=hx(cen(pv[BASE, j]).mean(0)), pvc_lopo=float(le.mean()), pvc_rescan_r=float(np.mean(rs_)), pvc_LR=lr)
            if b == 5000: c_ = cvD(pv[RE1, j], pv[RE2, j]); o["cross_session_D"] = summ(c_[0]-c_[1])
        o["tissue_T"] = {n: (lambda l: (l[2:]-l[:2]).round(4).tolist())(fast_spline(tis[BASE, j].mean(0)[None, i])[0]) for i, n in enumerate(("GM", "WM"))}; out[f"blur_{f:g}mm"] = o
    hp = cen(nullT[BASE]).mean(0)[E]; out["half_split_map"] = dict(group_sd=hp.std(0).tolist(), T_group_sd=gm[E].std(0).tolist(), T_after_removing_it=[float(np.sqrt(1-np.corrcoef(hp[:, k], gm[E, k])[0, 1]**2)) for k in range(2)])
    (TAB/"pv_null.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: {a: ({c: d for c, d in b.items() if c != "values"} if isinstance(b, dict) else b) for a, b in v.items()} for k, v in out.items()}, indent=0))
