"""Gate 1. Head shift two ways, plus a PHYSICAL test of the isocentre. usage: a3_shift.py subject_index
A. cortex-top height from released DWI-space labels (no registration). B. rigid T1-T1 registration in scanner mm, carried to DWI space.
C. If the correction centre were wrong by e, or its strength wrong (a != 1), a moved head would be deformed between sessions:
   true r = q + u(q) - a*u(q - e), and true positions must map rigidly. Fit rigid + a, rigid + e_z. No diffusion intensity is read."""
import sys, json
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation as Ro
from p1common import *
from a2_isocentre import basis
CO = np.array(json.load(open(RES/"isocentre.json"))["coef_centre0_L7"])[:-1]
def u(r):
    o = np.zeros_like(r)
    for (ax, q), c in zip(basis(r, 7), CO): o[:, ax] += c*q
    return o
def dewarp(q, a, e): return q + u(q) - a*u(q - e)
def main(i):
    s = SUBS[i]; V, G = [], []
    for e in SES:
        im = nib.load(str(DER/s/e/"anat"/f"{s}_{e}_desc-biascorr_T1w.nii.gz")); x = np.asarray(im.dataobj, np.float32); L, La = lab(seg_t1(s, e)); br = L > 0
        x = gaussian_filter(x/np.median(x[np.isin(L, (2, 41))]), 1.); V.append((x, np.linalg.inv(im.affine), br)); G.append((L, La))
    # initialise from label centroids
    def cen(L, a, ls): return np.array([(np.argwhere(L == l).mean(0)) @ a[:3, :3].T + a[:3, 3] for l in ls])
    ls = (10, 49, 11, 50, 12, 51, 17, 53, 16, 1024, 2024, 1021, 2021, 1028, 2028); a, b = cen(*G[0], ls), cen(*G[1], ls); R0, _ = Ro.align_vectors(b - b.mean(0), a - a.mean(0)); p0 = np.r_[R0.as_rotvec(), b.mean(0) - R0.apply(a.mean(0))]
    L, La = G[0]; ijk = np.argwhere(L > 0); rng = np.random.default_rng(0); ijk = ijk[rng.permutation(len(ijk))[:25000]]; q1 = ijk @ La[:3, :3].T + La[:3, 3]
    smp = lambda k, q: map_coordinates(V[k][0], (q @ V[k][1][:3, :3].T + V[k][1][:3, 3]).T, order=1, mode="nearest"); f1 = smp(0, q1)
    def fwd(p, al, ez, q):                                                 # ses1 released -> true -> rigid -> ses2 released (fixed-point inverse)
        e = np.array([0, 0, ez]); r = Ro.from_rotvec(p[:3]).apply(dewarp(q, al, e)) + p[3:]; z = r.copy()
        for _ in range(4): z = r - (u(z) - al*u(z - e))
        return z
    def res(p, mode, q=q1, f=f1):
        p = p - OFF[:len(p)]                                               # every parameter is stored near 1 so relative steps are well defined
        al = 1 + p[7]/10 if mode == "a" else 1.; ez = p[7] if mode == "e" else 0.; return smp(1, fwd(p[:6]*sc, al, ez, q))*p[6] - f
    sc = np.r_[[.01]*3, [1.]*3]; OFF = np.r_[[20.]*6, 0., 20.]; O = {"subject": s}; base = None
    for mode in ("rigid", "a", "e"):
        st = np.r_[p0/sc + 20, 1.] if base is None else np.r_[base, 20.]
        g = least_squares(res, st, args=(mode,), loss="soft_l1", f_scale=.1, diff_step=2e-3, x_scale=1., ftol=1e-6, xtol=1e-5, max_nfev=25)
        if mode == "rigid": base = g.x; P = (g.x[:6] - 20)*sc
        O[mode + "_cost"] = float(g.cost); O[mode + "_par"] = g.x.tolist()
        if mode != "rigid":                                               # block jackknife over 8 octants for a robust standard error
            oc = ((q1 > np.median(q1, 0)) * [1, 2, 4]).sum(1); w = (1 + (g.fun/.1)**2)**-.5; Jc = np.stack([(res(g.x + d, mode) - res(g.x - d, mode))/(2*.02) for d in .02*np.eye(8)], 1)
            J = [g.x[7] - np.linalg.lstsq(Jc[k_]*w[k_, None]**.5, g.fun[k_]*w[k_]**.5, rcond=None)[0][7] for k_ in (oc != k for k in range(8))]   # one Gauss-Newton step per left-out octant
            J = np.array(J) - 20; O[mode] = float(1 + (g.x[7] - 20)/10 if mode == "a" else g.x[7] - 20); O[mode + "_se"] = float(np.sqrt(7/8*((J - np.mean(J))**2).sum()) * (.1 if mode == "a" else 1))
    O["r_T1"] = float(np.corrcoef(smp(1, fwd(P, 1, 0, q1)), f1)[0, 1]); T = np.eye(4); T[:3, :3] = Ro.from_rotvec(P[:3]).as_matrix(); T[:3, 3] = P[3:]
    O["rot_deg"] = np.degrees(P[:3]).tolist(); M = [np.load(C1W/f"anat_{s}_{e}.npz")["real_M"] for e in SES]; Td = np.linalg.inv(M[1]) @ T @ M[0]; O["T1_ses1_to_ses2"] = T.tolist(); O["DWI_ses1_to_ses2"] = Td.tolist()
    top = {}
    for sp, fn in (("T1", lambda e: seg_t1(s, e)), ("DWIreal", lambda e: seg_dwi(s, e)), ("DWImag", lambda e: seg_dwi(s, e, "mag"))):
        h = []; C = []
        for e in SES:
            D, Da = lab(fn(e)); m = (D >= 1000) & (D < 3000); vv = abs(np.linalg.det(Da[:3, :3])); idx = np.argwhere(m); z = idx @ Da[2, :3] + Da[2, 3]; z = np.sort(z)[::-1]; n = int(2000/vv)   # height above which 2 cm3 of cortex lies
            h.append(float(z[n])); C.append((idx @ Da[:3, :3].T + Da[:3, 3]).mean(0).tolist())
        top[sp] = h; O["ctxcentroid_" + sp] = C
    O["top"] = top
    # registration shift evaluated at the ses-01 cortex top (DWI), i.e. where the landmark is
    D, Da = lab(seg_dwi(s, "ses-01")); q = np.argwhere((D >= 1000) & (D < 3000)) @ Da[:3, :3].T + Da[:3, 3]; t = q[q[:, 2] >= top["DWIreal"][0] - 5]; O["reg_dxyz_at_top"] = ((t @ Td[:3, :3].T + Td[:3, 3]) - t).mean(0).tolist(); O["reg_dxyz_at_ctx_centroid"] = (Td[:3, :3] @ q.mean(0) + Td[:3, 3] - q.mean(0)).tolist()
    json.dump(O, open(RES/f"shift_{s}.json", "w"), indent=1); print(s, "top DWI", np.round(top["DWIreal"], 1), "d", round(top["DWIreal"][1]-top["DWIreal"][0], 1), "reg at top", np.round(O["reg_dxyz_at_top"], 1), "rot", np.round(O["rot_deg"], 1), "r", round(O["r_T1"], 3), f"a {O['a']:.2f}+-{O['a_se']:.2f} e_z {O['e']:.1f}+-{O['e_se']:.1f}", flush=True)
main(int(sys.argv[1]))
