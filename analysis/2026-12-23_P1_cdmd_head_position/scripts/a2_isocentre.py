"""Gate 1. Fit the gradient-distortion field left in the T1 field-of-view edges with solid harmonics (what a gradient coil can produce),
with the distortion centre FREE in every session. Outward source displacement at a face = run - 0.5 + edge.
Gives (i) the centre of the applied correction relative to header (0,0,0), (ii) the coil field u(r), hence the local gradient tensor I + du/dr."""
import json
from scipy.optimize import least_squares
from p1common import *
RS = 100.                                            # mm, scaling of the harmonics
def basis(r, L=7):
    """field deviation basis per coil: list of (coil axis, values) for r in mm/RS. Harmonic polynomials, x- and y-coils m=1,3; z-coil m=0."""
    x, y, z = r[:, 0]/RS, r[:, 1]/RS, r[:, 2]/RS; p = x*x + y*y; z2 = z*z; B = []
    f3, f5 = 4*z2 - p, 8*z2*z2 - 12*z2*p + p*p; f7 = 64*z2**3 - 240*z2*z2*p + 120*z2*p*p - 5*p**3
    g5 = 8*z2 - p
    for ax, c, c3 in ((0, x, x**3 - 3*x*y*y), (1, y, 3*x*x*y - y**3)):
        t = [c*f3/4, c3/4] + ([c*f5/8, c3*g5/8] if L >= 5 else []) + ([c*f7/64] if L >= 7 else [])
        B += [(ax, q) for q in t]
    t = [z*(2*z2 - 3*p)/2] + ([z*(8*z2*z2 - 40*z2*p + 15*p*p)/8] if L >= 5 else []) + ([z*(16*z2**3 - 168*z2*z2*p + 210*z2*p*p - 35*p**3)/16] if L >= 7 else [])
    return B + [(2, q) for q in t]
def load(s, e, m=18):
    d = np.load(WORK/f"edges_{s}_{e}.npz"); a, n = d["aff"], d["shape"]; o = []
    for ax in range(3):
        oth = [q for q in range(3) if q != ax]
        for side in (0, 1):
            k = d[f"r{ax}{side}"].astype(float); I, J = np.meshgrid(np.arange(n[oth[0]]), np.arange(n[oth[1]]), indexing="ij")
            ok = (I >= m) & (I < n[oth[0]] - m) & (J >= m) & (J < n[oth[1]] - m) & (k >= 1) & (k <= 12); ok &= (I % 3 == 0) & (J % 3 == 0)
            # drop lines where other-face zeros or defacing meet the run: depth must be locally smooth
            med = np.median(np.stack([np.roll(k, q, 0) for q in (-3, 0, 3)] + [np.roll(k, q, 1) for q in (-3, 3)]), 0); ok &= np.abs(k - med) <= 1
            v = np.zeros((ok.sum(), 3)); v[:, oth[0]], v[:, oth[1]] = I[ok], J[ok]; dep = k[ok] - .5; v[:, ax] = dep if side == 0 else n[ax] - 1 - dep
            sg = (-1 if side == 0 else 1) * np.sign(a[ax, ax])           # outward normal in scanner mm
            o.append(np.column_stack([v @ a[:3, :3].T + a[:3, 3], np.full(len(dep), ax), np.full(len(dep), sg), dep]))
    return np.vstack(o)
def design(D, c, L):
    B = basis(D[:, :3] - c, L); return np.column_stack([np.where(D[:, 3] == ax, q, 0) * D[:, 4] for ax, q in B] + [-np.ones(len(D))])   # w = depth + edge
def fit(DS, L=7, z_only=False):
    n = len(DS); P = 3*n
    def res(p, full=False):
        C = p.reshape(n, 3); A = np.vstack([design(d, c, L) for d, c in zip(DS, C)]); y = np.concatenate([d[:, 5] for d in DS])
        b = np.linalg.lstsq(A, y, rcond=None)[0]; r = y - A @ b; return (r, b) if full else r
    f = least_squares(res, np.zeros(P), method="trf", loss="soft_l1", f_scale=.5, x_scale=5.); r, b = res(f.x, True); return f.x.reshape(n, 3), b, r
if __name__ == "__main__":
    DS = [load(*j) for j in JOBS]; out = {"n_points": [len(d) for d in DS]}
    for L in (3, 5, 7):
        C, b, r = fit(DS, L); out[f"L{L}"] = dict(centre_mm=C.tolist(), centre_mean=C.mean(0).tolist(), centre_sd=C.std(0, ddof=1).tolist(), coef=b.tolist(), rms_mm=float((r**2).mean()**.5)); print(L, "rms", out[f"L{L}"]["rms_mm"].__round__(3), "centre mean", C.mean(0).round(2), "sd", C.std(0, ddof=1).round(2)); 
    print(C.round(2)); print("coef", np.round(b, 2))
    # does the centre follow the header? centre voxel index against header isocentre voxel index
    hz = np.array([-(nib.load(str(t1(*j))).affine[2, 3]) for j in JOBS]); cz = hz + C[:, 2]; s = np.polyfit(hz, cz, 1); out["header_index_range"] = [float(hz.min()), float(hz.max())]; out["slope_centre_vs_header"] = float(s[0]); print("header z index range", hz.min(), hz.max(), "slope", s[0], "r", np.corrcoef(hz, cz)[0, 1])
    # leave-one-session-out: coefficients from the other 13, predict this session's edges with centre at header zero
    pr = []
    for i in range(14):
        T = [d for q, d in enumerate(DS) if q != i]; A = np.vstack([design(d, np.zeros(3), 7) for d in T]); bb = np.linalg.lstsq(A, np.concatenate([d[:, 5] for d in T]), rcond=None)[0]; e = DS[i][:, 5] - design(DS[i], np.zeros(3), 7) @ bb; pr.append(float((e**2).mean()**.5))
    out["loso_rms_mm_centre_fixed_at_header_zero"] = pr; print("LOSO rms", np.round(pr, 2))
    A = np.vstack([design(d, np.zeros(3), 7) for d in DS]); out["coef_centre0_L7"] = np.linalg.lstsq(A, np.concatenate([d[:, 5] for d in DS]), rcond=None)[0].tolist()
    json.dump(out, open(RES/"isocentre.json", "w"), indent=1)
