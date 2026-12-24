"""Cortical ribbon + MRI point-spread function. Tissue-weighted SIGNALS are blurred first; logs and ratios come last.

Geometry: a cylindrically curved ribbon (one principal curvature). For an isotropic Gaussian PSF of SD s, the weight that a
voxel centred at radius r0 gives to radius r is exactly the Rice density  r/s^2 exp(-(r^2+r0^2)/2s^2) I0(r r0/s^2).
From the inside out a 'fundus' ribbon runs opposing bank - CSF gap - gray - white; a 'crown' ribbon is the reverse."""
import json, numpy as np
from pathlib import Path
from scipy.special import ive
from physics import f_exp, sphere_signal, T3
AN = json.load(open(Path(__file__).resolve().parents[1] / "outputs/anchors.json"))

FWHM_PER_VOXEL = 1.2                    # effective Gaussian FWHM / nominal voxel (sinc main lobe; EPI loses ~20 %)
S0 = dict(gm=1.0, wm=.70, csf=1.5)      # T2-weighted (TE ~66 ms, 3 T) baseline signal per unit volume, physical estimate
E_WM = AN["C1_tissue_signal"]["WM"]["b2500_19ms"]; E_CSF = float(np.exp(-2.5 * 3.0))
A_GM, TAU = .182, 11.                    # intrinsic gray matter: plateau, time constant (ms)
C_GM = dict(A=.0255, B=.0290, C=.0265)   # responsive amplitude at 12 ms, set per scenario so S1/M1 land near the 2 mm anchors
REG = {                                 # thickness (C1 label-derived group means), mid-ribbon radius and form, sulcal CSF gap
    "V1": dict(h=AN["C1_thickness_label_mm"]["V1"], R=2.6, form="fundus", gap=.9),
    "S1": dict(h=AN["C1_thickness_label_mm"]["S1"], R=9.0, form="crown", gap=1.6),
    "M1": dict(h=AN["C1_thickness_label_mm"]["M1"], R=30., form="fundus", gap=1.4)}
DZ = .02

def i0e(x):                                      # exp(-x) I0(x); asymptotic series above 60 (relative error < 1e-7)
    y = np.empty_like(x); m = x < 60; y[m] = ive(0, x[m]); z = 1 / x[~m]; y[~m] = np.sqrt(z / (2 * np.pi)) * (1 + z / 8 * (1 + 9 * z / 16 * (1 + 25 * z / 24))); return y
def gauss(z, m, s): return np.exp(-.5 * ((z - m) / s) ** 2)

# ---------------------------------------------------------------- schematic depth profiles, z = relative depth (0 pia, 1 white)
# Shapes follow published myeloarchitecture / soma-signal descriptions; the SCALE is set by the scenario, see ASSUMPTIONS.md
def fibre_shape(reg, z):
    if reg == "V1": p = .25 + .55 * z + .35 * gauss(z, .50, .055)                    # stria of Gennari in layer IVB
    elif reg == "S1": p = .15 + .55 * z + .35 * gauss(z, .60, .05) + .35 * gauss(z, .80, .05)   # deep tangential bands
    else: p = .20 + .75 * z                                                           # radial fibres through most depths
    return p
def soma_shape(reg, z): return gauss(z, {"V1": .65, "S1": .55, "M1": .40}[reg], .16)
_z = np.linspace(0, 1, 2001)
def normed(fn, reg): return lambda z: fn(reg, z) / fn(reg, _z).mean()

STABLE_MEAN = dict(V1=.62, S1=.12, M1=.12)       # scenario B: mean share of gray-matter signal that never changes
SOMA_MEAN = dict(V1=.0400, S1=.0030, M1=.0010)   # scenario C: mean EXTRA share in impermeable cell-body-sized spheres
R_SOMA = 5.0                                     # um

def intrinsic(scn, reg, z, t):
    """High-resolution gray-matter signal at relative depth z for times t -> array (z, t)."""
    z = np.atleast_1d(z)[:, None]; t = np.atleast_1d(t)[None]; base = A_GM + C_GM[scn] * f_exp(t, TAU)
    if scn == "A": return np.broadcast_to(base, (z.shape[0], t.shape[1])).copy()
    if scn == "B":                                                                    # stable pool GIVEN gray-matter-like static level
        phi = STABLE_MEAN[reg] * normed(fibre_shape, reg)(z); assert phi.max() < 1; return (1 - phi) * base + phi * A_GM
    s = SOMA_MEAN[reg] * normed(soma_shape, reg)(z); return (1 - s) * base + s * sphere_signal(t[0], R=R_SOMA)[None]

class Ribbon:
    def __init__(self, reg, h=None, R=None, gap=None, form=None):
        g = REG[reg]; self.reg = reg; self.h = h or g["h"]; self.R = R or g["R"]; self.gap = gap if gap is not None else g["gap"]; self.form = form or g["form"]
        n = round(self.h / .02); dz = self.h / n; r_in = self.R - self.h / 2       # grid aligned with both ribbon surfaces
        k = np.arange(-int(min(r_in, 8.) / dz), n + int(8. / dz)); self.r = r_in + (k + .5) * dz; s = self.r - r_in          # s: distance outward from inner GM surface
        self.depth = s if self.form == "fundus" else self.h - s                                            # mm below the pia
        d = self.depth; self.gm = (d >= 0) & (d <= self.h); self.wm = d > self.h; self.opp = d < -self.gap; self.csf = (d < 0) & ~self.opp
    def weights(self, depth0, fwhm):
        """PSF weight of every radius for voxels centred at the given depths (mm below pia) -> (centres, r)."""
        r0 = np.atleast_1d(depth0); r0 = (self.R - self.h / 2 + r0) if self.form == "fundus" else (self.R + self.h / 2 - r0)
        s = fwhm / 2.3548; x = self.r[None] * r0[:, None] / s ** 2
        w = self.r[None] / s ** 2 * np.exp(-(self.r[None] - r0[:, None]) ** 2 / (2 * s ** 2)) * i0e(x) * DZ
        return w / w.sum(1, keepdims=True), r0
    def tissue(self, depth0, fwhm):
        w, r0 = self.weights(depth0, fwhm); return {k: (w * getattr(self, k)).sum(1) for k in ("gm", "wm", "csf", "opp")}, r0
    def signal(self, scn, depth0, fwhm, t=T3, s0=S0, e_wm=E_WM, e_wm_change=0.):
        """Measured E at voxel centres: blur(S0*E) / blur(S0)."""
        w, r0 = self.weights(depth0, fwhm); t = np.atleast_1d(t); d = self.depth
        gm = self.gm | self.opp; z = np.where(self.gm, d / self.h, np.clip((-d - self.gap) / self.h, 0, 1))  # opposing bank: pia first
        E = np.zeros((d.size, t.size)); E[self.csf] = E_CSF; E[self.wm] = e_wm - e_wm_change * (1 - f_exp(t, TAU)); E[gm] = intrinsic(scn, self.reg, z[gm], t)
        base = np.where(gm, s0["gm"], np.where(self.wm, s0["wm"], s0["csf"])); return (w @ (base[:, None] * E)) / (w @ base)[:, None], r0
    def centres(self, part="all", n=41):
        """Voxel centres inside the ribbon; 'interior' = central 40 % of the thickness."""
        lo, hi = (0, 1) if part == "all" else (.30, .70); return (lo + (hi - lo) * (np.arange(n) + .5) / n) * self.h
    def parcel(self, scn, voxel, part="all", t=T3, **kw):
        E, r0 = self.signal(scn, self.centres(part), FWHM_PER_VOXEL * voxel, t, **kw); return (E * r0[:, None]).sum(0) / r0.sum()
    def outside(self, voxel, part="all"):
        """Share of baseline-weighted signal that comes from outside this ribbon, averaged over the chosen voxels."""
        T, r0 = self.tissue(self.centres(part), FWHM_PER_VOXEL * voxel); a = S0["gm"] * T["gm"]; o = S0["wm"] * T["wm"] + S0["csf"] * T["csf"] + S0["gm"] * T["opp"]
        return ((o / (a + o)) * r0).sum() / r0.sum()

def drop(E): return 100 * (1 - E[..., 1:] / E[..., :-1])        # percent signal lost in each interval, as in the briefing

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    for r in REG:
        rb = Ribbon(r); T, r0 = rb.tissue(rb.centres(), 2 * 2.3548 / 12 ** .5); m = {k: round(float((v * r0).sum() / r0.sum()), 3) for k, v in T.items()}
        print(r, "h %.2f" % rb.h, "2 mm box-equivalent fractions", m, "| C2 mask", {k: round(v, 3) for k, v in AN["C2_mask_fractions"][r].items()})
    obs = {r: AN["C2"][r]["2500"] for r in REG}
    for scn in "ABC":
        for v in (2.0, 1.0, .5):
            for part in ("all", "interior"):
                print(scn, v, part, {r: (Ribbon(r).parcel(scn, v, part).round(4).tolist(), drop(Ribbon(r).parcel(scn, v, part)).round(2).tolist()) for r in REG})
    print("observed", {r: ([round(obs[r][str(t)]["mean"], 4) for t in (12, 27, 45)]) for r in REG})
