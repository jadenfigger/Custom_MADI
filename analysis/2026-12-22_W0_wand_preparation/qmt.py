"""qMT: T1/B1 by DESPOT1-HIFI (Deoni 2007) and the Ramani (2002) CW-power-equivalent two-pool model, as published for this
protocol (Koller 2021; WAND ses-02). Signal equation and pulse follow qMRLab (SPGR_R_fun, Hann-apodised Gaussian).

Free: pool-size ratio F and T2 of the free pool. Fixed for stability (6 distinct contrasts only): exchange kr, bound-pool T2r, R1r=1/s.
Reported: BPF = F/(1+F), a myelin-SENSITIVE bound-pool fraction; not a myelin volume. Saturation-pulse shape is not published
(assumption), which scales BPF by a factor common to everyone.
"""
import numpy as np
TR, TRF = .055, .01536; TR_SP, TI = .004, .45; FA_SP = np.deg2rad([3, 4, 5, 6, 7, 9, 13, 18.]); FA_IR = np.deg2rad(5.); NPE_IR = 104
KR, T2R, R1R = 15.9, 1.092e-5, 1.0   # shared constants: joint fit of R1-binned tissue averages (pilot sub-01187; residual rms 0.0019)

def w1cw_per_deg(bw=None):
    """CW power-equivalent amplitude (rad/s) per degree of nominal flip angle; Hann-apodised Gaussian of TRF."""
    t = np.linspace(0, TRF, 20001); s2 = (TRF/7.434)**2 if bw is None else 2*np.log(2)/(np.pi*bw)**2
    p = np.exp(-(t-TRF/2)**2/(2*s2)) * .5*(1-np.cos(2*np.pi*t/TRF)); w = np.deg2rad(1.)*p/np.trapezoid(p, t)
    return np.sqrt(np.trapezoid(w**2, t)/TR)

_x, _w = np.polynomial.legendre.leggauss(4000); _u = .5*(_x+1); _w = .5*_w
def lineshape(df, T2r=T2R):
    d = np.asarray(df, float).copy(); near = d <= 1500; d[near] = 1.6e-4*d[near]**2+1140   # qMRLab near-resonance rule
    a = np.abs(3*_u**2-1); return (np.sqrt(2/np.pi)*T2r/a*np.exp(-2*(2*np.pi*d[..., None]*T2r/a)**2)*_w).sum(-1)

def r1free(R1, F, kr=KR, R1r=R1R):
    """Free-pool R1 from observed R1 (Henkelman 1993), as in qMRLab computeR1."""
    kf = kr*F; return R1 - kf*(R1r-R1)/(R1r-R1+kr)

def ramani(F, T2f, R1, w1, df, kr=KR, T2r=T2R):
    """F, T2f, R1: (n,); w1 (n, m) CW amplitude; df (m,). Returns S/S0."""
    F, T2f, R1 = (np.asarray(v, float)[:, None] for v in (F, T2f, R1)); R1f = r1free(R1, F, kr)
    WB = np.pi*w1**2*lineshape(df, T2r)[None]; WF = (w1/(2*np.pi*df[None]))**2/(R1f*T2f); q = kr*F/R1f
    return (R1R*q+WB+R1R+kr)/(q*(R1R+WB)+(1+WF)*(WB+R1R+kr))

def fit(Y, R1, B1, FA, df, n_iter=40, kr=KR, T2r=T2R, bw=None, tr=None):
    """Y (n, m) MT-weighted / MT-off. Gauss-Newton (LM) in log parameters with bounds. Returns F, T2f, rmse."""
    w1 = w1cw_per_deg(bw)*FA[None]*B1[:, None]*(1 if tr is None else np.sqrt(TR/np.asarray(tr))[None]);   # tr: actual repetition time of each volume
    lo, hi = np.log([1e-3, 2e-3]), np.log([.5, .5]); n = len(Y)
    x = np.tile(np.log([.08, .03]), (n, 1)); lam = np.full(n, 1e-2); f = lambda x: ramani(np.exp(x[:, 0]), np.exp(x[:, 1]), R1, w1, df, kr, T2r)
    r = f(x)-Y; c = (r**2).sum(1)
    for _ in range(n_iter):
        y0 = r+Y; J = np.stack([(f(x+np.eye(2)[k]*1e-4)-y0)/1e-4 for k in (0, 1)], -1); A = np.einsum('nmi,nmj->nij', J, J); g = np.einsum('nmi,nm->ni', J, r)
        A = A + (lam[:, None, None]*np.einsum('nii->ni', A)[:, :, None]+1e-12)*np.eye(2); xn = np.clip(x-np.linalg.solve(A, g[..., None])[..., 0], lo, hi); rn = f(xn)-Y; cn = (rn**2).sum(1); k = cn < c
        x[k], r[k], c[k] = xn[k], rn[k], cn[k]; lam = np.where(k, lam*.3, lam*8).clip(1e-9, 1e6)
    return np.exp(x[:, 0]), np.exp(x[:, 1]), np.sqrt(c/Y.shape[1])

def spgr(M0, R1, a, tr=TR_SP): E = np.exp(-tr*R1); return M0*np.sin(a)*(1-E)/(1-E*np.cos(a))

def hifi(S, SIR, b1grid=np.arange(.5, 1.51, .02), inv_eff=.97):
    """Per voxel (S (n,8), SIR (n,)): for each trial B1, linear DESPOT1 fit then SPGR + IR misfit; returns R1, B1, M0. B1 is noisy per voxel:
    smooth it, then call t1_given_b1. IR model: Deoni 2007, effective repetition TI + readout."""
    n = len(S); best = np.full(n, np.inf); out = np.zeros((3, n))
    for b in b1grid:
        R1, M0 = despot1(S, np.full(n, b)); m = spgr(M0[:, None], R1[:, None], FA_SP[None]*b); trr = TI+NPE_IR*TR_SP
        ir = np.abs(M0*np.sin(FA_IR*b)*(1-(1-np.cos(inv_eff*np.pi))*np.exp(-TI*R1)+np.exp(-trr*R1))); c = ((m-S)**2).sum(1)+(ir-SIR)**2
        k = np.isfinite(c) & (c < best); best[k] = c[k]; out[0, k], out[1, k], out[2, k] = R1[k], b, M0[k]
    return out

def despot1(S, B1, n_iter=6):
    """Iteratively reweighted linear DESPOT1 (Chang 2008 weights). S (n, 8), B1 (n,)."""
    a = FA_SP[None]*B1[:, None]; y, x = S/np.sin(a), S/np.tan(a); w = np.ones_like(S)
    for _ in range(n_iter):
        sw = w.sum(1); mx, my = (w*x).sum(1)/sw, (w*y).sum(1)/sw; E = ((w*(x-mx[:, None])*(y-my[:, None])).sum(1)/(w*(x-mx[:, None])**2).sum(1)).clip(.9, .99995)
        w = (np.sin(a)/(1-E[:, None]*np.cos(a)))**2
    return -np.log(E)/TR_SP, (my-E*mx)/(1-E)
