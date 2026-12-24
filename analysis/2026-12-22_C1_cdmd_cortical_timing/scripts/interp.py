"""Within-support interpolation of a normalized shell curve S(b)/S0 at one diffusion time. b in ms/um^2.
Every method returns S (not log S) at the targets. Support check raises instead of extrapolating."""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
B19 = np.array([.05, .35, .8, 1.5, 2.4, 3.45, 4.75, 6.0])
B49 = np.array([.2, .95, 2.3, 4.25, 6.75, 9.85, 13.5, 17.8])
TARGETS = np.array([2.5, 5.0])

def _chk(b, t):
    if np.min(t) < b.min() or np.max(t) > b.max(): raise ValueError("extrapolation refused")

def _logfit(b, S, t, kind, x):
    """interpolate log S on coordinate x(b); the exact point S(0)=1 anchors the curve."""
    _chk(b, t)
    if np.any(S <= 0): raise ValueError("non-positive averaged signal")
    X, Y = np.r_[x(0.), x(b)], np.r_[0., np.log(S)]
    if kind == "lin": return np.exp(np.interp(x(t), X, Y))
    if kind == "pchip": return np.exp(PchipInterpolator(X, Y)(x(t)))
    return np.exp(CubicSpline(X, Y)(x(t)))

ident = lambda b: np.asarray(b, float)
def _use(b, S, bmax): k = b <= bmax; return b[k], S[k]
def loglin(b, S, t): return _logfit(b, S, t, "lin", ident)
def logpchip(b, S, t): return _logfit(*_use(b, S, 10.), t, "pchip", ident)
def logspline(b, S, t): return _logfit(*_use(b, S, 10.), t, "spline", ident)
def logspline_log1p(b, S, t): return _logfit(*_use(b, S, 10.), t, "spline", np.log1p)
def linS(b, S, t):
    """linear in signal: the only method defined for any sign"""
    _chk(b, t); return np.interp(t, b, S)
METHODS = dict(logspline_log1p=logspline_log1p, logspline=logspline, logpchip=logpchip, loglin=loglin, linS=linS)
