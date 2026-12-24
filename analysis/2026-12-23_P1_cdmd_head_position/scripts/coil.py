"""Local diffusion-weighting scale from the coil field recovered in a2_isocentre.py. A coil's field is G*(r + u(r)), so the effective gradient is
(I + du/dr)^T g and b scales as |.|^2; averaged over directions: trace(L L^T)/3."""
import json, numpy as np
from p1common import RES
from a2_isocentre import basis
CO = np.array(json.load(open(RES/"isocentre.json"))["coef_centre0_L7"])[:-1]
def u(r):
    o = np.zeros_like(r, float)
    for (ax, q), c in zip(basis(r, 7), CO): o[:, ax] += c*q
    return o
def jac(r, h=.5):
    r = np.asarray(r, float); L = np.zeros((len(r), 3, 3))
    for j in range(3): d = np.zeros(3); d[j] = h; L[:, :, j] = (u(r + d) - u(r - d))/(2*h)
    return L + np.eye(3)
def bscale(r): L = jac(r); return (L**2).sum((1, 2))/3
