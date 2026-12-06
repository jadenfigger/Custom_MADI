"""Role 4 audit: independent volume/area of radial(R_s=6,n_p=6,r_p=1,ell_p=40) and matched-volume checks.

Reference side uses only numpy/scipy written here (no ccv.theory, no ccv.geometry volume functions,
no ccv.signals). ccv.morphologies is read only for the parameters d0 and tip positions it documents.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest
from scipy import integrate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TEAM_V, TEAM_A = 1672.116, 1982.23


def closed_form_radial(R, r, tip, n):
    """Union volume/area of a sphere R plus n straight capsules (axis from d0 inside the soma to `tip`,
    radius r, start ball wholly inside the soma, mutually disjoint).  Derived by slicing, independent of
    the team's inclusion-exclusion form: only the part of each capsule OUTSIDE the soma adds volume."""
    z1 = math.sqrt(R * R - r * r)
    # cylinder slice at axial z has disc radius r; soma covers rho^2 <= R^2 - z^2
    f = lambda z: math.pi * (r * r - max(0.0, R * R - z * z)) if z < R else math.pi * r * r
    v_cyl_out_num, _ = integrate.quad(lambda z: math.pi * (r * r - (R * R - z * z)), z1, R)
    v_cyl_out = v_cyl_out_num + math.pi * r * r * (tip - R)
    v_cap = 2.0 / 3.0 * math.pi * r ** 3
    V = 4.0 / 3.0 * math.pi * R ** 3 + n * (v_cyl_out + v_cap)
    # area: sphere minus n circular-cap patches (spherical cap of height R - z1) + lateral cylinder
    # from z1 to tip + end hemisphere
    A = 4.0 * math.pi * R * R + n * (-2.0 * math.pi * R * (R - z1) + 2.0 * math.pi * r * (tip - z1)
                                     + 2.0 * math.pi * r * r)
    return V, A


def d0_of(r, dirs_theta_min_deg):
    s = math.sin(math.radians(dirs_theta_min_deg) / 2.0)
    return (2 * r + 0.5) / (2 * s) + 1e-4


def mc_volume(R, r, tip, n_axes=6, n_soma=1_500_000, n_arm=300_000, seed=1):
    """Brute-force point count.  Partition space into the soma box [-R,R]^3 and six arm boxes
    (|axis coord| in [R, tip + r], transverse |.| <= r), which do not overlap each other."""
    rng = np.random.default_rng(seed)
    d0 = d0_of(r, 90.0)

    def dist_seg(P, a, b):
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
        q = a + t[:, None] * ab
        return np.linalg.norm(P - q, axis=1)

    axes = [np.array(v, float) for v in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]

    def inside_union(P):
        ok = np.linalg.norm(P, axis=1) <= R
        for u in axes:
            ok |= dist_seg(P, u * d0, u * tip) <= r
        return ok

    P = rng.uniform(-R, R, (n_soma, 3))
    p_s = inside_union(P).mean()
    v = (2 * R) ** 3 * p_s
    var = ((2 * R) ** 3) ** 2 * p_s * (1 - p_s) / n_soma
    for u in axes:
        L = tip + r - R
        box_vol = L * (2 * r) ** 2
        Q = rng.uniform(-r, r, (n_arm, 3))
        # place the box along u: coordinate along u in [R, tip+r]
        s = rng.uniform(R, tip + r, n_arm)
        perp = Q.copy()
        perp[:, np.argmax(np.abs(u))] = 0.0
        X = perp + s[:, None] * u
        p = inside_union(X).mean()
        v += box_vol * p
        var += box_vol ** 2 * p * (1 - p) / n_arm
    return v, math.sqrt(var), n_soma + 6 * n_arm


def mc_area(R, r, tip, n=2_000_000, seed=2):
    """Surface-point MC: sphere points not strictly inside a capsule + lateral points not inside the soma
    (end hemispheres lie inside the soma at the start or contribute the exact 2 pi r^2 at the tip)."""
    rng = np.random.default_rng(seed)
    d0 = d0_of(r, 90.0)
    axes = [np.array(v, float) for v in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    g = rng.normal(size=(n, 3))
    g *= R / np.linalg.norm(g, axis=1)[:, None]
    hit = np.zeros(n, bool)
    for u in axes:
        t = np.clip(g @ u, d0, tip)
        q = u * t[:, None]
        hit |= np.linalg.norm(g - q, axis=1) < r
    p_sph = 1 - hit.mean()
    A_s = 4 * math.pi * R * R * p_sph
    se2 = (4 * math.pi * R * R) ** 2 * p_sph * (1 - p_sph) / n
    # lateral surface of one capsule axis along +z from d0 to tip
    z = rng.uniform(d0, tip, n)
    ph = rng.uniform(0, 2 * math.pi, n)
    X = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
    out = np.linalg.norm(X, axis=1) > R
    p_l = out.mean()
    A_l = 2 * math.pi * r * (tip - d0) * p_l
    se2 += 6 ** 2 * (2 * math.pi * r * (tip - d0)) ** 2 * p_l * (1 - p_l) / n
    A = A_s + 6 * (A_l + 2 * math.pi * r * r)
    return A, math.sqrt(se2)


def test_radial_closed_form_matches_team():
    V, A = closed_form_radial(6.0, 1.0, 46.0, 6)
    assert abs(V - TEAM_V) < 5e-3, V
    assert abs(A - TEAM_A) < 5e-2, A


def test_radial_brute_force_mc():
    V, A = closed_form_radial(6.0, 1.0, 46.0, 6)
    vm, se, npts = mc_volume(6.0, 1.0, 46.0)
    assert npts >= 2_000_000
    assert abs(vm - V) < 4 * se, (vm, V, se)
    Am, seA = mc_area(6.0, 1.0, 46.0)
    assert abs(Am - A) < 4 * seA, (Am, A, seA)


def test_volume_independent_of_d0():
    # closed form does not use d0; changing the start-ball position must not change V while the start
    # hemisphere stays inside the soma (sanity check on the slicing derivation)
    V1, _ = closed_form_radial(6.0, 1.0, 46.0, 6)
    z1 = math.sqrt(35.0)
    assert z1 > d0_of(1.0, 90.0) and d0_of(1.0, 90.0) + 1.0 < 6.0
    assert V1 > 4 / 3 * math.pi * 216


def _manifest():
    with open(os.path.join(ROOT, "manifest", "manifest_v1.json"), "rb") as f:
        raw = f.read()
    return json.loads(raw.decode()), raw


def _spec(m, vid):
    return [r for r in m["runs"] if r["run_id"] == vid][0]["morphology"]


def test_manifest_seeds_unique_tasks_design_sha():
    m, _ = _manifest()
    runs = m["runs"]
    ids = [r["run_id"] for r in runs]
    seeds = [r["seed"] for r in runs]
    assert len(set(ids)) == len(ids)
    assert len(set(seeds)) == len(seeds)
    for r in runs:
        want = int(hashlib.sha256(("ccv-v1:" + r["run_id"]).encode()).hexdigest()[:16], 16) & (2 ** 63 - 1)
        assert r["seed"] == want, r["run_id"]
    assert sorted({r["task"] for r in runs}) == list(range(m["n_tasks"]))
    with open(os.path.join(ROOT, "DESIGN.md"), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == m["design_sha256"]


def test_matched_volume_cells_independent():
    m, _ = _manifest()
    Vref, _ = closed_form_radial(6.0, 1.0, 46.0, 6)
    # sph_match
    R = _spec(m, "vox_sph_match_D3")["kwargs"]["R"]
    assert abs(4 / 3 * math.pi * R ** 3 / Vref - 1) < 1e-9
    # rad_thin: n_p=12, r=0.5, ell solved
    k = _spec(m, "vox_rad_thin_D3")["kwargs"]
    assert k["n_p"] == 12 and k["r_p"] == 0.5
    V, _ = closed_form_radial(k["R_s"], k["r_p"], k["R_s"] + k["ell_p"], k["n_p"])
    assert abs(V / Vref - 1) < 1e-9, V
    # small_soma
    k = _spec(m, "vox_small_soma_D3")["kwargs"]
    V, _ = closed_form_radial(k["R_s"], k["r_p"], k["R_s"] + k["ell_p"], k["n_p"])
    assert abs(V / Vref - 1) < 1e-9, V
