"""Hand-built toy geometries (test-only; independent of Role 1's geometry.py)."""
import numpy as np


def sphere_row(c, r):
    c = np.asarray(c, float)
    return np.array([0, *c, *c, r, 0, 0, 0, 0.0])


def capsule_row(a, b, r):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    return np.array([1, *a, *b, r, *u, L])


def _seg_seg_dist(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-14 and e < 1e-14:
        return np.linalg.norm(r)
    if a < 1e-14:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-14:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-14 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return np.linalg.norm((p1 + s * d1) - (p2 + t * d2))


def _axis(row):
    return row[1:4], row[4:7]


def overlaps(r1, r2):
    a1, b1 = _axis(r1)
    a2, b2 = _axis(r2)
    return _seg_seg_dist(a1, b1, a2, b2) < r1[7] + r2[7]


def build(prims, soma=None, flag=None):
    """Returns dict of Geometry arrays for run_batch.  soma: list of soma sphere index per prim (or -1)."""
    P = np.array(prims, float)
    n = len(P)
    adj = [[j for j in range(n) if j != i and overlaps(P[i], P[j])] for i in range(n)]
    ptr = np.zeros(n + 1, np.int64)
    ptr[1:] = np.cumsum([len(a) for a in adj])
    idx = np.array([j for a in adj for j in a], np.int64)
    cid = -np.ones(n, np.int64)
    c = 0
    for i in range(n):
        if cid[i] < 0:
            stack = [i]
            cid[i] = c
            while stack:
                k = stack.pop()
                for j in adj[k]:
                    if cid[j] < 0:
                        cid[j] = c
                        stack.append(j)
            c += 1
    return dict(prims=P, nbr_ptr=ptr, nbr_idx=idx, cell_id=cid,
                soma_idx=np.array(soma if soma is not None else [-1] * n, np.int64),
                flag=np.array(flag if flag is not None else [0] * n, np.int8))


def inside_any(P, X):
    """Brute-force union membership; returns (inside bool (m,), first containing prim (m,))."""
    X = np.atleast_2d(X)
    ins = np.zeros((len(P), len(X)), bool)
    for i, row in enumerate(P):
        d = X - row[1:4]
        if row[0] < 0.5:
            ins[i] = (d ** 2).sum(1) <= row[7] ** 2
        else:
            s = np.clip(d @ row[8:11], 0, row[11])
            q = d - s[:, None] * row[8:11]
            ins[i] = (q ** 2).sum(1) <= row[7] ** 2
    return ins.any(0), ins.argmax(0)


def sample_union(P, n, rng):
    lo = (np.minimum(P[:, 1:4], P[:, 4:7]) - P[:, 7:8]).min(0)
    hi = (np.maximum(P[:, 1:4], P[:, 4:7]) + P[:, 7:8]).max(0)
    out, cnt, tot = [], 0, 0
    while cnt < n:
        X = lo + (hi - lo) * rng.random((max(4 * n, 1000), 3))
        tot += len(X)
        m, _ = inside_any(P, X)
        out.append(X[m])
        cnt += m.sum()
    X = np.concatenate(out)[:n]
    return X, inside_any(P, X)[1], (cnt / tot) * np.prod(hi - lo)


def radial_cell(n_proc, R=3.0, r=0.5, ell=4.0, d0=2.0):
    dirs = {2: [(1, 0, 0), (-1, 0, 0)],
            6: [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]}[n_proc]
    prims = [sphere_row((0, 0, 0), R)]
    for u in dirs:
        u = np.array(u, float)
        prims.append(capsule_row(d0 * u, (d0 + ell) * u, r))
    soma = [0] * len(prims)
    return build(prims, soma=soma)


def run(g, x0, prim0, D, ts, seed, batch, device="cpu", **kw):
    from ccv import engine
    return engine.run_batch(g["prims"], g["nbr_ptr"], g["nbr_idx"], g["cell_id"], g["soma_idx"], g["flag"],
                            x0, prim0, D, ts, seed, batch, device, **kw)
