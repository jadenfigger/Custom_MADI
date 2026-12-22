"""Structural inspection of the Williamson et al. (2019, eLife 8:e51101) source data.

Feasibility audit only. This script establishes file integrity, variable layout,
coordinates, units, normalization and missingness. By design it does NOT:
  * compare signals across mixing times (no recovery curves, no differences),
  * compute matrix ranks, singular values, residuals, fits or test statistics,
  * select encoding regions.
Per-grid summaries are restricted to what is needed to establish scaling,
normalization, phasing and integrity.

Usage (from the repository root, with PYTHONDONTWRITEBYTECODE=1):
    python -I analysis/2026-12-16_williamson_dexsy_feasibility/inspect_dataset.py \
        data/external/williamson_2019_dexsy > \
        analysis/2026-12-16_williamson_dexsy_feasibility/inspection_output.txt
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.io as sio

GAMMA = 2.6752218744e8  # rad s^-1 T^-1, proton
G_STATIC = 15.3  # T/m, as published

MAT_FILES = [
    "elife-51101-fig3-data1-v2.mat",
    "elife-51101-fig4-data1-v2.mat",
    "elife-51101-fig1-data1-v2.mat",
    "elife-51101-fig1-data2-v2.mat",
    "elife-51101-fig2-data1-v2.mat",
    "elife-51101-fig6-data1-v2.mat",
    "elife-51101-fig7-data1-v2.mat",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_struct(o) -> bool:
    return hasattr(o, "_fieldnames")


def describe(o, name: str, ind: str = "", depth: int = 0, seen: set | None = None):
    """Recursive layout dump. Object arrays: describe first element, then
    report whether all elements share the same layout signature."""
    if seen is None:
        seen = set()
    if is_struct(o):
        print(f"{ind}{name}: struct fields={list(o._fieldnames)}")
        for fn in o._fieldnames:
            describe(getattr(o, fn), fn, ind + "  ", depth + 1, seen)
        return
    if isinstance(o, np.ndarray):
        if o.dtype == object:
            print(f"{ind}{name}: cell/struct-array shape={o.shape} n={o.size}")
            if o.size:
                sigs = {layout_sig(x) for x in o.flat}
                print(f"{ind}  distinct element layouts: {len(sigs)}")
                describe(o.flat[0], name + "[0]", ind + "  ", depth + 1, seen)
            return
        kind = "complex" if np.iscomplexobj(o) else o.dtype.kind
        extra = ""
        if o.dtype.kind in "fc" and o.size:
            fin = np.isfinite(o)
            extra = f" finite={int(fin.sum())}/{o.size}"
        elif o.dtype.kind in "U":
            extra = f" value={o.tolist()}"
        elif o.dtype.kind in "iu" and o.size <= 4:
            extra = f" value={o.ravel().tolist()}"
        print(f"{ind}{name}: ndarray shape={o.shape} dtype={o.dtype} kind={kind}{extra}")
        return
    print(f"{ind}{name}: {type(o).__name__} {o!r}"[:200])


def layout_sig(o) -> str:
    if is_struct(o):
        return "S(" + ",".join(f"{fn}:{layout_sig(getattr(o, fn))}" for fn in o._fieldnames) + ")"
    if isinstance(o, np.ndarray):
        if o.dtype == object:
            return f"O{o.shape}[" + ("|".join(sorted({layout_sig(x) for x in o.flat})) if o.size else "") + "]"
        return f"{o.dtype.kind}{o.shape}" if o.dtype.kind != "U" else "U"
    return type(o).__name__


def b_static_se(tau_s: np.ndarray) -> np.ndarray:
    """b of one static-gradient spin echo with half echo time tau (s): (2/3) g^2 G^2 tau^3, s/m^2."""
    return (2.0 / 3.0) * GAMMA**2 * G_STATIC**2 * tau_s**3


def header(p: Path) -> str:
    with open(p, "rb") as f:
        return f.read(116).decode("latin-1").strip()


def inspect_fig3(m):
    S = m["S"]
    print("\n## Figure 3 source data: full 2-D DEXSY")
    print(f"S shape={S.shape}  (struct array; one element per specimen)")
    s0 = S.flat[0]
    t1 = np.asarray(s0.taulist1, float).ravel()
    t2 = np.asarray(s0.taulist2, float).ravel()
    b1 = np.asarray(s0.b1Axis, float).ravel()
    b2 = np.asarray(s0.b2Axis, float).ravel()
    print("\n### Encoding coordinates (specimen 0)")
    np.set_printoptions(linewidth=160, precision=6, suppress=False)
    print("taulist1 =", t1)
    print("taulist2 =", t2)
    print("diff(taulist1) unique (rounded 1e-9):", np.unique(np.round(np.diff(t1), 9)))
    print("diff(taulist2) unique (rounded 1e-9):", np.unique(np.round(np.diff(t2), 9)))
    print("taulist2 - taulist1 unique (rounded 1e-9):", np.unique(np.round(t2 - t1, 9)))
    print("b1Axis =", b1)
    print("b2Axis =", b2)
    for unit, scale in [("ms", 1e-3), ("s", 1.0)]:
        pred1 = b_static_se(t1 * scale)
        pred2 = b_static_se(t2 * scale)
        r1 = b1 / pred1
        r2 = b2 / pred2
        print(f"if tau in {unit}: b1Axis / [(2/3)gamma^2 G^2 tau^3 in s/m^2] range [{r1.min():.6g}, {r1.max():.6g}];"
              f" b2: [{r2.min():.6g}, {r2.max():.6g}]")
    print("coordinates identical across specimens:",
          all(np.array_equal(np.asarray(S.flat[j].taulist1), np.asarray(s0.taulist1))
              and np.array_equal(np.asarray(S.flat[j].taulist2), np.asarray(s0.taulist2))
              and np.array_equal(np.asarray(S.flat[j].b1Axis), np.asarray(s0.b1Axis))
              and np.array_equal(np.asarray(S.flat[j].b2Axis), np.asarray(s0.b2Axis))
              for j in range(S.size)))

    print("\n### Specimen / repeat / mixing-time inventory")
    print("idx | sample | MixingTimelist (ms) | n_sets | n_tm per set")
    grid_hashes = {}
    corner_vals = []
    rows = []
    for j in range(S.size):
        s = S.flat[j]
        tm = np.asarray(s.MixingTimelist, float).ravel()
        sets = s.set
        ntm = [np.asarray(st.MixingTime).size for st in sets.flat]
        print(f"{j} | {np.asarray(s.sample).ravel()[0]} | {tm.tolist()} | {sets.size} | {ntm}")
        for r, st in enumerate(sets.flat):
            for k, g in enumerate(np.asarray(st.MixingTime).flat):
                I = np.asarray(g.I)
                Q = np.asarray(g.ImagI)
                snr = np.asarray(g.SNR).ravel()
                h = hashlib.sha256(I.tobytes() + Q.tobytes()).hexdigest()[:16]
                grid_hashes.setdefault(h, []).append((j, r, k))
                imax = np.unravel_index(np.nanargmax(I), I.shape)
                corner_vals.append(I[0, 0])
                rows.append((j, r, k, tm[k] if k < tm.size else np.nan, I.shape, I.dtype, np.iscomplexobj(I),
                             int(np.isfinite(I).sum()), int(np.isfinite(Q).sum()),
                             float(I[0, 0]), tuple(int(x) for x in imax), float(np.nanmax(I)),
                             int((I < 0).sum()), float(np.nanmean(Q)), float(np.nanstd(Q, ddof=1)),
                             snr.tolist(), h))
    print("\n### Per-grid structural summary (no cross-mixing-time comparison)")
    print("spec rep tmidx tm_ms | shape dtype complex | finite I/Q | I[0,0] | argmax(I) | max(I) | n(I<0) |"
          " mean(ImagI) | sd(ImagI) | stored SNR | hash16")
    for row in rows:
        (j, r, k, tm, shp, dt, cpx, fI, fQ, c00, am, mx, nneg, qm, qs, snr, h) = row
        print(f"{j:2d} {r} {k} {tm:6.1f} | {shp} {dt} {cpx} | {fI}/{fQ} | {c00:.6f} | {am} | {mx:.6f} | {nneg:3d} |"
              f" {qm:+.5f} | {qs:.5f} | {snr} | {h}")
    dup = {h: v for h, v in grid_hashes.items() if len(v) > 1}
    print(f"\nTotal grids: {len(rows)}; distinct (I,ImagI) payloads: {len(grid_hashes)}; duplicated payloads: {dup}")
    cv = np.asarray(corner_vals)
    print(f"I[0,0] == 1 exactly in {int((cv == 1.0).sum())}/{cv.size} grids;"
          f" pooled range of I[0,0] over all grids [{cv.min():.6f}, {cv.max():.6f}]")
    print("argmax(I) at (0,0) in", sum(1 for r in rows if r[10] == (0, 0)), "/", len(rows), "grids")


def inspect_generic(m, label):
    print(f"\n## {label}")
    for k, v in m.items():
        if k.startswith("__"):
            continue
        describe(v, k)
        if isinstance(v, np.ndarray) and v.dtype == object:
            for j, el in enumerate(v.flat):
                if is_struct(el) and "sample" in el._fieldnames:
                    print(f"  [{j}] sample = {np.asarray(el.sample).ravel().tolist()}")


def inspect_fig4(m):
    S = m["S"]
    print("\n## Figure 4 source data: rapid (four-point) exchange, per-element detail")
    for j in range(S.size):
        s = S.flat[j]
        tm = np.asarray(s.MixingTimelist, float).ravel()
        print(f"[{j}] sample={np.asarray(s.sample).ravel().tolist()} MixingTimelist={tm.tolist()} "
              f"nIdecay={np.asarray(s.nIdecay).ravel().tolist()} IntList shape={np.asarray(s.IntList).shape}")
        if j == 0:
            print("    IntList (row = point index?, col = tm):")
            print(np.asarray(s.IntList))
        T = s.T
        describe(T, "T", "    ")


def main():
    d = Path(sys.argv[1])
    print("# Williamson 2019 DEXSY feasibility audit: structural inspection")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}")
    print("\n## File integrity")
    for fn in MAT_FILES:
        p = d / fn
        print(f"{fn}: bytes={p.stat().st_size} sha256={sha256(p)}")
        print(f"   header: {header(p)}")
        print(f"   whosmat: {sio.whosmat(str(p))}")
    load = lambda fn: sio.loadmat(str(d / fn), squeeze_me=False, struct_as_record=False)
    m3 = load(MAT_FILES[0])
    print("\n## Figure 3 full layout (first element; layout uniformity reported)")
    describe(m3["S"], "S")
    inspect_fig3(m3)
    inspect_fig4(load(MAT_FILES[1]))
    for fn in MAT_FILES[2:]:
        inspect_generic(load(fn), fn)


if __name__ == "__main__":
    main()
