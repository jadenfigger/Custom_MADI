"""C2: signal collisions in the coarse library.

For each arm, entry pairs closer than thr in signal space (thr in {sigma_m*sqrt(n_shells), sigma_m}) are found with a
cKDTree, turned into a graph, and summarised by connected components (chaining inflates these) and by the per-entry
direct-neighbourhood spread of rho (log10), V (log10) and kio.  Cross-reference: tier1 voxel A8 posterior means are
mapped to the nearest coarse entry (scaled log rho, log V, kio/37.6) and that entry's neighbourhood rho-span under each
arm is Spearman-correlated with the voxel's own rho_sd/rho_mean under that arm.
Writes outputs/c2_collisions.csv, c2_neighbourhood.csv, c2_crossref.csv.
Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s6_collisions.py  [--crossref-only reuses outputs/c2_nbspans.npz
to refresh the tier1 cross-reference when more voxels exist]
"""
from __future__ import annotations

import contextlib
import io
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import core as K

T0 = time.time()
THRS = ["sigma*sqrt(n)", "sigma"]


def cands(arm):
    with contextlib.redirect_stdout(io.StringIO()):
        return K.candidates(arm, lib_path=K.LIB_COARSE)


def seg_minmax(order_key, vals, n):
    """min/max of vals grouped by integer key in [0,n) (every key present)."""
    o = np.argsort(order_key, kind="stable")
    k = order_key[o]
    starts = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    assert len(starts) == n
    v = vals[o]
    return np.minimum.reduceat(v, starts), np.maximum.reduceat(v, starts), starts


def spans_by_group(key, n, logrho, logV, kio, idx=None):
    out = []
    for x, lg in ((logrho, True), (logV, True), (kio, False)):
        mn, mx, _ = seg_minmax(key, x if idx is None else x[idx], n)
        out.append((mx - mn) / np.log(10) if lg else mx - mn)
    return out  # rho_span_log10, V_span_log10, kio_span


def main(crossref_only=False):
    if crossref_only:
        zz = np.load(K.OUT / 'c2_nbspans.npz')
        nb_rho = {tuple(k.split('|')): zz[k] for k in zz.files}
        coll = neigh = None
        return crossref(nb_rho, coll, neigh)
    P0 = cands("A8_all")[2]
    n = len(P0["kio"])
    logrho, logV, kio = P0["logrho"], P0["logV"], P0["kio"]
    gm = (P0["V"] >= 0.2) & (P0["V"] <= 5) & (P0["rho"] >= 0.1) & (P0["rho"] <= 5) & (kio <= 130)
    print(f"coarse library entries {n}; GM-box entries {gm.sum()}")
    coll, neigh = [], []
    nb_rho = {}
    for arm in K.ARMS:
        L = cands(arm)[0]
        ns = L.shape[1]
        tree = cKDTree(L)
        sq = (L ** 2).sum(1)
        for tname, thr in zip(THRS, (K.SIGMA_M * np.sqrt(ns), K.SIGMA_M)):
            # memory-lean: chunked exact distance test; neighbourhood spans computed on the fly, edges kept as int32
            npair = (tree.count_neighbors(tree, thr) - n) // 2
            deg = np.zeros(n, np.int64)
            nr = np.zeros(n); nv = np.zeros(n); nk = np.zeros(n)
            ei, ej = [], []
            for s0 in range(0, n, 400):
                s1 = min(n, s0 + 400)
                d2 = sq[s0:s1, None] + sq[None, :] - 2 * L[s0:s1] @ L.T
                m = d2 < thr ** 2          # includes self
                deg[s0:s1] = m.sum(1) - 1
                for x, out, lg in ((logrho, nr, True), (logV, nv, True), (kio, nk, False)):
                    hi = np.where(m, x[None, :], -np.inf).max(1)
                    lo = np.where(m, x[None, :], np.inf).min(1)
                    out[s0:s1] = (hi - lo) / (np.log(10) if lg else 1)
                ii, jj = np.nonzero(m)
                keep_ = (ii + s0) < jj      # upper triangle only
                ei.append((ii[keep_] + s0).astype(np.int32)); ej.append(jj[keep_].astype(np.int32))
                del d2, m
            ei = np.concatenate(ei); ej = np.concatenate(ej)
            assert abs(len(ei) - npair) <= max(5, 1e-4 * npair), (len(ei), npair)   # float rounding at the edge
            npair = len(ei)
            g = coo_matrix((np.ones(len(ei), np.int8), (ei, ej)), shape=(n, n)).tocsr()
            del ei, ej
            nc, lab = connected_components(g, directed=False)
            del g
            sizes = np.bincount(lab, minlength=nc)
            rs, vs, ks = spans_by_group(lab, nc, logrho, logV, kio)
            big = int(np.argmax(sizes))
            wmed = lambda x: float(x[np.argsort(x)][np.searchsorted(np.cumsum(sizes[np.argsort(x)]), sizes.sum() / 2)])
            top5 = np.sort(sizes)[::-1][:5]
            coll.append(dict(arm=arm, thr_name=tname, thr=thr, n_shells=ns, n_pairs=npair, n_components=nc,
                             top5_sizes=" ".join(map(str, top5)), frac_with_neighbour=float((deg > 0).mean()),
                             frac_GM_with_neighbour=float((deg[gm] > 0).mean()),
                             largest_rho_log10span=rs[big], largest_V_log10span=vs[big], largest_kio_span=ks[big],
                             wmedian_rho_log10span=wmed(rs), wmedian_V_log10span=wmed(vs), wmedian_kio_span=wmed(ks)))
            nb_rho[(arm, tname)] = nr
            for sel, sname in ((np.ones(n, bool), "all"), (gm, "GM_box")):
                rec = dict(arm=arm, thr_name=tname, set=sname, n_entries=int(sel.sum()),
                           mean_degree=float(deg[sel].mean()), median_degree=float(np.median(deg[sel])))
                for nm, x in (("rho_log10span", nr), ("V_log10span", nv), ("kio_span", nk)):
                    rec[f"{nm}_median"] = float(np.median(x[sel]))
                    rec[f"{nm}_p90"] = float(np.percentile(x[sel], 90))
                neigh.append(rec)
            print(f"{arm} {tname}: pairs {npair}, comps {nc}, t={time.time() - T0:.0f}s", flush=True)
    coll = pd.DataFrame(coll)
    neigh = pd.DataFrame(neigh)
    np.savez(K.OUT / 'c2_nbspans.npz', **{f'{a}|{t}': v for (a, t), v in nb_rho.items()})
    coll.to_csv(K.OUT / "c2_collisions.csv", index=False)
    neigh.to_csv(K.OUT / "c2_neighbourhood.csv", index=False)

    crossref(nb_rho, coll, neigh)


def crossref(nb_rho, coll, neigh):
    P0 = cands('A8_all')[2]
    n = len(P0['kio'])
    logrho, logV, kio = P0['logrho'], P0['logV'], P0['kio']
    # ---- cross-reference with tier1 voxels
    z = np.load(K.OUT / "tier1_voxels.npz", allow_pickle=True)
    stats = list(z["stats"])
    arms = list(z["arms"])
    d = z["data"]
    sub = z["meta"][:, 0].astype(int)
    reg = z["meta"][:, 1].astype(int)
    nsub = len(np.unique(sub))
    print(f"tier1_voxels: {d.shape[0]} voxels, {nsub} distinct subjects ({sorted(set(sub))}); "
          f"{'COMPLETE' if nsub == 14 else 'INCOMPLETE'}")
    a8 = arms.index("A8_all")
    g = lambda st, a: d[:, a, stats.index(st)]
    xs = np.array([np.log(g("rho_mean", a8)), np.log(g("V_mean", a8)), g("kio_mean", a8) / 37.6]).T
    ok = np.isfinite(xs).all(1)
    X = np.stack([logrho, logV, kio / 37.6], 1)
    _, near = cKDTree(X).query(xs[ok])
    print(f"voxel A8 mean units check: rho_mean median {np.nanmedian(g('rho_mean', a8)):.3f}, V_mean median "
          f"{np.nanmedian(g('V_mean', a8)):.3f}, kio_mean median {np.nanmedian(g('kio_mean', a8)):.2f}")
    rows = []
    for arm in K.ARMS:
        a = arms.index(arm)
        rel = (g("rho_sd", a) / g("rho_mean", a))[ok]
        for tname in THRS:
            span = nb_rho[(arm, tname)][near]
            for rname, m in [("all", np.ones(ok.sum(), bool))] + [(K.GM[r], reg[ok] == r) for r in range(5)]:
                if m.sum() > 5 and np.ptp(span[m]) > 0:
                    rho_, p = spearmanr(span[m], rel[m])
                else:
                    rho_, p = np.nan, np.nan
                rows.append(dict(arm=arm, thr_name=tname, region=rname, n_vox=int(m.sum()), n_subjects=nsub,
                                 spearman=rho_, p=p, median_nb_rho_log10span=float(np.median(span[m])),
                                 median_voxel_rho_rel_sd=float(np.median(rel[m])),
                                 frac_nearest_entry_isolated=float((span[m] == 0).mean())))
    cr = pd.DataFrame(rows)
    cr.to_csv(K.OUT / "c2_crossref.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\n=== c2_collisions (components) ===")
    print(coll.round(4).to_string(index=False)) if coll is not None else None
    print("\n=== c2_neighbourhood (direct-neighbour spreads) ===")
    print(neigh.round(4).to_string(index=False)) if neigh is not None else None
    print("\n=== c2_crossref (all regions pooled, then per region) ===")
    print(cr[cr.region == "all"].round(4).to_string(index=False))
    print(cr[cr.region != "all"].pivot_table(index=["arm", "thr_name"], columns="region", values="spearman").round(3).to_string())
    print(f"\nruntime {time.time() - T0:.0f}s")


if __name__ == "__main__":
    import sys
    main(crossref_only="--crossref-only" in sys.argv)
