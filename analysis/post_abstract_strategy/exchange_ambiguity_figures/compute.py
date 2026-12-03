"""FIG4 numbers: posterior and library-PCA quantities behind the exchange-ambiguity figures.

Read-only on the library and the window-test CSV. Writes CSVs into this folder.
Uses the all-b rhoV2x library through probes/pas.py (Lib, loglik, SIGMA_M).
Signal: CDMD mag-mag 2nd-moment, cortex-like tail column (class-median signal, not a voxel).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "analysis/post_abstract_strategy/probes"))
from pas import Lib, loglik, SIGMA_M  # noqa: E402

LIB = ROOT / "analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz"
SIG = ROOT / "analysis/post_abstract_strategy/work/window_test_matched_signals.csv"
COL = "CDMD mag mag 2nd-moment [cortex-like tail]"
D19 = [(19, 1500), (19, 2400), (19, 3450), (19, 4750), (19, 6000)]
D49 = [(49, 2300), (49, 4250), (49, 6750), (49, 9850)]
ALL9 = D19 + D49
GM_BOX = dict(V=(0.2, 5.0), rho=(0.1, 5.0), kio_max=130.0)


def read_signal():
    df = pd.read_csv(SIG, index_col=0)
    s = {}
    for lab, val in df[COL].items():
        parts = lab.split()          # e.g. "b1500 short"
        b = int(parts[0][1:]); dl = parts[1]
        s[(19 if dl == "short" else 49, b)] = float(val)
    return {k: s[k] for k in ALL9}


def posterior(lib, shells, m):
    """Joint posterior weights over library entries (prior = lib.q, Gaussian at SIGMA_M, fixed amplitude)."""
    L = lib.signals(shells)
    ll = loglik(np.asarray([m]), L, SIGMA_M)[0]
    w = lib.q * np.exp(ll - ll.max())
    return w / w.sum()


def summarise(lib, w, name):
    lnV = np.log(lib.V); lnr = np.log(lib.rho); k = lib.kio
    def mom(x):
        m = (w * x).sum(); return m, np.sqrt((w * (x - m) ** 2).sum())
    out = {"arm": name}
    for lab, x in [("kio", k), ("lnV", lnV), ("lnrho", lnr), ("rho", lib.rho), ("V", lib.V)]:
        m, sd = mom(x); out[f"{lab}_mean"] = m; out[f"{lab}_sd"] = sd
    out["rho_relsd"] = out["rho_sd"] / out["rho_mean"]
    out["V_relsd"] = out["V_sd"] / out["V_mean"]
    out["kio_relsd"] = out["kio_sd"] / max(out["kio_mean"], 1e-9)
    return out


def nominal_entries(key="nominal_Vs"):
    """Nominal (grid-node) V or rho for each entry of Lib, using the same filter as probes/pas.py Lib."""
    z = np.load(LIB)
    ok = (~z["is_free_water"]) & (z["vis"] >= 0.40) & (z["vis"] <= 0.99)
    return z[key][ok].astype(float)


def ridge_map(lib, w):
    """2-D (lnV, kio) mass: sum over rho, binned on the NOMINAL refined V nodes (one bin per node)."""
    key = np.round(nominal_entries("nominal_Vs"), 6)
    assert len(key) == lib.N
    Vn = np.unique(key); kn = np.unique(lib.kio)
    iv = np.searchsorted(Vn, key); ik = np.searchsorted(kn, lib.kio)
    M = np.zeros((len(Vn), len(kn)))
    np.add.at(M, (iv, ik), w)
    return Vn, kn, M


def hpd_threshold(M, mass=0.90):
    """Density level such that cells above it hold `mass` of total weight."""
    f = np.sort(M.ravel())[::-1]
    c = np.cumsum(f)
    return f[np.searchsorted(c, mass * c[-1])]


def ridge_orientation(Vn, kn, M, thr):
    """Weighted principal axis of the 90% region in (lnV, kio) raw units; returns slope d kio / d lnV."""
    iv, ik = np.nonzero(M >= thr)
    X = np.log(Vn[iv]); Y = kn[ik]; wt = M[iv, ik]
    mx = (wt * X).sum() / wt.sum(); my = (wt * Y).sum() / wt.sum()
    C = np.array([[(wt * (X - mx) ** 2).sum(), (wt * (X - mx) * (Y - my)).sum()],
                  [(wt * (X - mx) * (Y - my)).sum(), (wt * (Y - my) ** 2).sum()]]) / wt.sum()
    ev, evec = np.linalg.eigh(C)
    v = evec[:, -1]
    return v[1] / v[0], np.sqrt(ev[-1] / max(ev[0], 1e-30)), int((M >= thr).sum())


def pca_gm(lib, shells):
    """Unweighted PCA of noiseless GM-box signals (as s5_cumulants.part2). Returns sd per component (signal units)."""
    P = lib.true_params(1.0)
    keep = (lib.V >= GM_BOX["V"][0]) & (lib.V <= GM_BOX["V"][1]) & (lib.rho >= GM_BOX["rho"][0]) & \
           (lib.rho <= GM_BOX["rho"][1]) & (lib.kio <= GM_BOX["kio_max"])
    X = lib.signals(shells)[keep]
    Xc = X - X.mean(0)
    sv = np.linalg.svd(Xc, compute_uv=False)
    return sv / np.sqrt(len(X) - 1), int(keep.sum())


def main():
    lib = Lib(LIB)
    m = read_signal()
    sets = {"D19": D19, "D49": D49, "ALL9": ALL9}
    m_vec = {k: np.array([m[s] for s in v]) for k, v in sets.items()}

    W = {k: posterior(lib, sets[k], m_vec[k]) for k in sets}
    rows = [summarise(lib, W[k], k) for k in sets]
    summ = pd.DataFrame(rows)
    k9 = summ.loc[summ.arm == "ALL9", "kio_mean"].item()
    node_k9 = float(lib.kio[np.argmin(np.abs(lib.kio - k9))])
    summ["k9_node_used"] = node_k9

    # ridges in (lnV, kio)
    ridge_rows = []
    for k in sets:
        Vn, kn, M = ridge_map(lib, W[k])
        thr = hpd_threshold(M, 0.90)
        slope, axis_ratio, ncell = ridge_orientation(Vn, kn, M, thr)
        ridge_rows.append(dict(arm=k, hpd90_cells=ncell, kio_slope_per_lnV=slope,
                               axis_ratio=axis_ratio, kio_at_peak=kn[np.unravel_index(M.argmax(), M.shape)[1]]))
    ridge = pd.DataFrame(ridge_rows)

    # conditional on k_io = node_k9 (single slice)
    cond_rows = []
    sl = lib.kio == node_k9
    for k in ["D19", "D49"]:
        wc = W[k] * sl
        if wc.sum() <= 0:
            continue
        wc = wc / wc.sum()
        c = summarise(lib, wc, f"{k}|kio={node_k9:g}")
        cond_rows.append(c)
    cond = pd.DataFrame(cond_rows)

    # 1-D rho marginal and conditional (per rho node)
    rho_key = np.round(nominal_entries("nominal_rhos") / 1e6, 6)
    rho_nodes = np.unique(rho_key)
    ri = np.searchsorted(rho_nodes, rho_key)
    rho1 = []
    for k in ["D19", "D49"]:
        for lab, w in [("marginal", W[k]), ("cond_k9", W[k] * sl)]:
            mass = np.bincount(ri, weights=w, minlength=len(rho_nodes))
            if lab == "cond_k9":
                mass = mass / max(mass.sum(), 1e-300)
            for r, mm in zip(rho_nodes, mass):
                rho1.append(dict(arm=k, posterior=lab, rho=r, mass=mm))
    rho1 = pd.DataFrame(rho1)

    # 2-D (lnrho, lnV) conditional for D49 on the k9 slice
    wc = W["D49"] * sl; wc = wc / wc.sum()
    nr_ = nominal_entries("nominal_rhos") / 1e6; nv_ = nominal_entries("nominal_Vs")
    keep2 = wc > 1e-6
    d2 = pd.DataFrame(dict(lnrho=np.log(np.round(nr_[keep2], 6)), lnV=np.log(np.round(nv_[keep2], 6)),
                           vi=lib.vi[keep2], w=wc[keep2]))

    # library PCA, GM box, unweighted (as s5_cumulants.py)
    pca_rows = []
    for name, shells in [("D19 (5 shells)", D19), ("D49 (4 shells)", D49), ("All 9 shells", ALL9)]:
        sd, n = pca_gm(lib, shells)
        rec = dict(set=name, n_entries=n, n_shells=len(shells))
        for i in range(len(shells)):
            rec[f"sd{i+1}"] = sd[i]; rec[f"sd{i+1}_over_sigma"] = sd[i] / SIGMA_M
        rec["n_gt_sigma"] = int((sd > SIGMA_M).sum())
        pca_rows.append(rec)
    pca = pd.DataFrame(pca_rows)

    # nested shells at one time: count of components above sigma_m (inset)
    nest_rows = []
    for name, full in [("D19", D19), ("D49", D49)]:
        for k in range(1, len(full) + 1):
            sd, _ = pca_gm(lib, full[:k])
            nest_rows.append(dict(set=name, n_shells=k, n_gt_sigma=int((sd > SIGMA_M).sum()),
                                  sd_last_over_sigma=sd[-1] / SIGMA_M))
    nest = pd.DataFrame(nest_rows)

    # write CSVs
    summ.to_csv(HERE / "fig1_fig2_posterior_summary.csv", index=False)
    ridge.to_csv(HERE / "fig1_ridge_orientation.csv", index=False)
    cond.to_csv(HERE / "fig2_conditional_summary.csv", index=False)
    rho1.to_csv(HERE / "fig2_rho_marginal_vs_conditional.csv", index=False)
    d2.to_csv(HERE / "fig2_D49_conditional_lnrho_lnV.csv", index=False)
    pca.to_csv(HERE / "fig3_library_pca_gm_box.csv", index=False)
    nest.to_csv(HERE / "fig3_inset_nested_shells.csv", index=False)
    pd.DataFrame([dict(arm=k, shell_order=str(sets[k]), signal=str([round(x, 6) for x in m_vec[k]]))
                  for k in sets]).to_csv(HERE / "input_signal_used.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("k9 (nine-shell posterior mean kio) =", round(k9, 3), "-> library node", node_k9)
    print(summ.round(4).to_string(index=False))
    print(ridge.round(4).to_string(index=False))
    print(cond.round(4).to_string(index=False))
    print(pca.round(4).to_string(index=False))
    print(nest.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
