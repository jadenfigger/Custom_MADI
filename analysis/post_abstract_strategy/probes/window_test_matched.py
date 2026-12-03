"""Matched whole-brain window test (12 Nov 2026).

The Connectome 2.0 block of window_test.main is reproduced exactly by process() for any maps file, so that CDMD sub-002
whole-brain magnitude and real-valued maps (cdmd_maps_prep.py) go through the same voxel selection, noise correction, class
rule, tail bins and fits as Connectome 2.0 sub-02 and sub-03.  Corrections, class rule and fits are imported from window_test.py
(unchanged).

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/window_test_matched.py  > work/window_test_matched.log
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import window_test as wt

pd.set_option("display.width", 300); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 60)
BS, BL = wt.BS, wt.BL
SHELL_LABELS = [f"b{int(b)} short" for b in BS] + [f"b{int(b)} long" for b in BL]
LEVELS = ("class median", "voxel MAP median", "voxel posterior-mean median")
MODES = ("a=1", "a free")
TAILS = ((0.04, 0.085, "cortex-like tail"), (0.085, 0.115, "striatum-like tail"))


def find(shells, D, B):
    """Index of the shell with Delta within 0.6 and b within 60 of (D, B); nearest b wins."""
    best = None
    for i, (d, b) in enumerate(shells):
        if abs(d - D) <= 0.6 and abs(b - B) <= 60 and (best is None or abs(b - B) < abs(shells[best][1] - B)):
            best = i
    if best is None:
        raise KeyError((D, B))
    return best


def process(label, maps_path, lib, short_Delta, long_Delta, kind):
    """Connectome 2.0 block of window_test.main, for any maps file.  kind: 'mag' (three corrections) or 'real' (uncorrected)."""
    z = np.load(maps_path, allow_pickle=True)
    sh = [(float(d), float(b)) for d, b in z["shells"]]
    shS = [(short_Delta, b) for b in BS]; shL = [(long_Delta, b) for b in BL]; libsh = shS + shL
    c9 = [find(sh, D, B) for D, B in libsh]
    i50, i350, i800 = find(sh, short_Delta, 50.), find(sh, short_Delta, 350.), find(sh, short_Delta, 800.)
    # mask: as window_test (b0 > 0.3 x 98th percentile, holes filled, eroded 2 voxels)
    b0 = z["b0"]
    mask = b0 > 0.3 * np.percentile(b0, 98)
    mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
    idx = np.flatnonzero(mask.ravel())
    # per-volume sigma from the b = 50 odd/even half difference of the short Delta (as window_test)
    n50 = int(z["n_dirs"][i50]); hd = z["halfdiff"][i50].astype(float)
    with np.errstate(invalid="ignore"):
        sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
    sg = sigmap.ravel()[idx]
    mean = z["mean"][c9].reshape(9, -1)[:, idx].astype(float)
    msq = z["msq"][c9].reshape(9, -1)[:, idx].astype(float)
    if kind == "mag":
        cor = wt.corrections(mean, msq, sg)
        primary = cor["2nd-moment"]
        r = wt.class_rule(primary[0], primary[3])
        class_by_corr = {k: int(wt.class_rule(v[0], v[3]).sum()) for k, v in cor.items()}
        tag_of = lambda k: f"mag {k}"
        tail_tag = "mag 2nd-moment"
    elif kind == "real":
        cor = {"real": mean}
        primary = mean
        r = wt.class_rule(primary[0], primary[3])
        class_by_corr = {"real": int(r.sum())}
        tag_of = lambda k: "real"
        tail_tag = "real"
    else:
        raise ValueError(kind)
    # CSF check as window_test
    lo = {"S50": z["mean"][i50].ravel()[idx], "S350": z["mean"][i350].ravel()[idx], "S800": z["mean"][i800].ravel()[idx]}
    d_adc = -np.log(np.clip(lo["S800"] / np.clip(lo["S350"], 1e-6, None), 1e-6, None)) / 0.45
    csf = (d_adc > 2.5) & (lo["S350"] > 0.2)
    info = dict(n_mask=int(len(idx)), n_class=int(r.sum()), class_by_corr=class_by_corr, rule_on=("2nd-moment" if kind == "mag" else "real"),
                sig_med=float(np.median(sg[r])) if r.any() else np.nan, n_nan_sigma=int(np.isnan(sg).sum()),
                csf_n=int(csf.sum()), csf_adc_median=float(np.median(d_adc[csf])) if csf.any() else np.nan,
                csf_adc_p90=float(np.percentile(d_adc[csf], 90)) if csf.any() else np.nan,
                matched_shells=[sh[i] for i in c9], b0_median_mask=float(np.median(b0.ravel()[idx])))
    print(f"\n=== {label}: maps {Path(maps_path).name}; mask {len(idx)} voxels; class voxels {info['n_class']} (rule on {info['rule_on']}) ===")
    print("   matched shells (Delta, b):", info["matched_shells"])
    print("   class voxels per correction:", class_by_corr, f"; median sigma (class voxels) {info['sig_med']:.4f}; NaN sigma in mask {info['n_nan_sigma']}")
    rows, sigtab = [], {}
    for k, v in cor.items():
        sigtab[f"{label} {tag_of(k)}"] = wt.fit_set(f"{label} (rule voxels)", v[:, r].T, lib, libsh, rows, tag_of(k))
    n_tail = {}
    for lo_, hi_, nm in TAILS:
        b = r & (primary[3] >= lo_) & (primary[3] < hi_)
        n_tail[nm] = int(b.sum())
        sigtab[f"{label} {tail_tag} [{nm}]"] = wt.fit_set(f"{label} [{nm}]", primary[:, b].T, lib, libsh, rows, tail_tag)
    info["n_tail"] = n_tail
    print("   tail voxels:", n_tail)
    for rr in rows:
        rr["label"] = label
    print(f"   csf-like voxels (ADC 350-800 > 2.5 and S350 > 0.2): {info['csf_n']}; median apparent diffusivity {info['csf_adc_median']:.3f}; 90th pct {info['csf_adc_p90']:.3f}", flush=True)
    return dict(rows=rows, sig=sigtab, info=info)


def get(fits, set_, data, mode, level):
    d = fits[(fits.set == set_) & (fits.data == data) & (fits["mode"] == mode) & (fits.level == level)]
    assert len(d) == 1, (set_, data, mode, level, len(d))
    return d.iloc[0]


def ratio_row(x, c, **keys):
    return dict(**keys, n_C2=int(x.n), n_CDMD=int(c.n), V_C2=x.V, V_CDMD=c.V, V_ratio=x.V / c.V, kio_C2=x.kio, kio_CDMD=c.kio, k_ratio=x.kio / c.kio,
                rho_C2=x.rho, rho_CDMD=c.rho, rho_ratio=x.rho / c.rho, vi_C2=x.vi, vi_CDMD=c.vi, vi_ratio=x.vi / c.vi)


def main():
    t0 = time.time()
    libC = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz"); lib2 = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
    res = {}
    res["CDMD mag"] = process("CDMD mag", pas.WORK / "cdmdmag_sub-002_maps.npz", libC, 19., 49., "mag")
    res["CDMD real"] = process("CDMD real", pas.WORK / "cdmdreal_sub-002_maps.npz", libC, 19., 49., "real")
    for sub in ("sub-02", "sub-03"):
        res[f"C2 {sub}"] = process(f"C2 {sub}", pas.WORK / f"c2_{sub}_maps.npz", lib2, 13., 30., "mag")
    print(f"\n[timing] {time.time()-t0:.0f}s", flush=True)
    rows, sig = [], {}
    for rr in res.values():
        rows += rr["rows"]; sig.update(rr["sig"])
    fits = pd.DataFrame(rows)
    fits.to_csv(pas.WORK / "window_test_matched_fits.csv", index=False)
    S = pd.DataFrame(sig, index=SHELL_LABELS)
    S.to_csv(pas.WORK / "window_test_matched_signals.csv")

    # (a)
    print("\n##### (a) mask and class voxel counts, median sigma")
    a = []
    for lab, rr in res.items():
        inf = rr["info"]
        a.append(dict(dataset=lab, mask_voxels=inf["n_mask"], class_voxels=inf["n_class"], rule_on=inf["rule_on"], median_sigma_class=round(inf["sig_med"], 5),
                      n_NaN_sigma_mask=inf["n_nan_sigma"], cortex_tail=inf["n_tail"]["cortex-like tail"], striatum_tail=inf["n_tail"]["striatum-like tail"],
                      **{f"class n ({k})": v for k, v in inf["class_by_corr"].items()}))
    print(pd.DataFrame(a).to_string(index=False))

    # (b)
    print("\n##### (b) class-median nine-shell signals (rows: shell; columns: dataset, correction, tail)")
    print(S.round(4).T.to_string())

    # (c)
    print("\n##### (c) fits per level and mode")
    for lev in LEVELS:
        for mode in MODES:
            d = fits[(fits.level == lev) & (fits["mode"] == mode)]
            print(f"\n--- {lev}, {mode} ---")
            print(d[["set", "data", "n", "kio", "rho", "V", "vi", "amp", "chi2"]].round(3).to_string(index=False))

    # (d)
    print("\n##### (d) ratios C2/CDMD: V, k_io, rho, v_i (CDMD mag with the same correction; and CDMD real)")
    d1, d2 = [], []
    for sub in ("sub-02", "sub-03"):
        for cor in ("2nd-moment", "rice-mean", "none"):
            for lev in LEVELS:
                for mode in MODES:
                    c = get(fits, "CDMD mag (rule voxels)", f"mag {cor}", mode, lev)
                    x = get(fits, f"C2 {sub} (rule voxels)", f"mag {cor}", mode, lev)
                    d1.append(ratio_row(x, c, sub=sub, versus="CDMD mag", correction=cor, level=lev, mode=mode))
                    cr = get(fits, "CDMD real (rule voxels)", "real", mode, lev)
                    d2.append(ratio_row(x, cr, sub=sub, versus="CDMD real", correction=f"C2 {cor}", level=lev, mode=mode))
    D1 = pd.DataFrame(d1); D2 = pd.DataFrame(d2)
    print("(d1) versus CDMD magnitude with the same correction"); print(D1.round(3).to_string(index=False))
    print("(d2) versus CDMD real-valued (uncorrected)"); print(D2.round(3).to_string(index=False))
    pd.concat([D1, D2]).to_csv(pas.WORK / "window_test_matched_ratios.csv", index=False)

    # (e)
    print("\n##### (e) ratios C2/CDMD for the two tail bins (magnitude, 2nd-moment correction)")
    e = []
    for sub in ("sub-02", "sub-03"):
        for nm in ("cortex-like tail", "striatum-like tail"):
            for lev in ("class median", "voxel MAP median"):
                for mode in MODES:
                    c = get(fits, f"CDMD mag [{nm}]", "mag 2nd-moment", mode, lev)
                    x = get(fits, f"C2 {sub} [{nm}]", "mag 2nd-moment", mode, lev)
                    e.append(ratio_row(x, c, sub=sub, versus="CDMD mag", tail=nm, level=lev, mode=mode))
    E = pd.DataFrame(e); print(E.round(3).to_string(index=False)); E.to_csv(pas.WORK / "window_test_matched_tail_ratios.csv", index=False)

    # sanity against window_test.log
    print("\n##### sanity: Connectome 2.0 must reproduce work/window_test.log")
    exp = {"C2 sub-02": dict(n=38772, kio=70., V=0.402), "C2 sub-03": dict(n=40798, kio=90., V=0.372)}
    for lab, e_ in exp.items():
        f = get(fits, f"{lab} (rule voxels)", "mag 2nd-moment", "a=1", "class median")
        print(f"   {lab}: class voxels {res[lab]['info']['n_class']} (log {e_['n']}); class median a=1 k_io {f.kio} (log {e_['kio']}), V {f.V:.3f} (log {e_['V']})")
    rv = res["CDMD real"]["sig"]["CDMD real real"]
    print("   CDMD real class-median signal:", np.round(rv, 4).tolist())
    print("   reference 'whole-brain' values quoted in BRIEF3: b1500 short ~0.31-0.32, b4750 short ~0.079, b9850 long ~0.031")

    # (f)
    print("\n##### (f) CSF check, CDMD maps (voxels in mask with ADC 350-800 > 2.5 and S350 > 0.2)")
    f_ = [dict(map=lab, csf_voxels=res[lab]["info"]["csf_n"], median_apparent_diffusivity_um2_per_ms=round(res[lab]["info"]["csf_adc_median"], 3),
               p90=round(res[lab]["info"]["csf_adc_p90"], 3)) for lab in ("CDMD mag", "CDMD real")]
    print(pd.DataFrame(f_).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
