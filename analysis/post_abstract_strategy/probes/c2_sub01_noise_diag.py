"""Connectome 2.0 sub-01 (raw and preprocessed) noise and ventricle diagnostics (12 Nov 2026).

Read-only on the maps files.  Reuses window_test_matched.find and the mask / sigma definitions of window_test_matched.process.
Writes work/c2_sub01_noise_diag.json; stdout is redirected to work/c2_sub01_noise_diag.log by the caller.

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_noise_diag.py > analysis/post_abstract_strategy/work/c2_sub01_noise_diag.log 2>&1
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import window_test_matched as wtm

FILES = [("C2 sub-01raw", "c2raw_sub-01_maps.npz"), ("C2 sub-01pre", "c2pre_sub-01_maps.npz"),
         ("C2 sub-02", "c2_sub-02_maps.npz"), ("C2 sub-03", "c2_sub-03_maps.npz")]
FLOOR_SHELLS = [(13., 6000.), (30., 6750.), (30., 9850.), (30., 13500.), (30., 17800.)]
F_SHELLS = [(30., 6750.), (30., 9850.), (30., 13500.), (30., 17800.)]


def q3(a):
    a = np.asarray(a, float)
    return float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75))


def slope_ls(x, Y):
    """Least-squares slope of each row of Y (n, k) against x (k,)."""
    xm = x.mean(); ym = Y.mean(1, keepdims=True)
    return ((x - xm)[None, :] * (Y - ym)).sum(1) / ((x - xm) ** 2).sum()


store, per = {}, {}
for lab, fn in FILES:
    print(f"\n==================== {lab}: {fn} ====================", flush=True)
    z = np.load(pas.WORK / fn, allow_pickle=True)
    sh = [(float(d), float(b)) for d, b in z["shells"]]
    find = wtm.find
    # mask and sigma exactly as window_test_matched.process
    b0 = z["b0"]
    mask = b0 > 0.3 * np.percentile(b0, 98)
    mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
    nmask = int(mask.sum())
    i50 = find(sh, 13., 50.)
    n50 = int(z["n_dirs"][i50])
    hd = z["halfdiff"][i50].astype(float)
    with np.errstate(invalid="ignore"):
        sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
    sm = sigmap[mask]
    n_nan = int(np.sum(~np.isfinite(sm)))
    b0sd = z["b0sd_rel"][mask].astype(float)
    s_med, s_p10, s_p90 = float(np.median(sm)), float(np.percentile(sm, 10)), float(np.percentile(sm, 90))
    b0sd_med = float(np.median(b0sd))
    print(f"mask voxels: {nmask}  (non-finite sigma in mask: {n_nan})")
    print(f"sigmap over mask: median {s_med:.6g}  p10 {s_p10:.6g}  p90 {s_p90:.6g}")
    print(f"b0sd_rel median over mask: {b0sd_med:.6g}")
    print(f"ratio median(sigmap)/median(b0sd_rel): {s_med / b0sd_med:.6g}")

    # ventricle CSF mask
    M = z["mean"]; MS = z["msq"]
    S50 = M[i50].astype(float)
    S350 = M[find(sh, 13., 350.)].astype(float)
    S800 = M[find(sh, 13., 800.)].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_adc = -np.log(np.clip(S800 / np.clip(S350, 1e-6, None), 1e-6, None)) / 0.45
    csf = mask & (d_adc > 2.5) & (S350 > 0.2)
    deep = ndi.binary_erosion(mask, iterations=8)
    vent = ndi.binary_erosion(csf & deep, iterations=1)
    fallback = False
    if vent.sum() < 30:
        vent = csf & deep
        fallback = True
        print(f"WARNING: eroded ventricle set has {int(ndi.binary_erosion(csf & deep, iterations=1).sum())} voxels (<30); "
              f"UN-ERODED FALLBACK csf & deep USED.")
    print(f"voxels: csf {int(csf.sum())}; csf & deep {int((csf & deep).sum())}; vent {int(vent.sum())}"
          f"{'  (FALLBACK USED)' if fallback else ''}")
    nv = int(vent.sum())

    # CSF diffusivity (um^2/ms; b in ms/um^2 = s/mm^2 / 1000)
    bsec = np.array([50., 350., 800.]) / 1000.
    Sv = np.stack([S50[vent], S350[vent], S800[vent]], 1)
    Dls = -slope_ls(bsec, np.log(np.clip(Sv, 1e-6, None)))
    Dls_med, Dls_p25, Dls_p75 = q3(Dls)
    mv = Sv.mean(0)
    Dls_vm = float(-slope_ls(bsec, np.log(np.clip(mv, 1e-6, None))[None, :])[0])
    D2 = d_adc[vent]
    D2_med, D2_p25, D2_p75 = q3(D2)
    D2_vm = float(-np.log(np.clip(mv[2] / np.clip(mv[1], 1e-6, None), 1e-6, None)) / 0.45)
    S200 = M[find(sh, 30., 200.)].astype(float)
    S950 = M[find(sh, 30., 950.)].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        DL = -np.log(np.clip(S950[vent] / np.clip(S200[vent], 1e-6, None), 1e-6, None)) / 0.75
    DL_med, DL_p25, DL_p75 = q3(DL)
    DL_vm = float(-np.log(np.clip(S950[vent].mean() / np.clip(S200[vent].mean(), 1e-6, None), 1e-6, None)) / 0.75)
    print("CSF diffusivity in vent (um^2/ms):")
    print(f"  (i) short Delta 13, LS slope of ln S over b 50/350/800: median {Dls_med:.4f}  p25 {Dls_p25:.4f}  p75 {Dls_p75:.4f}"
          f"  | voxel-mean signals: {Dls_vm:.4f}")
    print(f"  (ii) short Delta 13, two-point -ln(S800/S350)/0.45: median {D2_med:.4f}  p25 {D2_p25:.4f}  p75 {D2_p75:.4f}"
          f"  | voxel-mean signals: {D2_vm:.4f}")
    print(f"  (iii) long Delta 30, -ln(S950/S200)/0.75: median {DL_med:.4f}  p25 {DL_p25:.4f}  p75 {DL_p75:.4f}"
          f"  | voxel-mean signals: {DL_vm:.4f}")

    # noise floor in vent
    print("Noise floor in vent:")
    print(f"  {'shell':>12s} {'m (mean)':>12s} {'s (sigma)':>12s} {'m/s':>10s} {'sqrt(msq)/s':>12s}")
    floor = {}
    for D, B in FLOOR_SHELLS:
        i = find(sh, D, B)
        m = float(M[i][vent].astype(float).mean())
        s = float(sigmap[vent].mean())
        rs = float(np.sqrt(MS[i][vent].astype(float).mean()) / s)
        nm = f"D{int(D)} b{int(B)}"
        floor[nm] = dict(m=m, s=s, m_over_s=m / s, rms_over_s=rs)
        print(f"  {nm:>12s} {m:12.6f} {s:12.6f} {m / s:10.4f} {rs:12.4f}")
    s_vent = float(sigmap[vent].mean())
    mF = float(np.mean([floor[f"D{int(D)} b{int(B)}"]["m"] for D, B in F_SHELLS]))

    per[lab] = dict(mask_voxels=nmask, nonfinite_sigma_in_mask=n_nan, sigma_median=s_med, sigma_p10=s_p10, sigma_p90=s_p90,
                    b0sd_rel_median=b0sd_med, sigma_over_b0sd=s_med / b0sd_med, csf_voxels=int(csf.sum()),
                    csf_deep_voxels=int((csf & deep).sum()), vent_voxels=nv, vent_fallback=fallback,
                    csf_D_short_LS_median=Dls_med, csf_D_short_LS_p25=Dls_p25, csf_D_short_LS_p75=Dls_p75, csf_D_short_LS_voxelmean=Dls_vm,
                    csf_D_short_2pt_median=D2_med, csf_D_short_2pt_p25=D2_p25, csf_D_short_2pt_p75=D2_p75, csf_D_short_2pt_voxelmean=D2_vm,
                    csf_D_long_median=DL_med, csf_D_long_p25=DL_p25, csf_D_long_p75=DL_p75, csf_D_long_voxelmean=DL_vm,
                    floor=floor, floor_F_mean_m=mF, vent_sigma_mean=s_vent)
    store[lab] = dict(mask=mask, sigmap=sigmap)
    del M, MS, z, S50, S350, S800, S200, S950, hd, d_adc
    print(flush=True)

# ---------------------------------------------------------------- across files
print("\n==================== across files ====================")
raw, pre = store["C2 sub-01raw"], store["C2 sub-01pre"]
assert raw["sigmap"].shape == pre["sigmap"].shape and raw["mask"].shape == pre["mask"].shape, "grids differ"
R_sigma = float(np.median(pre["sigmap"][pre["mask"]]) / np.median(raw["sigmap"][raw["mask"]]))
both = pre["mask"] & raw["mask"]
with np.errstate(divide="ignore", invalid="ignore"):
    rv = pre["sigmap"][both] / raw["sigmap"][both]
fin = np.isfinite(rv)
R_vox = float(np.median(rv[fin]))
print(f"R_sigma (ratio of medians over each own mask): {R_sigma:.6f}")
print(f"median of voxelwise sigmap_pre/sigmap_raw over intersection of masks ({int(both.sum())} voxels, {int((~fin).sum())} non-finite excluded): {R_vox:.6f}")
F = per["C2 sub-01pre"]["floor_F_mean_m"] / per["C2 sub-01raw"]["floor_F_mean_m"]
print(f"F = mean_{{D30 b>=6750}} m(pre) / same(raw): {per['C2 sub-01pre']['floor_F_mean_m']:.6f} / {per['C2 sub-01raw']['floor_F_mean_m']:.6f} = {F:.6f}")
print("Floor mean over the four Delta-30 shells (b >= 6750), expressed as m/s:")
for lab in ("C2 sub-01raw", "C2 sub-01pre"):
    p = per[lab]
    mm = p["floor_F_mean_m"]
    print(f"  {lab}: mean m = {mm:.6f}; s (vent mean sigma) = {p['vent_sigma_mean']:.6f}; m/s = {mm / p['vent_sigma_mean']:.4f}")
pp = per["C2 sub-01pre"]
print(f"  C2 sub-01pre with sigma/R_sigma: s/R = {pp['vent_sigma_mean'] / R_sigma:.6f}; m/(s/R) = {pp['floor_F_mean_m'] / (pp['vent_sigma_mean'] / R_sigma):.4f}")
print("\nPer-file ventricle voxel counts and CSF diffusivities:")
for lab in per:
    p = per[lab]
    print(f"  {lab}: vent {p['vent_voxels']} (fallback {p['vent_fallback']}); D short LS {p['csf_D_short_LS_median']:.4f}; "
          f"D short 2pt {p['csf_D_short_2pt_median']:.4f}; D long {p['csf_D_long_median']:.4f}")

out = dict(per_file=per, R_sigma=R_sigma, R_sigma_voxelwise_median=R_vox, F=F,
           floor_mean_over_s={"C2 sub-01raw": per["C2 sub-01raw"]["floor_F_mean_m"] / per["C2 sub-01raw"]["vent_sigma_mean"],
                              "C2 sub-01pre": per["C2 sub-01pre"]["floor_F_mean_m"] / per["C2 sub-01pre"]["vent_sigma_mean"],
                              "C2 sub-01pre_over_R": per["C2 sub-01pre"]["floor_F_mean_m"] / (per["C2 sub-01pre"]["vent_sigma_mean"] / R_sigma)})
with open(pas.WORK / "c2_sub01_noise_diag.json", "w") as fh:
    json.dump(out, fh, indent=2)
print(f"\nwritten {pas.WORK / 'c2_sub01_noise_diag.json'}")
