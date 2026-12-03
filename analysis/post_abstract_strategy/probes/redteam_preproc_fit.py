"""Red-team fits on the preprocessed sub-01 maps (12-13 Nov 2026).  Does NOT import window_test_preproc.py or window_test_matched.py.

Sections (log -> work/redteam_preproc_fit.log):
  A  independent refit: class-median nine-shell signals and a=1 / a-free fits, from the maps rebuilt from the NIfTI by
     probes/redteam_preproc_maps.py (scratchpad file), compared with work/preproc_test.log values;
     also the lead's npz (work/c2pre_sub-01_maps.npz) through the same code, and the raw npz for the within-subject ratio.
  B  R_sigma (voxelwise median vs ratio of medians), CSF diffusivity under alternative definitions, noise floor F on common voxels.
  C  robustness of the class-median fit on work/c2pre_sub-01_maps.npz (drop shells, shell subsets, rule thresholds, halves,
     sigma scaling), and flatness of chi2 over the library.
Only pas.py (Lib, profile_chi2, SIGMA_M) and window_test.rice_invert (Rician-mean inversion table) are imported from the repo.

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/redteam_preproc_fit.py > analysis/post_abstract_strategy/work/redteam_preproc_fit.log 2>&1
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[3]
WORK = REPO / "analysis/post_abstract_strategy/work"
SCR = Path(r"C:\Users\jaden\AppData\Local\Temp\claude\bc0c40d605d0c298\d7ce3aa7-e7fd-4f5a-a11e-8c80b0d97319\scratchpad")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import window_test as wt

t0 = time.time()
lib = pas.Lib(WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
SH = [(13., b) for b in (1500., 2400., 3450., 4750., 6000.)] + [(30., b) for b in (2300., 4250., 6750., 9850.)]
print(f"library entries after filters: {lib.N}; class-median shells {SH}")
CD = pd.read_csv(WORK / "window_test_matched_fits.csv")
cd = CD[(CD["set"] == "CDMD mag (rule voxels)") & (CD.data == "mag 2nd-moment") & (CD.level == "class median")]
V_CDMD = {m: float(cd[cd["mode"] == m].V.iloc[0]) for m in ("a=1", "a free")}
K_CDMD = {m: float(cd[cd["mode"] == m].kio.iloc[0]) for m in ("a=1", "a free")}
print("CDMD denominators (window_test_matched_fits.csv, 2nd-moment):", V_CDMD, K_CDMD)
cdn = CD[(CD["set"] == "CDMD mag (rule voxels)") & (CD.data == "mag none") & (CD.level == "class median")]
print("CDMD 'none' correction, class median:", {m: float(cdn[cdn["mode"] == m].V.iloc[0]) for m in ("a=1", "a free")})


def find_idx(shells, D, B):
    best = None
    for i, (d, b) in enumerate(shells):
        if abs(d - D) <= 0.6 and abs(b - B) <= 60 and (best is None or abs(b - B) < abs(shells[best][1] - B)):
            best = i
    return best


def fit_class(sig_vals, shells):
    """Class median over voxels, then profile fit over the library for a=1 and a free (0.8-1.25); pas.profile_chi2."""
    med = np.median(sig_vals, 0)[None, :]
    L = lib.signals(shells); s = np.full(len(shells), pas.SIGMA_M)
    out = {}
    for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
        c, i, a = pas.profile_chi2(med, L, s, amp)
        out[mode] = dict(V=float(lib.V[i[0]]), kio=float(lib.kio[i[0]]), chi2=float(c[0]), amp=float(a[0]), entry=int(i[0]))
    return out, med[0]


def class_mask(s1500, s4750, dlo=0.55, dhi=0.95, slo=0.04, shi=0.115):
    d = -np.log(np.clip(s1500, 1e-6, None)) / 1.5
    return (d >= dlo) & (d <= dhi) & (s4750 < shi) & (s4750 > slo)


def correct(mean, msq, sg, kind):
    if kind == "none":
        return mean
    if kind == "2nd":
        return np.sqrt(np.clip(msq - 2 * sg[None, :] ** 2, 0, None))
    if kind == "rice":
        return wt.rice_invert(mean, sg[None, :])
    raise ValueError(kind)


def variant(mean_all, msq_all, sig_map, mask, idx9, vox_mask=None, rule=(0.55, 0.95, 0.04, 0.115), keep=None,
            sig_scale=1.0, R=None, kinds=("2nd", "none", "rice_raw")):
    """Class by own-sigma 2nd-moment signals (as the lead's primary); fit with corrections for P-own / P-none / P-rawsig."""
    sel = mask if vox_mask is None else (mask & vox_mask)
    vox = np.flatnonzero(sel.ravel())
    mean = mean_all[idx9].reshape(9, -1)[:, vox].astype(float); msq = msq_all[idx9].reshape(9, -1)[:, vox].astype(float)
    sg = sig_map.ravel()[vox].astype(float)
    c2 = correct(mean, msq, sg * sig_scale, "2nd")
    cls = class_mask(c2[0], c2[3], *rule)
    keep = list(range(9)) if keep is None else keep
    shells = [SH[k] for k in keep]
    res = {}
    for kind in kinds:
        if kind == "2nd":
            x = c2
        elif kind == "none":
            x = mean
        elif kind == "rice_raw":
            x = correct(mean, msq, sg / (R if R else 1.0), "rice")
        fits, med = fit_class(x[keep][:, cls].T, shells)
        res[kind] = fits
    return res, int(cls.sum()), med


def report(name, res, n):
    line = f"{name:<48} n={n:>6}"
    for kind in ("2nd", "none", "rice_raw"):
        if kind not in res:
            continue
        r = res[kind]
        line += (f" | {kind}: a=1 V {r['a=1']['V']:.4f} k {r['a=1']['kio']:.0f} ratio {r['a=1']['V'] / V_CDMD['a=1']:.3f}"
                 f" ; afree V {r['a free']['V']:.4f} k {r['a free']['kio']:.0f} ratio {r['a free']['V'] / V_CDMD['a free']:.3f}")
    print(line, flush=True)


# ====================================================================== A: independent refit
print("\n########## A. independent refit (maps rebuilt from NIfTI by redteam_preproc_maps.py)")
RB = np.load(SCR / "redteam_preproc_rebuilt.npz")
keysRB = [(float(d), float(b)) for d, b in RB["keys"]]
idxRB = [find_idx(keysRB, D, B) for D, B in SH]
mask_RB = RB["mask"]; sig_RB = RB["sigma"].astype(float)
print(f"rebuilt mask voxels {int(mask_RB.sum())}; rebuilt sigma median over mask {np.median(sig_RB[mask_RB]):.6f}")
A_res, A_n, A_med = variant(RB["mean"], RB["msq"], sig_RB, mask_RB, idxRB, R=0.926405)
report("A rebuilt-from-NIfTI, R=0.926405 (lead's ratio of medians)", A_res, A_n)
print("   class-median nine-shell signals (rebuilt, 2nd-moment with own sigma):", np.round(A_med, 4).tolist())

# same code applied to the lead's npz (independent of the rebuild only in the first step)
Z = np.load(WORK / "c2pre_sub-01_maps.npz", allow_pickle=True)
keysZ = [(float(d), float(b)) for d, b in Z["shells"]]
idxZ = [find_idx(keysZ, D, B) for D, B in SH]
b0Z = Z["b0"]
mask_Z = ndi.binary_erosion(ndi.binary_fill_holes(b0Z > 0.3 * np.percentile(b0Z, 98)), iterations=2)
hdZ = Z["halfdiff"][find_idx(keysZ, 13., 50.)].astype(float)
sig_Z = np.sqrt(ndi.uniform_filter(hdZ ** 2, 5)) * np.sqrt(int(Z["n_dirs"][find_idx(keysZ, 13., 50.)])) / 2
Z_res, Z_n, Z_med = variant(Z["mean"], Z["msq"], sig_Z, mask_Z, idxZ, R=0.926405)
report("lead npz c2pre through this code, R=0.926405", Z_res, Z_n)
print("   class-median signals (lead npz):", np.round(Z_med, 4).tolist())
# the R the pre-registration asks for (median over the mask of the voxelwise ratio) is computed in section B
print("   rebuilt-vs-npz sigma map: max |diff| over mask", float(np.max(np.abs(sig_Z[mask_Z] - sig_RB[mask_RB]))) if mask_Z.shape == mask_RB.shape else "shape differs")
print("   mask identical:", bool(np.array_equal(mask_Z, mask_RB)) if mask_Z.shape == mask_RB.shape else "shape differs")
print("   lead's logged values (preproc_test.log): P-own a=1 V 0.3717 k 95 chi2 0.7099 | P-none a=1 V 0.3717 k 80 chi2 0.5216 | P-rawsig a=1 V 0.3717 k 95 chi2 0.4924")

# ====================================================================== B: R_sigma, CSF, F
print("\n########## B. noise and CSF diagnostics")
RAW = np.load(WORK / "c2raw_sub-01_maps.npz", allow_pickle=True)
keysR = [(float(d), float(b)) for d, b in RAW["shells"]]
b0R = RAW["b0"]
mask_R = ndi.binary_erosion(ndi.binary_fill_holes(b0R > 0.3 * np.percentile(b0R, 98)), iterations=2)
hdR = RAW["halfdiff"][find_idx(keysR, 13., 50.)].astype(float)
sig_R = np.sqrt(ndi.uniform_filter(hdR ** 2, 5)) * np.sqrt(int(RAW["n_dirs"][find_idx(keysR, 13., 50.)])) / 2
print("raw and pre grids identical:", sig_R.shape == sig_Z.shape, sig_R.shape, sig_Z.shape)
print(f"b0 correlation pre vs raw over the pre mask (grids identical?): r = {np.corrcoef(b0Z[mask_Z], b0R[mask_Z])[0, 1]:.4f}" if b0R.shape == b0Z.shape else "")
both = mask_Z & mask_R
pv = sig_Z[both]; rv = sig_R[both]; ok = np.isfinite(pv) & np.isfinite(rv) & (rv > 0)
print(f"R_sigma ratio of medians (each own mask): {np.median(sig_Z[mask_Z]) / np.median(sig_R[mask_R]):.6f}")
print(f"R_sigma median of voxelwise ratio over intersection of masks ({int(both.sum())} voxels): {np.median(pv[ok] / rv[ok]):.6f}  <- pre-registered definition")
print(f"R_sigma with the rebuilt pre sigma: {np.median(sig_RB[mask_RB] / 1):.6f} median; voxelwise median ratio vs raw: "
      f"{np.median(sig_RB[both][np.isfinite(sig_RB[both]) & (rv > 0)] / rv[np.isfinite(sig_RB[both]) & (rv > 0)]):.6f}")
R_vox = float(np.median(pv[ok] / rv[ok]))
print(f"sigma map medians: pre {np.median(sig_Z[mask_Z]):.5f}  raw {np.median(sig_R[mask_R]):.5f}")

# CSF definitions: S(b) from the rebuilt pre maps (13 ms short Delta; b in ms/um^2 = s/mm^2 * 1e-3)
def getS(Zf, keys, D, B):
    i = find_idx(keys, D, B)
    return Zf["mean"][i].astype(float)

def dD(Sa, Sb, ba, bb):  # apparent diffusivity in um^2/ms from two b-values (b in s/mm^2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.log(np.clip(Sb, 1e-6, None) / np.clip(Sa, 1e-6, None)) / ((bb - ba) * 1e-3)

def csf_stats(tag, Zf, keys, b0, mask_eroded, extra=None):
    S50 = getS(Zf, keys, 13., 50.); S350 = getS(Zf, keys, 13., 350.); S800 = getS(Zf, keys, 13., 800.)
    mask_filled = b0 > 0.3 * np.percentile(b0, 98)
    mask_filled = ndi.binary_fill_holes(mask_filled)
    D2 = dD(S350, S800, 350., 800.); D1 = dD(S50, S350, 50., 350.)
    out = []
    # A: the pre-registration's intent / the matched-test csf-like rule (eroded mask, ADC 350-800 > 2.5, S350 > 0.2)
    sA = mask_eroded & (D2 > 2.5) & (S350 > 0.2)
    out.append(("A eroded, D(350-800)>2.5, S350>0.2 (matched-test rule)", sA))
    # B: top 1% of D(350-800) in the filled brain mask with S350 > 0.2 (no window on the value)
    cand = mask_filled & np.isfinite(D2) & (S350 > 0.2)
    thr = np.percentile(D2[cand], 99)
    out.append((f"B filled, top 1% of D(350-800) (thr {thr:.3f})", cand & (D2 >= thr)))
    # C: free-water-consistent: both D(50-350) and D(350-800) inside 2.8-3.5 in the filled mask, S350 > 0.2
    sC = mask_filled & (D1 >= 2.8) & (D1 <= 3.5) & (D2 >= 2.8) & (D2 <= 3.5) & (S350 > 0.2)
    out.append(("C filled, D(50-350) and D(350-800) both in 2.8-3.5", sC))
    if extra is not None:
        out.append(extra)
    for nm, m in out:
        n = int(m.sum())
        if n == 0:
            print(f"   {tag} | {nm}: 0 voxels"); continue
        print(f"   {tag} | {nm}: n {n}; median D(350-800) {np.median(D2[m]):.3f} [IQR {np.percentile(D2[m], 25):.3f}-{np.percentile(D2[m], 75):.3f}];"
              f" median D(50-350) {np.median(D1[m]):.3f}; in 2.8-3.5: {np.mean((D2[m] >= 2.8) & (D2[m] <= 3.5)):.2f}", flush=True)

# D: T1-intensity CSF class (from the exploratory anatomical file, pre grid only; P6 judged the segmentation unusable)
ANAT = np.load(WORK / "c2pre_sub-01_anat_gm.npz", allow_pickle=True)
b0_pre_filled = ndi.binary_fill_holes(b0Z > 0.3 * np.percentile(b0Z, 98))
t1csf = ANAT["csf"].astype(bool) & b0_pre_filled
print(f"pre grid check: anat csf shape {ANAT['csf'].shape} vs maps {b0Z.shape}")
print("pre (rebuilt-from-NIfTI maps, own filled/eroded masks):")
csf_stats("pre", RB, keysRB, RB["b0"], mask_RB, extra=("D T1-intensity CSF class (P6), filled mask", t1csf))
print("pre (lead npz):")
csf_stats("pre-npz", Z, keysZ, b0Z, mask_Z)
print("raw (lead npz c2raw):")
csf_stats("raw", RAW, keysR, b0R, mask_R)

# noise floor F: mean of long-Delta (b >= 6750) signal in a CSF set, pre over raw.  Sets: lead's CSF-core (different voxels per file)
# and the same-voxel version (intersection of each file's own filled-mask CSF set A, on identical grids)
def floor_mean(Zf, keys, m):
    return np.mean([Zf["mean"][find_idx(keys, 30., B)].astype(float)[m].mean() for B in (6750., 9850.)] +
                   [Zf["mean"][find_idx(keys, 13., 6000.)].astype(float)[m].mean()])
S50p = getS(RB, keysRB, 13., 50.); S350p = getS(RB, keysRB, 13., 350.); S800p = getS(RB, keysRB, 13., 800.)
S50r = getS(RAW, keysR, 13., 50.); S350r = getS(RAW, keysR, 13., 350.); S800r = getS(RAW, keysR, 13., 800.)
Dp = dD(S350p, S800p, 350., 800.); Dr = dD(S350r, S800r, 350., 800.)
csf_p = mask_RB & (Dp > 2.5) & (S350p > 0.2); csf_r = mask_R & (Dr > 2.5) & (S350r > 0.2)
print(f"F on each file's own CSF set A: pre {floor_mean(RB, keysRB, csf_p):.5f} (n {int(csf_p.sum())}) raw {floor_mean(RAW, keysR, csf_r):.5f} (n {int(csf_r.sum())})"
      f" -> F {floor_mean(RB, keysRB, csf_p) / floor_mean(RAW, keysR, csf_r):.4f}")
common = csf_p & csf_r
print(f"F on the same voxels (A pre & A raw, n {int(common.sum())}): pre {floor_mean(RB, keysRB, common):.5f} raw {floor_mean(RAW, keysR, common):.5f}"
      f" -> F {floor_mean(RB, keysRB, common) / floor_mean(RAW, keysR, common):.4f}")
tc = t1csf & mask_R
print(f"F on T1-CSF voxels (pre grid, same indices in raw grid; n {int(t1csf.sum())}): pre {floor_mean(RB, keysRB, t1csf):.5f} raw {floor_mean(RAW, keysR, t1csf):.5f}"
      f" -> F {floor_mean(RB, keysRB, t1csf) / floor_mean(RAW, keysR, t1csf):.4f}")
print(f"floor check (CSF set A, pre): mean m at b6750/9850 divided by sigma_pre over the set: "
      f"{floor_mean(RB, keysRB, csf_p) / np.mean(sig_RB[csf_p]):.4f} (Rayleigh floor 1.2533); raw {floor_mean(RAW, keysR, csf_r) / np.mean(sig_R[csf_r]):.4f}")
print(f"R_vox used for P-rawsig variant with pre-registered R: {R_vox:.6f}")

# P-rawsig with the pre-registered R (voxelwise median) versus the lead's ratio of medians
R_ratio = float(np.median(sig_Z[mask_Z]) / np.median(sig_R[mask_R]))
B_res, B_n, _ = variant(Z["mean"], Z["msq"], sig_Z, mask_Z, idxZ, R=R_vox)
report("lead npz, P-rawsig with R = voxelwise median (pre-reg)", {"rice_raw": B_res["rice_raw"]}, B_n)
B2, _, _ = variant(Z["mean"], Z["msq"], sig_Z, mask_Z, idxZ, R=R_ratio, kinds=("rice_raw",))
report("lead npz, P-rawsig with R = ratio of medians (lead)", B2, B_n)

# ====================================================================== C: robustness (lead npz maps)
print("\n########## C. robustness on work/c2pre_sub-01_maps.npz")
print("   (P-own = 2nd-moment with own sigma; P-none = no correction; P-rawsig = Rician inversion with sigma / R, R = 0.926405)")
ROB = []
def row(name, **kw):
    res, n, _ = variant(Z["mean"], Z["msq"], sig_Z, mask_Z, idxZ, R=0.926405, **kw)
    report(name, res, n)
    ROB.append((name, res, n))

row("base (nine shells, rule 0.55-0.95 / 0.04-0.115)")
row("(a) drop long b6750 and b9850", keep=[0, 1, 2, 3, 4, 5, 6])
row("(b) only b <= 4750 (short 1500-4750, long 2300, 4250)", keep=[0, 1, 2, 3, 5, 6])
row("(c1) rule s4750 window 0.05-0.10", rule=(0.55, 0.95, 0.05, 0.10))
row("(c2) rule diffusivity window 0.6-0.9", rule=(0.60, 0.90, 0.04, 0.115))
row("(c3) rule both (c1 + c2)", rule=(0.60, 0.90, 0.05, 0.10))
# (d) halves: x (first array axis) and z (third axis); voxel coordinates over the mask
xx, yy, zz = np.indices(mask_Z.shape)
xm = np.median(xx[mask_Z]); zm = np.median(zz[mask_Z])
row("(d) half x < median (first axis)", vox_mask=(xx < xm))
row("(d) half x >= median (first axis)", vox_mask=(xx >= xm))
row("(d) half z < median (inferior if z up)", vox_mask=(zz < zm))
row("(d) half z >= median (superior if z up)", vox_mask=(zz >= zm))
row("(e) sigma x 0.7 in 2nd-moment correction (and class)", sig_scale=0.7)
row("(e) sigma x 1.3 in 2nd-moment correction (and class)", sig_scale=1.3)

print("\n   V ratio vs CDMD (a=1 0.7539; a free 0.8822) and k_io, from section C rows (P-own = 2nd; P-none; P-rawsig):")
for name, res, n in ROB:
    s = f"   {name[:58]:<58}"
    for kind in ("2nd", "none", "rice_raw"):
        r = res[kind]
        s += f" | {kind[:4]} a1 {r['a=1']['V']:.3f}/{r['a=1']['kio']:.0f}/{r['a=1']['V'] / V_CDMD['a=1']:.2f} af {r['a free']['V']:.3f}/{r['a free']['kio']:.0f}/{r['a free']['V'] / V_CDMD['a free']:.2f}"
    print(s)

# ----------------------------------------------------------- flatness
print("\n   flatness: chi2 (sigma_m units) over ALL library entries for the base class median (P-own, 2nd-moment)")
res_base, n_base, med_base = variant(Z["mean"], Z["msq"], sig_Z, mask_Z, idxZ, R=0.926405, kinds=("2nd",))
L9 = lib.signals(SH)
X = med_base / pas.SIGMA_M; Y = L9 / pas.SIGMA_M
XX = float(np.sum(X ** 2)); YY = np.sum(Y ** 2, 1); XY = Y @ X
chi_a1 = XX - 2 * XY + YY
a_free = np.clip(XY / YY, 0.8, 1.25)
chi_af = XX - 2 * a_free * XY + a_free ** 2 * YY
for mode, chi, thr in (("a=1", chi_a1, 0.64), ("a free", chi_af, 0.75)):
    j0 = int(np.argmin(chi))
    m_hi = lib.V >= thr
    jh = int(np.flatnonzero(m_hi)[np.argmin(chi[m_hi])])
    print(f"   {mode}: global min chi2 {chi[j0]:.3f} at V {lib.V[j0]:.4f} k {lib.kio[j0]:.0f} (entry {j0}); "
          f"min over V >= {thr}: {chi[jh]:.3f} at V {lib.V[jh]:.4f} k {lib.kio[jh]:.0f}; delta chi2 {chi[jh] - chi[j0]:.2f}; "
          f"entries with V >= {thr}: {int(m_hi.sum())}; entries with chi2 <= global min + 1: {int(np.sum(chi <= chi[j0] + 1))}"
          f" (V range {lib.V[chi <= chi[j0] + 1].min():.3f}-{lib.V[chi <= chi[j0] + 1].max():.3f})")
print(f"   library V grid values near the minimum: {sorted(set(np.round(lib.V[(lib.V > 0.35) & (lib.V < 0.5)], 4)))}")
print(f"\ntotal {time.time() - t0:.0f}s")
