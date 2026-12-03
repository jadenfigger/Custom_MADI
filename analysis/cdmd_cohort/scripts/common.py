"""Shared helpers for the CDMD multi-Delta cohort analysis (paths, regions, loaders, statistics).

Output root can be redirected with the environment variable CDMD_ANALYSIS_OUT (default: analysis/cdmd_cohort);
used by the synthetic self-test so that real outputs are never touched.
"""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DERIV = REPO / "data/subjects/cdmd/derivatives"
FITS = DERIV / "madi-fits"
PREP = DERIV / "madi-prep"
SEGS = DERIV / "cdmd"
COHORT_DIR = REPO / "analysis/cdmd_cohort"
OUT_ROOT = Path(os.environ.get("CDMD_ANALYSIS_OUT", COHORT_DIR))
OUTPUTS = OUT_ROOT / "outputs"
FIGURES = OUT_ROOT / "figures"
DELTA_OUT = REPO / "analysis/cdmd_delta_comparison/outputs"
LIMITS_JSON = DELTA_OUT / "fig_maps_bayes_grid_sigopt_limits.json"

SIGMA_M = 0.010934
N_SUBJECTS = 26
N_RESCAN = 7          # sub-001..007 have ses-02
N_REAL = 14           # sub-001..014 have part-real data
ADC_MAX = 1.5e-3
RHO_SCALE = 1e6

REGIONS = {
    "cortical_GM": list(range(1000, 1036)) + list(range(2000, 2036)),
    "cerebral_WM": [2, 41],
    "thalamus": [10, 49],
    "caudate": [11, 50],
    "putamen": [12, 51],
    "hippocampus": [17, 53],
    "cerebellar_cortex": [8, 47],
    "cerebellar_WM": [7, 46],
    "brainstem": [16],
}
REGION_NAMES = list(REGIONS)
REGION_PRETTY = {"cortical_GM": "Cortical GM", "cerebral_WM": "Cerebral WM", "thalamus": "Thalamus",
                 "caudate": "Caudate", "putamen": "Putamen", "hippocampus": "Hippocampus",
                 "cerebellar_cortex": "Cerebellar cortex", "cerebellar_WM": "Cerebellar WM", "brainstem": "Brainstem"}
CSF_LABELS = [4, 43, 14, 15, 24]
# lateral temporal cortex (bankssts, inferior/middle/superior temporal, transverse temporal), used to pick the montage slice
TEMPORAL_LABELS = [1001, 1009, 1015, 1030, 1034, 2001, 2009, 2015, 2030, 2034]

BAYES_ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB", "A8_all"]
ARM_SHORT = {"A1_D19": "A1", "A2_D49": "A2", "A3_mixA": "A3", "A4_mixB": "A4", "A8_all": "A8"}
ARM_LABEL = {"A1_D19": "A1  Δ19 (3 shells)", "A2_D49": "A2  Δ49 (3 shells)", "A3_mixA": "A3  mixed Δ (3)",
             "A4_mixB": "A4  mixed Δ (3)", "A8_all": "A8  all (9 shells)"}
ARM_GROUP = {"A1_D19": "single", "A2_D49": "single", "A3_mixA": "mixed", "A4_mixB": "mixed", "A8_all": "all"}
# one colour scheme everywhere: single-Delta = blues, mixed-Delta = orange/vermillion, all shells = dark grey
ARM_COLOR = {"A1_D19": "#0072B2", "A2_D49": "#56B4E9", "A3_mixA": "#D55E00", "A4_mixB": "#E69F00", "A8_all": "#333333"}
REGION_COLOR = {"cortical_GM": "#0072B2", "cerebral_WM": "#E69F00", "thalamus": "#009E73", "caudate": "#CC79A7",
                "putamen": "#D55E00", "hippocampus": "#56B4E9", "cerebellar_cortex": "#999999",
                "cerebellar_WM": "#F0E442", "brainstem": "#000000"}

# key, label, unit label (matplotlib), plain unit
PARAMS = [("kio", r"$k_{io}$", r"s$^{-1}$", "1/s"),
          ("rho", r"$\rho$", r"$10^{6}$ cells/µL", "1e6 cells/uL"),
          ("V", r"$V$", "pL", "pL"),
          ("vi", r"$v_i$", "unitless", "-")]
PARAM_KEYS = [p[0] for p in PARAMS]
PARAM_PLAIN = {"kio": "k_io", "rho": "rho", "V": "V", "vi": "v_i"}
PARAM_LABEL = {p[0]: (f"{p[1]} ({p[2]})" if p[2] != "unitless" else p[1]) for p in PARAMS}
RELSD_PARAMS = ["kio", "rho", "V"]

SETS = ["main", "mag_all", "real_only"]


def main_part(sub: str) -> str:
    """'main' data type: part-real where available (sub-001..014), else magnitude."""
    return "real" if int(sub.split("-")[1]) <= N_REAL else "mag"


def all_sessions():
    out = []
    for i in range(1, N_SUBJECTS + 1):
        out.append((f"sub-{i:03d}", "ses-01"))
        if i <= N_RESCAN:
            out.append((f"sub-{i:03d}", "ses-02"))
    return out


def parts_for(sub: str):
    return ["real", "mag"] if int(sub.split("-")[1]) <= N_REAL else ["mag"]


# ------------------------------------------------------------------------------------------ fit discovery
def fit_folder(sub, ses, part, arm, method) -> Path:
    pre = "mag_" if part == "mag" else ""
    if method == "map":
        return FITS / sub / ses / f"{pre}{arm}_map"
    return FITS / sub / ses / f"{pre}{arm}_bayes_sigopt"


def fit_ok(folder: Path) -> bool:
    t = folder / "timing.json"
    if not t.is_file():
        return False
    try:
        return json.loads(t.read_text(encoding="utf-8")).get("returncode", None) == 0
    except Exception:
        return False


def fit_mtime(folder: Path) -> int:
    return int((folder / "timing.json").stat().st_mtime)


# ------------------------------------------------------------------------------------------ image IO
def load_ras(path, vol=None, dtype=np.float32):
    """Load as closest-canonical (RAS+) array; returns (data, affine, voxel sizes)."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    assert nib.aff2axcodes(img.affine) == ("R", "A", "S"), path
    d = np.asanyarray(img.dataobj)
    if vol is not None:
        d = d[..., vol]
    return d.astype(dtype), img.affine, np.array(img.header.get_zooms()[:3], float)


def prep_file(sub, ses, part, delta, ext="nii.gz"):
    pre = "part-real_" if part == "real" else ""
    return PREP / sub / ses / "dwi" / f"{sub}_{ses}_{pre}acq-delta{delta}_desc-shellavg_dwi.{ext}"


def seg_files(sub, ses, part):
    pre = "part-real_" if part == "real" else ""
    d = SEGS / sub / ses / "dwi"
    return d / f"{sub}_{ses}_{pre}space-dwi_desc-brain_mask.nii.gz", d / f"{sub}_{ses}_{pre}space-dwi_desc-aparcaseg_dseg.nii.gz"


class Geom:
    """Per session x part geometry: brain mask, segmentation, inclusion mask (mask & b0>0 & ADC<=1.5e-3), region ids."""

    def __init__(self, sub, ses, part):
        self.sub, self.ses, self.part = sub, ses, part
        mf, sf = seg_files(sub, ses, part)
        m, self.affine, self.zooms = load_ras(mf)
        self.mask = m > 0
        self.shape = self.mask.shape
        self.seg = np.rint(load_ras(sf)[0]).astype(np.int32)
        f19 = prep_file(sub, ses, part, 19)
        bvals = np.loadtxt(prep_file(sub, ses, part, 19, "bval")).ravel()
        assert abs(bvals[1] - 1500) < 1, f"{f19}: vol1 is not b=1500"
        self.b0 = load_ras(f19, 0, np.float64)[0]
        self.s1500 = load_ras(f19, 1, np.float64)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            adc = np.log(self.b0 / self.s1500) / 1500.0
        adc_def = (self.b0 > 0) & (self.s1500 > 0) & np.isfinite(adc)
        self.b0pos = self.b0 > 0
        self.adc_bad = ~adc_def | (adc > ADC_MAX)
        self.keep = self.mask & self.b0pos & ~self.adc_bad
        self.regid = np.zeros(self.shape, np.int8)
        self.counts = {}
        for k, (r, labs) in enumerate(REGIONS.items(), start=1):
            reg = self.mask & np.isin(self.seg, labs)
            self.regid[reg & self.keep] = k
            self.counts[r] = dict(n_in_mask=int(reg.sum()), n_b0_le0=int((reg & ~self.b0pos).sum()),
                                  n_adc_excl=int((reg & self.b0pos & self.adc_bad).sum()),
                                  n_kept=int((reg & self.keep).sum()))
        self._idx = None

    def region_idx(self):
        if self._idx is None:
            flat = self.regid.ravel()
            self._idx = {r: np.flatnonzero(flat == k) for k, r in enumerate(REGIONS, start=1)}
        return self._idx

    @property
    def tissue_show(self):
        """Display mask: inclusion mask & labelled & not CSF/ventricle."""
        return self.keep & (self.seg > 0) & ~np.isin(self.seg, CSF_LABELS)


@functools.lru_cache(maxsize=6)
def get_geom(sub, ses, part) -> Geom:
    return Geom(sub, ses, part)


def geom_available(sub, ses, part) -> bool:
    mf, sf = seg_files(sub, ses, part)
    return mf.is_file() and sf.is_file() and prep_file(sub, ses, part, 19).is_file()


# ------------------------------------------------------------------------------------------ statistics
def wcv_pairs(x1, x2):
    """Within-subject CV = sqrt(mean_i(s_i^2 / m_i^2)), s_i^2 = (x1-x2)^2/2, m_i = pair mean (pairs with m<=0 dropped).
    Works on the last axis; leading axes are batch axes (bootstrap)."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    m = (x1 + x2) / 2
    s2 = (x1 - x2) ** 2 / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(m > 0, s2 / m ** 2, np.nan)
    return np.sqrt(np.nanmean(r, axis=-1))


def icc31(x1, x2):
    """ICC(3,1): two-way mixed, consistency, single measure; n targets x k=2 measurements (last axis = targets)."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    n = x1.shape[-1]
    k = 2
    rm = (x1 + x2) / 2
    gm = rm.mean(axis=-1, keepdims=True)
    c1 = x1.mean(axis=-1, keepdims=True)
    c2 = x2.mean(axis=-1, keepdims=True)
    ssr = k * ((rm - gm) ** 2).sum(axis=-1)
    ssc = n * (((c1 - gm) ** 2) + ((c2 - gm) ** 2))[..., 0]
    sst = ((x1 - gm) ** 2 + (x2 - gm) ** 2).sum(axis=-1)
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    mse = sse / ((n - 1) * (k - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (msr - mse) / (msr + (k - 1) * mse)


def boot_ci(x1, x2, fn, n_boot=2000, seed=20261016, alpha=0.05, min_n=3):
    """Bootstrap percentile CI over subjects (rows of the pair vectors)."""
    n = len(x1)
    if n < min_n:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    a, b = np.asarray(x1)[idx], np.asarray(x2)[idx]
    with np.errstate(all="ignore"):
        v = fn(a, b)
    v = v[np.isfinite(v)]
    if v.size < 50:
        return np.nan, np.nan
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def nanmed(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def load_region_medians(path=None) -> pd.DataFrame:
    p = Path(path) if path else OUTPUTS / "region_medians.csv"
    return pd.read_csv(p)


def long_params(df: pd.DataFrame) -> pd.DataFrame:
    """region_medians (wide in parameter) -> long: one row per sub/ses/part/arm/method/region/param."""
    keys = ["sub", "ses", "part", "arm", "method", "region", "n_vox"]
    parts = []
    for p in PARAM_KEYS:
        d = df[keys].copy()
        d["param"] = p
        d["value"] = df[f"med_{p}"]
        d["relsd"] = df[f"relsd_{p}"] if f"relsd_{p}" in df else np.nan
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def subset_set(df: pd.DataFrame, which: str) -> pd.DataFrame:
    """Rows (ses-01 only) for an inter-subject set: main / mag_all / real_only."""
    d = df[df.ses == "ses-01"]
    if which == "main":
        if not len(d):
            return d
        return d[[p == main_part(s) for s, p in zip(d["sub"], d["part"])]]
    if which == "mag_all":
        return d[d.part == "mag"]
    if which == "real_only":
        return d[d.part == "real"]
    raise ValueError(which)


def md_table(df: pd.DataFrame, floatfmt="{:.3g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def note(msg: str):
    print(f"[note] {msg}", flush=True)
