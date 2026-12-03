"""Tabulate Test B (sub-001 ses-01 part-real): regional medians of the Bayes refits next to Springer MADI II.

Read-only on data/; writes only outputs/test_b_region_medians.csv and outputs/test_b_table.md.  Re-runnable:
folders without a timing.json returncode 0 are reported with status "missing" and NaNs.

    python analysis/cdmd_cohort/springer_discrepancy/tabulate_test_b.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/scripts"))
import common as C  # noqa: E402

SUB, SES, PART = "sub-001", "ses-01", "real"
OUT = Path(__file__).resolve().parent / "outputs"
REGIONS = ["cortical_GM", "cerebral_WM", "thalamus", "caudate", "putamen", "hippocampus"]
ARMS = {"A8_all": 19, "A2_D49": 49}      # arm -> Delta of the measured-S0 file
VARIANTS = ["baseline", "fits0", "fw", "fits0fw"]
SUFFIX = {"baseline": "", "fits0": "_fits0", "fw": "_fw", "fits0fw": "_fits0fw"}
# NMR Biomed 2023 Table 2 (MADI II): k_io (1/s), rho (1e6/uL), V (pL).  Caudate rho printed 0.11 (probably 1.1).
SPRINGER = {"cortical_GM": (6.6, 0.11, 6.0), "cerebral_WM": (22, 0.69, 0.91), "thalamus": (22, 0.62, 1.2),
            "caudate": (40, 0.11, 0.72), "putamen": (17, 0.29, 2.6), "hippocampus": (np.nan, np.nan, np.nan)}

COLS = ["arm", "variant", "folder", "status", "region", "n_vox", "med_kio", "med_rho_1e6", "med_V", "med_vi",
        "med_n_eff", "med_resid_bayes", "med_resid_bayes_norm", "med_s0_ratio", "p05_s0_ratio", "p95_s0_ratio",
        "med_fw_mass", "mean_fw_mass", "frac_kio_nan", "med_resid_map"]


def arm_file(arm, D):
    return (C.PREP / SUB / SES / "dwi" / "arms" / f"{SUB}_{SES}_part-{PART}_arm-{arm}_acq-delta{D}_dwi.nii.gz")


def rd(folder, name, idx):
    p = folder / name
    return C.load_ras(p)[0].ravel()[idx] if p.is_file() else None


def main():
    OUT.mkdir(exist_ok=True)
    geom = C.get_geom(SUB, SES, PART)
    ridx = geom.region_idx()

    # measured S0 per arm
    s0 = {}
    allidx = np.concatenate([ridx[r] for r in REGIONS])
    a19 = C.load_ras(arm_file("A8_all", 19), vol=0, dtype=np.float64)[0].ravel()
    a49 = C.load_ras(arm_file("A8_all", 49), vol=0, dtype=np.float64)[0].ravel()
    rel = np.abs(a19[allidx] - a49[allidx]) / np.maximum(np.abs(a19[allidx]), 1e-12)
    print(f"[check] A8_all vol0 delta19 vs delta49: max rel diff on region voxels = {rel.max():.3e}")
    assert rel.max() < 1e-6, "A8_all vol 0 differs between delta19 and delta49"
    for arm, D in ARMS.items():
        s0[arm] = C.load_ras(arm_file(arm, D), vol=0, dtype=np.float64)[0].ravel()

    base = C.FITS / SUB / SES
    rows = []
    for arm in ARMS:
        mapf = base / f"{arm}_map"
        resid_map = rd(mapf, "residual_map.nii.gz", slice(None)) if C.fit_ok(mapf) else None
        for var in VARIANTS:
            name = f"{arm}_bayes_sigopt{SUFFIX[var]}"
            folder = base / name
            ok = C.fit_ok(folder)
            print(f"[fit] {name}: {'ok' if ok else 'MISSING'}")
            if ok:
                kio = C.load_ras(folder / "kio_mean.nii.gz")[0].ravel()
                maps = {k: rd(folder, f, slice(None)) for k, f in
                        [("rho", "rho_mean.nii.gz"), ("V", "V_mean.nii.gz"), ("vi", "vi_map.nii.gz"),
                         ("neff", "n_eff.nii.gz"), ("res", "residual.nii.gz"), ("s0fit", "s0_fit_map.nii.gz"),
                         ("fw", "free_water_mass.nii.gz")]}
            for reg in REGIONS:
                idx = ridx[reg]
                r = dict.fromkeys(COLS, np.nan)
                r.update(arm=arm, variant=var, folder=name, status="ok" if ok else "missing", region=reg,
                         n_vox=len(idx))
                if ok:
                    g = lambda a: None if a is None else a[idx]  # noqa: E731
                    S0 = s0[arm][idx]
                    r["med_kio"] = C.nanmed(kio[idx])
                    r["frac_kio_nan"] = float(np.mean(~np.isfinite(kio[idx])))
                    r["med_rho_1e6"] = C.nanmed(g(maps["rho"])) / C.RHO_SCALE
                    r["med_V"] = C.nanmed(g(maps["V"]))
                    r["med_vi"] = C.nanmed(g(maps["vi"])) if maps["vi"] is not None else np.nan
                    r["med_n_eff"] = C.nanmed(g(maps["neff"])) if maps["neff"] is not None else np.nan
                    if maps["res"] is not None:
                        res = maps["res"][idx]
                        r["med_resid_bayes"] = C.nanmed(res)
                        if var in ("fits0", "fits0fw"):
                            with np.errstate(divide="ignore", invalid="ignore"):
                                r["med_resid_bayes_norm"] = C.nanmed(res / S0 ** 2)
                        else:
                            r["med_resid_bayes_norm"] = r["med_resid_bayes"]
                    if maps["s0fit"] is not None:
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ratio = maps["s0fit"][idx] / S0
                        ratio = ratio[np.isfinite(ratio)]
                        if ratio.size:
                            r["med_s0_ratio"] = float(np.median(ratio))
                            r["p05_s0_ratio"] = float(np.percentile(ratio, 5))
                            r["p95_s0_ratio"] = float(np.percentile(ratio, 95))
                    if maps["fw"] is not None:
                        fw = maps["fw"][idx]
                        r["med_fw_mass"] = C.nanmed(fw)
                        fwf = fw[np.isfinite(fw)]
                        r["mean_fw_mass"] = float(fwf.mean()) if fwf.size else np.nan
                if resid_map is not None:
                    r["med_resid_map"] = C.nanmed(resid_map[idx])   # baseline MAP residual, same for all variants
                rows.append(r)
        # Springer rows
        for reg in REGIONS:
            k, rho, V = SPRINGER[reg]
            r = dict.fromkeys(COLS, np.nan)
            r.update(arm=arm, variant="springer_MADI_II", folder="NMR Biomed 2023 Table 2", status="reference",
                     region=reg, n_vox=np.nan, med_kio=k, med_rho_1e6=rho, med_V=V)
            rows.append(r)

    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(OUT / "test_b_region_medians.csv", index=False)

    # ---- markdown
    short = {"baseline": "base", "fits0": "fits0", "fw": "fw", "fits0fw": "fits0fw", "springer_MADI_II": "springer"}
    md = ["# Test B: sub-001 ses-01 part-real regional medians vs Springer MADI II", "",
          "Medians over inclusion-mask voxels (brain & b0>0 & ADC<=1.5e-3). k_io in 1/s, rho in 1e6 cells/uL, V in pL. "
          "Blank = fit missing / not available. Springer caudate rho printed as 0.11 (probably 1.1).", ""]
    for arm in ARMS:
        d = df[df.arm == arm]
        miss = [v for v in VARIANTS if (d[(d.variant == v)].status == "missing").all()]
        md += [f"## {arm}", ""]
        if miss:
            md += [f"Missing variants: {', '.join(miss)}", ""]
        t = pd.DataFrame({"region": REGIONS})
        for v in VARIANTS + ["springer_MADI_II"]:
            dv = d[d.variant == v].set_index("region")
            for col, lab in [("med_kio", "k_io"), ("med_rho_1e6", "rho"), ("med_V", "V")]:
                t[f"{short[v]} {lab}"] = [dv.loc[g, col] for g in REGIONS]
        md += [C.md_table(t, "{:.3g}"), ""]
        t2 = pd.DataFrame({"region": REGIONS})
        for v in VARIANTS:
            dv = d[d.variant == v].set_index("region")
            for col, lab in [("med_resid_bayes_norm", "resid_norm"), ("med_resid_map", "resid_map"),
                             ("med_s0_ratio", "s0_ratio"), ("med_fw_mass", "fw_mass"), ("med_n_eff", "n_eff")]:
                t2[f"{short[v]} {lab}"] = [dv.loc[g, col] for g in REGIONS]
        md += ["Secondary diagnostics (resid_norm = Bayes residual on S/S0 scale; resid_map = baseline MAP residual, "
               "same for all variants):", "", C.md_table(t2, "{:.3g}"), ""]
    (OUT / "test_b_table.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[done] wrote {OUT / 'test_b_region_medians.csv'} and test_b_table.md")


if __name__ == "__main__":
    main()
