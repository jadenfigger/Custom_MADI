"""Regional medians of the low-b production fits (run_lowb_fits.py) next to the b >= 1500 baselines and Springer.

Output: outputs/lowb_region_medians.csv and outputs/lowb_table.md.

    python analysis/cdmd_cohort/springer_discrepancy/tabulate_lowb.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tabulate_test_b import C, OUT, REGIONS, SES, SPRINGER, SUB

FOLDERS = [  # (label, bayes folder, map folder)
    ("A8 (b>=1500, 9 shells)", "A8_all_bayes_sigopt", "A8_all_map"),
    ("L8 (all 14 shells)", "L8_all_bayes_sigopt", "L8_all_map"),
    ("L8 without b=50 (13)", "L8_noB50_bayes_sigopt", None),
    ("A2 (D49, 3 shells)", "A2_D49_bayes_sigopt", "A2_D49_map"),
    ("L2 (D49 + b200, 950)", "L2_D49_bayes_sigopt", "L2_D49_map"),
]


def main():
    geom = C.get_geom(SUB, SES, "real")
    ridx = geom.region_idx()
    base = C.FITS / SUB / SES
    rows = []
    for label, bf, mf in FOLDERS:
        folder = base / bf
        assert C.fit_ok(folder), folder
        maps = {k: C.load_ras(folder / f)[0].ravel() for k, f in
                [("kio", "kio_mean.nii.gz"), ("rho", "rho_mean.nii.gz"), ("V", "V_mean.nii.gz"),
                 ("vi", "vi_map.nii.gz"), ("neff", "n_eff.nii.gz"), ("res", "residual.nii.gz")]}
        rmap = C.load_ras(base / mf / "residual_map.nii.gz")[0].ravel() if mf and C.fit_ok(base / mf) else None
        for reg in REGIONS:
            i = ridx[reg]
            rows.append(dict(fit=label, folder=bf, region=reg, n_vox=len(i),
                             med_kio=C.nanmed(maps["kio"][i]), med_rho_1e6=C.nanmed(maps["rho"][i]) / 1e6,
                             med_V=C.nanmed(maps["V"][i]), med_vi=C.nanmed(maps["vi"][i]),
                             med_n_eff=C.nanmed(maps["neff"][i]), med_resid_bayes=C.nanmed(maps["res"][i]),
                             med_resid_map=C.nanmed(rmap[i]) if rmap is not None else np.nan))
    for reg in REGIONS:
        k, rho, V = SPRINGER[reg]
        rows.append(dict(fit="Springer MADI II", folder="NMR Biomed 2023 Table 2", region=reg,
                         med_kio=k, med_rho_1e6=rho, med_V=V))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lowb_region_medians.csv", index=False)
    t = df.pivot(index="region", columns="fit", values=["med_kio", "med_rho_1e6", "med_V"]).reindex(REGIONS)
    md = ["# Low-b production fits: regional medians (k_io / rho 1e6 / V pL)", ""]
    labels = [f[0] for f in FOLDERS] + ["Springer MADI II"]
    tab = pd.DataFrame({"region": REGIONS})
    for lab in labels:
        tab[lab] = [f"{t.loc[r, ('med_kio', lab)]:.3g} / {t.loc[r, ('med_rho_1e6', lab)]:.3g} / "
                    f"{t.loc[r, ('med_V', lab)]:.3g}" if np.isfinite(t.loc[r, ('med_kio', lab)]) else ""
                    for r in REGIONS]
    md += [C.md_table(tab), "", "MAP residual (SSE on S/S0) / n_eff:", ""]
    tab2 = pd.DataFrame({"region": REGIONS})
    for lab in labels[:-1]:
        d = df[df.fit == lab].set_index("region")
        tab2[lab] = [f"{d.loc[r, 'med_resid_map']:.3g} / {d.loc[r, 'med_n_eff']:.3g}" for r in REGIONS]
    md += [C.md_table(tab2), ""]
    (OUT / "lowb_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
