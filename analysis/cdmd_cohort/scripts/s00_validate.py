"""Validation of region_medians.csv (sub-001 ses-01 part-real, Bayes) against analysis/cdmd_delta_comparison/outputs/slide_table_v2.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as C

PRETTY_TO_KEY = {v: k for k, v in C.REGION_PRETTY.items()}


def run():
    ref_f = C.DELTA_OUT / "slide_table_v2.csv"
    rm_f = C.OUTPUTS / "region_medians.csv"
    if not (ref_f.exists() and rm_f.exists()):
        C.note("validation: slide_table_v2.csv or region_medians.csv missing")
        return None
    ref = pd.read_csv(ref_f)
    ref = ref[ref.kept & ref.region.isin(PRETTY_TO_KEY)]
    ref["region"] = ref.region.map(PRETTY_TO_KEY)
    ref["arm"] = ref.arm.str.replace("_bayes_sigopt", "", regex=False)
    ref["param"] = ref.parameter.map({"k_io": "kio", "rho": "rho", "V": "V", "v_i": "vi"})
    ref.loc[ref.param == "rho", "median"] /= C.RHO_SCALE
    L = C.long_params(C.load_region_medians())
    mine = L[(L["sub"] == "sub-001") & (L.ses == "ses-01") & (L.part == "real") & (L.method == "bayes")]
    if mine.empty:
        C.note("validation: sub-001 ses-01 part-real Bayes rows absent")
        return None
    m = ref.merge(mine, on=["arm", "region", "param"], suffixes=("_ref", "_new"))
    m["rel_err"] = (m["median"] - m["value"]).abs() / m["median"].abs()
    m["n_diff"] = m["n_voxels"] - m["n_vox"]
    ok_rs = m[m.param.isin(C.RELSD_PARAMS)]
    rs_err = (ok_rs["median_rel_sd"] - ok_rs["relsd"]).abs().max()
    msg = (f"validation vs slide_table_v2.csv: {len(m)} arm x region x parameter cells, max relative error of medians "
           f"{m.rel_err.max():.2e}, max |N voxel difference| {int(m.n_diff.abs().max())}, max |relSD difference| {rs_err:.2e}")
    print(msg)
    (C.OUTPUTS / "validation_slide_table_v2.txt").write_text(msg + "\n", encoding="utf-8")
    return dict(n_cells=len(m), max_rel_err=float(m.rel_err.max()), max_n_diff=int(m.n_diff.abs().max()), max_relsd_diff=float(rs_err))


if __name__ == "__main__":
    run()
