"""FIG3 Connectome 2.0 numbers: the same library-PCA GM-box and nested-shell quantities as compute.py, for the C2 library.

Reuses compute.py's functions unchanged (pca_gm, GM_BOX, SIGMA_M via probes/pas.py). First reproduces the CDMD CSVs
(fig3_library_pca_gm_box.csv, fig3_inset_nested_shells.csv) exactly, then computes the Connectome 2.0 values.
Writes only new files: fig3c2_library_pca_gm_box.csv and fig3c2_inset_nested_shells.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compute as C  # noqa: E402

LIB_C2 = C.ROOT / "analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz"
C2_SHORT = [(13, 1500), (13, 2400), (13, 3450), (13, 4750), (13, 6000)]
C2_LONG = [(30, 2300), (30, 4250), (30, 6750), (30, 9850)]
C2_ALL9 = C2_SHORT + C2_LONG


def pca_table(lib, sets):
    """Same construction as compute.py main() for the library PCA table."""
    rows = []
    for name, shells in sets:
        sd, n = C.pca_gm(lib, shells)
        rec = dict(set=name, n_entries=n, n_shells=len(shells))
        for i in range(len(shells)):
            rec[f"sd{i+1}"] = sd[i]; rec[f"sd{i+1}_over_sigma"] = sd[i] / C.SIGMA_M
        rec["n_gt_sigma"] = int((sd > C.SIGMA_M).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def nest_table(lib, fulls):
    """Same construction as compute.py main() for the nested-shell (inset) table."""
    rows = []
    for name, full in fulls:
        for k in range(1, len(full) + 1):
            sd, _ = C.pca_gm(lib, full[:k])
            rows.append(dict(set=name, n_shells=k, n_gt_sigma=int((sd > C.SIGMA_M).sum()),
                             sd_last_over_sigma=sd[-1] / C.SIGMA_M))
    return pd.DataFrame(rows)


def main():
    # 1. CDMD reproduction check
    lib_c = C.Lib(C.LIB)
    pca_c = pca_table(lib_c, [("D19 (5 shells)", C.D19), ("D49 (4 shells)", C.D49), ("All 9 shells", C.ALL9)])
    nest_c = nest_table(lib_c, [("D19", C.D19), ("D49", C.D49)])
    ref_pca = pd.read_csv(HERE / "fig3_library_pca_gm_box.csv")
    ref_nest = pd.read_csv(HERE / "fig3_inset_nested_shells.csv")
    assert list(pca_c.columns) == list(ref_pca.columns), (list(pca_c.columns), list(ref_pca.columns))
    assert list(nest_c.columns) == list(ref_nest.columns)
    num = lambda df: df.select_dtypes(include=[np.number]).to_numpy(float)
    ok_pca = np.allclose(num(pca_c), num(ref_pca), rtol=1e-9, atol=0, equal_nan=True)
    ok_nest = np.allclose(num(nest_c), num(ref_nest), rtol=1e-9, atol=0, equal_nan=True)
    print("CDMD reproduction: pca", ok_pca, "nested", ok_nest,
          "max rel diff pca", np.nanmax(np.abs(num(pca_c) - num(ref_pca)) / np.maximum(np.abs(num(ref_pca)), 1e-300)))
    assert ok_pca and ok_nest, "CDMD reproduction failed"

    # 2. Connectome 2.0
    lib_2 = C.Lib(LIB_C2)
    pca_2 = pca_table(lib_2, [("D13 (5 shells)", C2_SHORT), ("D30 (4 shells)", C2_LONG), ("All 9 shells", C2_ALL9)])
    nest_2 = nest_table(lib_2, [("D13", C2_SHORT), ("D30", C2_LONG)])
    pca_2.to_csv(HERE / "fig3c2_library_pca_gm_box.csv", index=False)
    nest_2.to_csv(HERE / "fig3c2_inset_nested_shells.csv", index=False)

    keep_c = lambda L: int(((L.V >= C.GM_BOX["V"][0]) & (L.V <= C.GM_BOX["V"][1]) & (L.rho >= C.GM_BOX["rho"][0])
                            & (L.rho <= C.GM_BOX["rho"][1]) & (L.kio <= C.GM_BOX["kio_max"])).sum())
    print("GM box entries CDMD:", keep_c(lib_c), " C2:", keep_c(lib_2))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("CDMD pca:\n", pca_c.round(6).to_string(index=False))
    print("C2 pca:\n", pca_2.round(6).to_string(index=False))
    print("C2 nest:\n", nest_2.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
