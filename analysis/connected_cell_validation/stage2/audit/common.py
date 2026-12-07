import sys, json, numpy as np
ROOT=r"C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/connected_cell_validation"
sys.path.insert(0, ROOT)
from ccv import units as U
from ccv import schema as SC
Z=np.load(ROOT+"/sol_returns/unpacked/out/ccv_v1_merged.npz",allow_pickle=True)
def arr(r,a): return Z[f"{r}__{a}"]
def meta(r): return json.loads(str(Z[f"{r}__meta_json"]))
def idx9(proto):
    return U.nine_shell_columns(*U.PROTOCOLS[proto])
