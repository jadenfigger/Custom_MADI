"""Paths and shared helpers. W0 and C3 code and data are imported READ-ONLY."""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
ROOT = Path(__file__).resolve().parents[3]; STUDY = Path(__file__).resolve().parents[1]
W0 = ROOT/'analysis/2026-12-22_W0_wand_preparation'; C3 = ROOT/'analysis/2026-12-22_C3_cortical_biology'
P0 = ROOT/'data/external/wand_w0_private'; REL = P0/'release'; P2 = ROOT/'data/external/wand_w2_private'; DL = P2/'downloads'
OUT = P2/'proc'; TAB = STUDY/'tables'; FIG = STUDY/'figures'
if str(W0) not in sys.path: sys.path.append(str(W0))
if str(C3/'scripts') not in sys.path: sys.path.append(str(C3/'scripts'))
# ASL constants (Alsop et al. 2015, single-PLD PCASL; two background-suppression inversions at 0.95 each)
LD, PLD0, T1B, ALPHA, LAM, LAM_GM, T1GM, T1WM = 1.8, 2.0, 1.65, 0.85*0.95**2, 0.90, 0.98, 1.33, 0.83
TR_M0 = 6.0
def load(p): i = nib.load(p); return np.asarray(i.dataobj, dtype=np.float32), i.affine
def apply(A, x): return nib.affines.apply_affine(A, x)
