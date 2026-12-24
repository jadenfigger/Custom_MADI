"""Shared paths and helpers for W1. Participant-level data stay in PRIV (untracked); only aggregates go in the study folder."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / 'analysis/2026-12-22_W1_wand_gamma'
W0 = ROOT / 'data/external/wand_w0_private'; REL = W0 / 'release'
PRIV = ROOT / 'data/external/wand_w1_private'
RED = PRIV / 'reduced'; SRC = PRIV / 'source'; REG = PRIV / 'coreg'
COREG = W0 / 'official/cardiff_wand/ancillary_files/meg/Coregistered_MRI_scans'
VIS = ['pericalcarine', 'cuneus', 'lingual', 'lateraloccipital']
FS = 300.0            # Hz after reduction
T0, T1 = -1.6, 3.2    # s around stimulus onset kept in the reduced files

def w0_retrieve():
    """W0's checksum-verified downloader, imported read-only and pointed at the W1 folder."""
    sys.path.insert(0, str(ROOT / 'analysis/2026-12-22_W0_wand_preparation')); sys.dont_write_bytecode = True
    import retrieve; retrieve.DL = PRIV / 'raw'; retrieve.DL.mkdir(parents=True, exist_ok=True); return retrieve
