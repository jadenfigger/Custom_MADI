"""Gate 1: compare every AxCaliber1/2 (and 3/4, CHARMED) sidecar + gradient table. Metadata only; opens no image."""
import json, re, glob, os
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; W0 = ROOT/'data/external/wand_w0_private'; OUT = ROOT/'data/external/wand_w4_private'; HERE = Path(__file__).resolve().parents[1]/'verification'
OUT.mkdir(exist_ok=True); HERE.mkdir(exist_ok=True)
FIELDS = 't_bdel ProtocolName SeriesDescription EchoTime RepetitionTime PartialFourier ParallelReductionFactorInPlane EffectiveEchoSpacing DerivedVendorReportedEchoSpacing TotalReadoutTime PixelBandwidth BandwidthPerPixelPhaseEncode DwellTime PulseSequenceDetails SequenceName DiffusionScheme SoftwareVersions WipMemBlock ReceiveCoilName ReceiveCoilActiveElements CoilCombinationMethod MatrixCoilMode PhaseEncodingDirection FlipAngle SliceThickness AcquisitionMatrixPE BaseResolution EchoTrainLength RefLinesPE ConversionSoftwareVersion ScanOptions ImageType'.split()
rows = []
for f in sorted(glob.glob(str(W0/'downloads/sub-*/ses-02/dwi/*AxCaliber[1-4]_*.json')) + glob.glob(str(W0/'downloads/sub-*/ses-02/dwi/*CHARMED_dir-AP*.json')) + glob.glob(str(W0/'downloads/sub-*/ses-02/dwi/*AxCaliberRef*.json'))):
    n = os.path.basename(f); j = json.load(open(f)); m = re.search(r'acq-([A-Za-z]+\d?)', n)[1]; r = dict(participant_id=n[:9], acq=m, file=n, n_field=len(j))
    for k in FIELDS: r[k] = json.dumps(j[k]) if isinstance(j.get(k), list) else j.get(k)
    r['SeriesNumber'] = j.get('SeriesNumber'); r['AcquisitionTime'] = str(j.get('AcquisitionTime')); r['ShimSetting'] = json.dumps(j.get('ShimSetting')); r['TxRefAmp'] = j.get('TxRefAmp')
    b = np.loadtxt(f[:-5]+'.bval').reshape(-1); g = np.loadtxt(f[:-5]+'.bvec').reshape(3, -1); r['n_vol'] = len(b); r['bcounts'] = json.dumps({str(int(k)): int((b == k).sum()) for k in np.unique(b)}); r['b_order'] = hash(tuple(b)); r['bseq'] = ','.join(str(int(x)) for x in b); r['gseq'] = json.dumps(np.round(g, 3).tolist()); r['gtxt'] = np.round(g, 2).tobytes().hex()[:0]
    rows.append(r)
d = pd.DataFrame(rows); d.to_pickle(OUT/'g1_sidecars.pkl'); print(d.groupby('acq').size())
