"""Extract deterministic per-subject sampled anatomical voxels for A8."""
import os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
os.environ['CDMD_ANALYSIS_OUT'] = str(OUT)
sys.path.insert(0, str(ROOT / 'analysis/cdmd_cohort/pi_update'))
import posterior_width as PW
from madi.library import load_library_meta

regions = ['cortical_GM', 'cerebral_WM', 'thalamus', 'caudate', 'putamen', 'hippocampus']
meta = load_library_meta(str(ROOT / 'data/libraries/madi_cdmd_d8_D19-49.npz'))
for n in range(1,15):
    sub = f'sub-{n:03d}'
    geom = PW.C.get_geom(sub, 'ses-01', 'real')
    idx = geom.region_idx()
    rng = np.random.default_rng(20261204+n)
    choices = [np.sort(rng.choice(idx[r], min(100,len(idx[r])), replace=False)) for r in regions]
    ras = np.concatenate(choices)
    region = np.concatenate([np.full(len(c),i) for i,c in enumerate(choices)])
    m, triples, mask_idx, shape, mask = PW.load_arm(sub,'A8_all',meta['b_values'])
    rows = PW.PE.native_rows(mask,mask_idx,shape,ras)
    assert (rows>=0).all()
    np.savez_compressed(OUT / f'{sub}_roi_a8.npz', measured=m[rows].astype('float32'), ras=ras, region=region,
                        region_names=np.array(regions), triples=np.array(triples))
    full_means=[]; counts=[]
    for name in regions:
        allrows=PW.PE.native_rows(mask,mask_idx,shape,idx[name])
        assert (allrows>=0).all()
        full_means.append(np.mean(m[allrows],axis=0)); counts.append(len(allrows))
    np.savez_compressed(OUT / f'{sub}_roi_a8_fullmeans.npz',means=np.array(full_means),counts=np.array(counts),region_names=np.array(regions),triples=np.array(triples))
    print(sub, len(rows), flush=True)
