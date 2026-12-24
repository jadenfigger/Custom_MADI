"""Hash every input used, list exclusions. Usage: python -B manifest.py <study>"""
import sys, os, json, hashlib, glob
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts"); from common import *
st = sys.argv[1]; F = []
for s, e in VISITS + [(8, 1)]:
    b = dwi_base(s, e); F += [b + x for x in (".nii.gz", ".bval", ".bvec", ".delta")] + [released(s, e, k) for k in ("dwi", "t1") if os.path.exists(released(s, e, k))] + glob.glob(deriv(s, e) + "dwi/*xfm.mat") + ([t1_path(s, e)] if s <= 3 or (s, e) in ((5, 2), (7, 1)) else [])
F += glob.glob(ROOT + "/derivatives/preproc/sub-03/ses-0*/dwi/*noisemap_dwi.nii.gz") + sorted(glob.glob(REGEN + "/*")) + [os.path.dirname(REGEN) + "/surf/aparc_fsa5.csv"] + glob.glob(os.path.dirname(REGEN) + "/FastSurfer/checkpoints/*.pkl")
def h(p):
    q = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 22): q.update(c)
    return dict(path=p.replace("\\", "/"), bytes=os.path.getsize(p), sha256=q.hexdigest())
with ThreadPoolExecutor(6) as x: rows = list(x.map(h, F))
json.dump({"dataset": "OpenNeuro ds008771 1.0.5", "files": rows}, open(f"{st}/outputs/source_manifest.json", "w"), indent=1)
json.dump({"excluded": [{"path": ROOT + "/derivatives/preproc/sub-03/ses-02/dwi/tmpg69h6s3h", "reason": "stray temporary file (metadata audit section 5); never opened"},
  {"path": "12 derivatives for sub-01 and sub-02", "reason": "HTTP 403 from OpenNeuro; see download_manifest.json and DEVIATIONS D1"},
  {"path": "raw complex DWI, revpeb0", "reason": "not needed; only sidecars and gradient tables were read"}],
  "participants_excluded": [], "visits_excluded": [], "parcels_excluded": [], "sub-08": "descriptive only",
  "voxels": "labelled voxels with first-volume b0 below 3% of its 99th percentile were dropped at extraction (DEVIATIONS D5); non-positive S0 or 27/45 ms signal at b<=5000 dropped as planned"}, open(f"{st}/outputs/exclusion_manifest.json", "w"), indent=1); print(len(rows), "files hashed")
