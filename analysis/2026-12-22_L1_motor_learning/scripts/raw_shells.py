"""Stream each raw session, keep per-shell mean images, all b0 volumes and per-volume statistics; discard the raw 4D file.
usage: raw_shells.py WORKERS [sub ...]   Output: data/external/.../shells/sub_ses.npz"""
import gzip, io, os, re, sys, threading, time, zipfile, numpy as np, nibabel as nib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_zip import HTTPFile, BASE
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../data/external/griffa_zenodo_20527091"))
OUT = ROOT + "/shells"; os.makedirs(OUT, exist_ok=True)
SUBS = "003 004 006 007 009 010 011 012 013 014 017 018 019 021 022 024 025 026 027 028 029 030 031 032 033 034 035 036".split()
def one(t):
    sub, ses = t; o = f"{OUT}/sub-{sub}_ses-{ses}.npz"
    if os.path.exists(o): return
    t0 = time.time(); z = zipfile.ZipFile(HTTPFile(BASE % f"diff_data_sub-{sub}.zip"))
    n = {os.path.basename(i.filename): i for i in z.infolist()}; p = f"sub-{sub}_ses-{ses}_diff"
    b = np.array(z.read(n[p + ".bval"]).split(), float); bv = np.array(z.read(n[p + ".bvec"]).split(), float).reshape(3, -1)
    b = np.round(b, -1); us = np.unique(b)
    with z.open(n[p + ".nii.gz"]) as raw, gzip.GzipFile(fileobj=io.BufferedReader(raw, 1 << 22)) as g:
        h = nib.Nifti1Header.from_fileobj(g); g.read(int(h["vox_offset"]) - g.tell())
        sh = h.get_data_shape(); dt = h.get_data_dtype(); nb = int(np.prod(sh[:3])) * dt.itemsize
        sl, ic = [float(x) if np.isfinite(x) else 0. for x in (h["scl_slope"], h["scl_inter"])]; sl = sl or 1.
        assert sh[3] == len(b)
        S = {u: np.zeros(sh[:3], np.float64) for u in us}; b0 = []; first = {}; vm = []
        mask = None; T = np.zeros((6,) + sh[:3]); 
        for v in range(sh[3]):
            x = np.frombuffer(g.read(nb), dt).reshape(sh[:3], order="F") * sl + ic
            S[b[v]] += x
            if b[v] == 0: b0.append(x.astype(np.float32))
            if mask is None: mask = x > 0.3 * np.percentile(x, 98)
            vm.append([x[mask].mean(), np.median(x[mask]), x[mask].std()])
        assert len(g.read(1)) == 0  # reaches gzip CRC check
    np.savez_compressed(o + f".{os.getpid()}.tmp.npz", b=b, bvec=bv, shells=us, S=np.stack([S[u] / (b == u).sum() for u in us]).astype(np.float32),
                        b0=np.stack(b0), vm=np.array(vm), affine=h.get_best_affine(), mask=mask)
    os.replace(o + f".{os.getpid()}.tmp.npz", o); print(sub, ses, sh, round(time.time() - t0), "s", flush=True)
if __name__ == "__main__":
    w = int(sys.argv[1]); subs = sys.argv[2:] or SUBS
    def safe(t):
        for k in range(4):
            try: return one(t)
            except Exception as e: print("RETRY", t, repr(e)[:200], flush=True); time.sleep(10)
        print("FAILED", t, flush=True)
    with ThreadPoolExecutor(w) as ex: list(ex.map(safe, [(s, k) for s in subs for k in ("01", "02", "03")]))
