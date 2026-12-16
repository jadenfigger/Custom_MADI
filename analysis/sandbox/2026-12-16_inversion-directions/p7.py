"""P7: does the noiseless V0 posterior track packing? true v_i vs posterior E[v_i] per arm at k=60 (all 369), plus
posterior mass on the generating geometry and on geometries within |dv_i|<0.02. Finite V0, orig grid."""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import edir as E
lib = E.Lib(E.ORIG)
gvi = np.array([lib.vi[lib.gix == g][0] for g in range(lib.G)]); gV = np.array([lib.V[lib.gix == g][0] for g in range(lib.G)])
for k in (20.0, 60.0):
    Y = np.array([lib.y(lib.entry(g, k)) for g in range(lib.G)])
    for arm, sl in (("A1", slice(0, 3)), ("A2", slice(3, 6))):
        K, _, pg, _ = E.post(lib, arm, Y[:, sl])
        Evi = pg @ gvi; ElV = pg @ np.log(gV)
        near = np.array([pg[g][np.abs(gvi - gvi[g]) < 0.02].sum() for g in range(lib.G)])
        r = np.corrcoef(gvi, Evi)[0, 1]; rV = np.corrcoef(np.log(gV), ElV)[0, 1]
        sl_ = np.polyfit(gvi, Evi, 1)[0]
        print("k%g %s corr(true vi, E[vi]) %.3f slope %.3f E[vi] range %.3f-%.3f | corr(logV) %.3f | p(true g) median %.3f | p(|dvi|<.02) median %.3f | K median %.2f" % (
            k, arm, r, sl_, Evi.min(), Evi.max(), rV, np.median(pg[np.arange(lib.G), np.arange(lib.G)]), np.median(near), np.median(K)))
