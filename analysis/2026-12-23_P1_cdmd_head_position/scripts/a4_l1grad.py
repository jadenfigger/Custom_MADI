"""Spread of session-to-session MD gradients along z in L1 that position does NOT explain (beta*P removed). Saved L1 outputs only."""
import glob, os
from p1common import *
def main():
    import pandas as pd; from coil import bscale
    t = pd.read_csv(REPO/"data/external/griffa_zenodo_20527091/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv"); x = t[["R", "A", "S"]].values.astype(float); V = np.load(L1/"work/position_cache.npz")["V"][..., 0]; S = [os.path.basename(f)[:-4] for f in sorted(glob.glob(str(L1/"work/raw/*.npz")))]; P = np.load(L1/"work/parcels.npz"); sb = list(P["subs"]); lm = np.log(P["MD"][[sb.index(s) for s in S]]); g = []
    for i in range(26):
        p = [np.log(bscale(np.column_stack([x[:, 0]*.93, x[:, 1]*.93, V[i, k] - .93*(77 - x[:, 2])]))) for k in range(3)]
        for k in (1, 2):
            d = lm[i, k] - lm[i, 0] - .724*(p[k] - p[0]); ok = np.isfinite(d); g.append(100*np.polyfit(x[ok, 2]*.093, d[ok], 1)[0])
    g = np.array(g).reshape(26, 2); print("L1 unexplained z-gradient %/cm: mean", g.mean(0).round(3), "SD", g.std(0, ddof=1).round(3)); return float(np.sqrt((g.std(0, ddof=1)**2).mean()))
if __name__ == "__main__": main()
