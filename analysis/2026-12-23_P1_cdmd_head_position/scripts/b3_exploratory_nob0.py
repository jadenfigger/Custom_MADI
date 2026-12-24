"""EXPLORATORY, after the frozen result and after b2 showed a near-constant offset of each timing's shells relative to b0. One analysis: same blocks, predictor,
weights and pooling, but MD fitted without the b=0 images, so a common gain offset between b0 and the diffusion-weighted run cancels."""
from b1_stageB import *
import b1_stageB as B
L = {s: dict(np.load(WORK/f"stageB_{s}_real.npz")) for s in SUBS}; O = {}
for nm, sh in (("19", [(19, 50), (19, 350), (19, 800)]), ("49", [(49, 200), (49, 950)])):
    B.SH["x"] = sh; b, w, iso = [], [], []
    for s in SUBS:
        d = L[s]; t = d["main|tissue"]; m = np.isin(t, ("ctx", "wm")); y = lnmd(d, "main", 1, "x") - lnmd(d, "main", 0, "x"); q = person(y[m], (d["main|lb1"] - d["main|lb0"])[m], t[m]); b.append(q[0]); w.append(q[1]); n = m & (np.abs(d["main|r0"][:, 2]) < 20) & (np.abs(d["main|r1"][:, 2]) < 20); iso.append(float(100*np.nanmean(y[n])))
    i = np.array(iso); h = stats.t.ppf(.975, 6)*i.std(ddof=1)/7**.5; O[nm] = dict(pooled=pool(b, w), person=b, without_003=pool(np.delete(b, 2), np.delete(w, 2)), near_isocentre=[float(i.mean()), float(i.mean() - h), float(i.mean() + h)], iso_person=iso)
    print(nm, {k: np.round(v, 2).tolist() for k, v in O[nm].items()})
json.dump(O, open(RES/"exploratory_nob0.json", "w"), indent=1)
