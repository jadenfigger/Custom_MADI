"""Gate 2. Carry the L1 expectation to CDMD head heights. Geometry + L1 saved outputs only."""
import json, zipfile
from p1common import *
import a4_expect as X                      # re-runs the L1 fit (few seconds) and exposes its arrays
O = {}; V, lm, xyz = X.V, X.lm, X.xyz
z = np.stack([V[:, k][:, None] - .93*(X.Stop - xyz[:, 2]) for k in range(3)], 1); R = {}
for lab, cap in (("all heights", 999), ("both sessions <= 85 mm (CDMD range)", 85), ("<= 60 mm", 60)):
    a, b = [], []
    for k in (1, 2):
        m = (z[:, 0] <= cap) & (z[:, k] <= cap); p = np.where(m, X.p0[:, k] - X.p0[:, 0], np.nan); y = np.where(m, lm[:, k] - lm[:, 0], np.nan); a.append(p - np.nanmean(p, 1, keepdims=True)); b.append(y - np.nanmean(y, 1, keepdims=True))
    R[lab] = X.boot(np.hstack(a), np.hstack(b)); print(lab, np.round(R[lab], 3))
O["beta_L1_by_height_cap"] = R
r = []                                     # superior cortex: blocks whose ses-01 centre lies within 30 mm of the cortex top
T = json.load(open(RES/"shift_table.json"))["rows"]
for s, t in zip(SUBS, T):
    d = np.load(WORK/f"noise_{s}.npz"); m = (d["tissue"] == "ctx") & (d["r0"][:, 2] > t[0] - 30); dl = 100*(d["lb1"] - d["lb0"])[m].mean(); iso = (np.abs(d["r0"][:, 2]) < 20) & (np.abs(d["r1"][:, 2]) < 20) & np.isin(d["tissue"], ("ctx", "wm")); r.append([t[2], int(m.sum()), dl, .72*dl, int(iso.sum()), .72*100*(d["lb1"] - d["lb0"])[iso].mean()]); print(s, "shift %.1f mm, %d sup. ctx blocks, coil dlnb %.2f%%, expected MD change %.2f%% | near-isocentre blocks %d, expected %.2f%%" % tuple(r[-1]))
r = np.array(r); s_ = np.polyfit(r[:, 0], r[:, 3], 1); O["superior_cortex_expected"] = r.tolist(); O["expected_slope_pct_per_10mm"] = float(10*s_[0]); print("expected CDMD superior-cortex slope %.2f %% per 10 mm; without sub-003 %.2f" % (10*s_[0], 10*np.polyfit(np.delete(r[:, 0], 2), np.delete(r[:, 3], 2), 1)[0]))
n = {}
for s in SUBS:
    for sfx in ("", "_rescan"):
        nm = s.replace("-", "_") + sfx + ".zip"; f = [i.filename for i in zipfile.ZipFile(RAW/"sourcedata"/nm).infolist() if not i.filename.endswith("/")]; n[nm] = sorted({x.split("/")[-1].replace(s.replace("-", "_") + sfx, "") for x in f})
u = {tuple(v) for v in n.values()}; O["archive_file_types"] = [list(q) for q in u]; print("distinct archive contents:", len(u)); [print("  ", q) for q in u]
bn = [(float(np.abs(np.linalg.norm(b, axis=0)[np.linalg.norm(b, axis=0) > 0] - 1).max()), sorted(set(np.loadtxt(str(dwi(s, e)).replace(".nii.gz", ".bval")).ravel().tolist()))) for s, e in JOBS for b in [np.loadtxt(str(dwi(s, e)).replace(".nii.gz", ".bvec")).reshape(3, -1) if np.loadtxt(str(dwi(s, e)).replace(".nii.gz", ".bvec")).shape[0] == 3 else np.loadtxt(str(dwi(s, e)).replace(".nii.gz", ".bvec")).T]]
print("max |bvec norm-1|", max(q[0] for q in bn), "distinct b lists", {tuple(q[1]) for q in bn}); O["bvec_norm_max_dev"] = max(q[0] for q in bn); json.dump(O, open(RES/"translation.json", "w"), indent=1)
