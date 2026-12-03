import csv
W = "C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/work/"
def load(fn):
    return list(csv.DictReader(open(W + fn)))
M = load("window_test_matched_fits.csv")
P = load("preproc_test_fits.csv")
def pick(rows, set_, data, amp):
    for r in rows:
        if r["set"] == set_ and r["data"] == data and r["level"] == "class median" and r["mode"] == amp:
            return r
    raise KeyError((set_, data, amp))
def fmt(r):
    return dict(n=r["n"], k=float(r["kio"]), rho=float(r["rho"]), V=float(r["V"]), vi=float(r["vi"]), amp=float(r["amp"]), chi2=float(r["chi2"]))
cols = {}
treat = [("2nd", "mag 2nd-moment"), ("rice", "mag rice-mean"), ("none", "mag none")]
for amp in ("a=1", "a free"):
    pass
# CDMD and sub-02/03 from matched fits
for name, setname in [("CDMD", "CDMD mag (rule voxels)"), ("C2 sub-02", "C2 sub-02 (rule voxels)"), ("C2 sub-03", "C2 sub-03 (rule voxels)")]:
    for tname, data in treat:
        for amp in ("a=1", "a free"):
            r = pick(M, setname, data, amp)
            cols[(name, tname, amp)] = fmt(r)
for tname, data in treat:
    for amp in ("a=1", "a free"):
        cols[("C2 sub-01raw", tname, amp)] = fmt(pick(P, "C2 sub-01raw (rule voxels)", data, amp))
# preproc primary: P-own = 2nd own sigma; P-rawsig = rice rawsig (33381 rule set); P-none = none
for tname, data, sn in [("P-own", "mag 2nd-moment", "C2 sub-01pre (rule voxels)"), ("P-rawsig", "mag rice-mean rawsig", "C2 sub-01pre (rule voxels)"), ("P-none", "mag none", "C2 sub-01pre (rule voxels)")]:
    for amp in ("a=1", "a free"):
        cols[("C2 sub-01pre", tname, amp)] = fmt(pick(P, sn, data, amp)) if False else None
        cols[("C2 sub-01pre", tname, amp)] = fmt(pick(P, sn, data, amp))
print("CDMD and C2 rows (V, k, rho, vi, n) with same-treatment ratios")
for key, v in cols.items():
    if v is None: continue
    print(key, v["n"], "V", round(v["V"], 4), "k", v["k"], "rho", round(v["rho"], 4), "vi", round(v["vi"], 4), "amp", round(v["amp"], 4), "chi2", round(v["chi2"], 3))
print()
ccols = {"C2 sub-02": "C2 sub-02", "C2 sub-03": "C2 sub-03", "C2 sub-01raw": "C2 sub-01raw", "C2 sub-01pre": "C2 sub-01pre"}
for key in cols:
    if key[0] == "CDMD" or cols[key] is None: continue
    cd_t = key[1]
    if key[0] == "C2 sub-01pre":
        cd_t = {"P-own": "2nd", "P-rawsig": "rice", "P-none": "none"}[key[1]]
    cd = cols[("CDMD", cd_t, key[2])]
    print(key, "V ratio same-treatment", round(cols[key]["V"] / cd["V"], 4), "k ratio", round(cols[key]["k"] / cd["k"], 4))
