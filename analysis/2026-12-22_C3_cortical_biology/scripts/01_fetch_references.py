"""Download public reference maps (pinned commits / md5) into untracked data/external. Never overwrites."""
import csv, hashlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "c3_reference_maps"
BBW = "https://raw.githubusercontent.com/caseypaquola/BigBrainWarp/a802e0fb4d17b4c03f08162ac58b184e76421eff/spaces/"
SPH = "https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/BigBrainWarp_Support/BigBrain_to_fsavg/spheres/"
CBIG = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/10858c07f8c7de85343be5d8b5ab3fac05efaf61/stable_projects/"
        "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/")
GGS = "https://raw.githubusercontent.com/ggsegverse/ggsegDKT/fbd9416b407743cd8212a9495c6c99971ae466ba/data-raw/"
ENI = "https://raw.githubusercontent.com/MICA-MNI/ENIGMA/4f4ff060aed4ce66e181988116385d5a21b47cd8/enigmatoolbox/"
NMI = "https://raw.githubusercontent.com/netneurolab/neuromaps/main/neuromaps/datasets/data/osf.json"

def osf(u): return f"https://files.osf.io/v1/resources/{u[0]}/providers/osfstorage/{u[1]}"

def jobs():
    j = []
    for H, h in (("L", "lh"), ("R", "rh")):
        for d in [f"layer{i}_thickness.txt" for i in range(1, 7)] + ["Hist_G1.txt", "Hist_G2.txt"]:
            f = f"tpl-bigbrain_hemi-{H}_desc-{d}"; j.append((f"bigbrain/{f}", BBW + "tpl-bigbrain/" + f, None))
        for d in ("Hist_G1", "Hist_G2"):
            f = f"tpl-fsaverage_hemi-{H}_den-164k_desc-{d}.shape.gii"; j.append((f"bigbrain/{f}", BBW + "tpl-fsaverage/" + f, None))
        for f in (f"{h}.fsavg.sphere.surf.gii", f"{h}.sphere_fsavg_rsled_like_BigBrain.sphere.reg.surf.gii"):
            j.append((f"bigbrain/{f}", SPH + f, None))
        for s in ("fsaverage", "fsaverage5"):
            j.append((f"parc/{s}.{h}.aparc.annot", CBIG + f"{s}/label/{h}.aparc.annot", None))
        j.append((f"parc/fsaverage5.{h}.aparc.DKTatlas.annot", GGS + f"{h}.aparc.DKTatlas.annot", None))
    j.append(("bigbrain/tpl-fsaverage_den-164k_desc-profiles.txt", BBW + "tpl-fsaverage/tpl-fsaverage_den-164k_desc-profiles.txt", None))
    j.append(("enigma/economo_koskinas_fsa5.csv", ENI + "datasets/parcellations/economo_koskinas_fsa5.csv", None))
    j.append(("enigma/bb_gradient_aparc.csv", ENI + "histology/bb_gradient_aparc.csv", None))
    j.append(("enigma/bb_moments_aparc.csv", ENI + "histology/bb_moments_aparc.csv", None))
    m = json.load(urllib.request.urlopen(NMI, timeout=30))
    j.append(("neuromaps/atlas_fsaverage_164k.tar.gz", osf(m["fsaverage"]["164k"]["url"]), m["fsaverage"]["164k"]["md5"]))
    j.append(("neuromaps/atlas_fsLR_32k.tar.gz", osf(m["fsLR"]["32k"]["url"]), m["fsLR"]["32k"]["md5"]))
    want = {("hcps1200", "myelinmap"), ("hcps1200", "thickness"), ("margulies2016", "fcgradient01"), ("sydnor2021", "SAaxis")}
    for a in m["annotations"]:
        if (a["source"], a["desc"]) in want:
            j.append((f"neuromaps/{a['fname']}", osf(a["url"]), a["checksum"]))
    return j

def get(job):
    rel, url, md5 = job; p = OUT / rel; p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        for k in range(4):
            try:
                b = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60).read(); break
            except Exception as e:
                if k == 3: return dict(file=rel, url=url, error=repr(e))
        p.write_bytes(b)
    b = p.read_bytes(); got = hashlib.md5(b).hexdigest()
    return dict(file=rel, url=url, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), md5=got,
                publisher_md5=md5 or "", md5_ok="" if md5 is None else got == md5, error="")

if __name__ == "__main__":
    with ThreadPoolExecutor(8) as ex: rows = list(ex.map(get, jobs()))
    cols = ["file", "url", "bytes", "sha256", "md5", "publisher_md5", "md5_ok", "error"]
    with open(STUDY / "inventory" / "downloads_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if r["error"] or r.get("md5_ok") is False]
    print(len(rows), "files", sum(r.get("bytes", 0) for r in rows) / 1e6, "MB; bad:", bad); sys.exit(bool(bad))
