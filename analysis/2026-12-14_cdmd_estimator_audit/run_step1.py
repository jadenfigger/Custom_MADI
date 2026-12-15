"""Step 1 (RDR §4.1.1): replay the stored CDMD voxel fits at their saved indices.

Modes (run from the repo root with PYTHONDONTWRITEBYTECODE=1):
  --smoke           sub-001 ses-01 A1_D19, cortical_GM, first 256 voxels of the stratified order (dry run)
  --sample N        every scan (14 first visits + 7 repeats) x primary arm, every audit region, first N voxels
  --full            same scans/arms/regions, every voxel of the stored fit
Writes raw/step1/<mode>/<sub>_<ses>_<arm>.npz (replayed and stored posterior means at the same ras_idx) and a
matching .json (fit_triples, shell inventory, input hashes, wall time, peak memory). Existing outputs are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import audit_core as AC  # noqa: E402

CFG = AC.load_config()
PARAMS = ("kio", "rho", "V", "vi")


def scans():
    f, r = CFG["first_visits"], CFG["repeats"]
    return [(f"sub-{n:03d}", f["ses"]) for n in range(1, f["subjects"] + 1)] + \
           [(f"sub-{n:03d}", r["ses"]) for n in range(1, r["subjects"] + 1)]


def canonical_shape(mask_path) -> tuple:
    import nibabel as nib
    return tuple(nib.as_closest_canonical(nib.load(str(mask_path))).shape[:3])


def peak_mem_mb() -> float:
    mi = psutil.Process().memory_info()
    return float(getattr(mi, "peak_wset", mi.rss)) / 2 ** 20


def replay_job(lib, meta, cache, sub, ses, arm, regions, n_take, out_dir: Path):
    stem = out_dir / f"{sub}_{ses}_{arm}"
    if stem.with_suffix(".npz").is_file():
        return None
    t0 = time.time()
    est = CFG["estimator"]
    data = AC.load_scan_arm(sub, ses, arm, CFG["arms"][arm], meta["b_values"])
    t_load = time.time() - t0
    key = tuple(data["fit_triples"])
    if key not in cache:
        cache[key] = AC.Candidates(lib, meta, data["fit_triples"], est["vi_min"], est["vi_max"],
                                   est["include_free_water"])
    cand = cache[key]
    stored = AC.stored_fit(AC.REPO / CFG["stored_fits"], sub, ses, arm)
    shape = canonical_shape(data["mask_path"])
    ras_all, reg_all, rank_all = [], [], []
    for r in regions:
        ri = CFG["stored_region_index"][r]
        pos = np.flatnonzero(stored["region"] == ri)
        order = AC.stratified_order(stored["ras_idx"][pos], shape)
        take = order if n_take is None else order[:n_take]
        ras_all.append(stored["ras_idx"][pos[take]])
        reg_all.append(np.full(len(take), ri, np.int8))
        rank_all.append(np.arange(len(take), dtype=np.int32))
    ras = np.concatenate(ras_all)
    region = np.concatenate(reg_all)
    rank = np.concatenate(rank_all)
    loc = {v: i for i, v in enumerate(stored["ras_idx"])}
    spos = np.array([loc[v] for v in ras])
    rows = AC.native_rows(data["mask_path"], data["mask_idx"], data["shape"], ras)
    t1 = time.time()
    rep = AC.posterior_means(data["measured"][rows], cand, est["sigma_m"], est["chunk"])
    t_fit = time.time() - t1
    np.savez_compressed(stem.with_suffix(".npz"), ras_idx=ras, region=region, rank=rank,
                        replay=rep, stored=np.c_[[stored[f"mean_{p}"][spos] for p in PARAMS]].T,
                        signal=data["measured"][rows], s0=data["s0"][rows])
    meta_out = dict(sub=sub, ses=ses, arm=arm, n_vox=int(len(ras)), n_candidates=int(len(cand.q)),
                    fit_triples=data["fit_triples"], inventory=data["inventory"], prep_counts=data["prep_counts"],
                    input_sha256=data["input_sha256"],
                    n_mask_voxels=int(len(data["mask_idx"][0])), wall_load_s=t_load, wall_fit_s=t_fit,
                    wall_total_s=time.time() - t0, peak_mem_mb=peak_mem_mb())
    stem.with_suffix(".json").write_text(json.dumps(meta_out, indent=1), encoding="utf-8")
    return meta_out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--sample", type=int)
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    from madi.library import load_library, load_library_meta
    lib_path = AC.REPO / CFG["library"]
    lib, meta = load_library(str(lib_path)), load_library_meta(str(lib_path))
    if a.smoke:
        mode, jobs, regions, n = "smoke", [("sub-001", "ses-01", "A1_D19")], ["cortical_GM"], CFG["step1"]["pilot_n"]
    else:
        mode = "full" if a.full else f"n{a.sample}"
        jobs = [(s, ses, arm) for s, ses in scans() for arm in CFG["primary_arms"]]
        regions, n = CFG["regions"], (None if a.full else a.sample)
    out = HERE / "raw" / "step1" / mode
    out.mkdir(parents=True, exist_ok=True)
    (out / "library_sha256.txt").write_text(f"{AC.sha256(lib_path)}  {CFG['library']}\n", encoding="utf-8")
    cache = {}
    for i, (sub, ses, arm) in enumerate(jobs, 1):
        r = replay_job(lib, meta, cache, sub, ses, arm, regions, n, out)
        if r:
            print(f"[{i}/{len(jobs)}] {sub} {ses} {arm}: {r['n_vox']} vox, {r['n_candidates']} candidates, "
                  f"load {r['wall_load_s']:.1f} s, fit {r['wall_fit_s']:.1f} s, peak {r['peak_mem_mb']:.0f} MB",
                  flush=True)


if __name__ == "__main__":
    main()
