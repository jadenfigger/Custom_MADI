"""Step 2 (RDR §4.1.2): shell and baseline perturbations, refit, and per-region median reaggregation.

Interventions on the normalized shell signal m = S/S0 (frozen in config/audit_config.json, step2):
  shell j additive  d in {-0.001, +0.001}:   m_j + d
  shell j fractional f in {-1%, +1%}:        m_j * (1 + f)
  shared baseline   f in {-1%, +1%}:         m / (1 + f)        (S0 scaled by 1 + f)
  all-shell additive d in {-0.001, +0.001}:  m + d
plus the unperturbed reference. Every intervention is refitted with the frozen estimator; the per-voxel posterior
mean k_io (and v_i) is stored so medians are recomputed from raw values by verify_cdmd_estimator_audit.py.

Modes (repo root, PYTHONDONTWRITEBYTECODE=1):  --smoke | --sample N | --full
Writes raw/step2/<mode>/<sub>_<ses>_<arm>.npz and .json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))
import audit_core as AC  # noqa: E402
import run_step1 as S1  # noqa: E402

CFG = AC.load_config()


def interventions(n_shells: int) -> list[tuple[str, callable]]:
    iv = CFG["step2"]["interventions"]
    out = [("reference", lambda m: m)]
    for j in range(n_shells):
        for d in iv["shell_additive"]:
            out.append((f"shell{j}_add{d:+g}", lambda m, j=j, d=d: m + d * (np.arange(m.shape[1]) == j)))
        for f in iv["shell_fractional"]:
            out.append((f"shell{j}_frac{f:+g}", lambda m, j=j, f=f: m * (1 + f * (np.arange(m.shape[1]) == j))))
    for f in iv["baseline_fractional"]:
        out.append((f"baseline_frac{f:+g}", lambda m, f=f: m / (1 + f)))
    for d in iv["all_shell_additive"]:
        out.append((f"allshell_add{d:+g}", lambda m, d=d: m + d))
    return out


def job(lib, meta, cache, sub, ses, arm, regions, n_take, out_dir: Path):
    stem = out_dir / f"{sub}_{ses}_{arm}"
    if stem.with_suffix(".npz").is_file():
        return None
    t0 = time.time()
    est = CFG["estimator"]
    data = AC.load_scan_arm(sub, ses, arm, CFG["arms"][arm], meta["b_values"])
    key = tuple(data["fit_triples"])
    if key not in cache:
        cache[key] = AC.Candidates(lib, meta, data["fit_triples"], est["vi_min"], est["vi_max"],
                                   est["include_free_water"])
    cand = cache[key]
    stored = AC.stored_fit(AC.REPO / CFG["stored_fits"], sub, ses, arm)
    shape = S1.canonical_shape(data["mask_path"])
    ras, region = [], []
    for r in regions:
        ri = CFG["stored_region_index"][r]
        pos = np.flatnonzero(stored["region"] == ri)
        order = AC.stratified_order(stored["ras_idx"][pos], shape)
        take = order if n_take is None else order[:n_take]
        ras.append(stored["ras_idx"][pos[take]])
        region.append(np.full(len(take), ri, np.int8))
    ras, region = np.concatenate(ras), np.concatenate(region)
    m0 = data["measured"][AC.native_rows(data["mask_path"], data["mask_idx"], data["shape"], ras)]
    ivs = interventions(m0.shape[1])
    kio = np.empty((len(ras), len(ivs)))
    vi = np.empty((len(ras), len(ivs)))
    for c, (_name, fn) in enumerate(ivs):
        pm = AC.posterior_means(fn(m0), cand, est["sigma_m"], est["chunk"])
        kio[:, c], vi[:, c] = pm[:, 0], pm[:, 3]
    np.savez_compressed(stem.with_suffix(".npz"), ras_idx=ras, region=region, signal=m0, kio=kio, vi=vi,
                        names=np.array([n for n, _ in ivs]))
    meta_out = dict(sub=sub, ses=ses, arm=arm, n_vox=int(len(ras)), interventions=[n for n, _ in ivs],
                    fit_triples=data["fit_triples"], prep_counts=data["prep_counts"],
                    input_sha256=data["input_sha256"], wall_total_s=time.time() - t0, peak_mem_mb=S1.peak_mem_mb())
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
        jobs = [(s, ses, arm) for s, ses in S1.scans() for arm in CFG["primary_arms"]]
        regions, n = CFG["regions"], (None if a.full else a.sample)
    out = HERE / "raw" / "step2" / mode
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    for i, (sub, ses, arm) in enumerate(jobs, 1):
        r = job(lib, meta, cache, sub, ses, arm, regions, n, out)
        if r:
            print(f"[{i}/{len(jobs)}] {sub} {ses} {arm}: {r['n_vox']} vox x {len(r['interventions'])} fits, "
                  f"{r['wall_total_s']:.1f} s, peak {r['peak_mem_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
