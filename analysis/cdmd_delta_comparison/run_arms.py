"""Run the controlled multi-Delta MADI fit comparison on cdmd sub-001.

fit_data.py has no option to restrict which (delta, Delta, b) triples are fitted
(``fit_triples`` is built from every library-matching shell in each --input), so
each arm gets a small subset NIfTI per Delta: volume 0 (b0) plus the selected
shells, with a matching .bval.  Every fit is then a plain ``fit_data.py --fit``
subprocess.  Per fit this saves the exact command, the combined stdout/stderr
log, wall time and peak memory (process tree RSS sampled with psutil).

Usage (from the repo root):
    python analysis/cdmd_delta_comparison/run_arms.py                # all 16
    python analysis/cdmd_delta_comparison/run_arms.py --arms A8_all --methods map
    python analysis/cdmd_delta_comparison/run_arms.py --skip-existing
    python analysis/cdmd_delta_comparison/run_arms.py --sub sub-002 --ses ses-01 --part mag

``--sub/--ses/--part`` select the session (defaults sub-001 / ses-01 / real, i.e. the
original behaviour).  The functions take a ``Session`` so other drivers can import them
(analysis/cdmd_cohort/run_cohort.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

REPO = Path(__file__).resolve().parents[2]
DERIV = REPO / "data/subjects/cdmd/derivatives"
LIBRARY = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
SMALL_DELTA = 8.0
SIGMA_M = 0.007


class Session:
    """Paths of one (sub, ses, part) acquisition.

    part "real": inputs/masks carry the ``part-real_`` entity, fit folders have no prefix.
    part "mag" : no part entity, fit folders (and only those) get the ``mag_`` prefix.
    """

    def __init__(self, sub: str = "sub-001", ses: str = "ses-01", part: str = "real"):
        if part not in ("real", "mag"):
            raise ValueError(f"part must be 'real' or 'mag', got {part!r}")
        self.sub, self.ses, self.part = sub, ses, part
        self.base = f"{sub}_{ses}"
        self.entity = "part-real_" if part == "real" else ""
        self.prefix = "" if part == "real" else "mag_"
        self.raw_dir = REPO / "data/subjects/cdmd" / sub / ses / "dwi"
        self.prep = DERIV / "madi-prep" / sub / ses / "dwi"
        self.seg_dir = DERIV / "cdmd" / sub / ses / "dwi"
        self.arms_dir = self.prep / "arms"
        self.fits_dir = DERIV / "madi-fits" / sub / ses
        self.mask = self.seg_dir / f"{self.base}_{self.entity}space-dwi_desc-brain_mask.nii.gz"
        self.seg = self.seg_dir / f"{self.base}_{self.entity}space-dwi_desc-aparcaseg_dseg.nii.gz"

    @property
    def tag(self) -> str:
        return f"{self.base}_{self.part}"

    def raw_stem(self) -> Path:
        """Raw 4D DWI path without the extension."""
        return self.raw_dir / f"{self.base}_{self.entity}dwi"

    def shellavg(self, Delta: int) -> Path:
        """Shell-averaged input stem for one Delta (no extension)."""
        return self.prep / f"{self.base}_{self.entity}acq-delta{Delta}_desc-shellavg_dwi"

    def arm_stem(self, arm: str, Delta: int, arms_dir: Path | None = None) -> Path:
        d = Path(arms_dir) if arms_dir is not None else self.arms_dir
        return d / f"{self.base}_{self.entity}arm-{arm}_acq-delta{Delta}_dwi"

    def fit_dir(self, name: str) -> Path:
        return self.fits_dir / f"{self.prefix}{name}"


DEFAULT_SESSION = Session()
SUB, SES = DEFAULT_SESSION.sub, DEFAULT_SESSION.ses
PREP = DEFAULT_SESSION.prep
SEG_DIR = DEFAULT_SESSION.seg_dir
ARMS_DIR = DEFAULT_SESSION.arms_dir
FITS_DIR = DEFAULT_SESSION.fits_dir
MASK = DEFAULT_SESSION.mask

# acq -> source dwi stem (Delta in ms)
SOURCES = {D: DEFAULT_SESSION.shellavg(D) for D in (19, 49)}

# The single table that defines every arm: name -> {Delta: [b values]}
ARMS: dict[str, dict[int, list[int]]] = {
    "A1_D19": {19: [2400, 4750, 6000]},
    "A2_D49": {49: [2300, 4250, 6750]},
    "A3_mixA": {19: [2400, 6000], 49: [4250]},
    "A4_mixB": {49: [2300, 6750], 19: [4750]},
    "A5_both_matched": {19: [2400, 4750, 6000], 49: [2300, 4250, 6750]},
    "A6_D19_all": {19: [1500, 2400, 3450, 4750, 6000]},
    "A7_D49_all": {49: [2300, 4250, 6750, 9850]},
    "A8_all": {19: [1500, 2400, 3450, 4750, 6000],
               49: [2300, 4250, 6750, 9850]},
}
METHODS = ["map", "bayes"]


def rel(p: Path) -> str:
    """Repo-relative POSIX path (relative paths avoid the drive-letter colon)."""
    return Path(os.path.relpath(p, REPO)).as_posix()


def subset_paths(arm: str, Delta: int, sess: Session | None = None,
                 out_dir: Path | None = None) -> tuple[Path, Path]:
    """(.nii.gz, .bval) paths of the arm/Delta subset, without writing anything."""
    stem = (sess or DEFAULT_SESSION).arm_stem(arm, Delta, out_dir)
    return Path(str(stem) + ".nii.gz"), Path(str(stem) + ".bval")


def build_subset(arm: str, Delta: int, bvals_sel: list[int],
                 sess: Session | None = None, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write <arm>_acq-delta<Delta> NIfTI (b0 + selected shells) and .bval."""
    sess = sess or DEFAULT_SESSION
    src = sess.shellavg(Delta)
    img = nib.load(str(src) + ".nii.gz")
    data = np.asarray(img.dataobj)
    bv = np.loadtxt(str(src) + ".bval").ravel()
    idx = [0]
    for b in bvals_sel:
        hit = np.flatnonzero(np.isclose(bv, b))
        if hit.size != 1:
            raise ValueError(f"{arm}: b={b} found {hit.size}x in {src}.bval ({bv})")
        idx.append(int(hit[0]))
    if not np.isclose(bv[0], 0):
        raise ValueError(f"volume 0 of {src} is not b0")
    nii, bval = subset_paths(arm, Delta, sess, out_dir)
    nii.parent.mkdir(parents=True, exist_ok=True)
    sub_img = nib.Nifti1Image(data[..., idx].astype(np.float32), img.affine, img.header)
    sub_img.header.set_data_shape(data[..., idx].shape)
    nib.save(sub_img, str(nii))
    bval.write_text(" ".join(str(int(bv[i])) for i in idx) + "\n")
    return nii, bval


def build_command(arm: str, method: str, out_dir: Path, sess: Session | None = None,
                  sigma_m: float | None = None, library: Path | None = None,
                  subset_dir: Path | None = None, write_subsets: bool = True) -> list[str]:
    """fit_data.py command line.

    Defaults (sess=None, sigma_m=None, library=None, subset_dir=None, write_subsets=True)
    reproduce the original behaviour (module-level SIGMA_M / LIBRARY are read at call time).
    write_subsets=False only computes the subset paths (they must already exist).
    """
    sess = sess or DEFAULT_SESSION
    sigma_m = SIGMA_M if sigma_m is None else sigma_m
    library = LIBRARY if library is None else library
    cmd = [sys.executable, "scripts/fit_data.py", "--fit",
           "--library", rel(library)]
    inputs = []
    for Delta in sorted(ARMS[arm]):
        if write_subsets:
            nii, bval = build_subset(arm, Delta, ARMS[arm][Delta], sess, subset_dir)
        else:
            nii, bval = subset_paths(arm, Delta, sess, subset_dir)
        inputs.append(f"{SMALL_DELTA:g},{Delta}:{rel(nii)}:{rel(bval)}")
    cmd += ["--input", *inputs]
    cmd += ["--mask", rel(sess.mask),
            "--direction-scheme", "prescanner_averaged",
            "--device", "cpu",
            "--method", method]
    if method == "bayes":
        cmd += ["--sigma-m", f"{sigma_m:g}"]
    cmd += ["--out", rel(out_dir)]
    return cmd


class PeakMem:
    """Sample the RSS of a process tree; keep the maximum."""

    def __init__(self, pid: int):
        self.peak = 0
        self._stop = threading.Event()
        self._pid = pid
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        if psutil is None:
            return
        try:
            root = psutil.Process(self._pid)
        except psutil.Error:
            return
        while not self._stop.is_set():
            try:
                procs = [root] + root.children(recursive=True)
                total = 0
                for p in procs:
                    try:
                        total += p.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak = max(self.peak, total)
            except psutil.Error:
                pass
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


WARN_RE = re.compile(r"⚠|WARNING|warning|dropp|discard", re.IGNORECASE)


def run_fit(arm: str, method: str, sess: Session | None = None) -> dict:
    sess = sess or DEFAULT_SESSION
    out_dir = sess.fit_dir(f"{arm}_{method}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(arm, method, out_dir, sess)
    (out_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    log_path = out_dir / "driver_stdout_stderr.log"
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=logf,
                                stderr=subprocess.STDOUT)
        with PeakMem(proc.pid) as pm:
            rc = proc.wait()
    wall = time.time() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    warnings = sorted({ln.strip() for ln in text.splitlines() if WARN_RE.search(ln)})
    rec = {
        "arm": arm, "method": method, "returncode": rc,
        "wall_time_s": round(wall, 1),
        "peak_rss_gb": round(pm.peak / 1e9, 3) if psutil else None,
        "command": cmd, "warnings": warnings,
        "shells": {str(k): v for k, v in ARMS[arm].items()},
    }
    (out_dir / "timing.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip fits whose timing.json reports returncode 0")
    ap.add_argument("--sub", default="sub-001")
    ap.add_argument("--ses", default="ses-01")
    ap.add_argument("--part", choices=["real", "mag"], default="real")
    args = ap.parse_args()
    sess = Session(args.sub, args.ses, args.part)
    for arm in args.arms:
        for method in args.methods:
            tj = sess.fit_dir(f"{arm}_{method}") / "timing.json"
            if args.skip_existing and tj.exists() and \
                    json.loads(tj.read_text(encoding="utf-8")).get("returncode") == 0:
                print(f"[skip] {arm} {method}", flush=True)
                continue
            print(f"[run ] {arm} {method} ...", flush=True)
            rec = run_fit(arm, method, sess)
            print(f"[done] {arm} {method} rc={rec['returncode']} "
                  f"wall={rec['wall_time_s']}s peak={rec['peak_rss_gb']}GB "
                  f"warnings={len(rec['warnings'])}", flush=True)
            if rec["returncode"] != 0:
                print("  FIT FAILED; see", sess.fit_dir(f"{arm}_{method}"), flush=True)
                sys.exit(rec["returncode"])


if __name__ == "__main__":
    main()
