"""Resumable cohort driver: MADI fits for the MGH CDMD sessions (sub-001..026).

Per session and part (real = part-real data, mag = magnitude) the steps are, in order

    prep   scripts/prepare_cdmd_inputs.py -> shell-averaged inputs (madi-prep)
    map    A8_all MAP fit (fixed S0, linear residual)       -> [mag_]A8_all_map
    sigma  sigma_m check (analysis/cdmd_delta_comparison/sigma_check.py)
                                                            -> outputs/sigma/<sub>_<ses>_<part>.json
    bayes  Bayes fits A8_all, A3_mixA, A4_mixB, A1_D19, A2_D49 -> [mag_]<arm>_bayes_sigopt[_sigsess]

Fits run strictly sequentially, as plain ``scripts/fit_data.py --fit`` subprocesses built by
``run_arms.build_command`` (so the arguments are identical to the sub-001 reference fits).
A fit whose ``timing.json`` has returncode 0 is skipped and a folder with a finished
timing.json is never overwritten.  A folder without timing.json (interrupted run) is moved
aside to ``<folder>.interrupted-<timestamp>`` and rerun.  A fit that finished with a nonzero
return code is reported as FAIL and only rerun with --retry-failed (moved aside to
``<folder>.failed-<timestamp>``).

Sessions are discovered again before every session iteration; a session is ready when
``analysis/cdmd_cohort/data_prep/status/<sub>_<ses>.json`` has ``"verified": true``
(sub-001_ses-01 is always ready).  The driver exits when nothing is pending.

Run from the repo root (PYTHONUTF8=1):
    python analysis/cdmd_cohort/run_cohort.py --status
    python analysis/cdmd_cohort/run_cohort.py --phase prep map sigma --dry-run
    python analysis/cdmd_cohort/run_cohort.py --phase prep map sigma
    python analysis/cdmd_cohort/run_cohort.py --phase bayes --sigma-mode global --sigma-m 0.010934
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis/cdmd_delta_comparison"))
import run_arms as ra  # noqa: E402
import sigma_check as sc  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

STATUS_DIR = HERE / "data_prep/status"
OUT = HERE / "outputs"
SIGMA_DIR = OUT / "sigma"
PREP_TIMING_DIR = OUT / "prep_timing"
LOGS = HERE / "logs"
LOG_FILE = LOGS / "run_cohort.log"
LOCK_FILE = LOGS / "run_cohort.lock"
STAGING = LOGS / "staging"

GLOBAL_SIGMA_M = 0.010934          # sub-001 part-real (sigma_m_decision.json, 5 significant digits)
BAYES_ARMS = ["A8_all", "A3_mixA", "A4_mixB", "A1_D19", "A2_D49"]   # run order
# single-Delta arms with all of that Delta's shells: opt-in only (--bayes-arms), never part of the default run
EXTRA_BAYES_ARMS = ["A6_D19_all", "A7_D49_all"]
MAP_ARM = "A8_all"
PHASE_ORDER = ["prep", "map", "sigma", "bayes"]
DELTAS = (19, 49)
PARTS = ("real", "mag")
REFERENCE = ("sub-001", "ses-01", "real")      # shell structure every session must match
MIN_SHELL_FRACTION = 0.75          # accepted: n_directions >= 75% of the sub-001 count per shell
SHELL_DEV_CSV = OUT / "shell_deviations.csv"
SHELL_DEV_COLS = ["sub", "ses", "part", "Delta", "b", "n_ref", "n_this"]

# default durations [s] when no timing is available yet (sub-001 reference runs)
DEFAULT_WALL = {"prep": 25.0, "sigma": 5.0, "map": 31.0, "bayes": 150.0}


# --------------------------------------------------------------------------- logging

def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def log(msg: str, *, to_file: bool = True) -> None:
    line = f"{now_iso()} {msg}"
    print(line, flush=True)
    if to_file:
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# --------------------------------------------------------------------------- sessions

def expected_sessions() -> list[str]:
    """Priority order: test-retest sub-001..007 (ses-01 then ses-02), then the rest by subject."""
    out = []
    for n in range(1, 8):
        out += [f"sub-{n:03d}_ses-01", f"sub-{n:03d}_ses-02"]
    out += [f"sub-{n:03d}_ses-01" for n in range(8, 27)]
    return out


def split_sid(sid: str) -> tuple[str, str]:
    sub, ses = sid.split("_")
    return sub, ses


def is_ready(sid: str) -> bool:
    if sid == "sub-001_ses-01":
        return True
    p = STATUS_DIR / f"{sid}.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("verified") is True
    except (OSError, ValueError):
        return False


def make_session(sid: str, part: str) -> ra.Session:
    sub, ses = split_sid(sid)
    return ra.Session(sub, ses, part)


def part_available(sess: ra.Session) -> bool:
    raw = sess.raw_stem()
    need = [Path(str(raw) + ext) for ext in (".nii.gz", ".bval", ".bvec", ".delta")]
    need += [sess.mask, sess.seg]
    return all(p.exists() for p in need)


def discover(requested: list[str] | None, parts: list[str]) -> list[tuple[str, str]]:
    """Ordered (sid, part) pairs that are ready and have their inputs."""
    order = expected_sessions()
    if requested:
        order = [s for s in requested]          # keep the user's order
    items = []
    for sid in order:
        if not is_ready(sid):
            continue
        for part in parts:
            if part_available(make_session(sid, part)):
                items.append((sid, part))
    return items


# --------------------------------------------------------------------------- prep checks

def prep_files(sess: ra.Session) -> list[Path]:
    return [Path(str(sess.shellavg(D)) + ext) for D in DELTAS for ext in (".nii.gz", ".bval", ".json")]


def prep_state(sess: ra.Session) -> str:
    have = [p.exists() for p in prep_files(sess)]
    if all(have):
        return "done"
    if not any(have):
        return "pending"
    return "failed"          # partial outputs; prepare_cdmd_inputs refuses to overwrite


def shell_signature(sess: ra.Session) -> dict:
    sig = {}
    for D in DELTAS:
        j = json.loads(Path(str(sess.shellavg(D)) + ".json").read_text(encoding="utf-8"))
        sig[D] = [(float(s["b_s_mm2"]), int(s["n_directions_averaged"])) for s in j["shells_kept"]]
    return sig


_REF_SIG: dict | None = None


def reference_signature() -> dict:
    global _REF_SIG
    if _REF_SIG is None:
        _REF_SIG = shell_signature(ra.Session(*REFERENCE))
    return _REF_SIG


def compare_shell_signatures(sig: dict, ref: dict) -> tuple[list[str], list[dict]]:
    """Shell structure of one session vs the reference.

    Per Delta the b-value list must be identical (exact) and every shell must have
    n_directions >= MIN_SHELL_FRACTION * the reference count.  Returns (problems,
    deviations); deviations lists every shell whose n_directions differs from the
    reference ({Delta, b, n_ref, n_this}), also the accepted ones."""
    probs, devs = [], []
    for D in DELTAS:
        b_this, b_ref = [b for b, _ in sig[D]], [b for b, _ in ref[D]]
        if b_this != b_ref:
            probs.append(f"Delta {D}: shell b-values {b_this} != sub-001 {b_ref}")
            continue
        for (b, n_this), (_, n_ref) in zip(sig[D], ref[D]):
            if n_this != n_ref:
                devs.append({"Delta": D, "b": b, "n_ref": n_ref, "n_this": n_this})
            if n_this < MIN_SHELL_FRACTION * n_ref:
                probs.append(f"Delta {D}: shell b={b:g} has {n_this} directions < "
                             f"{MIN_SHELL_FRACTION:.0%} of sub-001's {n_ref}")
    return probs, devs


def check_prep_detail(sess: ra.Session) -> tuple[list[str], list[dict]]:
    """(problems, shell deviations) of the shell-averaged inputs; empty problems = OK."""
    probs = []
    ref = reference_signature()
    try:
        sig = shell_signature(sess)
    except (OSError, KeyError, ValueError) as exc:
        return [f"cannot read shellavg JSON: {exc}"], []
    shell_probs, devs = compare_shell_signatures(sig, ref)
    probs += shell_probs
    for D in DELTAS:
        j = json.loads(Path(str(sess.shellavg(D)) + ".json").read_text(encoding="utf-8"))
        if Path(j["source_dwi"].replace("\\", "/")).name != Path(str(sess.raw_stem()) + ".nii.gz").name:
            probs.append(f"Delta {D}: source_dwi {j['source_dwi']} is not {sess.raw_stem().name}.nii.gz")
        if j.get("b_min") != 1000.0 or j.get("b_max") != 12000.0:
            probs.append(f"Delta {D}: b range {j.get('b_min')}-{j.get('b_max')} != 1000-12000")
        if j.get("direction_scheme_for_fit") != "prescanner_averaged":
            probs.append(f"Delta {D}: direction scheme {j.get('direction_scheme_for_fit')}")
        noise = j.get("b0_noise") or {}
        if "implied_shell_mean_noise_over_S0" not in noise:
            probs.append(f"Delta {D}: no b0 noise estimate in JSON (mask missing at prep time?)")
    return probs, devs


def check_prep(sess: ra.Session) -> list[str]:
    """Problems with the shell-averaged inputs (empty list = OK): shells/n_dir vs sub-001, provenance."""
    return check_prep_detail(sess)[0]


def record_shell_deviations(sess: ra.Session, devs: list[dict], path: Path | None = None) -> None:
    """Append accepted shell deviations to shell_deviations.csv (idempotent per sub/ses/part/Delta/b)."""
    path = SHELL_DEV_CSV if path is None else path
    have = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            have = {(r["sub"], r["ses"], r["part"], r["Delta"], r["b"]) for r in csv.DictReader(f)}
    rows = [{"sub": sess.sub, "ses": sess.ses, "part": sess.part, "Delta": d["Delta"], "b": f"{d['b']:g}",
             "n_ref": d["n_ref"], "n_this": d["n_this"]} for d in devs]
    rows = [r for r in rows if (r["sub"], r["ses"], r["part"], str(r["Delta"]), r["b"]) not in have]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHELL_DEV_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- fit state

def read_timing(folder: Path) -> dict | None:
    tj = folder / "timing.json"
    if not tj.exists():
        return None
    try:
        return json.loads(tj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"returncode": None}


def fit_state(folder: Path) -> str:
    """pending | done | failed | interrupted"""
    if not folder.exists():
        return "pending"
    t = read_timing(folder)
    if t is None:
        return "interrupted"
    return "done" if t.get("returncode") == 0 else "failed"


def sigma_json_path(sid: str, part: str) -> Path:
    return SIGMA_DIR / f"{sid}_{part}.json"


def sigma_state(sid: str, part: str) -> str:
    return "done" if sigma_json_path(sid, part).exists() else "pending"


def sigma_for_bayes(sid: str, part: str, mode: str, global_sigma: float) -> float | None:
    if mode == "global":
        return global_sigma
    p = sigma_json_path(sid, part)
    if not p.exists():
        return None
    return float(f"{json.loads(p.read_text(encoding='utf-8'))['sigma_m']:.5g}")


def bayes_folder_name(sess: ra.Session, arm: str, mode: str) -> str:
    return f"{sess.prefix}{arm}_bayes_sigopt" + ("_sigsess" if mode == "session" else "")


def map_folder(sess: ra.Session) -> Path:
    return sess.fits_dir / f"{sess.prefix}{MAP_ARM}_map"


# --------------------------------------------------------------------------- steps

class Step:
    def __init__(self, kind, label, state, folder=None, arm=None):
        self.kind, self.label, self.state, self.folder, self.arm = kind, label, state, folder, arm

    def __repr__(self):
        return f"{self.kind}:{self.label}={self.state}"


def steps_for(sid: str, part: str, phases: list[str], mode: str,
              arms: list[str] | None = None) -> list[Step]:
    sess = make_session(sid, part)
    steps = []
    if "prep" in phases:
        steps.append(Step("prep", "prep", prep_state(sess)))
    if "map" in phases:
        f = map_folder(sess)
        steps.append(Step("map", f"{MAP_ARM}_map", fit_state(f), f, MAP_ARM))
    if "sigma" in phases:
        steps.append(Step("sigma", "sigma", sigma_state(sid, part)))
    if "bayes" in phases:
        for arm in (arms or BAYES_ARMS):
            f = sess.fits_dir / bayes_folder_name(sess, arm, mode)
            steps.append(Step("bayes", f"{arm}_bayes", fit_state(f), f, arm))
    return steps


def has_pending(sid: str, part: str, phases: list[str], mode: str, retry_failed: bool,
                arms: list[str] | None = None) -> bool:
    for st in steps_for(sid, part, phases, mode, arms):
        if st.state in ("pending", "interrupted") or (st.state == "failed" and retry_failed):
            return True
    return False


# --------------------------------------------------------------------------- process helpers

def kill_tree(proc: subprocess.Popen) -> None:
    try:
        if psutil is not None:
            root = psutil.Process(proc.pid)
            kids = root.children(recursive=True)
            for p in kids + [root]:
                try:
                    p.kill()
                except psutil.Error:
                    pass
        else:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=30)
    except Exception:
        pass


def run_subprocess(cmd: list[str], log_path: Path) -> tuple[int, float, float | None]:
    """Run cmd (cwd REPO), stdout+stderr to log_path. Returns (rc, wall_s, peak_rss_bytes).

    On KeyboardInterrupt / SIGTERM the whole process tree is killed before re-raising.
    """
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=logf, stderr=subprocess.STDOUT)
        try:
            with ra.PeakMem(proc.pid) as pm:
                while True:
                    try:
                        rc = proc.wait(timeout=1.0)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        except BaseException:
            kill_tree(proc)
            raise
    return rc, time.time() - t0, (pm.peak if psutil else None)


def move_aside(folder: Path, why: str) -> Path:
    dest = folder.with_name(f"{folder.name}.{why}-{stamp()}")
    folder.rename(dest)
    return dest


def ensure_subsets(sess: ra.Session, arm: str) -> None:
    """Write the arm subset NIfTIs if they do not exist (never rewrites existing ones)."""
    for D, bs in ra.ARMS[arm].items():
        nii, bval = ra.subset_paths(arm, D, sess)
        if not (nii.exists() and bval.exists()):
            ra.build_subset(arm, D, bs, sess)


# --------------------------------------------------------------------------- actions

def do_prep(sid: str, part: str) -> bool:
    sess = make_session(sid, part)
    raw = Path(str(sess.raw_stem()) + ".nii.gz")
    stage = STAGING / f"prep_{sess.tag}"
    if stage.exists():
        shutil.rmtree(stage)                       # our own scratch from an interrupted prep
    stage.mkdir(parents=True)
    cmd = [sys.executable, "scripts/prepare_cdmd_inputs.py", "--dwi", ra.rel(raw),
           "--out-dir", ra.rel(stage), "--derivative-root", ra.rel(ra.DERIV / "madi-prep")]
    log(f"START prep {sess.tag}")
    PREP_TIMING_DIR.mkdir(parents=True, exist_ok=True)
    rc, wall, _ = run_subprocess(cmd, STAGING / f"prep_{sess.tag}.log")
    if rc != 0:
        log(f"FAIL  prep {sess.tag} rc={rc} (see {ra.rel(STAGING / f'prep_{sess.tag}.log')})")
        return False
    sess.prep.mkdir(parents=True, exist_ok=True)
    moved = []
    for D in DELTAS:
        for ext in (".nii.gz", ".bval", ".json"):       # json last: it marks the pair complete
            src = Path(str(stage / sess.shellavg(D).name) + ext)
            dst = Path(str(sess.shellavg(D)) + ext)
            if dst.exists():
                log(f"FAIL  prep {sess.tag}: {dst.name} appeared meanwhile; not overwriting")
                return False
            if not src.exists():
                log(f"FAIL  prep {sess.tag}: expected output {src.name} missing")
                return False
            shutil.move(str(src), str(dst))
            moved.append(dst.name)
    shutil.rmtree(stage, ignore_errors=True)
    (PREP_TIMING_DIR / f"{sess.tag}.json").write_text(
        json.dumps({"wall_time_s": round(wall, 1), "command": cmd, "finished": now_iso()}, indent=2),
        encoding="utf-8")
    log(f"DONE  prep {sess.tag} wall={wall:.1f}s")
    return True


def do_fit(sid: str, part: str, arm: str, method: str, folder: Path,
           sigma_m: float | None, mode: str, retry_failed: bool) -> bool:
    sess = make_session(sid, part)
    state = fit_state(folder)
    if state == "interrupted":
        dest = move_aside(folder, "interrupted")
        log(f"MOVED interrupted folder {ra.rel(folder)} -> {dest.name}")
    elif state == "failed":
        if not retry_failed:
            return False
        dest = move_aside(folder, "failed")
        log(f"MOVED failed folder {ra.rel(folder)} -> {dest.name}")
    elif state == "done":
        return True
    ensure_subsets(sess, arm)
    folder.mkdir(parents=True, exist_ok=False)
    cmd = ra.build_command(arm, method, folder, sess, sigma_m=sigma_m, write_subsets=False)
    (folder / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    log(f"START fit {folder.name} ({sid} {part}) sigma_m={sigma_m if method == 'bayes' else '-'}")
    log_path = folder / "driver_stdout_stderr.log"
    rc, wall, peak = run_subprocess(cmd, log_path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    warnings = sorted({ln.strip() for ln in text.splitlines() if ra.WARN_RE.search(ln)})
    rec = {"arm": arm, "method": method, "sub": sess.sub, "ses": sess.ses, "part": part,
           "library": ra.rel(ra.LIBRARY),
           "sigma_m": sigma_m if method == "bayes" else None,
           "sigma_mode": mode if method == "bayes" else None,
           "returncode": rc, "wall_time_s": round(wall, 1),
           "peak_rss_gb": round(peak / 1e9, 3) if peak is not None else None,
           "command": cmd, "warnings": warnings,
           "shells": {str(k): v for k, v in ra.ARMS[arm].items()},
           "finished": now_iso()}
    (folder / "timing.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"{'DONE ' if rc == 0 else 'FAIL '} fit {folder.name} rc={rc} wall={wall:.1f}s "
        f"peak={rec['peak_rss_gb']}GB warnings={len(warnings)}")
    return rc == 0


def do_sigma(sid: str, part: str) -> bool:
    sess = make_session(sid, part)
    f = map_folder(sess)
    if not (f / "residual_map.nii.gz").exists():
        log(f"FAIL  sigma {sid} {part}: {ra.rel(f)}/residual_map.nii.gz missing")
        return False
    t0 = time.time()
    rec = sc.compute(sess)
    rec = {**rec, "session": {"sub": sess.sub, "ses": sess.ses, "part": part},
           "map_fit": ra.rel(f), "created": now_iso()}
    SIGMA_DIR.mkdir(parents=True, exist_ok=True)
    p = sigma_json_path(sid, part)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    log(f"DONE  sigma {sid} {part} sigma_noise={rec['sigma_noise_rms_9_shells']:.6f} "
        f"median_rms={rec['residual_check']['GM_union_WM']['median_rms_resid_per_dof']:.6f} "
        f"branch={rec['branch']} sigma_m={rec['sigma_m']:.6f} ({time.time() - t0:.1f}s)")
    write_sigma_summary()
    return True


def write_sigma_summary() -> None:
    rows = []
    for p in sorted(SIGMA_DIR.glob("sub-*_ses-*_*.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        s = j.get("session") or {}
        rc = j["residual_check"]
        rows.append({
            "sub": s.get("sub"), "ses": s.get("ses"), "part": s.get("part"),
            "sigma_noise": j["sigma_noise_rms_9_shells"],
            "median_rms_GM_WM": rc["GM_union_WM"]["median_rms_resid_per_dof"],
            "median_rms_GM": rc["cortical_GM"]["median_rms_resid_per_dof"],
            "median_rms_WM": rc["cerebral_WM"]["median_rms_resid_per_dof"],
            "n_voxels": rc["GM_union_WM"]["n_voxels"],
            "rms_over_sigma_noise": rc["GM_union_WM"]["median_rms_resid_per_dof"] / j["sigma_noise_rms_9_shells"],
            "threshold_1p5_sigma_noise": j["threshold_1p5_sigma_noise"],
            "branch": j["branch"], "sigma_m": j["sigma_m"],
            "sigma_m_5g": float(f"{j['sigma_m']:.5g}"),
            "sigma_m_over_global": j["sigma_m"] / GLOBAL_SIGMA_M,
        })
    rows.sort(key=lambda r: (r["sub"] or "", r["ses"] or "", r["part"] or ""))
    SIGMA_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["sub", "ses", "part", "sigma_noise", "median_rms_GM_WM", "median_rms_GM", "median_rms_WM",
              "n_voxels", "rms_over_sigma_noise", "threshold_1p5_sigma_noise", "branch", "sigma_m",
              "sigma_m_5g", "sigma_m_over_global"]
    tmp = SIGMA_DIR / "sigma_summary.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, SIGMA_DIR / "sigma_summary.csv")


# --------------------------------------------------------------------------- item execution

def process_item(sid: str, part: str, phases: list[str], args, dry: bool) -> None:
    """Run (or, with dry, print) all pending steps of one session x part, in dependency order."""
    sess = make_session(sid, part)
    mode, retry = args.sigma_mode, args.retry_failed
    say = (lambda m: print(f"  [dry-run] {m}", flush=True)) if dry else (lambda m: log(m))
    steps = steps_for(sid, part, phases, mode, args.bayes_arms)

    # what is (or, in a dry run, would be) available; kinds outside `phases` are taken as found
    ok = {"prep": prep_state(sess) == "done",
          "map": fit_state(map_folder(sess)) == "done",
          "sigma": sigma_state(sid, part) == "done"}

    prep = next((s for s in steps if s.kind == "prep"), None)
    if prep is not None:
        if prep.state == "failed":
            say(f"BLOCKED prep {sess.tag}: partial prep outputs exist; resolve manually")
        elif prep.state == "pending":
            if dry:
                say(f"would run prep {sess.tag}")
                ok["prep"] = True
            else:
                ok["prep"] = do_prep(sid, part)
    if ok["prep"] and prep_state(sess) == "done":
        probs, devs = check_prep_detail(sess)   # shells / n_directions vs sub-001, provenance
        if probs:
            for p in probs:
                say(f"FAIL  shell/provenance check {sess.tag}: {p}")
            return
        for d in devs:
            say(f"WARN  shell deviation {sess.tag}: Delta {d['Delta']} b={d['b']:g} "
                f"n_directions {d['n_this']} vs sub-001 {d['n_ref']}")
        if devs and not dry:
            record_shell_deviations(sess, devs)
        if prep is not None and prep.state == "done":
            say(f"prep {sess.tag}: shellavg present, shells/provenance match sub-001"
                + (f" ({len(devs)} accepted n_directions deviation(s))" if devs else "")
                + " (skipped)")

    for st in steps:
        if st.kind == "prep":
            continue
        pend = st.state in ("pending", "interrupted") or (st.state == "failed" and retry)
        if st.state == "failed" and not retry:
            say(f"SKIP  {st.label} {sess.tag}: previous run failed (use --retry-failed)")
        if not pend:
            if st.state == "done" and st.kind == "bayes":
                got = (read_timing(st.folder) or {}).get("sigma_m")
                want = sigma_for_bayes(sid, part, mode, args.sigma_m)
                if want is not None and got is not None and abs(got - want) > 1e-6 * abs(want):
                    say(f"WARN  existing {st.folder.name} used sigma_m={got}, requested {want}")
            continue
        if not ok["prep"]:
            say(f"BLOCKED {st.label} {sess.tag}: prep not available")
            continue
        if st.kind == "map":
            if dry:
                say(f"would run {st.folder.name} (MAP)")
                ok["map"] = True
            else:
                ok["map"] = do_fit(sid, part, MAP_ARM, "map", st.folder, None, mode, retry)
                args._n_failures += (not ok["map"])
        elif st.kind == "sigma":
            if not ok["map"]:
                say(f"BLOCKED sigma {sess.tag}: A8 MAP fit not done")
            elif dry:
                say(f"would run sigma check {sess.tag} -> {ra.rel(sigma_json_path(sid, part))}")
                ok["sigma"] = True
            else:
                ok["sigma"] = do_sigma(sid, part)
        elif st.kind == "bayes":
            sigma_m = sigma_for_bayes(sid, part, mode, args.sigma_m)
            if mode == "session" and not ok["sigma"]:
                say(f"BLOCKED {st.label} {sess.tag}: session sigma check not done")
            elif dry:
                s = sigma_m if sigma_m is not None else "<from session sigma check>"
                say(f"would run {st.folder.name} (Bayes, sigma_m={s})")
            elif not do_fit(sid, part, st.arm, "bayes", st.folder, sigma_m, mode, retry):
                args._n_failures += 1
        if args._n_failures >= args.max_failures:
            raise RuntimeError(f"aborting after {args._n_failures} failed fits (--max-failures)")


# --------------------------------------------------------------------------- status

def collect_walls() -> dict:
    walls = {"map": [], "bayes": {}, "prep": []}
    for p in PREP_TIMING_DIR.glob("*.json") if PREP_TIMING_DIR.exists() else []:
        try:
            walls["prep"].append(json.loads(p.read_text())["wall_time_s"])
        except Exception:
            pass
    fits_root = ra.DERIV / "madi-fits"
    for t in fits_root.glob("sub-*/ses-*/*/timing.json"):
        name = t.parent.name.removeprefix("mag_")
        try:
            j = json.loads(t.read_text(encoding="utf-8"))
        except Exception:
            continue
        if j.get("returncode") != 0 or not j.get("wall_time_s"):
            continue
        if name == f"{MAP_ARM}_map":
            walls["map"].append(j["wall_time_s"])
        for arm in BAYES_ARMS + EXTRA_BAYES_ARMS:
            if name.startswith(f"{arm}_bayes_sigopt") and not name.endswith("oldlib"):
                walls["bayes"].setdefault(arm, []).append(j["wall_time_s"])
    return walls


def estimate_wall(step: Step, walls: dict) -> float:
    med = lambda v, d: statistics.median(v) if v else d
    if step.kind == "prep":
        return med(walls["prep"], DEFAULT_WALL["prep"])
    if step.kind == "sigma":
        return DEFAULT_WALL["sigma"]
    if step.kind == "map":
        return med(walls["map"], DEFAULT_WALL["map"])
    allb = [w for v in walls["bayes"].values() for w in v]
    return med(walls["bayes"].get(step.arm, []), med(allb, DEFAULT_WALL["bayes"]))


SYM = {"done": "ok", "pending": ".", "failed": "FAIL", "interrupted": "INT", "n/a": "-"}


def print_status(args, phases: list[str]) -> None:
    mode = args.sigma_mode
    walls = collect_walls()
    cols = ["prep", "map", "sigma"] + [a.split("_")[0] for a in BAYES_ARMS]
    print(f"sigma mode: {mode}"
          + (f" (global sigma_m = {args.sigma_m})" if mode == "global" else " (per-session sigma_m, _sigsess folders)")
          + f"; phases considered for ETA: {' '.join(phases)}")
    hdr = f"{'session':15s} {'part':4s} " + " ".join(f"{c:>5s}" for c in cols) + "  notes"
    print(hdr)
    print("-" * len(hdr))
    total, n_pending, not_ready = 0.0, 0, 0
    order = args.sessions or expected_sessions()
    for sid in order:
        if not is_ready(sid):
            not_ready += 1
            print(f"{sid:15s} {'':4s} not ready (no verified status file)")
            continue
        for part in args.parts:
            sess = make_session(sid, part)
            if not part_available(sess):
                print(f"{sid:15s} {part:4s} n/a (inputs not present)")
                continue
            note = []
            cells = {}
            all_steps = steps_for(sid, part, PHASE_ORDER, mode, args.bayes_arms)
            for st in all_steps:
                key = st.kind if st.kind != "bayes" else st.arm.split("_")[0]
                cells[key] = st.state
            if cells["prep"] == "done":
                probs = check_prep(sess)
                if probs:
                    note.append("SHELL/PROVENANCE MISMATCH: " + probs[0])
            blocked = bool(note)
            for st in all_steps:
                want = st.kind in phases
                pend = st.state in ("pending", "interrupted") or (st.state == "failed" and args.retry_failed)
                if want and pend and not blocked:
                    total += estimate_wall(st, walls)
                    n_pending += 1
            row = " ".join(f"{SYM[cells.get(c, 'n/a')]:>5s}" for c in cols)
            print(f"{sid:15s} {part:4s} {row}  {'; '.join(note)}")
    h = total / 3600
    print(f"\npending steps (selected phases, ready sessions, not blocked): {n_pending}; "
          f"ETA {h:.2f} h ({total / 60:.0f} min) from median walls: "
          f"MAP {statistics.median(walls['map']) if walls['map'] else DEFAULT_WALL['map']:.0f}s, "
          + ", ".join(f"{a.split('_')[0]} {statistics.median(v):.0f}s" for a, v in walls['bayes'].items()))
    if not_ready:
        print(f"{not_ready} expected sessions are not ready yet (not included in the ETA).")
    print("legend: ok = done (timing.json rc 0 / files present), . = pending, FAIL = finished with rc!=0 "
          "or partial outputs, INT = interrupted (folder without timing.json; moved aside on next run)")


# --------------------------------------------------------------------------- main

def acquire_lock() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        try:
            pid = int(LOCK_FILE.read_text().split()[0])
        except Exception:
            pid = -1
        if pid > 0 and psutil is not None and psutil.pid_exists(pid) and pid != os.getpid():
            raise SystemExit(f"another run_cohort.py seems to be running (pid {pid}); "
                             f"remove {LOCK_FILE} if that is stale")
    LOCK_FILE.write_text(f"{os.getpid()} {now_iso()}\n")


def release_lock() -> None:
    try:
        if LOCK_FILE.exists() and LOCK_FILE.read_text().split()[0] == str(os.getpid()):
            LOCK_FILE.unlink()
    except OSError:
        pass


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", nargs="+", default=["all"], choices=PHASE_ORDER + ["all"],
                    help="phases to run (default all = prep map sigma bayes)")
    ap.add_argument("--sessions", nargs="+", default=None, metavar="sub-NNN_ses-SS",
                    help="restrict to these sessions (default: all ready sessions)")
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS,
                    help="data parts (real only where part-real exists)")
    ap.add_argument("--sigma-mode", choices=["global", "session"], default="global",
                    help="Bayes sigma_m: one global value, or each session's own sigma check "
                         "(folders get the _sigsess suffix)")
    ap.add_argument("--sigma-m", type=float, default=GLOBAL_SIGMA_M, help="global sigma_m (default %(default)s)")
    ap.add_argument("--dry-run", action="store_true", help="print what would run; run and write nothing")
    ap.add_argument("--status", action="store_true", help="print the done/pending table and ETA, then exit")
    ap.add_argument("--bayes-arms", nargs="+", default=None, choices=BAYES_ARMS + EXTRA_BAYES_ARMS,
                    help="restrict the Bayes phase to these arms (default: A8_all A3_mixA A4_mixB A1_D19 A2_D49; "
                         "A6_D19_all and A7_D49_all run only when named here)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="also rerun fits that finished with a nonzero return code (moved aside first)")
    ap.add_argument("--max-failures", type=int, default=3, help="abort after this many failed fits")
    ap.add_argument("--worker", default=None,
                    help="worker name: uses its own lock file (run_cohort_<name>.lock) so two drivers can run "
                         "concurrently on DISJOINT work, e.g. --parts real vs --parts mag")
    args = ap.parse_args(argv)
    args._n_failures = 0
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    phases = PHASE_ORDER if "all" in args.phase else [p for p in PHASE_ORDER if p in args.phase]
    if args.sessions:
        bad = [s for s in args.sessions if s not in expected_sessions()]
        if bad:
            raise SystemExit(f"unknown sessions: {bad}")
    if args.status:
        print_status(args, phases)
        return 0

    dry = args.dry_run
    if args.worker:
        global LOCK_FILE
        LOCK_FILE = LOGS / f"run_cohort_{args.worker}.lock"
    if not dry:
        acquire_lock()
        for sig_name in ("SIGTERM", "SIGBREAK"):
            if hasattr(signal, sig_name):
                signal.signal(getattr(signal, sig_name), _raise_interrupt)
        log(f"RUN start pid={os.getpid()} phases={phases} sessions={args.sessions or 'all-ready'} "
            f"parts={args.parts} sigma_mode={args.sigma_mode} sigma_m={args.sigma_m}")
        if SIGMA_DIR.exists():
            write_sigma_summary()
    handled: set[tuple[str, str]] = set()
    rc = 0
    try:
        while True:
            items = discover(args.sessions, args.parts)      # re-discover: new sessions may be ready
            target = next((it for it in items
                           if it not in handled
                           and has_pending(it[0], it[1], phases, args.sigma_mode, args.retry_failed, args.bayes_arms)), None)
            if target is None:
                break
            handled.add(target)
            sid, part = target
            if dry:
                print(f"[dry-run] {sid} {part}", flush=True)
            else:
                log(f"SESSION {sid} {part}")
            process_item(sid, part, phases, args, dry)
        if not dry:
            log("RUN finished: nothing pending")
        else:
            print("[dry-run] nothing further pending")
    except KeyboardInterrupt:
        log("RUN INTERRUPTED; the fit in progress (if any) was killed and its folder has no timing.json - "
            "the next run moves it aside and reruns it")
        rc = 130
    except RuntimeError as exc:
        log(f"RUN ABORTED: {exc}")
        rc = 1
    finally:
        if not dry:
            release_lock()
    return rc


if __name__ == "__main__":
    sys.exit(main())
