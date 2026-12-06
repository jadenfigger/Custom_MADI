"""Lead operational test on REAL preflight shards: each corruption must make the strict merger exit 1.

    python tests/broken_shard_check.py <manifest> <good_shard_dir> <scratch_dir>
Also checks bitwise reproducibility: re-simulates one run into scratch and compares every array.
"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

man, good, scratch = map(Path, sys.argv[1:4])
py = sys.executable


def merge(d):
    r = subprocess.run([py, "-m", "ccv.merge", "--manifest", str(man), "--shard-dir", str(d), "--out",
                        str(d) + "_m.npz"], capture_output=True, text=True)
    return r.returncode, (r.stderr.strip().splitlines() or [""])[0]


def fresh(name):
    d = scratch / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(good, d)
    return d


def resave(npz, sidecar, mutate):
    z = dict(np.load(npz, allow_pickle=False))
    mutate(z)
    np.savez(npz, **z)
    from ccv.runner import sha256_file
    s = json.loads(sidecar.read_text())
    s["npz_sha256"] = sha256_file(npz)
    s["npz_bytes"] = npz.stat().st_size
    sidecar.write_text(json.dumps(s))


rid = "pre_rad_thick_l40_D3"
cases = {}
d = fresh("truncated"); p = d / f"{rid}.npz"; p.write_bytes(p.read_bytes()[:5000]); cases["truncated npz"] = merge(d)
d = fresh("missing"); (d / f"{rid}.npz").unlink(); (d / f"{rid}.json").unlink(); cases["missing run"] = merge(d)
d = fresh("nosidecar"); (d / f"{rid}.json").unlink(); cases["npz without sidecar"] = merge(d)
d = fresh("badsha"); s = json.loads((d / f"{rid}.json").read_text()); s["npz_sha256"] = "0" * 64
(d / f"{rid}.json").write_text(json.dumps(s)); cases["sidecar sha mismatch"] = merge(d)
d = fresh("violation")
resave(d / f"{rid}.npz", d / f"{rid}.json", lambda z: z["counters"].__setitem__((0, 7), 1))
cases["cell_violations = 1 (hashes consistent)"] = merge(d)
d = fresh("nan")
resave(d / f"{rid}.npz", d / f"{rid}.json", lambda z: z["S_powder"].__setitem__((0, 0, 3), np.nan))
cases["NaN in S_powder (hashes consistent)"] = merge(d)
d = fresh("shape")
resave(d / f"{rid}.npz", d / f"{rid}.json", lambda z: z.__setitem__("S_powder", z["S_powder"][:, :, :31].copy()))
cases["wrong shape"] = merge(d)
d = fresh("identity")
resave(d / "pre_loc_extent_d7p5_D3.npz", d / "pre_loc_extent_d7p5_D3.json",
       lambda z: z["identity_violations"].__setitem__(0, 3))
cases["locality identity_violations = 3"] = merge(d)
d = fresh("seed")
resave(d / "pre_sph_R5_D3.npz", d / "pre_sph_R5_D3.json", lambda z: z["batch_seed"].__setitem__(1, z["batch_seed"][0]))
cases["repeated batch seed"] = merge(d)
d = fresh("extra"); shutil.copy(d / f"{rid}.npz", d / "rogue_run.npz"); shutil.copy(d / f"{rid}.json", d / "rogue_run.json")
cases["unknown extra shard"] = merge(d)
d = fresh("code")
s = json.loads((d / f"{rid}.json").read_text()); s["code_sha256"] = "f" * 64; (d / f"{rid}.json").write_text(json.dumps(s))
cases["code sha differs between sidecar and npz"] = merge(d)
d = fresh("control"); cases["CONTROL (unmodified copy)"] = merge(d)

ok = True
for k, (rc, msg) in cases.items():
    want = 0 if k.startswith("CONTROL") else 1
    ok &= rc == want
    print(f"{'PASS' if rc == want else 'FAIL'}  exit={rc}  {k}: {msg[:110]}")

# bitwise reproducibility of a rerun (same device type)
rr = scratch / "rerun"
if rr.exists():
    shutil.rmtree(rr)
r = subprocess.run([py, "-m", "ccv.runner", "--manifest", str(man), "--task", "0", "--runs", rid, "--out-dir", str(rr),
                    "--device", "gpu"], capture_output=True, text=True)
a, b = np.load(good / f"{rid}.npz"), np.load(rr / f"{rid}.npz")
same = all(np.array_equal(a[k], b[k]) for k in a.files if k != "meta_json")
print(f"{'PASS' if same else 'FAIL'}  rerun of {rid} bitwise identical arrays: {same}")
ok &= same
sys.exit(0 if ok else 1)
