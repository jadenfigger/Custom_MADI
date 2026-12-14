"""Download OpenNeuro ds008771 v1.0.5 from its snapshot file list and verify every file.

Annexed files: SHA256 from the git-annex key (SHA256E-s<size>--<sha256>.<ext>).
Non-annexed files: git blob SHA1 (sha1(b"blob <size>\\0" + content)).
Skips derivative files larger than SKIP_DERIV_BYTES (disk budget); records them as deferred.
Usage: python -I download_ds008771.py <snap2.json> <dest_dir> <out_manifest.tsv>
"""
import hashlib, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SKIP_DERIV_BYTES = 1 << 62  # storage cleared 2026-12-13: download derivatives too
snap, dest, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MAX_BYTES = int(sys.argv[4]) if len(sys.argv) > 4 else 1 << 62
files = [f for f in json.loads(snap.read_text())["data"]["snapshot"]["files"] if not f["directory"]]


def verify(path, f):
    if path.stat().st_size != f["size"]:
        return False
    if f["annexed"]:
        want = f["id"].split("--", 1)[1].split(".", 1)[0]
        h = hashlib.sha256()
    else:
        want = f["id"]
        h = hashlib.sha1(b"blob %d\0" % f["size"])
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest() == want


def fetch(f):
    rel = f["filename"]
    if rel.startswith("derivatives/") and f["size"] > SKIP_DERIV_BYTES:
        return rel, f["size"], "deferred_disk"
    if f["size"] > MAX_BYTES:
        return rel, f["size"], "deferred_paused"
    path = dest / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and verify(path, f):
        return rel, f["size"], "ok_existing"
    urls = list(f["urls"])
    if not f["annexed"]:  # git-tracked small files are also on the GitHub mirror at the release tag
        urls.append("https://raw.githubusercontent.com/OpenNeuroDatasets/ds008771/1.0.5/" + rel)
    for attempt in range(2 * len(urls)):
        try:
            tmp = path.with_name(path.name + ".part")
            with urllib.request.urlopen(urls[attempt % len(urls)], timeout=120) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 22):
                    fh.write(chunk)
            tmp.replace(path)
            if verify(path, f):
                return rel, f["size"], "ok"
        except Exception as e:  # noqa: BLE001
            print("retry", rel, e, flush=True)
        time.sleep(5 * (attempt + 1))
    return rel, f["size"], "FAILED"


rows = []
with ThreadPoolExecutor(6) as ex:
    for i, row in enumerate(ex.map(fetch, files), 1):
        rows.append(row)
        if i % 50 == 0 or row[2] == "FAILED":
            print(i, len(files), row, flush=True)
out.write_text("path\tbytes\tstatus\n" + "".join(f"{r}\t{s}\t{st}\n" for r, s, st in sorted(rows)))
from collections import Counter
print(Counter(r[2] for r in rows))
