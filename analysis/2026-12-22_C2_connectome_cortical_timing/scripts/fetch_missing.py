"""Ask OpenNeuro's official release endpoint for the 12 derivatives missing locally and record the HTTP status.
A file is kept only if it downloads and matches the listed size.
Usage: python -I -B fetch_missing.py <audit_compare_json> <dest_dir> <out_manifest_json>"""
import datetime, hashlib, json, os, sys, urllib.error, urllib.parse, urllib.request
want = json.load(open(sys.argv[1]))["missing_locally"]
dest, out, rows = sys.argv[2], sys.argv[3], []
for key, size in sorted(want.items()):
    url = "https://openneuro.org/crn/datasets/ds008771/snapshots/1.0.5/files/" + urllib.parse.quote(key.replace("/", ":"))
    row = {"key": key, "listed_bytes": size}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "metadata-audit"}), timeout=120) as r:
            data = r.read()
        row.update(status=200, size_ok=len(data) == size, sha256=hashlib.sha256(data).hexdigest())
        if row["size_ok"]:
            p = os.path.join(dest, key); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(data)
    except urllib.error.HTTPError as e:
        row.update(status=e.code, reason=e.reason)
    rows.append(row); print(row["status"], key)
json.dump({"endpoint": "openneuro.org snapshot files, ds008771 1.0.5", "checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "files": rows}, open(out, "w"), indent=1)
