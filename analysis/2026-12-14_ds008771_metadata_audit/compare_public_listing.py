"""Compare local file names and sizes with OpenNeuro's public S3 listing of ds008771.

Reads only the bucket listing (names, sizes) and local os.path.getsize. Nothing is
downloaded to disk and no file content is opened. The listing reflects whatever
snapshot is public at run time.

Usage: python -I -B compare_public_listing.py <dataset_root>
"""
import collections
import json
import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def public_listing():
    files, token = {}, None
    while True:
        query = {"list-type": "2", "prefix": "ds008771/"}
        if token:
            query["continuation-token"] = token
        url = "https://s3.amazonaws.com/openneuro.org?" + urllib.parse.urlencode(query)
        request = urllib.request.Request(url, headers={"User-Agent": "metadata-audit"})
        with urllib.request.urlopen(request, timeout=60) as response:
            tree = ET.fromstring(response.read())
        for item in tree.findall(NS + "Contents"):
            files[item.findtext(NS + "Key")[len("ds008771/") :]] = int(item.findtext(NS + "Size"))
        token = tree.findtext(NS + "NextContinuationToken")
        if not token:
            return files


def main(root):
    local = {}
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            local[os.path.relpath(path, root).replace("\\", "/")] = os.path.getsize(path)
    remote = public_listing()
    missing = sorted(set(remote) - set(local))
    result = {
        "n_public": len(remote),
        "n_local": len(local),
        "missing_locally": {k: remote[k] for k in missing},
        "local_only": {k: local[k] for k in sorted(set(local) - set(remote))},
        "size_mismatch": {
            k: {"local": local[k], "public": remote[k]} for k in sorted(set(local) & set(remote)) if local[k] != remote[k]
        },
        "missing_by_top_folder": dict(collections.Counter(k.split("/")[0] for k in missing)),
    }
    json.dump(result, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
