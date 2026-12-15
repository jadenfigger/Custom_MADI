"""Metadata-only audit of OpenNeuro ds008771.

Authorised by the RDR ruling "PI rulings - 2026-12-14 - ds008771 metadata audit".
Opens only: .json, .bval, .bvec, .delta, .tsv and the first 348 decompressed bytes
of each .nii.gz (the NIfTI-1 header). zlib is capped with max_length, so no voxel
byte is ever decompressed. No image library is imported.

Usage: python -I -B audit_metadata.py <dataset_root>
"""
import collections
import json
import math
import os
import re
import struct
import sys
import zlib

ACQS = ["D12", "D15", "D20", "D27", "D45", "revpeb0"]
NAME = re.compile(r"(sub-\d+)_(ses-\d+)_acq-(\w+?)_(?:part-(\w+?)_)?dwi\.(nii\.gz|bval|bvec|json)$")


def nifti_header(path):
    """Return NIfTI-1 header fields, decompressing exactly 348 bytes."""
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = b""
    with open(path, "rb") as fh:
        while len(out) < 348:
            chunk = inflater.unconsumed_tail or fh.read(256)
            if not chunk:
                raise ValueError("truncated header: " + path)
            out += inflater.decompress(chunk, 348 - len(out))
    for end in "<>":
        if struct.unpack_from(end + "i", out, 0)[0] == 348:
            break
    else:
        raise ValueError("not NIfTI-1: " + path)
    dim = struct.unpack_from(end + "8h", out, 40)
    pix = struct.unpack_from(end + "8f", out, 76)
    return {
        "shape": list(dim[1 : dim[0] + 1]),
        "voxel_mm": [round(v, 4) for v in pix[1:4]],
        "datatype": struct.unpack_from(end + "h", out, 70)[0],
        "qform": struct.unpack_from(end + "h", out, 252)[0],
        "sform": struct.unpack_from(end + "h", out, 254)[0],
    }


def read_table(path):
    with open(path) as fh:
        return [[float(x) for x in line.split()] for line in fh if line.strip()]


def gradients(bval_path, bvec_path):
    bvals = read_table(bval_path)[0]
    rows = read_table(bvec_path)
    vecs = list(zip(*rows))
    return bvals, vecs


def shells(bvals, vecs, deltas=None):
    """Per (delta, nominal b): volume count and distinct axes (antipodes merged)."""
    by_delta = collections.defaultdict(list)
    for i, (b, v) in enumerate(zip(bvals, vecs)):
        by_delta[None if deltas is None else deltas[i]].append((b, v))
    groups = {}
    for delta, items in by_delta.items():
        cluster = []
        for b, v in sorted(items, key=lambda x: x[0]):
            if cluster and b - cluster[-1][0] > 200:
                groups[(delta, round(sum(x for x, _ in cluster) / len(cluster)))] = cluster
                cluster = []
            cluster.append((b, v))
        groups[(delta, round(sum(x for x, _ in cluster) / len(cluster)))] = cluster
    rows = []
    for (delta, b), members in sorted(groups.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1])):
        bs = [x for x, _ in members]
        members = [v for _, v in members]
        axes = []
        for v in members:
            norm = math.sqrt(sum(c * c for c in v))
            if norm < 0.5:
                continue
            u = [c / norm for c in v]
            if not any(abs(sum(p * q for p, q in zip(u, a))) > 0.99999 for a in axes):
                axes.append(u)
        norms = [math.sqrt(sum(c * c for c in v)) for v in members]
        rows.append(
            {
                "delta": delta,
                "b": b,
                "n_volumes": len(members),
                "b_min": min(bs),
                "b_max": max(bs),
                "n_axes": len(axes),
                "norm_min": round(min(norms), 4),
                "norm_max": round(max(norms), 4),
            }
        )
    return rows


def gram_distance(a, b):
    """Largest difference in pairwise dot products: zero if b is a rotation of a."""
    if len(a) != len(b):
        return None
    worst = 0.0
    for i in range(len(a)):
        for j in range(i, len(a)):
            da = sum(p * q for p, q in zip(a[i], a[j]))
            db = sum(p * q for p, q in zip(b[i], b[j]))
            worst = max(worst, abs(da - db))
    return round(worst, 5)


def main(root):
    out = {}
    rel = lambda p: os.path.relpath(p, root).replace("\\", "/")
    every = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs)
    raw = [p for p in every if rel(p).startswith("sub-") and "/dwi/" in rel(p)]

    # 1. Visit completeness of the raw diffusion data.
    present = collections.defaultdict(set)
    for p in raw:
        m = NAME.search(os.path.basename(p))
        sub, ses, acq, part, ext = m.groups()
        present[(sub, ses)].add((acq, part or "mag", ext))
    expected = {(a, p, e) for a in ACQS for p in ("mag", "phase") for e in ("nii.gz", "bval", "bvec", "json")}
    out["completeness"] = {
        f"{s}/{v}": {"n": len(got), "missing": sorted(expected - got), "extra": sorted(got - expected)}
        for (s, v), got in sorted(present.items())
    }

    # 2. Sidecars: every key, with its distinct values per acquisition.
    values = collections.defaultdict(lambda: collections.defaultdict(set))
    keys = set()
    n_json = 0
    for p in every:
        if not p.endswith(".json") or "/dwi/" not in rel(p):
            continue
        n_json += 1
        acq, part = NAME.search(os.path.basename(p)).group(3, 4)
        with open(p, encoding="utf-8") as fh:
            meta = json.load(fh)
        keys |= set(meta)
        for k, v in meta.items():
            values[k][f"{acq}/{part or 'mag'}"].add(json.dumps(v))
    out["sidecar_count"] = n_json
    out["sidecar_keys"] = sorted(keys)
    report = [
        "EchoTime", "RepetitionTime", "FlipAngle", "SliceThickness", "PhaseEncodingDirection",
        "TotalReadoutTime", "MultibandAccelerationFactor", "ParallelReductionFactorInPlane",
        "PartialFourier", "DiffusionScheme", "PulseSequenceName", "SoftwareVersions",
        "ManufacturersModelName", "NonlinearGradientCorrection", "CoilCombinationMethod",
    ]
    out["sidecar_values"] = {
        k: {a: sorted(json.loads(x) if len(s) == 1 else x for x in s) for a, s in values[k].items()}
        for k in report
        if k in values
    }

    # 3. Raw gradient tables and headers.
    reference = {}
    raw_rows = {}
    for p in raw:
        if not p.endswith(".bval"):
            continue
        sub, ses, acq, part, _ = NAME.search(os.path.basename(p)).groups()
        stem = p[: -len(".bval")]
        bvals, vecs = gradients(p, stem + ".bvec")
        head = nifti_header(stem + ".nii.gz")
        key = f"{acq}/{part or 'mag'}"
        dwi_b = [b for b in bvals if b > 100]
        dwi_v = [v for b, v in zip(bvals, vecs) if b > 100]
        reference.setdefault((key, head["shape"][0]), (dwi_b, dwi_v))
        ref_b, ref_v = reference[(key, head["shape"][0])]
        raw_rows[f"{sub}/{ses}/{key}"] = {
            "shape": head["shape"],
            "voxel_mm": head["voxel_mm"],
            "n_bval": len(bvals),
            "n_bvec": len(vecs),
            "volumes_match": (head["shape"][3] if len(head["shape"]) > 3 else 1) == len(bvals) == len(vecs),
            "shells": shells(bvals, vecs),
            "n_dwi": len(dwi_b),
            "n_b0": len(bvals) - len(dwi_b),
            "max_b_diff_vs_first": max((abs(a - b) for a, b in zip(dwi_b, ref_b)), default=0) if len(dwi_b) == len(ref_b) else None,
            "gram_diff_vs_first": gram_distance(dwi_v, ref_v),
        }
    out["raw"] = raw_rows

    # Magnitude and phase tables of the same acquisition should agree.
    pairs = {}
    for p in raw:
        if p.endswith(".bval") and "_part-phase_" in p:
            q = p.replace("_part-phase_", "_part-mag_")
            if not os.path.exists(q):
                q = p.replace("_part-phase_", "_")
            a, av = gradients(p, p[:-5] + ".bvec")
            b, bv = gradients(q, q[:-5] + ".bvec")
            db = max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else None
            dv = max(abs(x - y) for u, w in zip(av, bv) for x, y in zip(u, w)) if len(av) == len(bv) else None
            if db != 0 or dv is None or dv > 1e-4:
                pairs[rel(p)] = {"max_b_diff": db, "max_vec_diff": None if dv is None else round(dv, 5)}
    out["mag_phase_disagreement"] = pairs

    # Per-visit timing and sequence fields, which vary between visits.
    visit = collections.defaultdict(lambda: collections.defaultdict(dict))
    for p in raw:
        if p.endswith(".json") and "_part-phase_" not in p:
            sub_, ses_, acq_ = NAME.search(os.path.basename(p)).group(1, 2, 3)
            with open(p, encoding="utf-8") as fh:
                meta = json.load(fh)
            for k in ("RepetitionTime", "EchoTime", "PulseSequenceName", "SliceThickness", "TotalReadoutTime"):
                visit[f"{sub_}/{ses_}"][k][acq_] = meta.get(k)
    out["per_visit_sidecar"] = visit

    # 4. Preprocessed derivatives: gradient/delta tables and headers only.
    deriv = {}
    for p in every:
        r = rel(p)
        if not (r.startswith("derivatives/") and r.endswith("_desc-preproc_dwi.bval")):
            continue
        sub, ses = r.split("/")[2:4]
        stem = p[: -len(".bval")]
        bvals, vecs = gradients(p, stem + ".bvec")
        deltas = [x for row in read_table(stem + ".delta") for x in row]
        head = nifti_header(stem + ".nii.gz")
        deriv[f"{sub}/{ses}"] = {
            "shape": head["shape"],
            "voxel_mm": head["voxel_mm"],
            "n_bval": len(bvals),
            "n_bvec": len(vecs),
            "n_delta": len(deltas),
            "volumes_match": head["shape"][3] == len(bvals) == len(vecs) == len(deltas),
            "shells": shells(bvals, vecs, deltas),
        }
    out["derivative_dwi"] = deriv

    # 5. Which derivative products exist per visit, and files outside BIDS naming.
    kinds = collections.defaultdict(set)
    for p in every:
        r = rel(p)
        if r.startswith("derivatives/"):
            sub, ses = r.split("/")[2:4]
            kinds[re.sub(r"sub-\d+_ses-\d+_", "", r.split("/", 4)[4])].add(f"{sub}/{ses}")
    visits = sorted(out["completeness"])
    out["derivative_coverage"] = {
        k: {"n": len(v), "missing": sorted(set(visits) - v)} for k, v in sorted(kinds.items())
    }
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1])
