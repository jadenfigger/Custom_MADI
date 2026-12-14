"""Read-only audit of the Custom_MADI literature corpus (LIT-SCHEMA v1.0 / v1.1).

Usage:
    python -B scripts/lit_verify.py                      # == --audit (offline, deterministic)
    python -B scripts/lit_verify.py --strict             # legacy soft warnings become errors
    python -B scripts/lit_verify.py --json-out out.json  # also write the full machine report
    python -B scripts/lit_verify.py --check-preprints    # audit + open-API published-version check

Modes:
  --audit (default, offline):
    * every docs/literature/distilled/*.md has the 9 LIT-SCHEMA sections, in order, once each;
      Sections 1-7 carry no DO_NOT_CLAIM guards and Sections 1-8 carry no crosswalk content;
    * 1-to-1 consistency between distilled/, catalog.json and docs/papers/extracted/, plus
      unprocessed files in docs/papers/uploads/;
    * every quoted `verbatim_anchor` is <= 25 words and is searched (normalised) in the paper's
      extracted full text;
    * preprints are detected and listed (publication_status, preprint ids, venue strings).
  --check-preprints (network, open metadata APIs only: Crossref, OpenAlex, Europe PMC):
    * for every preprint, look for a peer-reviewed journal version and print an actionable list.
      Never modifies any file.

Exit codes: 0 = no hard errors; 1 = hard errors (or, with --strict, any warning); 2 = usage/IO error.
This script never writes anywhere except the optional --json-out path.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIT_ROOT = REPO_ROOT / "docs" / "literature"
DISTILLED_DIR = LIT_ROOT / "distilled"
CATALOG_PATH = LIT_ROOT / "catalog.json"
PAPERS_ROOT = REPO_ROOT / "docs" / "papers"
EXTRACTED_DIR = PAPERS_ROOT / "extracted"
UPLOADS_DIR = PAPERS_ROOT / "uploads"

REQUIRED_SECTIONS = [
    (1, "META"),
    (2, "SYMBOL_AND_UNIT_LEXICON"),
    (3, "FORWARD_MODEL_AND_MATH"),
    (4, "EXPERIMENTAL_AND_PROTOCOL_SPECS"),
    (5, "ESTIMATOR_AND_AGGREGATION_OPERATOR"),
    (6, "QUANTITATIVE_FINDINGS"),
    (7, "EVIDENCE_BOUNDARY"),
    (8, "ANTI_MISINTERPRETATION_GUARDS"),
    (9, "CUSTOM_MADI_CROSSWALK"),
]
SECTION_RE = re.compile(r"^## (\d+)\. \[([A-Z_]+)\]\s*$", re.M)
RECORD_HEADER_RE = re.compile(r"^# DISTILLED_LITERATURE_RECORD: (\S+)\s*$", re.M)
SCHEMA_VERSION_RE = re.compile(r'^SCHEMA_VERSION:\s*"([^"]+)"', re.M)
KNOWN_SCHEMA_VERSIONS = {"LIT-SCHEMA-v1.0", "LIT-SCHEMA-v1.1"}
PUBLICATION_STATUSES = {"peer-reviewed", "preprint", "conference", "thesis"}
PREPRINT_BANNER = "[PREPRINT — NOT PEER-REVIEWED"
QUOTE_RE = re.compile(r'verbatim_anchor`?\s*:\s*`"(.*?)"`', re.S)
ANCHOR_ANY_RE = re.compile(r"verbatim_anchor`?\s*:\s*`([^`]*)`")
MAX_QUOTE_WORDS = 25
NEAR_TOKEN_COVERAGE = 0.80
LOCATOR_IN_QUOTE_RE = re.compile(r"\bpp?\.\s*\d|\b(Table|Tables|Fig|Figs|Sec|Eq)\.?\s*\[?\w", re.I)
GUARD_DEF_RE = re.compile(r"^\s*-\s*`DO_NOT_CLAIM-\d+`\s*:", re.M)
GREEK = {"μ": "u", "µ": "u", "ρ": "rho", "δ": "delta", "Δ": "delta", "κ": "kappa", "τ": "tau",
         "σ": "sigma", "ζ": "zeta", "ν": "nu", "ξ": "xi", "α": "alpha", "β": "beta", "γ": "gamma",
         "θ": "theta", "λ": "lambda", "π": "pi", "ω": "omega", "χ": "chi", "φ": "phi", "η": "eta"}
PREPRINT_VENUE_RE = re.compile(r"\b(arxiv|biorxiv|medrxiv|preprint)\b", re.I)
UPLOAD_IGNORE = {"README.txt", "README.md", ".gitkeep"}

USER_AGENT = "CustomMADI-LitVerify/1.0 (open-metadata check; read-only)"


# --------------------------------------------------------------------------------------------
# parsing helpers
# --------------------------------------------------------------------------------------------
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


def split_sections(text: str) -> tuple[list[tuple[int, str, int]], dict[int, str]]:
    """Return ordered (number, name, offset) headers and {number: body} for top-level sections."""
    heads = [(int(m.group(1)), m.group(2), m.start()) for m in SECTION_RE.finditer(text)]
    bodies: dict[int, str] = {}
    for i, (num, _name, off) in enumerate(heads):
        end = heads[i + 1][2] if i + 1 < len(heads) else len(text)
        bodies.setdefault(num, text[off:end])
    return heads, bodies


def parse_meta(meta_body: str) -> dict[str, str | None]:
    """Minimal, dependency-free reader for scalar `key: value` lines of the META yaml block."""
    meta: dict[str, str | None] = {}
    for line in meta_body.splitlines():
        m = re.match(r"^([a-z_]+):\s*(.*)$", line)
        if not m:
            continue
        key, raw = m.group(1), m.group(2).strip()
        if raw in ("", "[]"):
            meta.setdefault(key, raw or None)
            continue
        if raw == "null":
            meta[key] = None
            continue
        if len(raw) >= 2 and raw[0] == raw[-1] == '"':
            raw = raw[1:-1]
        meta[key] = raw
    meta["_raw_paths"] = None
    paths = re.findall(r'^\s+-\s+"([^"]+)"', meta_body, re.M)
    meta["_raw_paths"] = json.dumps(paths)
    return meta


def normalise(s: str) -> str:
    """Normalise for quote matching: unicode, ligatures, de-hyphenate line breaks, collapse space."""
    s = unicodedata.normalize("NFKC", s)
    s = (s.replace("‐", "-").replace("‑", "-").replace("‒", "-")
         .replace("–", "-").replace("—", "-").replace("−", "-")
         .replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
         .replace(" ", " ").replace("­", ""))
    s = re.sub(r"-\s*\n\s*", "", s)  # hyphenation across line breaks
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def alnum_only(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", normalise(s))


def tokens(s: str) -> list[str]:
    s = normalise(s)
    for g, name in GREEK.items():
        s = s.replace(g, f" {name} ")
    return re.findall(r"[0-9a-z]+", s)


def best_window_coverage(q_tokens: list[str], ext_tokens: list[str]) -> float:
    """Max fraction of the quote's distinct tokens found together in one extract window."""
    need = set(t for t in q_tokens if len(t) >= 2) or set(q_tokens)
    if not need or not ext_tokens:
        return 0.0
    w = max(8, 2 * len(q_tokens))
    counts: dict[str, int] = {}
    present = 0
    best = 0
    for i, t in enumerate(ext_tokens):
        if t in need:
            counts[t] = counts.get(t, 0) + 1
            if counts[t] == 1:
                present += 1
        if i >= w:
            o = ext_tokens[i - w]
            if o in need:
                counts[o] -= 1
                if counts[o] == 0:
                    present -= 1
        if present > best:
            best = present
            if best == len(need):
                break
    return best / len(need)


def quote_fragments(q: str) -> list[str]:
    """Split a quote on ellipses; each fragment must be found on its own."""
    parts = re.split(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*", q)
    return [p for p in parts if p.strip()]


def word_count(q: str) -> int:
    return len(re.findall(r"\S+", q))


# --------------------------------------------------------------------------------------------
# preprint detection
# --------------------------------------------------------------------------------------------
def classify_publication(meta: dict, cat: dict | None) -> dict:
    """Return {'status', 'basis', 'preprint_id', 'source_is_preprint'} for one record."""
    status = (meta.get("publication_status") or "").strip() or None
    venue = meta.get("venue") or ""
    source = (meta.get("source_version_distilled") or "").upper()
    tier = (meta.get("completeness_tier") or "").upper()
    preprint_id = meta.get("preprint_source") or meta.get("preprint_id")
    if preprint_id in ("none", "null"):
        preprint_id = None
    cat_type = (cat or {}).get("canonical_type")
    cat_ids = [x for x in ((cat or {}).get("arxiv_id"), (cat or {}).get("biorxiv_doi")) if x]
    if not preprint_id and cat_ids:
        preprint_id = ("arXiv:" + cat_ids[0]) if re.match(r"^\d{4}\.\d", cat_ids[0]) else cat_ids[0]
    source_is_preprint = ("ARXIV" in source or "BIORXIV" in source or "MEDRXIV" in source
                          or "PREPRINT" in tier)
    basis = []
    if status:
        basis.append(f"publication_status={status}")
        inferred = status
    else:
        venue_bare = re.sub(r"\(.*?\)", "", venue)  # "(distilled from arXiv...)" notes don't count
        if cat_type == "preprint":
            basis.append("catalog canonical_type=preprint")
        if PREPRINT_VENUE_RE.search(venue_bare):
            basis.append(f"venue='{venue}'")
        if basis:
            inferred = "preprint"
        elif re.search(r"monograph|thesis|dissertation", venue, re.I):
            inferred = "thesis"
            basis.append(f"venue='{venue}' (non-journal; mapped to thesis/other)")
        elif re.search(r"MICCAI|conference|proceedings|LNCS", venue, re.I):
            inferred = "conference"
            basis.append(f"venue='{venue}'")
        else:
            inferred = "peer-reviewed"
            basis.append("inferred from journal venue (legacy v1.0 record)")
    return {
        "status": inferred,
        "declared": bool(status),
        "basis": "; ".join(basis),
        "preprint_id": preprint_id,
        "source_is_preprint": source_is_preprint,
        "venue": venue,
    }


# --------------------------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------------------------
class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.data: dict = {}

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def load_catalog(rep: Report) -> dict[str, dict]:
    if not CATALOG_PATH.exists():
        rep.err(f"catalog missing: {CATALOG_PATH.relative_to(REPO_ROOT)}")
        return {}
    try:
        raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        rep.err(f"catalog.json does not parse: {e}")
        return {}
    papers = raw.get("papers", raw if isinstance(raw, list) else [])
    out: dict[str, dict] = {}
    for p in papers:
        pid = p.get("paper_id")
        if not pid:
            rep.err("catalog.json entry without paper_id")
            continue
        if pid in out:
            rep.err(f"catalog.json duplicate paper_id: {pid}")
        out[pid] = p
    return out


def audit_record(path: Path, cat: dict | None, rep: Report) -> dict:
    pid = path.stem
    text = read_text(path)
    rec: dict = {"paper_id": pid, "file": path.relative_to(REPO_ROOT).as_posix()}

    m = RECORD_HEADER_RE.search(text)
    if not m or text[: m.start()].strip():
        rep.err(f"{pid}: first line must be '# DISTILLED_LITERATURE_RECORD: {pid}'")
    elif m.group(1) != pid:
        rep.err(f"{pid}: header paper_id '{m.group(1)}' != filename")
    sv = SCHEMA_VERSION_RE.search(text)
    rec["schema_version"] = sv.group(1) if sv else None
    if not sv:
        rep.err(f"{pid}: SCHEMA_VERSION line missing")
    elif sv.group(1) not in KNOWN_SCHEMA_VERSIONS:
        rep.err(f"{pid}: unknown SCHEMA_VERSION {sv.group(1)}")

    heads, bodies = split_sections(text)
    got = [(n, name) for n, name, _ in heads]
    rec["sections_ok"] = got == REQUIRED_SECTIONS
    if not rec["sections_ok"]:
        rep.err(f"{pid}: sections {got} != required 1..9 in order")

    # separation of paper content / guards / project links
    for n in range(1, 8):
        if n in bodies and GUARD_DEF_RE.search(bodies[n]):
            rep.err(f"{pid}: DO_NOT_CLAIM guard defined inside Section {n} (guards belong in Section 8)")
    for n in range(1, 9):
        if n in bodies and re.search(r"relevance_targets|project_alignment_and_frictions|CUSTOM_MADI_CROSSWALK",
                                     bodies[n].split("\n", 1)[-1]):
            rep.err(f"{pid}: crosswalk content inside Section {n} (belongs in Section 9)")
    if 8 in bodies and not GUARD_DEF_RE.search(bodies[8]):
        rep.warn(f"{pid}: Section 8 has no DO_NOT_CLAIM-xx guard")
    leak = [n for n in range(3, 9) if n in bodies and re.search(r"custom_madi", bodies[n], re.I)]
    rec["custom_madi_mentions_in_sections_3_8"] = leak
    if leak:
        rep.warn(f"{pid}: 'Custom_MADI' named inside field Section(s) {leak} "
                 "(field-only master will still show it; tidy in a future audit)")

    meta = parse_meta(bodies.get(1, ""))
    rec["meta"] = {k: v for k, v in meta.items() if not k.startswith("_")}
    if meta.get("paper_id") and meta["paper_id"] != pid:
        rep.err(f"{pid}: META paper_id '{meta['paper_id']}' != filename")

    # v1.1 publication-status fields
    pub = classify_publication(meta, cat)
    rec["publication"] = pub
    is_v11 = rec["schema_version"] == "LIT-SCHEMA-v1.1"
    if meta.get("publication_status") and meta["publication_status"] not in PUBLICATION_STATUSES:
        rep.err(f"{pid}: publication_status '{meta['publication_status']}' not in {sorted(PUBLICATION_STATUSES)}")
    if not meta.get("publication_status"):
        (rep.err if is_v11 else rep.warn)(
            f"{pid}: publication_status missing"
            + ("" if is_v11 else f" (legacy v1.0; backfill as '{pub['status']}' at next audit)"))
    if is_v11 and "preprint_source" not in meta:
        rep.err(f"{pid}: v1.1 record lacks preprint_source")
    if pub["status"] == "preprint":
        if PREPRINT_BANNER not in text[:2000]:
            (rep.err if is_v11 else rep.warn)(
                f"{pid}: preprint without the '{PREPRINT_BANNER} ...]' banner at the top")

    # extracted text
    etp = meta.get("extracted_text_path")
    ext_path = REPO_ROOT / etp if etp else EXTRACTED_DIR / f"{pid}.txt"
    rec["extracted_text_path"] = ext_path.relative_to(REPO_ROOT).as_posix()
    rec["extract_exists"] = ext_path.exists()
    if not etp:
        rep.warn(f"{pid}: META extracted_text_path is null")
    if not ext_path.exists():
        rep.warn(f"{pid}: no full-text extract at {rec['extracted_text_path']} (quotes unverifiable)")

    # quotes
    quotes = [q for q in QUOTE_RE.findall(text)]
    unquoted = [a for a in ANCHOR_ANY_RE.findall(text) if not a.startswith('"')]
    rec["quote_total"] = len(quotes)
    rec["locator_style_anchors"] = unquoted
    ext_norm = normalise(read_text(ext_path)) if ext_path.exists() else None
    ext_alnum = re.sub(r"[^0-9a-z]+", "", ext_norm) if ext_norm is not None else None
    ext_tokens = tokens(ext_norm) if ext_norm is not None else None
    qres = []
    for q in quotes:
        wc = word_count(q)
        r = {"quote": q, "words": wc, "over_limit": wc > MAX_QUOTE_WORDS, "match": "no_extract"}
        if ext_norm is not None:
            frags = quote_fragments(q)
            if frags and all(normalise(f) in ext_norm for f in frags):
                r["match"] = "exact"
            elif frags and all(alnum_only(f) and alnum_only(f) in ext_alnum for f in frags):
                r["match"] = "loose"
            else:
                cov = best_window_coverage(tokens(q), ext_tokens)
                r["token_coverage"] = round(cov, 2)
                if cov >= NEAR_TOKEN_COVERAGE:
                    r["match"] = "near"
                elif LOCATOR_IN_QUOTE_RE.search(q):
                    r["match"] = "locator_shorthand"  # compressed locator/summary written in quote marks
                else:
                    r["match"] = "unmatched"
        qres.append(r)
        if r["over_limit"]:
            rep.warn(f"{pid}: verbatim_anchor has {wc} words (> {MAX_QUOTE_WORDS}): \"{q[:80]}...\"")
    rec["quotes"] = qres
    return rec


def scan_uploads(catalog: dict[str, dict], records: dict[str, dict]) -> list[str]:
    """Upload files/dirs not referenced by any catalog entry or distilled META path."""
    if not UPLOADS_DIR.exists():
        return []
    referenced: set[str] = set()
    for p in catalog.values():
        for key in ("local_files", "extra_local_supplements", "scanned_pdf"):
            v = p.get(key)
            for item in (v if isinstance(v, list) else [v] if isinstance(v, str) else []):
                referenced.add(item.replace("\\", "/"))
    for rec in records.values():
        meta_text = read_text(REPO_ROOT / rec["file"])
        referenced.update(x.replace("\\", "/") for x in re.findall(r'"(docs/papers/[^"]+)"', meta_text))
    for vf in EXTRACTED_DIR.glob("*_verification.json"):
        try:
            v = json.loads(vf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        referenced.update(str(x).replace("\\", "/") for x in v.get("extracted_sources", []) or [])
    known_ids = set(catalog) | set(records)
    unprocessed = []
    for item in sorted(UPLOADS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if item.name in UPLOAD_IGNORE or item.name.startswith("~$"):
            continue
        rel = item.relative_to(REPO_ROOT).as_posix()
        if rel in referenced or any(r.startswith(rel + "/") for r in referenced):
            continue
        stem = re.sub(r"(_SI|_supp.*)$", "", item.stem, flags=re.I)
        if stem in known_ids and stem in records:
            continue
        unprocessed.append(rel)
    return unprocessed


def run_audit() -> Report:
    rep = Report()
    catalog = load_catalog(rep)
    files = sorted(DISTILLED_DIR.glob("*.md"))
    if not files:
        rep.err(f"no distilled records in {DISTILLED_DIR.relative_to(REPO_ROOT)}")
    records = {p.stem: audit_record(p, catalog.get(p.stem), rep) for p in files}

    distilled_ids = set(records)
    catalog_ids = set(catalog)
    extract_ids = {p.stem for p in EXTRACTED_DIR.glob("*.txt")} if EXTRACTED_DIR.exists() else set()
    consistency = {
        "distilled_not_in_catalog": sorted(distilled_ids - catalog_ids),
        "catalog_not_distilled": sorted(catalog_ids - distilled_ids),
        "distilled_missing_extract": sorted(pid for pid, r in records.items() if not r["extract_exists"]),
        "extract_not_distilled": sorted(extract_ids - distilled_ids),
        "uploads_unprocessed": scan_uploads(catalog, records),
    }
    for pid in consistency["distilled_not_in_catalog"]:
        rep.err(f"{pid}: distilled record has no catalog.json entry")
    for pid in consistency["catalog_not_distilled"]:
        rep.warn(f"{pid}: catalog.json entry with no distilled record (orphan or stopped paper)")
    for pid in consistency["extract_not_distilled"]:
        rep.warn(f"{pid}: full-text extract present but not distilled")
    for rel in consistency["uploads_unprocessed"]:
        rep.warn(f"uploads: '{rel}' is not referenced by catalog.json or any distilled record")

    # catalog <-> record metadata drift (doi/year)
    drift = []
    for pid, r in records.items():
        c = catalog.get(pid)
        if not c:
            continue
        m = r["meta"]
        rd, cd = (m.get("doi") or "").lower(), (c.get("doi") or "").lower()
        if rd and cd and rd != cd:
            drift.append(f"{pid}: doi record={rd} catalog={cd}")
        if str(m.get("year") or "") and c.get("year") and str(m.get("year")) != str(c.get("year")):
            drift.append(f"{pid}: year record={m.get('year')} catalog={c.get('year')}")
    consistency["metadata_drift"] = drift
    for d in drift:
        rep.warn(f"catalog drift: {d}")

    all_q = [q for r in records.values() for q in r["quotes"]]
    checkable = [q for q in all_q if q["match"] != "no_extract"]
    quotes = {
        "total": len(all_q),
        "checkable": len(checkable),
        "exact": sum(q["match"] == "exact" for q in checkable),
        "loose": sum(q["match"] == "loose" for q in checkable),
        "near": sum(q["match"] == "near" for q in checkable),
        "locator_shorthand": sum(q["match"] == "locator_shorthand" for q in checkable),
        "unmatched": sum(q["match"] == "unmatched" for q in checkable),
        "no_extract": len(all_q) - len(checkable),
        "over_word_limit": sum(q["over_limit"] for q in all_q),
        "locator_style_anchors": sum(len(r["locator_style_anchors"]) for r in records.values()),
        "unmatched_list": [
            {"paper_id": pid, "quote": q["quote"], "words": q["words"], "match": q["match"],
             "token_coverage": q.get("token_coverage")}
            for pid, r in records.items() for q in r["quotes"]
            if q["match"] in ("near", "locator_shorthand", "unmatched")
        ],
    }

    pubs = {pid: r["publication"] for pid, r in records.items()}
    rep.data = {
        "tool": "scripts/lit_verify.py",
        "run_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_records": len(records),
        "n_catalog": len(catalog),
        "schema_versions": _count(r["schema_version"] for r in records.values()),
        "publication_status_counts": _count(p["status"] for p in pubs.values()),
        "publication_status_declared": sum(p["declared"] for p in pubs.values()),
        "preprints": [
            {"paper_id": pid, "preprint_id": p["preprint_id"], "venue": p["venue"], "basis": p["basis"]}
            for pid, p in sorted(pubs.items()) if p["status"] == "preprint"
        ],
        "published_but_distilled_from_preprint_source": [
            {"paper_id": pid, "preprint_id": p["preprint_id"], "venue": p["venue"]}
            for pid, p in sorted(pubs.items()) if p["status"] != "preprint" and p["source_is_preprint"]
        ],
        "consistency": consistency,
        "quotes": quotes,
        "records": records,
    }
    return rep


def _count(it) -> dict:
    out: dict = {}
    for x in it:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------------------------
# preprint -> published check (network, read-only)
# --------------------------------------------------------------------------------------------
def http_json(url: str, timeout: int = 30) -> tuple[dict | None, str | None]:
    """Single polite GET; HTTP 401/403/429 are reported, never retried or worked around."""
    time.sleep(1.0)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace")), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP_{e.code}"
    except Exception as e:  # noqa: BLE001 - report any network failure verbatim
        return None, f"{type(e).__name__}: {e}"


def _title_sim(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{4,}", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]{4,}", (b or "").lower()))
    return len(ta & tb) / max(1, len(ta | tb))


def _is_preprint_doi(doi: str) -> bool:
    d = (doi or "").lower()
    return d.startswith("10.1101/") or d.startswith("10.48550/") or "arxiv" in d or d.startswith("10.64898/")


def check_preprints(rep: Report) -> list[dict]:
    results = []
    records = rep.data["records"]
    for pre in rep.data["preprints"]:
        pid = pre["paper_id"]
        meta = records[pid]["meta"]
        title = meta.get("title") or ""
        pid_doi = None
        ident = pre["preprint_id"] or ""
        is_arxiv = False
        low = ident.lower()
        if low.startswith("10.1101/") or low.startswith("10.64898/"):
            pid_doi = ident
        elif low.startswith(("biorxiv:", "medrxiv:")):
            pid_doi = "10.1101/" + ident.split(":", 1)[1].strip()
        else:
            m = re.search(r"(\d{4}\.\d{4,5})", ident)
            if m:
                pid_doi, is_arxiv = f"10.48550/arXiv.{m.group(1)}", True
        res = {"paper_id": pid, "preprint_id": ident, "candidates": [], "errors": []}

        if pid_doi and not is_arxiv:  # Crossref relations (arXiv DOIs are DataCite, not Crossref)
            data, err = http_json("https://api.crossref.org/works/" + urllib.parse.quote(pid_doi))
            if err:
                res["errors"].append(f"crossref:{err}")
            else:
                rel = (data or {}).get("message", {}).get("relation", {})
                for r in rel.get("is-preprint-of", []) or []:
                    if r.get("id-type") == "doi":
                        res["candidates"].append({"source": "crossref is-preprint-of", "doi": r["id"]})

        q = urllib.parse.quote(re.sub(r"[^\w\s-]", " ", title)[:250])
        data, err = http_json(f"https://api.openalex.org/works?search={q}&per-page=10")
        if err:
            res["errors"].append(f"openalex:{err}")
        else:
            for w in (data or {}).get("results", []):
                doi = (w.get("doi") or "").replace("https://doi.org/", "")
                src = ((w.get("primary_location") or {}).get("source") or {})
                if (doi and not _is_preprint_doi(doi) and w.get("type") in ("article", "review")
                        and src.get("type") == "journal" and _title_sim(title, w.get("title")) >= 0.6):
                    res["candidates"].append({
                        "source": "openalex title search", "doi": doi, "venue": src.get("display_name"),
                        "year": w.get("publication_year"),
                        "open_access": (w.get("open_access") or {}).get("oa_status"),
                        "title_similarity": round(_title_sim(title, w.get("title")), 2),
                    })

        data, err = http_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&pageSize=10&query="
            + urllib.parse.quote(f'TITLE:"{title[:200]}"'))
        if err:
            res["errors"].append(f"europepmc:{err}")
        else:
            for h in (data or {}).get("resultList", {}).get("result", []):
                doi = h.get("doi") or ""
                if (doi and not _is_preprint_doi(doi) and h.get("source") != "PPR"
                        and _title_sim(title, h.get("title")) >= 0.6):
                    res["candidates"].append({
                        "source": "europepmc", "doi": doi, "venue": h.get("journalTitle"),
                        "year": h.get("pubYear"), "open_access": h.get("isOpenAccess"),
                        "title_similarity": round(_title_sim(title, h.get("title")), 2),
                    })
        seen, uniq = set(), []
        for c in res["candidates"]:
            if c["doi"].lower() not in seen:
                seen.add(c["doi"].lower())
                uniq.append(c)
        res["candidates"] = uniq
        res["network_ok"] = not res["errors"]
        results.append(res)
    return results


# --------------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------------
def print_report(rep: Report, strict: bool, pre_results: list[dict] | None) -> None:
    d = rep.data
    c, q = d["consistency"], d["quotes"]
    print("LIT-VERIFY report  (scripts/lit_verify.py, read-only)")
    print(f"run_utc: {d['run_utc']}   mode: {'strict' if strict else 'legacy-friendly'}")
    print(f"records: {d['n_records']} distilled | {d['n_catalog']} catalog entries | "
          f"schema versions: {d['schema_versions']}")
    print(f"publication status (declared on {d['publication_status_declared']}/{d['n_records']}, "
          f"rest inferred): {d['publication_status_counts']}")
    print("\n[consistency]")
    for k in ("distilled_not_in_catalog", "catalog_not_distilled", "distilled_missing_extract",
              "extract_not_distilled", "uploads_unprocessed", "metadata_drift"):
        print(f"  {k}: {len(c[k])}" + (f"  -> {', '.join(c[k])}" if c[k] else ""))
    print("\n[quotes]")
    rate = (q["exact"] / q["checkable"] * 100) if q["checkable"] else 0.0
    rate2 = ((q["exact"] + q["loose"]) / q["checkable"] * 100) if q["checkable"] else 0.0
    print(f"  quoted verbatim_anchors: {q['total']}  (checkable against an extract: {q['checkable']}; "
          f"no extract: {q['no_extract']}; locator-style anchors, not quotes: {q['locator_style_anchors']})")
    print(f"  exact normalised match: {q['exact']}/{q['checkable']} = {rate:.1f}%   "
          f"+ loose (alphanumeric-only) match: {q['loose']} -> {rate2:.1f}%")
    print(f"  not verbatim: near (>= {NEAR_TOKEN_COVERAGE:.0%} of tokens in one window; transliteration, "
          f"elision or light paraphrase): {q['near']}")
    print(f"               locator/summary shorthand written in quote marks (not a quote): "
          f"{q['locator_shorthand']}   NOT FOUND (needs manual check): {q['unmatched']}")
    print(f"  over {MAX_QUOTE_WORDS} words: {q['over_word_limit']}")
    for u in q["unmatched_list"]:
        tag = {"near": "NEAR     ", "locator_shorthand": "LOCATOR  "}.get(u["match"], "NOT_FOUND")
        print(f"    {tag} {u['paper_id']} ({u['words']}w, cov {u['token_coverage']}): \"{u['quote']}\"")
    print("\n[preprints]")
    if not d["preprints"]:
        print("  none")
    for p in d["preprints"]:
        print(f"  PREPRINT {p['paper_id']}  id={p['preprint_id']}  ({p['basis']})")
    print("  journal papers distilled from a preprint/manuscript source (final version not yet distilled):")
    for p in d["published_but_distilled_from_preprint_source"]:
        print(f"    {p['paper_id']}  id={p['preprint_id']}  venue='{p['venue']}'")
    if pre_results is not None:
        print("\n[check-preprints: open metadata APIs]")
        for r in pre_results:
            if r["candidates"]:
                for cnd in r["candidates"]:
                    print(f"  UPGRADE? {r['paper_id']} ({r['preprint_id']}) -> doi:{cnd['doi']}  "
                          f"venue={cnd.get('venue')} year={cnd.get('year')} oa={cnd.get('open_access')} "
                          f"[{cnd['source']}]")
            elif r["errors"]:
                print(f"  INCONCLUSIVE (some APIs failed; re-run later): {r['paper_id']} ({r['preprint_id']})")
            else:
                print(f"  no journal version found: {r['paper_id']} ({r['preprint_id']})")
            for e in r["errors"]:
                print(f"    network: {e}")
        print("  (no files were modified; follow Mode C in docs/agent_workflows/literature_pipeline.md)")
    print(f"\n[errors] {len(rep.errors)}")
    for e in rep.errors:
        print(f"  ERROR {e}")
    print(f"[warnings] {len(rep.warnings)}")
    for w in rep.warnings:
        print(f"  WARN  {w}")
    hard = bool(rep.errors) or (strict and bool(rep.warnings))
    print(f"\nSTATUS: {'FAIL' if hard else 'PASS'}"
          f" ({len(rep.errors)} errors, {len(rep.warnings)} warnings{', strict' if strict else ''})")


def status_line(rep: Report, strict: bool = False) -> str:
    hard = bool(rep.errors) or (strict and bool(rep.warnings))
    return f"{'FAIL' if hard else 'PASS'} ({len(rep.errors)} errors, {len(rep.warnings)} warnings)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", action="store_true", help="offline corpus audit (default; always runs)")
    ap.add_argument("--check-preprints", action="store_true",
                    help="also query Crossref/OpenAlex/Europe PMC for published versions of preprints")
    ap.add_argument("--strict", action="store_true", help="treat legacy soft warnings as errors")
    ap.add_argument("--json-out", type=Path, help="write the full machine-readable report here")
    args = ap.parse_args(argv)

    rep = run_audit()
    pre = check_preprints(rep) if args.check_preprints else None
    print_report(rep, args.strict, pre)
    if args.json_out:
        payload = dict(rep.data, errors=rep.errors, warnings=rep.warnings, preprint_check=pre,
                       status=status_line(rep, args.strict))
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if (rep.errors or (args.strict and rep.warnings)) else 0


if __name__ == "__main__":
    sys.exit(main())
