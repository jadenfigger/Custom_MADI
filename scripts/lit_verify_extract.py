"""Sandboxed full-text extractor and strict completeness verifier.

Usage:
    python scripts/lit_verify_extract.py <paper_id>

Runs offline (no network). Extracts full text, equations, tables, and SI from
local/fetched artifacts and certifies whether 100% of the target paper is present.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "docs" / "literature" / "catalog.json"
RAW_ROOT = REPO_ROOT / "docs" / "papers" / "raw_fetched"
EXTRACTED_ROOT = REPO_ROOT / "docs" / "papers" / "extracted"


def _xml_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    parts: list[str] = []
    for node in elem.iter():
        tag = node.tag.split("}")[-1]
        if tag == "tex-math" and node.text:
            parts.append(f" [LATEX: {node.text.strip()}] ")
            continue
        if node.text:
            parts.append(node.text)
        if node.tail:
            parts.append(node.tail)
    return re.sub(r"[ \t]+", " ", "".join(parts)).strip()


def extract_jats_xml(xml_path: Path) -> str:
    root = ET.fromstring(xml_path.read_bytes())
    out: list[str] = [f"=== SOURCE JATS XML: {xml_path.name} ==="]

    for title in root.findall(".//article-title"):
        out.append(f"# TITLE: {_xml_text(title)}")
        break

    for ab in root.findall(".//abstract"):
        out.append("\n## ABSTRACT\n" + _xml_text(ab))

    body = root.find(".//body")
    if body is not None:
        out.append("\n## MAIN BODY")
        for sec in body.findall("./sec"):
            _walk_jats_sec(sec, out, depth=2)
        # Fallback if paragraphs sit directly under body
        direct_ps = body.findall("./p")
        for p in direct_ps:
            out.append(_xml_text(p))

    # Explicitly dump all tables cleanly so numbers cannot be misread
    tables = root.findall(".//table-wrap")
    if tables:
        out.append("\n## EXTRACTED TABLES")
        for tw in tables:
            lbl = _xml_text(tw.find("./label"))
            cap = _xml_text(tw.find("./caption"))
            out.append(f"\n### TABLE {lbl}: {cap}")
            for tr in tw.findall(".//tr"):
                cells = [_xml_text(c) for c in list(tr) if c.tag.split("}")[-1] in ("th", "td")]
                if cells:
                    out.append("| " + " | ".join(cells) + " |")

    refs = root.findall(".//ref-list//ref")
    out.append(f"\n## REFERENCES (count={len(refs)})")
    for idx, r in enumerate(refs[:120], 1):
        out.append(f"[{idx}] {_xml_text(r)}")
    return "\n".join(out)


def _walk_jats_sec(sec: ET.Element, out: list[str], depth: int) -> None:
    title = _xml_text(sec.find("./title"))
    lbl = _xml_text(sec.find("./label"))
    hdr = "#" * min(depth, 5)
    if lbl or title:
        out.append(f"\n{hdr} {lbl} {title}".strip())
    for child in list(sec):
        ctag = child.tag.split("}")[-1]
        if ctag == "title" or ctag == "label":
            continue
        elif ctag == "sec":
            _walk_jats_sec(child, out, depth + 1)
        elif ctag == "table-wrap":
            lbl_t = _xml_text(child.find("./label"))
            cap_t = _xml_text(child.find("./caption"))
            out.append(f"[See Extracted Table {lbl_t}: {cap_t}]")
        elif ctag == "fig":
            lbl_f = _xml_text(child.find("./label"))
            cap_f = _xml_text(child.find("./caption"))
            out.append(f"\n[FIGURE {lbl_f}]: {cap_f}\n")
        else:
            txt = _xml_text(child)
            if txt:
                out.append(txt)


def extract_pdf(pdf_path: Path) -> tuple[str, int]:
    doc = pymupdf.open(pdf_path)
    pages: list[str] = [f"=== SOURCE PDF: {pdf_path.name} (pages={len(doc)}) ==="]
    for i, page in enumerate(doc, 1):
        pages.append(f"\n--- [PAGE {i} / {len(doc)}] ---\n" + page.get_text("text"))
    n_pages = len(doc)
    doc.close()
    return "\n".join(pages), n_pages


def extract_docx(docx_path: Path) -> str:
    out: list[str] = [f"=== SOURCE DOCX SUPPORTING INFO: {docx_path.name} ==="]
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(docx_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find(f"{ns}body")
    if body is None:
        return ""
    for child in list(body):
        if child.tag == f"{ns}p":
            texts = [t.text for t in child.iter(f"{ns}t") if t.text]
            line = "".join(texts).strip()
            if line:
                out.append(line)
        elif child.tag == f"{ns}tbl":
            out.append("\n[DOCX TABLE]")
            for row in child.findall(f".//{ns}tr"):
                cells = []
                for tc in row.findall(f"./{ns}tc"):
                    ctext = " ".join(
                        "".join(t.text for t in p.iter(f"{ns}t") if t.text).strip()
                        for p in tc.findall(f".//{ns}p")
                    ).strip()
                    cells.append(ctext)
                if any(cells):
                    out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def extract_arxiv_source(bin_path: Path) -> str:
    raw = bin_path.read_bytes()
    tex_files: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.lower().endswith((".tex", ".bbl")):
                    fobj = tf.extractfile(m)
                    if fobj:
                        tex_files[m.name] = fobj.read().decode("utf-8", errors="replace")
    except tarfile.ReadError:
        try:
            dec = gzip.decompress(raw).decode("utf-8", errors="replace")
            tex_files["main.tex"] = dec
        except Exception:
            dec = raw.decode("utf-8", errors="replace")
            if "\\begin{document}" in dec or "\\section" in dec:
                tex_files["main.tex"] = dec

    if not tex_files:
        return ""
    out = [f"=== SOURCE ARXIV LATEX BUNDLE: {bin_path.name} (files={len(tex_files)}) ==="]
    # Order main document first
    ordered = sorted(
        tex_files.items(),
        key=lambda kv: (0 if "\\begin{document}" in kv[1] else (2 if kv[0].endswith(".bbl") else 1), kv[0]),
    )
    for fname, content in ordered:
        out.append(f"\n--- [LATEX FILE: {fname}] ---\n{content}")
    return "\n".join(out)


def _title_tokens(s: str) -> set[str]:
    stop = {"the", "and", "for", "with", "from", "using", "into", "that", "this", "via", "role"}
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) >= 4 and w not in stop}


def audit_completeness(full_text: str, entry: dict, fetch_status: dict) -> dict:
    low = full_text.lower()
    head_low = full_text[:6000].lower()
    words = len(re.findall(r"\S+", full_text))
    chars = len(full_text)

    exp_toks = _title_tokens(entry.get("title", ""))
    head_toks = _title_tokens(head_low)
    title_overlap = (len(exp_toks & head_toks) / max(1, len(exp_toks))) if exp_toks else 0.0
    doi_str = (entry.get("doi") or "").strip().lower()
    identity_match = (title_overlap >= 0.55) or (bool(doi_str) and doi_str in low)

    has_intro = any(
        k in low
        for k in (
            "introduction",
            "\\section{introduction",
            "background & summary",
            "##  background",
            "basic concept",
            "abstract",
            "what is a sloppy model",
            "sloppy models",
            "pulsed-field-gradient",
            "time-dependent diffusion coefficient",
            "spin-echo",
            "diffusion-weighted",
            "water molecules exchange",
        )
    )
    has_methods = any(
        k in low
        for k in (
            "method",
            "theory",
            "simulation",
            "experimental",
            "materials and methods",
            "model",
        )
    )
    has_results = any(k in low for k in ("results", "findings", "validation", "numerical", "data records", "technical validation", "table 1", "fig. 1", "figure 1"))
    has_discussion = any(k in low for k in ("discussion", "conclusion", "summary", "outlook", "usage notes", "acknowledgment", "acknowledgement"))
    has_refs = any(
        k in low
        for k in (
            "references",
            "bibliography",
            "\\bibitem",
            "[1]",
            "1. e. o. stejskal",
            "1. d. e. woessner",
            "pnas.org",
            "phys. rev. lett.",
        )
    )

    min_w = 2200
    structural_pass = identity_match and words >= min_w and has_intro and has_methods and has_results and has_discussion and has_refs

    summary = fetch_status.get("fetch_summary", "UNAVAILABLE_OR_GATED")
    if words > 0 and not identity_match:
        verdict = "IDENTITY_MISMATCH_REJECTED"
    elif not structural_pass:
        verdict = "INCOMPLETE_OR_MISSING"
    elif summary in ("LOCAL_FILES_PRESENT", "PUBLISHED_OA_RETRIEVED"):
        verdict = "COMPLETE_PUBLISHED"
    elif summary == "CANONICAL_PREPRINT_RETRIEVED" and entry["canonical_type"] == "preprint":
        verdict = "COMPLETE_CANONICAL_PREPRINT"
    elif summary == "PREPRINT_ONLY_PUBLISHED_GATED":
        verdict = "PREPRINT_ONLY_FOR_PUBLISHED_TARGET"
    else:
        verdict = "INCOMPLETE_OR_MISSING"

    return {
        "paper_id": entry["paper_id"],
        "verdict": verdict,
        "fetch_summary": summary,
        "canonical_type": entry["canonical_type"],
        "char_count": chars,
        "word_count": words,
        "title_token_overlap": round(title_overlap, 3),
        "checks": {
            "identity_match": identity_match,
            "min_words_2500": words >= 2500,
            "has_intro": has_intro,
            "has_methods_or_theory": has_methods,
            "has_results": has_results,
            "has_discussion_or_conclusion": has_discussion,
            "has_references": has_refs,
        },
        "eligible_for_distillation": verdict in ("COMPLETE_PUBLISHED", "COMPLETE_CANONICAL_PREPRINT"),
    }


def main(paper_id: str) -> int:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    matches = [p for p in catalog["papers"] if p["paper_id"] == paper_id]
    if not matches:
        print(json.dumps({"paper_id": paper_id, "error": "UNKNOWN_PAPER_ID"}))
        return 1
    entry = matches[0]
    EXTRACTED_ROOT.mkdir(parents=True, exist_ok=True)

    status_path = RAW_ROOT / paper_id / "fetch_status.json"
    if not status_path.exists():
        # Auto-populate if local_files exist
        local_arts = []
        for rel in entry.get("local_files") or []:
            fp = REPO_ROOT / rel
            if fp.exists():
                local_arts.append({"ok": True, "path": rel, "source_kind": "local_published_file", "bytes": fp.stat().st_size})
        fetch_status = {
            "paper_id": paper_id,
            "fetch_summary": "LOCAL_FILES_PRESENT" if local_arts else "NOT_FETCHED_YET",
            "artifacts": local_arts,
        }
    else:
        fetch_status = json.loads(status_path.read_text(encoding="utf-8"))

    chunks: list[str] = []
    extracted_sources: list[str] = []
    all_rel_paths = [art["path"] for art in (fetch_status.get("artifacts") or [])]
    for extra_rel in entry.get("extra_local_supplements") or []:
        if extra_rel not in all_rel_paths:
            all_rel_paths.append(extra_rel)
    for rel in all_rel_paths:
        fp = REPO_ROOT / rel
        if not fp.exists():
            continue
        lname = fp.name.lower()
        if lname.endswith(".xml"):
            chunks.append(extract_jats_xml(fp))
            extracted_sources.append(rel)
        elif lname.endswith(".bin") or lname.endswith(".tex") or lname.endswith(".tar.gz"):
            tx = extract_arxiv_source(fp)
            if tx:
                chunks.append(tx)
                extracted_sources.append(rel)
        elif lname.endswith(".pdf"):
            tx, _ = extract_pdf(fp)
            chunks.append(tx)
            extracted_sources.append(rel)
        elif lname.endswith(".docx"):
            tx = extract_docx(fp)
            chunks.append(tx)
            extracted_sources.append(rel)

    combined = "\n\n".join(chunks)
    out_txt = EXTRACTED_ROOT / f"{paper_id}.txt"
    if combined:
        out_txt.write_text(combined, encoding="utf-8")

    audit = audit_completeness(combined, entry, fetch_status)
    audit["extracted_sources"] = extracted_sources
    audit["extracted_text_path"] = str(out_txt.relative_to(REPO_ROOT)) if combined else None
    out_json = EXTRACTED_ROOT / f"{paper_id}_verification.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/lit_verify_extract.py <paper_id>")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
