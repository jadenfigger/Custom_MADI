"""Strictly open-access scientific paper fetcher for Custom_MADI literature grounding.

Usage:
    python scripts/lit_fetch.py <paper_id>

Rules:
- Uses ONLY official open-access APIs and endpoints (Europe PMC REST API, OpenAlex,
  eLife XML, official arXiv e-print/PDF, and direct open-access publisher PDFs).
- Immediately aborts any endpoint returning HTTP 401/403/429, HTML login/paywall,
  or anti-bot/CAPTCHA challenges. Never attempts workarounds or bypasses.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "docs" / "literature" / "catalog.json"
RAW_ROOT = REPO_ROOT / "docs" / "papers" / "raw_fetched"

USER_AGENT = "CustomMADI-LiteratureGrounding/1.0 (mailto:research@localhost; OpenAccessOnly)"

CHALLENGE_MARKERS = (
    b"cf-chl",
    b"cloudflare",
    b"turnstile",
    b"just a moment...",
    b"verify you are human",
    b"g-recaptcha",
    b"hcaptcha",
    b"access denied",
)


def http_get(url: str, timeout: int = 25) -> tuple[int, str, bytes, str | None]:
    """Perform a single clean HTTP GET. Never retries or bypasses challenges."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            ctype = resp.headers.get("Content-Type", "").lower()
            cenc = resp.headers.get("Content-Encoding", "").lower()
            data = resp.read()
            if cenc == "gzip":
                try:
                    data = gzip.decompress(data)
                except Exception:
                    pass
            low_head = data[:4096].lower()
            if b"<html" in low_head or "text/html" in ctype:
                for marker in CHALLENGE_MARKERS:
                    if marker in low_head:
                        return status, ctype, b"", f"ABORTED_GATE_OR_CHALLENGE:{marker.decode()}"
            return status, ctype, data, None
    except urllib.error.HTTPError as e:
        return e.code, "", b"", f"HTTP_{e.code}"
    except Exception as e:
        return 0, "", b"", f"ERR:{type(e).__name__}:{e}"


def _title_tokens(s: str) -> set[str]:
    stop = {"the", "and", "for", "with", "from", "using", "into", "that", "this", "via", "role"}
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) >= 4 and w not in stop}


def _record_matches_entry(rec: dict, entry: dict) -> bool:
    rec_doi = (rec.get("doi") or "").strip().lower()
    exp_doilist = [
        (entry.get("doi") or "").strip().lower(),
        (entry.get("biorxiv_doi") or "").strip().lower(),
    ]
    exp_doilist = [d for d in exp_doilist if d]
    if rec_doi and rec_doi in exp_doilist:
        return True
    exp_toks = _title_tokens(entry.get("title", ""))
    rec_toks = _title_tokens(rec.get("title", ""))
    if exp_toks and rec_toks and (len(exp_toks & rec_toks) / max(1, len(exp_toks))) >= 0.55:
        return True
    return False


def try_europe_pmc_xml(query: str, entry: dict, out_path: Path, expected_source: str) -> dict:
    search_url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        + urllib.parse.urlencode({"query": query, "format": "json", "resultType": "core", "pageSize": "8"})
    )
    st, _, body, err = http_get(search_url)
    if err or st != 200 or not body:
        return {"ok": False, "reason": err or f"search_status_{st}"}
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
    except Exception as e:
        return {"ok": False, "reason": f"json_decode:{e}"}

    results = payload.get("resultList", {}).get("result", [])
    for rec in results:
        if not _record_matches_entry(rec, entry):
            continue
        pmcid = rec.get("pmcid")
        rec_id = rec.get("id")
        rec_src = rec.get("source")
        # Published PMC fullTextXML
        if pmcid and expected_source == "published":
            xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
            xst, _, xbody, xerr = http_get(xml_url)
            if not xerr and xst == 200 and b"<body" in xbody and len(xbody) > 12000:
                out_path.write_bytes(xbody)
                return {
                    "ok": True,
                    "path": str(out_path.relative_to(REPO_ROOT)),
                    "source_kind": "published_pmc_jats_xml",
                    "pmcid": pmcid,
                    "matched_title": rec.get("title"),
                    "bytes": len(xbody),
                    "url": xml_url,
                }
        # Preprint PPR fullTextXML in EuropePMC (official bioRxiv/medRxiv JATS feed)
        if rec_src == "PPR" and rec_id and expected_source == "preprint":
            xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{rec_id}/fullTextXML"
            xst, _, xbody, xerr = http_get(xml_url)
            if not xerr and xst == 200 and b"<body" in xbody and len(xbody) > 12000:
                out_path.write_bytes(xbody)
                return {
                    "ok": True,
                    "path": str(out_path.relative_to(REPO_ROOT)),
                    "source_kind": "preprint_epmc_jats_xml",
                    "ppr_id": rec_id,
                    "matched_title": rec.get("title"),
                    "bytes": len(xbody),
                    "url": xml_url,
                }
    return {"ok": False, "reason": "no_matching_open_fullTextXML_in_europepmc"}


def try_ncbi_pmc_efetch(pmcid: str, entry: dict, out_path: Path) -> dict:
    clean_num = re.sub(r"^PMC", "", pmcid.strip(), flags=re.IGNORECASE)
    if not clean_num.isdigit():
        return {"ok": False, "reason": "invalid_pmcid"}
    xml_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={clean_num}"
    xst, _, xbody, xerr = http_get(xml_url, timeout=30)
    if not xerr and xst == 200 and b"<body" in xbody and len(xbody) > 12000:
        low_head = xbody[:20000].decode("utf-8", errors="replace").lower()
        doi_str = (entry.get("doi") or "").strip().lower()
        exp_toks = _title_tokens(entry.get("title", ""))
        head_toks = _title_tokens(low_head)
        overlap = (len(exp_toks & head_toks) / max(1, len(exp_toks))) if exp_toks else 0.0
        if (doi_str and doi_str in low_head) or overlap >= 0.55:
            out_path.write_bytes(xbody)
            return {
                "ok": True,
                "path": str(out_path.relative_to(REPO_ROOT)),
                "source_kind": "published_ncbi_pmc_jats_xml",
                "pmcid": f"PMC{clean_num}",
                "bytes": len(xbody),
                "url": xml_url,
            }
        return {"ok": False, "reason": f"identity_mismatch_overlap_{overlap:.2f}"}
    return {"ok": False, "reason": xerr or f"ncbi_pmc_no_body_len_{len(xbody)}"}


def try_elife_xml(doi: str, out_path: Path) -> dict:
    m = re.search(r"10\.7554/eLife\.(\d+)", doi, flags=re.IGNORECASE)
    if not m:
        return {"ok": False, "reason": "not_elife_doi"}
    art_id = m.group(1)
    for url in (
        f"https://elifesciences.org/articles/{art_id}.xml",
        f"https://raw.githubusercontent.com/elifesciences/elife-article-xml/master/articles/elife-{art_id}-v2.xml",
        f"https://raw.githubusercontent.com/elifesciences/elife-article-xml/master/articles/elife-{art_id}-v1.xml",
    ):
        st, _, body, err = http_get(url)
        if not err and st == 200 and b"<body" in body and len(body) > 15000:
            out_path.write_bytes(body)
            return {
                "ok": True,
                "path": str(out_path.relative_to(REPO_ROOT)),
                "source_kind": "published_elife_jats_xml",
                "bytes": len(body),
                "url": url,
            }
    return {"ok": False, "reason": "elife_xml_not_found"}


def try_openalex_oa_pdf(doi: str, out_path: Path) -> dict:
    oa_api = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi, safe='/')}"
    st, _, body, err = http_get(oa_api)
    if err or st != 200 or not body:
        return {"ok": False, "reason": err or f"openalex_status_{st}"}
    try:
        work = json.loads(body.decode("utf-8", errors="replace"))
    except Exception as e:
        return {"ok": False, "reason": f"openalex_json:{e}"}

    candidate_urls: list[tuple[str, str]] = []
    primary = work.get("primary_location") or {}
    if primary.get("is_oa") and primary.get("pdf_url"):
        candidate_urls.append((primary["pdf_url"], "published_publisher_oa_pdf"))

    for loc in work.get("locations") or []:
        if not loc.get("is_oa"):
            continue
        purl = loc.get("pdf_url")
        src = (loc.get("source") or {}).get("display_name", "").lower()
        version = (loc.get("version") or "").lower()
        if not purl:
            continue
        if "arxiv" in purl.lower() or "biorxiv" in purl.lower() or "submittedversion" in version:
            continue
        kind = "published_oa_pdf" if ("published" in version or "pmc" in src) else "repository_oa_pdf"
        candidate_urls.append((purl, kind))

    attempts = []
    seen = set()
    for url, kind in candidate_urls:
        if url in seen:
            continue
        seen.add(url)
        pst, pctype, pbody, perr = http_get(url, timeout=30)
        if not perr and pst == 200 and pbody.startswith(b"%PDF") and len(pbody) > 50000:
            out_path.write_bytes(pbody)
            return {
                "ok": True,
                "path": str(out_path.relative_to(REPO_ROOT)),
                "source_kind": kind,
                "bytes": len(pbody),
                "url": url,
            }
        attempts.append({"url": url, "status": pst, "ctype": pctype, "error": perr})
    return {"ok": False, "reason": "no_direct_published_oa_pdf", "attempts": attempts}


def try_arxiv(arxiv_id: str, out_dir: Path) -> list[dict]:
    fetched = []
    clean_id = arxiv_id.replace("arXiv:", "").strip()
    eprint_url = f"https://arxiv.org/e-print/{clean_id}"
    est, ectype, ebody, eerr = http_get(eprint_url, timeout=30)
    if not eerr and est == 200 and len(ebody) > 5000 and not ebody.startswith(b"%PDF"):
        epath = out_dir / f"arxiv_{clean_id.replace('/', '_')}_source.bin"
        epath.write_bytes(ebody)
        fetched.append(
            {
                "ok": True,
                "path": str(epath.relative_to(REPO_ROOT)),
                "source_kind": "arxiv_eprint_source",
                "bytes": len(ebody),
                "url": eprint_url,
                "content_type": ectype,
            }
        )
    pdf_url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    pst, _, pbody, perr = http_get(pdf_url, timeout=30)
    if not perr and pst == 200 and pbody.startswith(b"%PDF") and len(pbody) > 40000:
        ppath = out_dir / f"arxiv_{clean_id.replace('/', '_')}.pdf"
        ppath.write_bytes(pbody)
        fetched.append(
            {
                "ok": True,
                "path": str(ppath.relative_to(REPO_ROOT)),
                "source_kind": "arxiv_pdf",
                "bytes": len(pbody),
                "url": pdf_url,
            }
        )
    return fetched


def fetch_one(paper_id: str) -> int:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    matches = [p for p in catalog["papers"] if p["paper_id"] == paper_id]
    if not matches:
        print(json.dumps({"paper_id": paper_id, "error": "UNKNOWN_PAPER_ID"}))
        return 1
    entry = matches[0]
    out_dir = RAW_ROOT / paper_id
    out_dir.mkdir(parents=True, exist_ok=True)

    record: dict = {
        "paper_id": paper_id,
        "canonical_type": entry["canonical_type"],
        "doi": entry.get("doi"),
        "pmcid": entry.get("pmcid"),
        "arxiv_id": entry.get("arxiv_id"),
        "biorxiv_doi": entry.get("biorxiv_doi"),
        "artifacts": [],
        "logs": [],
    }

    # 1. Check pre-existing local files first
    local_existing = []
    for rel in entry.get("local_files") or []:
        fp = REPO_ROOT / rel
        if fp.exists() and fp.stat().st_size > 1000:
            local_existing.append(
                {
                    "ok": True,
                    "path": rel,
                    "source_kind": "local_published_file",
                    "bytes": fp.stat().st_size,
                }
            )
    if local_existing:
        record["artifacts"].extend(local_existing)
        record["fetch_summary"] = "LOCAL_FILES_PRESENT"
        (out_dir / "fetch_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps({"paper_id": paper_id, "summary": record["fetch_summary"], "count": len(record["artifacts"])}))
        return 0

    doi = entry.get("doi")
    pmcid = entry.get("pmcid")
    pmid = entry.get("pmid")
    arxiv_id = entry.get("arxiv_id")
    biorxiv_doi = entry.get("biorxiv_doi")

    # 2. Published journal OA channels (strictly DOI & title verified first!)
    title_q = entry.get("title", "")
    if entry["canonical_type"] == "published_journal":
        if pmcid:
            res = try_ncbi_pmc_efetch(pmcid, entry, out_dir / "published_pmc.xml")
            record["logs"].append({"step": "ncbi_pmc_efetch", "result": res})
            if res.get("ok"):
                record["artifacts"].append(res)
        if not record["artifacts"] and doi:
            res = try_europe_pmc_xml(f'DOI:"{doi}"', entry, out_dir / "published_pmc.xml", "published")
            record["logs"].append({"step": "epmc_by_doi", "result": res})
            if res.get("ok"):
                record["artifacts"].append(res)
        if not record["artifacts"] and title_q:
            res = try_europe_pmc_xml(f'TITLE:"{title_q}"', entry, out_dir / "published_pmc.xml", "published")
            record["logs"].append({"step": "epmc_by_title", "result": res})
            if res.get("ok"):
                record["artifacts"].append(res)
        if not record["artifacts"] and pmcid:
            res = try_ncbi_pmc_efetch(pmcid, entry, out_dir / "published_pmc.xml")
            record["logs"].append({"step": "ncbi_pmc_efetch", "result": res})
            if res.get("ok"):
                record["artifacts"].append(res)
        if not record["artifacts"] and doi and "10.7554/elife" in doi.lower():
            res = try_elife_xml(doi, out_dir / "published_elife.xml")
            record["logs"].append({"step": "elife_xml", "result": res})
            if res.get("ok"):
                record["artifacts"].append(res)
        if not record["artifacts"] and doi:
            res = try_openalex_oa_pdf(doi, out_dir / "published_oa.pdf")
            record["logs"].append({"step": "openalex_oa_pdf", "result": res})
            if res.get("ok"):
                record["artifacts"].append(res)

    # 3. Preprint channels (canonical preprint OR supplementary reference if published was gated)
    if biorxiv_doi:
        res = try_europe_pmc_xml(f'DOI:"{biorxiv_doi}"', entry, out_dir / "preprint_epmc.xml", "preprint")
        record["logs"].append({"step": "epmc_biorxiv_xml", "result": res})
        if res.get("ok"):
            record["artifacts"].append(res)
    if not record["artifacts"] and entry["canonical_type"] == "preprint" and title_q:
        res = try_europe_pmc_xml(f'TITLE:"{title_q}"', entry, out_dir / "preprint_epmc.xml", "preprint")
        record["logs"].append({"step": "epmc_preprint_title", "result": res})
        if res.get("ok"):
            record["artifacts"].append(res)

    if arxiv_id and (entry["canonical_type"] == "preprint" or not record["artifacts"]):
        ares = try_arxiv(arxiv_id, out_dir)
        record["logs"].append({"step": "arxiv", "count": len(ares)})
        record["artifacts"].extend(ares)

    if any(a["source_kind"].startswith("published_") or a["source_kind"] == "repository_oa_pdf" for a in record["artifacts"]):
        record["fetch_summary"] = "PUBLISHED_OA_RETRIEVED"
    elif entry["canonical_type"] == "preprint" and record["artifacts"]:
        record["fetch_summary"] = "CANONICAL_PREPRINT_RETRIEVED"
    elif record["artifacts"]:
        record["fetch_summary"] = "PREPRINT_ONLY_PUBLISHED_GATED"
    else:
        record["fetch_summary"] = "UNAVAILABLE_OR_GATED"

    (out_dir / "fetch_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"paper_id": paper_id, "summary": record["fetch_summary"], "count": len(record["artifacts"])}))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/lit_fetch.py <paper_id>")
        sys.exit(2)
    sys.exit(fetch_one(sys.argv[1]))
