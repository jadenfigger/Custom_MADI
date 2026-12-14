"""Deterministic compiler for the literature master files.

Builds, from docs/literature/distilled/*.md only (sorted by paper_id):
  docs/literature/master_distilled.md             Sections 1-9 of every record
  docs/literature/master_distilled_field_only.md  Sections 1-8 only, plus the Section 2
                                                  "Custom_MADI Equivalent" column removed, so
                                                  field-first / blind agents see no project framing

Usage:
    python -B scripts/lit_compile.py                     # verify, then write both masters
    python -B scripts/lit_compile.py --check             # dry run: exit 1 if disk != compiled output
    python -B scripts/lit_compile.py --out-dir <dir>     # write to another folder (test compile)
    python -B scripts/lit_compile.py --allow-legacy-warnings  # compile despite lit_verify hard errors

The only non-deterministic content is the `compiled_utc_date` header line, which --check ignores.
Records are never modified. Preprints get a [PREPRINT] tag in the corpus index and, when a legacy
record lacks its banner, a compiler-inserted banner in the compiled copy only.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lit_verify as lv  # noqa: E402  (sibling module; read-only audit)

MASTER = "master_distilled.md"
FIELD_ONLY = "master_distilled_field_only.md"
DATE_LINE_RE = re.compile(r"^compiled_utc_date: .*$", re.M)
BANNER = ("> **[PREPRINT — NOT PEER-REVIEWED: verify claims independently and check for a published "
          "journal version during periodic audits]**")


def split_row(row: str) -> list[str]:
    """Split a markdown table row on '|' outside `code` spans and $math$ spans (and not escaped)."""
    cells, buf, in_code, in_math, i = [], [], False, False, 0
    while i < len(row):
        ch = row[i]
        if ch == "\\" and i + 1 < len(row):
            buf.append(row[i:i + 2])
            i += 2
            continue
        if ch == "`" and not in_math:
            in_code = not in_code
        elif ch == "$" and not in_code:
            in_math = not in_math
        if ch == "|" and not in_code and not in_math:
            cells.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf))
    return cells[1:-1]


def _md_cell(s: object) -> str:
    return str(s if s is not None else "").replace("|", "&#124;").replace("\n", " ").strip()


def escape_table_pipes(text: str) -> str:
    """Render-safety only: inside markdown table cells, write '|' and '\\|' as '&#124;' so a pipe in
    $math$ or `code` cannot split the row (the old hand-built masters did the same)."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("|") and s.endswith("|") and len(s) > 1:
            cells = [c.replace("\\|", "&#124;").replace("|", "&#124;") for c in split_row(s)]
            line = "|" + "|".join(cells) + "|"
        out.append(line)
    return "\n".join(out)


def strip_custom_madi_column(section2: str, pid: str, notes: list[str]) -> str:
    """Drop the lexicon's 'Custom_MADI Equivalent ...' column from every row of the Section 2 table."""
    lines = section2.split("\n")
    out, col, ncols = [], None, None
    for line in lines:
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = split_row(s)
            if col is None:
                idx = [i for i, c in enumerate(cells) if "custom_madi" in c.lower()]
                if idx:
                    col, ncols = idx[0], len(cells)
                out.append(line)
                if col is not None:
                    out[-1] = "|" + "|".join(c for i, c in enumerate(cells) if i != col) + "|"
                continue
            if len(cells) != ncols:
                notes.append(f"{pid}: Section 2 row has {len(cells)} cells (header {ncols}); "
                             "dropped the last cell")
                drop = len(cells) - 1
            else:
                drop = col
            out.append("|" + "|".join(c for i, c in enumerate(cells) if i != drop) + "|")
        else:
            if col is not None and s == "":
                col = None  # table ended; a later table in Section 2 is checked afresh
            out.append(line)
    return "\n".join(out)


def compile_record(path: Path, pub: dict, field_only: bool, notes: list[str]) -> str:
    text = lv.read_text(path).strip("\n")
    pid = path.stem
    if pub["status"] == "preprint" and lv.PREPRINT_BANNER not in text[:2000]:
        text = re.sub(r"^(SCHEMA_VERSION:.*)$",
                      lambda m: m.group(1) + "\n" + BANNER + "  _(compiler-inserted: record not yet backfilled)_",
                      text, count=1, flags=re.M)
    text = escape_table_pipes(text)
    if not field_only:
        return text
    heads, _ = lv.split_sections(text)
    cut = next((off for n, _name, off in heads if n == 9), None)
    if cut is not None:
        text = text[:cut].rstrip("\n")
    heads, _ = lv.split_sections(text)
    starts = {n: off for n, _name, off in heads}
    if 2 in starts:
        end = min([off for n, off in starts.items() if off > starts[2]] + [len(text)])
        text = text[:starts[2]] + strip_custom_madi_column(text[starts[2]:end], pid, notes) + text[end:]
    heads, _ = lv.split_sections(text)
    if heads:
        s3 = next((off for n, _name, off in heads if n == 3), len(text))
        lines, withheld = [], 0
        for line in text[s3:].split("\n"):
            if re.search(r"custom_madi", line, re.I) and not line.startswith("## "):
                indent = re.match(r"^\s*", line).group(0)
                lines.append(f"{indent}- _[field-only: one line withheld because it references the host project; "
                             f"read docs/literature/distilled/{pid}.md]_")
                withheld += 1
            else:
                lines.append(line)
        if withheld:
            notes.append(f"{pid}: field-only withheld {withheld} line(s) in Sections 3-8 that name Custom_MADI")
        text = text[:s3] + "\n".join(lines)
    return text


def build(rep: lv.Report, date: str) -> tuple[str, str, list[str]]:
    d = rep.data
    notes: list[str] = []
    recs = d["records"]
    ids = sorted(recs)
    counts = d["publication_status_counts"]
    verify = lv.status_line(rep)

    def header(kind: str) -> str:
        scope = ("Sections 1-9 (paper content, guards AND Custom_MADI crosswalk)" if kind == MASTER else
                 "Sections 1-8 ONLY (Section 9 project crosswalk and the Section 2 project-equivalence column removed)")
        return "\n".join([
            f"# {'MASTER DISTILLED LITERATURE' if kind == MASTER else 'MASTER DISTILLED LITERATURE — FIELD ONLY'}",
            "",
            "<!-- GENERATED FILE: do not edit by hand. Edit docs/literature/distilled/<paper_id>.md and re-run",
            "     `python -B scripts/lit_compile.py`. -->",
            "```yaml",
            "compiler: scripts/lit_compile.py",
            f"compiled_utc_date: {date}",
            "source_dir: docs/literature/distilled/",
            f"scope: {scope}",
            f"paper_count: {len(ids)}",
            f"peer_reviewed_count: {counts.get('peer-reviewed', 0)}",
            f"preprint_count: {counts.get('preprint', 0)}",
            f"conference_count: {counts.get('conference', 0)}",
            f"thesis_or_other_count: {counts.get('thesis', 0)}",
            f"publication_status_declared_in_record: {d['publication_status_declared']}  "
            "# rest inferred by lit_verify (legacy v1.0)",
            f"lit_verify_status: \"{verify}\"",
            "```",
            "",
            "**Evidence tier:** this file is a search index. Decisive claims must be checked in the per-paper "
            "record and in `docs/papers/extracted/` (see `docs/agent_workflows/literature_pipeline.md`).",
            "",
        ])

    rows = ["## 0. [MASTER_CORPUS_INDEX]", "",
            "| paper_id | Year | Venue | Publication status | Source version distilled | Completeness tier |",
            "| --- | --- | --- | --- | --- | --- |"]
    for pid in ids:
        m, pub = recs[pid]["meta"], recs[pid]["publication"]
        status = "**[PREPRINT]**" if pub["status"] == "preprint" else pub["status"]
        if not pub["declared"]:
            status += " (inferred)"
        rows.append("| " + " | ".join(_md_cell(x) for x in (
            pid, m.get("year"), m.get("venue"), status, m.get("source_version_distilled"),
            m.get("completeness_tier"))) + " |")
    index = "\n".join(rows) + "\n"

    full, field = [], []
    for pid in ids:
        path = lv.REPO_ROOT / recs[pid]["file"]
        pub = recs[pid]["publication"]
        full.append(compile_record(path, pub, False, notes))
        field.append(compile_record(path, pub, True, notes))
    master = header(MASTER) + "\n" + index + "\n" + "\n\n".join(full) + "\n"
    field_only = header(FIELD_ONLY) + "\n" + index + "\n" + "\n\n".join(field) + "\n"
    return master, field_only, notes


def catalog_sync(rep: lv.Report) -> list[str]:
    c = rep.data["consistency"]
    problems = [f"distilled record missing from catalog.json: {p}" for p in c["distilled_not_in_catalog"]]
    return problems


def _strip_date(s: str) -> str:
    return DATE_LINE_RE.sub("compiled_utc_date: <ignored>", s.replace("\r\n", "\n"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="dry run: compare compiled output with disk")
    ap.add_argument("--out-dir", type=Path, default=lv.LIT_ROOT, help="where to write (default docs/literature)")
    ap.add_argument("--allow-legacy-warnings", action="store_true",
                    help="compile even if lit_verify reports hard errors")
    args = ap.parse_args(argv)

    rep = lv.run_audit()
    print(f"lit_verify: {lv.status_line(rep)}")
    if rep.errors and not args.allow_legacy_warnings:
        for e in rep.errors:
            print(f"  ERROR {e}")
        print("REFUSING to compile: fix the errors above or pass --allow-legacy-warnings.")
        return 1
    sync = catalog_sync(rep)
    for s in sync:
        print(f"  CATALOG {s}")

    date = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    master, field_only, notes = build(rep, date)
    for n in notes:
        print(f"  NOTE {n}")

    outputs = {MASTER: master, FIELD_ONLY: field_only}
    if args.check:
        stale = []
        for name, content in outputs.items():
            p = args.out_dir / name
            on_disk = p.read_text(encoding="utf-8") if p.exists() else ""
            same = _strip_date(on_disk) == _strip_date(content)
            print(f"  {'OK   ' if same else 'STALE'} {p.relative_to(lv.REPO_ROOT) if p.is_relative_to(lv.REPO_ROOT) else p}")
            if not same:
                stale.append(name)
        ok = not stale and not sync
        print("CHECK: " + ("PASS (masters match records; catalog synced)" if ok else
                           "FAIL (re-run scripts/lit_compile.py" + (" and fix catalog.json" if sync else "") + ")"))
        return 0 if ok else 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        p = args.out_dir / name
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        print(f"  wrote {p} ({content.count(chr(10))} lines)")
    return 1 if sync else 0


if __name__ == "__main__":
    sys.exit(main())
