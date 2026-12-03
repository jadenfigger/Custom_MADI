"""Word and character counts for an abstract written in the abstract_corrected.md layout.

Sections start with '## NAME'; body headings with '# Heading'. Superscript citation markers ^{...} are removed first.
Two word counts:
  standard     : whitespace-separated tokens, symbols such as '=' and '+' included (a hyphenated term or a numeric
                 range such as 0.35–0.61 is one word)
  conservative : additionally splits every token at hyphens and en/em dashes (hyphenated terms, numeric ranges)
  + slashes    : also splits at slashes (S(Δ49)/S(Δ19), mT/m, s/mm²); an upper bound
Synopsis counts include the four section labels. Body counts include the headings. Captions: characters with spaces.

    python analysis/cdmd_cohort/abstract/audit/count_words.py [path/to/abstract.md]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def sections(text):
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur and line.strip():
            out[cur].append(line.rstrip())
    return out


def strip(s):
    return re.sub(r"\^\{[^}]*\}", "", s.lstrip("# ").strip())


def words(s, conservative=False, slashes=False):
    toks = s.split()
    if conservative:
        toks = [t for tok in toks for t in re.split(r"[-–—/]" if slashes else r"[-–—]", tok) if t]
    return len(toks)


def main(path):
    S = sections(Path(path).read_text(encoding="utf-8"))
    title = strip(S["TITLE"][0])
    print(f"Title: {len(title)} characters (limit 125)")
    for name, limit in (("IMPACT", 40), ("SYNOPSIS", 100)):
        t = " ".join(strip(x) for x in S[name])
        print(f"{name.title()}: {words(t)} words (conservative {words(t, True)}; limit {limit})")
    body = S["BODY"]
    heads = [x for x in body if x.startswith("# ")]
    t = " ".join(strip(x) for x in body)
    print(f"Body: {words(t)} words incl. {len(heads)} headings (conservative {words(t, True)}; "
          f"+ slashes {words(t, True, True)}; limit 750)")
    for x in body:
        if x.startswith("# "):
            print(f"  {x[2:]}")
    for cap in S["CAPTIONS"]:
        print(f"Caption {cap[:9]!r}: {len(cap)} characters (limit 500)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("abstract_corrected.md"))
