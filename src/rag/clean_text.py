"""Text cleaning for extracted PDF pages.

Removes: repeated headers/footers (top/bottom lines recurring on at least
``CFG.KB_HEADER_FOOTER_SHARE`` of pages — counted separately over odd and even pages, because
running headers often alternate — compared with digits masked so "Page 7" ~ "Page 8"), bare page
numbers, table-of-contents lines (dot leaders), bibliography sections, and hyphenation at line
breaks. Normalises whitespace.

Keeps: section headings (retrieval signal and citation context), and every number, unit and
table cell — much of the value is quantitative ("efficiency falls 0.3–0.5 %/°C").

Output: an ordered list of blocks ``{"page", "kind": "heading"|"para", "text"}`` per document.
"""
from __future__ import annotations

import re
from collections import Counter

from src.config import CFG

_PAGE_NUM = re.compile(r"^\s*(page\s*)?[-–]?\s*\d{1,4}\s*[-–]?(\s*(of|/)\s*\d{1,4})?\s*$", re.I)
_ROMAN = re.compile(r"^\s*[ivxlcdm]{1,6}\s*$", re.I)
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(\.\d{1,2}){0,3}|[A-Z]\.\d{0,2}|(chapter|section|annex|appendix)\s+\w+)"
                               r"[.)]?\s+[A-Z][^.!?]{2,90}$", re.I)
_SENT_END = re.compile(r"[.!?:;)\]\"”]\s*$")
_TOC_LINE = re.compile(r"(\.\s?){4,}\s*\d{1,4}\s*$|\s\d{1,4}\s*$(?<=\.{3}\s\d)")
_BIBLIO = re.compile(r"^\s*(\d{1,2}(\.\d)*\.?\s+)?(references|bibliography|literature cited|works cited)\s*$", re.I)
_RESUME_AFTER_BIBLIO = re.compile(r"^\s*(\d{1,2}(\.\d{1,2})*\.?\s+\S|(appendix|annex|chapter)\b)", re.I)
_TRAILING_FUNCTION_WORD = re.compile(r"\b(of|and|the|by|in|for|to|with|a|an|or|as|at|from|on)$", re.I)


def _mask(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def boilerplate_lines(pages: list[str], edge: int = 3) -> set[str]:
    """Masked lines that recur at the top or bottom of many pages (running headers/footers)."""
    n = len(pages)
    if n < CFG.KB_HEADER_FOOTER_MIN_PAGES:
        return set()
    out: set[str] = set()
    for subset in (pages, pages[0::2], pages[1::2]):          # all pages, odd pages, even pages
        counts: Counter = Counter()
        for p in subset:
            lines = [ln for ln in p.splitlines() if ln.strip()]
            for ln in set(lines[:edge] + lines[-edge:]):
                counts[_mask(ln)] += 1
        out |= {m for m, c in counts.items() if c >= CFG.KB_HEADER_FOOTER_SHARE * len(subset) and len(m) > 1}
    return out


def is_heading(line: str) -> bool:
    s = line.strip()
    if not (3 <= len(s) <= 100) or _SENT_END.search(s) and not _NUMBERED_HEADING.match(s):
        return False
    if s.endswith(",") or _TRAILING_FUNCTION_WORD.search(s):    # a fragment of running text, not a title
        return False
    if _NUMBERED_HEADING.match(s):
        return True
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*", s)
    if not (1 <= len(words) <= 12) or sum(c.isdigit() for c in s) > 3:
        return False
    if s.isupper() and len(words) >= 1 and len(s) >= 4:
        return True
    small = {"a", "an", "and", "of", "the", "in", "on", "for", "to", "with", "vs", "by", "at", "from", "or"}
    caps = [w for w in words if w.lower() not in small]
    return len(words) >= 2 and bool(caps) and all(w[0].isupper() for w in caps)


def clean_document(pages: list[str]) -> list[dict]:
    """Clean every page of one document into ordered heading/paragraph blocks."""
    boiler = boilerplate_lines(pages)
    blocks: list[dict] = []
    in_biblio = False
    for pno, raw in enumerate(pages, start=1):
        lines = []
        for ln in raw.splitlines():
            if not ln.strip():
                lines.append("")
                continue
            if _mask(ln) in boiler or _PAGE_NUM.match(ln) or _ROMAN.match(ln) or _TOC_LINE.search(ln):
                continue
            if _BIBLIO.match(ln):
                in_biblio = True                                  # skip the reference list ...
                continue
            if in_biblio:
                if _RESUME_AFTER_BIBLIO.match(ln) and is_heading(ln):
                    in_biblio = False                             # ... until the next numbered section/annex
                else:
                    continue
            lines.append(re.sub(r"[ \t ]+", " ", ln).strip())
        para: list[str] = []
        lens = [len(x) for x in lines if x]
        typical = sorted(lens)[len(lens) // 2] if lens else 80

        def flush():
            if para:
                text = re.sub(r"\s+", " ", " ".join(para)).strip()   # numbers/ranges ("0.3- 0.5") untouched
                if text:
                    blocks.append({"page": pno, "kind": "para", "text": text})
                para.clear()

        for ln in lines:
            if not ln:
                flush()
                continue
            if is_heading(ln) and (not para or _SENT_END.search(para[-1]) or len(para[-1]) < 0.6 * typical):
                flush()
                blocks.append({"page": pno, "kind": "heading", "text": ln})
                continue
            if para and para[-1].endswith("-") and ln[:1].islower():
                para[-1] = para[-1][:-1] + ln                         # join hyphenated word directly
                continue
            para.append(ln)
            if _SENT_END.search(ln) and len(ln) < 0.6 * typical:      # short line ending a sentence: paragraph end
                flush()
        flush()
    return blocks
