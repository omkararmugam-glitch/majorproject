"""Small deterministic text helpers shared by the graph, the mock LLM, the verifier and the evaluation."""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_NUM = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)*(?![\w])")
_CIT = re.compile(r"\[([^\[\]]+)\]")
# procedures: SOP-PTW-01#2 ; reference (page cited): T13-21 p.14#2
_CHUNK_ID = re.compile(r"^[A-Z][A-Z0-9\-]*(?: p\.\d+)?#\d+$")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|(?<=\])\s+(?=[A-Z0-9])|\n+")
_STOPWORDS = (
    "a an the of to in on for and or is are was were be been by with at as it its this that these those "
    "from what which when how does do did must should can could may might shall will would i we you me my "
    "our your there their they them he she his her if then than so not no yes any all each every per into "
    "about after before during up down out over under within without above below more most less least "
    "only also such other who whom whose where why"
)
STOP = frozenset(_STOPWORDS.split())


def content_tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in STOP and (len(t) > 2 or t.isdigit())]


def numbers(text: str) -> list[str]:
    """Numbers as written, normalised: thousands separators removed, unicode minus to '-', trailing '.0' kept."""
    out = []
    for m in _NUM.findall(text):
        n = m.replace("−", "-")
        if re.fullmatch(r"-?\d{1,3}(,\d{3})+", n):
            n = n.replace(",", "")
        out.append(n.rstrip(",."))
    return out


def number_set(text: str) -> set[str]:
    s = set()
    for n in numbers(text):
        s.add(n)
        try:
            f = float(n.replace(",", "."))
            s.add(f"{f:g}")
        except ValueError:
            pass
    return s


def citations_in(text: str) -> list[str]:
    ids = []
    for group in _CIT.findall(text):
        for part in re.split(r"[,;]\s*", group):
            p = part.strip()
            if _CHUNK_ID.match(p):
                ids.append(p)
    return ids


def doc_of(chunk_id: str) -> str:
    """Document id of a chunk id: ``SOP-PTW-01#2`` -> ``SOP-PTW-01``; ``T13-21 p.14#2`` -> ``T13-21``."""
    return chunk_id.split("#")[0].split(" p.")[0]


def strip_citations(text: str) -> str:
    return re.sub(r"\s*\[[^\[\]]*#\d+[^\[\]]*\]", "", text).strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text or "") if s and s.strip()]


def overlap(query: str, text: str) -> float:
    q = set(content_tokens(query))
    if not q:
        return 0.0
    t = set(content_tokens(text))
    return len(q & t) / len(q)


def escape_md(text: str) -> str:
    """Escape characters Streamlit markdown would interpret: $ (LaTeX), and a leading # or > is left alone."""
    return (text or "").replace("\\$", "$").replace("$", "\\$")
