"""Clause-aware chunking.

A document body is split into *units*: the preamble (title, synthetic notice, status line) and one unit per
numbered clause (``3.2 ...``). A section heading (``## 3. Survey conditions``) is attached to the first clause of
its section, so a clause is never separated from its heading's context and never split in the middle.

Units are packed greedily into chunks of ``chunk_min_tokens``..``chunk_max_tokens`` tokens, preferring to close a
chunk at a section boundary. Overlap: a chunk starts with the last unit of the previous chunk when that unit is no
longer than ``chunk_overlap_tokens`` x 1.5 (small overlap, whole clauses only). Each chunk records the clauses that
*start* in it (``clauses``) and those carried in as overlap (``overlap_clauses``).

Token counts are an approximation: words and punctuation marks (``\\w+|[^\\w\\s]``). The bge tokenizer gives
somewhat higher counts; the limits are design targets, not model limits (bge-small truncates at 512 tokens).

Chunk ids are ``<DOC-ID>#<n>`` with n from 1, deterministic for a given document text and chunk settings.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from src.gridmind_rag.corpus import Document

_TOKEN = re.compile(r"\w+|[^\w\s]")
_CLAUSE = re.compile(r"^(\d+\.\d+)\s+")
_HEADING = re.compile(r"^#{2,3}\s+(\d+)?\.?\s*(.*)$")


def n_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass
class Unit:
    clause: str            # "3.2" or "0" for the preamble
    section: str           # "3. Survey conditions"
    text: str

    @property
    def tokens(self) -> int:
        return n_tokens(self.text)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    seq: int
    text: str              # header line + units (what is embedded, indexed and shown)
    body: str              # units only (used for dedup)
    clauses: list = field(default_factory=list)
    overlap_clauses: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    tokens: int = 0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def split_units(body: str) -> list[Unit]:
    units: list[Unit] = []
    pre: list[str] = []
    section = ""
    pending_heading = ""
    cur: list[str] | None = None
    cur_clause = ""

    def flush():
        nonlocal cur
        if cur is not None:
            units.append(Unit(cur_clause, section, "\n".join(cur).strip()))
        cur = None

    for line in body.split("\n"):
        s = line.rstrip()
        h = _HEADING.match(s)
        if h and s.startswith("##"):
            flush()
            num, title = h.group(1), h.group(2).strip()
            section = f"{num}. {title}" if num else title
            pending_heading = s.lstrip("#").strip()
            continue
        c = _CLAUSE.match(s)
        if c:
            flush()
            cur_clause = c.group(1)
            cur = ([pending_heading] if pending_heading else []) + [s]
            pending_heading = ""
            continue
        if cur is not None:
            if s:
                cur.append(s)
        elif s:
            pre.append(s.lstrip("# ").strip() if s.startswith("# ") else s)
    flush()
    if pre:
        units.insert(0, Unit("0", "preamble", "\n".join(pre)))
    return units


def chunk_document(doc: Document, min_tokens: int = 200, max_tokens: int = 400,
                   overlap_tokens: int = 40) -> list[Chunk]:
    units = split_units(doc.body)
    header = f"[{doc.id}] {doc.title} (version {doc.version}, effective {doc.effective_date})"
    if doc.superseded_by:
        header += f" SUPERSEDED by {doc.superseded_by}"
    # the header line and a possible overlap unit are part of every chunk: pack the units within what remains
    max_tokens = max(min_tokens + 20, max_tokens - n_tokens(header) - int(overlap_tokens * 1.5))
    min_tokens = min(min_tokens, max_tokens - 20)
    groups: list[list[Unit]] = []
    cur: list[Unit] = []
    cur_tok = 0
    total = sum(u.tokens for u in units)
    n_target = max(1, -(-total // max_tokens))                # ceil: fewest chunks that respect the maximum
    target = total / n_target                                 # balanced size, so no tiny tail chunk
    for u in units:
        balanced = cur_tok >= target and len(groups) < n_target - 1
        if cur and (balanced or cur_tok + u.tokens > max_tokens):   # the maximum is hard; the minimum a target
            groups.append(cur)
            cur, cur_tok = [], 0
        cur.append(u)
        cur_tok += u.tokens
    if cur:
        if groups and cur_tok < min_tokens and sum(x.tokens for x in groups[-1]) + cur_tok <= max_tokens:
            groups[-1].extend(cur)
        else:
            groups.append(cur)

    chunks: list[Chunk] = []
    prev_last: Unit | None = None
    for n, g in enumerate(groups, start=1):
        overlap = [prev_last] if prev_last is not None and prev_last.tokens <= overlap_tokens * 1.5 else []
        body_units = overlap + g
        sections = list(dict.fromkeys(u.section for u in g))
        body = "\n".join(u.text for u in body_units)
        text = header + "\n" + body
        chunks.append(Chunk(chunk_id=f"{doc.id}#{n}", doc_id=doc.id, seq=n, text=text, body=body,
                            clauses=[u.clause for u in g], overlap_clauses=[u.clause for u in overlap],
                            sections=sections, tokens=n_tokens(text)))
        prev_last = g[-1]
    return chunks


def clause_text(doc: Document, clause: str) -> str:
    for u in split_units(doc.body):
        if u.clause == clause:
            return u.text
    raise KeyError(f"{doc.id} has no clause {clause}")
