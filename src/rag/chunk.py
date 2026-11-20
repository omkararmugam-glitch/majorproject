"""Chunking with metadata: 512 tokens, 64-token overlap, paragraph boundaries where possible,
never mid-sentence, section heading kept with its chunk.

Token counts use the EMBEDDING model's tokenizer (``CFG.EMBED_MODEL``), so a chunk never exceeds
what the embedder actually sees. The heading is counted inside the budget.

Each chunk: chunk_id, doc_id, title, publisher, year, tier, family, page_start, page_end,
section_heading, text, char_count (+ n_tokens, content_hash, chunk_hash).
Persisted to ``CFG.KB_CHUNKS_PARQUET``; unchanged documents keep their chunks (keyed by doc_id +
content hash), so adding documents does not reprocess existing ones.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Iterable

import pandas as pd

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

# sentence end: . ! ? followed by space + capital/digit/bracket; avoid common abbreviations and decimals
_ABBREV = r"(?<!\be\.g)(?<!\bi\.e)(?<!\bet al)(?<!\bFig)(?<!\bEq)(?<!\bNo)(?<!\bvs)(?<!\bapprox)(?<!\bRef)(?<!\bSec)"
_SENT_SPLIT = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9(\[“\"])")
# Bump when cleaning or chunking logic changes: cached chunks of unchanged documents are then rebuilt.
PIPELINE_VERSION = "3"          # 3: column-aware extraction
CHUNK_COLUMNS = ["chunk_id", "doc_id", "title", "publisher", "year", "tier", "family", "page_start", "page_end",
                 "section_heading", "text", "char_count", "n_tokens", "content_hash", "chunk_hash", "pipeline_version"]


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(CFG.EMBED_MODEL)


def n_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False))


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _split_long_sentence(s: str, budget: int) -> list[str]:
    """Last resort for a single sentence longer than the budget (tables, run-on lists): split on
    token windows. Recorded as ``forced_split`` by the caller."""
    ids = tokenizer().encode(s, add_special_tokens=False)
    return [tokenizer().decode(ids[i:i + budget]) for i in range(0, len(ids), budget)]


def chunk_document(doc, blocks: list[dict]) -> list[dict]:
    """Chunk one document's cleaned blocks (``clean_text.clean_document`` output)."""
    limit, overlap = CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP_TOKENS
    chunks: list[dict] = []
    cur: list[tuple[str, int, int]] = []           # (sentence, tokens, page)
    cur_tokens = 0
    heading, chunk_heading = "", ""

    def heading_cost(h: str) -> int:
        return n_tokens(h) + 1 if h else 0

    def emit(carry: bool) -> None:
        nonlocal cur, cur_tokens, chunk_heading
        if not cur:
            return
        body = " ".join(s for s, _, _ in cur)
        chunks.append({"section_heading": chunk_heading, "text": body,
                       "page_start": min(p for _, _, p in cur), "page_end": max(p for _, _, p in cur)})
        if carry:                                   # overlap: trailing whole sentences up to `overlap` tokens
            tail, t = [], 0
            for s, k, p in reversed(cur):
                if t + k > overlap:
                    break
                tail.insert(0, (s, k, p))
                t += k
            cur, cur_tokens = tail, t
        else:
            cur, cur_tokens = [], 0
        chunk_heading = heading

    for b in blocks:
        if b["kind"] == "heading":
            if cur_tokens >= CFG.CHUNK_MIN_TOKENS_BEFORE_HEADING:
                emit(carry=False)                   # a new section starts a new chunk (no cross-section overlap)
            heading = b["text"]
            if not cur:
                chunk_heading = heading
            continue
        sents = [(s, n_tokens(s), b["page"]) for s in sentences(b["text"])]
        para_tokens = sum(k for _, k, _ in sents)
        budget = limit - heading_cost(chunk_heading)
        if cur and cur_tokens + para_tokens > budget and para_tokens <= budget:
            emit(carry=True)                        # paragraph boundary preferred: whole paragraph moves on
        for s, k, p in sents:
            budget = limit - heading_cost(chunk_heading)
            if k > budget:                          # single over-long sentence: forced token split
                emit(carry=False)
                for piece in _split_long_sentence(s, budget):
                    cur, cur_tokens = [(piece, n_tokens(piece), p)], n_tokens(piece)
                    emit(carry=False)
                continue
            if cur_tokens + k > budget:
                emit(carry=True)
            cur.append((s, k, p))
            cur_tokens += k
    emit(carry=False)

    out = []
    for i, c in enumerate(chunks):
        text = c["text"]
        h = hashlib.sha1(f"{c['section_heading']}\n{text}".encode()).hexdigest()[:16]
        out.append({"chunk_id": f"{doc.doc_id}::{i:04d}", "doc_id": doc.doc_id, "title": doc.title,
                    "publisher": doc.publisher, "year": doc.year, "tier": doc.tier, "family": doc.family,
                    "page_start": int(c["page_start"]), "page_end": int(c["page_end"]),
                    "section_heading": c["section_heading"], "text": text, "char_count": len(text),
                    "n_tokens": n_tokens(text) + heading_cost(c["section_heading"]),
                    "content_hash": doc.content_hash, "chunk_hash": h, "pipeline_version": PIPELINE_VERSION})
    return out


def embed_text(row) -> str:
    """What is embedded / reranked: heading + text (the heading is part of the chunk's meaning)."""
    h = row["section_heading"] if isinstance(row, dict) else row.section_heading
    t = row["text"] if isinstance(row, dict) else row.text
    return f"{h}\n{t}" if h else t


def build_chunks(docs: Iterable, pages: pd.DataFrame) -> pd.DataFrame:
    """Chunks for all docs; documents whose content hash is unchanged keep their existing chunks."""
    from src.rag.clean_text import clean_document
    old = pd.read_parquet(CFG.KB_CHUNKS_PARQUET) if CFG.KB_CHUNKS_PARQUET.exists() else pd.DataFrame(
        columns=CHUNK_COLUMNS)
    frames, reused, rebuilt = [], 0, 0
    present = set(pages["doc_id"])
    for d in docs:
        if d.doc_id not in present:
            continue                                # rejected at extraction
        hit = old.loc[(old["doc_id"] == d.doc_id) & (old["content_hash"] == d.content_hash)
                      & (old.get("pipeline_version", pd.Series(dtype=str)) == PIPELINE_VERSION)]
        if len(hit):
            frames.append(hit[CHUNK_COLUMNS])
            reused += 1
            continue
        p = pages.loc[pages["doc_id"] == d.doc_id].sort_values("page")
        rows = chunk_document(d, clean_document(p["text"].tolist()))
        frames.append(pd.DataFrame(rows, columns=CHUNK_COLUMNS))
        rebuilt += 1
        log.info("chunked %s: %d chunks", d.doc_id, len(rows))
    out = pd.concat(frames, ignore_index=True) if frames else old.iloc[0:0]
    out.to_parquet(CFG.KB_CHUNKS_PARQUET, index=False)
    log.info("chunks: %d total (%d docs reused, %d rebuilt)", len(out), reused, rebuilt)
    return out
