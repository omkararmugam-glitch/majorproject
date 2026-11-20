"""Hybrid retrieval: dense (exact numpy cosine) + sparse (BM25), fused by Reciprocal Rank Fusion.

    RRF score(d) = sum over rankers i of 1 / (k + rank_i(d)),  k = CFG.RRF_K (60), ranks 1-based

Top ``CFG.RETRIEVE_K`` (20) from each ranker are fused; the fused top 20 go to the reranker.
RRF needs no score normalisation across incomparable scales (cosine vs BM25).

BM25 tokenisation keeps numbers and decimal values ("0.4", "1000") because much of the corpus
is quantitative. Ties are broken by chunk_id so every ranking is deterministic.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import CFG

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were "
                  "which with what why how does do when where who".split())


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk_id: str
    rank: int
    score: float
    ranks: dict = field(default_factory=dict)      # per-ranker rank (dense / bm25 / fused / rerank)
    scores: dict = field(default_factory=dict)


class HybridRetriever:
    """Loads kb_chunks.parquet once; dense queries use the numpy vector index, sparse an in-memory BM25."""

    def __init__(self, chunks: pd.DataFrame | None = None):
        from rank_bm25 import BM25Okapi
        from src.rag.chunk import embed_text
        self.chunks = (chunks if chunks is not None else pd.read_parquet(CFG.KB_CHUNKS_PARQUET)).reset_index(drop=True)
        self.by_id = self.chunks.set_index("chunk_id")
        self.ids = self.chunks["chunk_id"].tolist()
        self.bm25 = BM25Okapi([bm25_tokens(embed_text(r)) for r in self.chunks.to_dict("records")])

    # ---- single rankers -------------------------------------------------------------------
    def dense(self, query: str, k: int = CFG.RETRIEVE_K) -> list[Hit]:
        from src.rag.embed import embed_query, vector_index
        pairs = vector_index().search(embed_query(query), k)
        return [Hit(cid, i + 1, s, {"dense": i + 1}, {"dense": s}) for i, (cid, s) in enumerate(pairs)]

    def sparse(self, query: str, k: int = CFG.RETRIEVE_K) -> list[Hit]:
        s = self.bm25.get_scores(bm25_tokens(query))
        order = sorted(range(len(s)), key=lambda i: (-s[i], self.ids[i]))[:k]
        return [Hit(self.ids[i], r + 1, float(s[i]), {"bm25": r + 1}, {"bm25": float(s[i])})
                for r, i in enumerate(order) if s[i] > 0]

    # ---- fusion ------------------------------------------------------------------------------
    def hybrid(self, query: str, k: int = CFG.RETRIEVE_K) -> list[Hit]:
        lists = {"dense": self.dense(query, k), "bm25": self.sparse(query, k)}
        fused: dict[str, Hit] = {}
        for name, hits in lists.items():
            for h in hits:
                f = fused.setdefault(h.chunk_id, Hit(h.chunk_id, 0, 0.0))
                f.score += 1.0 / (CFG.RRF_K + h.rank)
                f.ranks[name] = h.rank
                f.scores[name] = h.scores[name]
        out = sorted(fused.values(), key=lambda h: (-h.score, h.chunk_id))[:k]
        for i, h in enumerate(out):
            h.rank = i + 1
            h.ranks["fused"] = i + 1
            h.scores["rrf"] = h.score
        return out

    def chunk(self, chunk_id: str) -> dict:
        return {"chunk_id": chunk_id, **self.by_id.loc[chunk_id].to_dict()}


@lru_cache(maxsize=1)
def default_retriever() -> HybridRetriever:
    return HybridRetriever()
