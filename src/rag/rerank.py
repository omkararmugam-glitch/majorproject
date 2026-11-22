"""Cross-encoder reranking (local, ``CFG.RERANK_MODEL``).

The fused top-20 candidates are scored jointly with the query in ONE ``predict`` call (all pairs
batched); the top ``CFG.RERANK_KEEP`` (5) are kept. The scores are RETAINED on every hit — raw logit
and sigmoid probability — because they are a confidence signal in Phase 5 (retrieval relevance),
not just an ordering device. Logit scales differ between reranker models, so a confidence threshold
must be set for the model in use.
"""
from __future__ import annotations

import math
from functools import lru_cache

from src.config import CFG
from src.rag.retrieve import Hit, HybridRetriever


@lru_cache(maxsize=4)
def cross_encoder(model: str | None = None):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model or CFG.RERANK_MODEL, device="cpu", max_length=512)


def rerank(query: str, hits: list[Hit], retriever: HybridRetriever, keep: int | None = CFG.RERANK_KEEP,
           model: str | None = None) -> list[Hit]:
    """Rerank ``hits`` in place of their fused order. ``keep=None`` returns all of them (for evaluation)."""
    import torch
    from src.rag.chunk import embed_text
    if not hits:
        return []
    pairs = [(query, embed_text(retriever.chunk(h.chunk_id))) for h in hits]
    # activation_fn=None would mean "model default" (sigmoid); Identity returns the raw logits
    logits = cross_encoder(model).predict(pairs, batch_size=CFG.RERANK_BATCH, show_progress_bar=False,
                                          activation_fn=torch.nn.Identity())
    scored = sorted(zip(hits, [float(x) for x in logits]), key=lambda x: (-x[1], x[0].chunk_id))
    out = []
    for i, (h, z) in enumerate(scored if keep is None else scored[:keep]):
        h.ranks["rerank"] = i + 1
        h.scores["rerank_logit"] = z
        h.scores["rerank_prob"] = 1.0 / (1.0 + math.exp(-z))
        h.rank, h.score = i + 1, h.scores["rerank_prob"]
        out.append(h)
    return out


MODES = ("hybrid_rerank", "hybrid", "dense_rerank")


def search(query: str, retriever: HybridRetriever | None = None, mode: str = "hybrid_rerank") -> list[dict]:
    """Full pipeline: hybrid top-20 -> rerank -> top-5 chunk records with all scores attached.

    Ablation modes: ``hybrid`` (no reranker: fused top-5, NO rerank_prob) and ``dense_rerank`` (no BM25 fusion)."""
    from src.rag.retrieve import default_retriever
    if mode not in MODES:
        raise ValueError(f"unknown retrieval mode {mode!r} (allowed: {MODES})")
    r = retriever or default_retriever()
    if mode == "hybrid":
        hits = r.hybrid(query)[:CFG.RERANK_KEEP]
    else:
        hits = rerank(query, r.dense(query) if mode == "dense_rerank" else r.hybrid(query), r)
    return [{**r.chunk(h.chunk_id), "rank": h.rank, "ranks": h.ranks, "scores": h.scores} for h in hits]
