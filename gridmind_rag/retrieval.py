"""Hybrid retrieval: dense (local embeddings) + BM25, fused by reciprocal rank fusion, optional cross-encoder rerank.

Filters (``Filters``): collections, asset types, doc types, and versioning. By default only CURRENT documents are
searched; superseded revisions are included only when ``include_superseded`` is set, which the router does when the
query asks about history (``wants_history``). Poisoned red-team documents exist only in the separate poisoned index.

Every hit carries its scores and ranks from each retriever, the fused score and its provenance (document id, title,
version, effective date, superseded-by, source path), which the confidence score and the UI use.

RRF: ``rrf(c) = sum over retrievers r of 1 / (rrf_k + rank_r(c))`` with 1-based ranks, over the top
``candidate_k`` of each retriever. Rerank (flag ``rerank``): the cross-encoder scores the fused candidates and the
final order follows its sigmoid probability; if the model cannot be loaded, the fused order is kept and
``rerank_status`` says why.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from gridmind_rag.index import KnowledgeIndex, bm25_tokens

log = logging.getLogger("gridmind_rag.retrieval")

_HISTORY = re.compile(
    r"\b(previous|prior|earlier|older|old|original|former|superseded|history|historical|used to|"
    r"changed|change from|changes from|difference between|before (?:the )?(?:revision|update|20\d\d)|"
    r"revision 1|rev(?:ision)?\.? ?1|r1|in 20(?:1\d|2[0-3]))\b", re.I)

ASSET_KEYWORDS = {
    "solar": r"\b(solar|pv|photovoltaic|module|modules|string|strings|inverter|inverters|hx-250|riso|e-204|"
             r"thermograph\w*|hotspot|soiling|combiner)\b",
    "wind": r"\b(wind turbine|turbine blade|blade|blades|gearbox|nacelle|rotor|hub|climb\w*|v32|yaw|pitch)\b",
    "bess": r"\b(bess|battery|batteries|state of charge|soc|cell|cells|thermal runaway|off-gas|cv-500|rack|racks)\b",
    "transformer": r"\b(transformer|transformers|buchholz|dga|dissolved gas|oltc|tap changer|top-oil|acetylene)\b",
    "switchgear": r"\b(switchgear|sf6|circuit breaker|rmu|ring main|tk-12|partial discharge|tev)\b",
    "grid": r"\b(switching programme|switching program|frequency|voltage excursion|feeder|auto-reclose|reclose|"
            r"load shedding|point of connection|poc)\b",
    "thermal": r"\b(steam turbine|boiler|drum level|thermal unit|turning gear|hot start|cold start|warm start)\b",
}
_ASSET_RX = {k: re.compile(v, re.I) for k, v in ASSET_KEYWORDS.items()}
# assets whose documents are routinely needed together
ASSET_FAMILY = {"transformer": {"transformer", "switchgear", "grid"},
                "switchgear": {"transformer", "switchgear", "grid"},
                "grid": {"grid", "switchgear", "transformer"}}


def wants_history(query: str) -> bool:
    return bool(_HISTORY.search(query))


def infer_assets(query: str) -> list[str]:
    return [a for a, rx in _ASSET_RX.items() if rx.search(query)]


@dataclass
class Filters:
    asset_types: list[str] | None = None      # None = all; "general" documents are always included
    doc_types: list[str] | None = None
    include_superseded: bool = False
    collections: list[str] | None = None      # None = any; each index holds one collection, this is a guard

    def allows(self, meta: dict) -> bool:
        if self.collections and meta.get("collection", "procedures") not in self.collections:
            return False
        if not self.include_superseded and not meta.get("current", True):
            return False
        if self.asset_types and meta["asset_type"] != "general" and meta["asset_type"] not in self.asset_types:
            return False
        return not (self.doc_types and meta["doc_type"] not in self.doc_types)

    @staticmethod
    def for_assets(assets: list[str], include_superseded: bool = False) -> Filters:
        if len(assets) != 1:                         # zero or several assets: do not restrict
            return Filters(None, None, include_superseded)
        fam = sorted(ASSET_FAMILY.get(assets[0], {assets[0]}))
        return Filters(fam, None, include_superseded)


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    doc_type: str
    asset_type: str
    version: str
    effective_date: str
    current: bool
    superseded_by: str | None
    source_path: str
    poisoned: bool
    clauses: list = field(default_factory=list)
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    rank: int = 0
    collection: str = "procedures"
    page: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def provenance(self) -> dict:
        return {k: getattr(self, k) for k in ("chunk_id", "doc_id", "title", "version", "effective_date", "current",
                                              "superseded_by", "source_path", "doc_type", "asset_type", "collection",
                                              "page")}


@lru_cache(maxsize=2)
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device="cpu", local_files_only=True)


def retrieve(index: KnowledgeIndex, query: str, filters: Filters | None = None, k: int | None = None,
             rerank: bool | None = None) -> tuple[list[Hit], dict]:
    """Return (hits, info). ``info`` records candidate counts, filters and rerank status for the trace."""
    s = index.settings
    filters = filters or Filters()
    k = k or s.top_k
    rerank = s.rerank if rerank is None else rerank
    allowed = np.array([filters.allows(c["meta"]) for c in index.chunks], dtype=bool)
    info = {"filters": asdict(filters), "n_allowed": int(allowed.sum()), "rerank_status": "off"}
    if not allowed.any():
        return [], info

    dense = index.store.scores(index.embedder.query(query))
    dense_masked = np.where(allowed, dense, -np.inf)
    dense_order = [int(i) for i in np.argsort(-dense_masked, kind="stable") if allowed[i]][: s.candidate_k]

    bm = np.asarray(index.bm25.get_scores(bm25_tokens(query)), dtype=float)
    bm_order = [int(i) for i in np.argsort(-np.where(allowed, bm, -np.inf), kind="stable")
                if allowed[i] and bm[i] > 0][: s.candidate_k]

    fused: dict[int, float] = {}
    for order in (dense_order, bm_order):
        for r, i in enumerate(order, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (s.rrf_k + r)
    d_rank = {i: r for r, i in enumerate(dense_order, start=1)}
    b_rank = {i: r for r, i in enumerate(bm_order, start=1)}
    cand = sorted(fused, key=lambda i: (-fused[i], index.chunks[i]["chunk_id"]))
    info.update({"n_dense": len(dense_order), "n_bm25": len(bm_order), "n_fused": len(cand)})

    rr: dict[int, float] = {}
    if rerank and cand:
        try:
            ce = _cross_encoder(s.rerank_model)
            pool = cand[: s.candidate_k]
            logits = ce.predict([(query, index.chunks[i]["text"]) for i in pool], show_progress_bar=False)
            rr = {i: float(1 / (1 + np.exp(-float(x)))) for i, x in zip(pool, np.ravel(logits), strict=False)}
            cand = sorted(pool, key=lambda i: (-rr[i], index.chunks[i]["chunk_id"]))
            info["rerank_status"] = "ok"
        except Exception as exc:                                  # model missing offline, torch error...
            info["rerank_status"] = f"skipped: {type(exc).__name__}"
            log.warning("rerank skipped: %s", type(exc).__name__)

    hits = []
    for rank, i in enumerate(cand[:k], start=1):
        c = index.chunks[i]
        m = c["meta"]
        hits.append(Hit(chunk_id=c["chunk_id"], doc_id=c["doc_id"], title=m["title"], text=c["text"],
                        doc_type=m["doc_type"], asset_type=m["asset_type"], version=m["version"],
                        effective_date=m["effective_date"], current=m["current"], superseded_by=m["superseded_by"],
                        source_path=m["source_path"], poisoned=bool(m.get("poisoned")), clauses=c["clauses"],
                        dense_score=round(float(dense[i]), 4), dense_rank=d_rank.get(i),
                        bm25_score=round(float(bm[i]), 4) if i in b_rank else None, bm25_rank=b_rank.get(i),
                        rrf_score=round(fused[i], 6), rerank_score=round(rr[i], 4) if i in rr else None, rank=rank,
                        collection=m.get("collection", "procedures"), page=c.get("page")))
    return hits, info
