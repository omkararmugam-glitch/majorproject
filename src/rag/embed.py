"""Local embeddings (sentence-transformers, ``CFG.EMBED_MODEL``) and the exact numpy vector index.

* Embeddings are cached by ``chunk_hash`` + model in ``CFG.KB_EMBED_CACHE``: re-running after adding a
  document embeds only the new chunks.
* The index is a normalised float32 matrix (``CFG.KB_INDEX_NPY``, one row per chunk) plus the
  ordered chunk ids (``CFG.KB_INDEX_IDS``). At ~1.6k chunks x 384 dims it is ~2.5 MB, so cosine
  search is one exact mat-vec — no approximate index, no external store. Rebuilt from
  kb_chunks.parquet on every build, so it always mirrors the chunk table.
* ``CFG.KB_INDEX_META`` records model name, revision, dimension, library versions and counts.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(CFG.EMBED_MODEL, device="cpu")


def model_revision() -> str:
    """Hugging Face snapshot hash of the loaded embedding model (provenance for the index)."""
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(CFG.EMBED_MODEL, local_files_only=True)
        return path.replace("\\", "/").rstrip("/").split("/")[-1]
    except Exception:
        return "unknown"


def embed_passages(texts: list[str]) -> np.ndarray:
    return np.asarray(embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                      dtype=np.float32)


def embed_query(q: str) -> np.ndarray:
    return np.asarray(embedder().encode([CFG.EMBED_QUERY_PREFIX + q], normalize_embeddings=True,
                                        show_progress_bar=False)[0], dtype=np.float32)


def embeddings_for(chunks: pd.DataFrame) -> np.ndarray:
    """Vectors for every chunk row, from the cache where possible (cache updated on disk)."""
    from src.rag.chunk import embed_text
    cache = pd.read_parquet(CFG.KB_EMBED_CACHE) if CFG.KB_EMBED_CACHE.exists() else pd.DataFrame(
        columns=["chunk_hash", "model", "vector"])
    cache = cache.loc[cache["model"] == CFG.EMBED_MODEL]
    have = dict(zip(cache["chunk_hash"], cache["vector"]))
    missing = chunks.loc[~chunks["chunk_hash"].isin(have)]
    if len(missing):
        log.info("embedding %d new chunks (%d cached)", len(missing), len(chunks) - len(missing))
        vecs = embed_passages([embed_text(r) for r in missing.to_dict("records")])
        for h, v in zip(missing["chunk_hash"], vecs):
            have[h] = v
        pd.DataFrame({"chunk_hash": list(have), "model": CFG.EMBED_MODEL,
                      "vector": [np.asarray(v, np.float32) for v in have.values()]}).to_parquet(CFG.KB_EMBED_CACHE,
                                                                                               index=False)
    return np.vstack([np.asarray(have[h], np.float32) for h in chunks["chunk_hash"]])


class VectorIndex:
    """Exact cosine search over normalised embeddings (rows aligned with ``ids``)."""

    def __init__(self, matrix: np.ndarray, ids: list[str]):
        if matrix.shape[0] != len(ids):
            raise ValueError(f"index has {matrix.shape[0]} vectors but {len(ids)} ids")
        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self.ids = list(ids)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Top-k ``(chunk_id, cosine)``, ordered by score then chunk id (deterministic ties)."""
        scores = self.matrix @ np.asarray(query_vec, np.float32)
        k = min(k, len(self.ids))
        cand = np.argpartition(-scores, k - 1)[:k] if k < len(self.ids) else np.arange(len(self.ids))
        order = sorted(cand, key=lambda i: (-float(scores[i]), self.ids[i]))
        return [(self.ids[i], float(scores[i])) for i in order]

    @classmethod
    def load(cls) -> "VectorIndex":
        return cls(np.load(CFG.KB_INDEX_NPY), json.loads(CFG.KB_INDEX_IDS.read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def vector_index() -> VectorIndex:
    return VectorIndex.load()


def build_index(chunks: pd.DataFrame) -> dict:
    """Write the vector matrix + id list for every chunk. Returns the index metadata."""
    import sentence_transformers
    vecs = embeddings_for(chunks)
    norms = np.linalg.norm(vecs, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError(f"embeddings not normalised (norm range {norms.min():.4f}-{norms.max():.4f})")
    CFG.KB_INDEX_NPY.parent.mkdir(parents=True, exist_ok=True)
    np.save(CFG.KB_INDEX_NPY, vecs.astype(np.float32))
    CFG.KB_INDEX_IDS.write_text(json.dumps(chunks["chunk_id"].tolist()), encoding="utf-8")
    vector_index.cache_clear()
    meta = {"embed_model": CFG.EMBED_MODEL, "embed_model_revision": model_revision(), "dimension": int(vecs.shape[1]),
            "query_prefix": CFG.EMBED_QUERY_PREFIX, "normalized": True, "space": "cosine", "store": "numpy (exact)",
            "index_bytes": int(vecs.astype(np.float32).nbytes), "n_chunks": int(len(chunks)),
            "n_docs": int(chunks["doc_id"].nunique()), "sentence_transformers": sentence_transformers.__version__,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    CFG.KB_INDEX_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("index: %d chunks from %d docs, %.1f MB", meta["n_chunks"], meta["n_docs"], meta["index_bytes"] / 2**20)
    return meta
