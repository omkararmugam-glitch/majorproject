"""Local embeddings.

* ``sentence-transformers``: ``Settings.embed_model`` (default BAAI/bge-small-en-v1.5, 384 dims), loaded from the
  local Hugging Face cache only when ``embedder=auto`` (no network); ``embedder=sentence-transformers`` may download.
* ``hash``: a deterministic hashed bag of words and word bigrams (512 dims, signed, L2-normalised). No model, no
  network. Used by the test suite and as the fallback when the model is not available offline. It is a lexical
  embedding: retrieval quality with it is NOT representative of the dense model, and the index metadata records
  which embedder was used so results can be labelled.
"""
from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache

import numpy as np

log = logging.getLogger("gridmind_rag.embeddings")
HASH_DIM = 512
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _hash_vec(text: str) -> np.ndarray:
    words = _WORD.findall(text.lower())
    feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
    v = np.zeros(HASH_DIM, dtype=np.float32)
    for f in feats:
        h = hashlib.md5(f.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % HASH_DIM
        v[idx] += 1.0 if h[4] & 1 else -1.0
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class HashEmbedder:
    name = "hash-bow-512"
    dim = HASH_DIM

    def passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([_hash_vec(t) for t in texts]) if texts else np.zeros((0, HASH_DIM), np.float32)

    def query(self, q: str) -> np.ndarray:
        return _hash_vec(q)


class STEmbedder:
    def __init__(self, model_name: str, query_prefix: str, local_only: bool):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu", local_files_only=local_only)
        self.name = model_name
        getdim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(getdim())
        self.prefix = query_prefix

    def passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)

    def query(self, q: str) -> np.ndarray:
        return np.asarray(self.model.encode([self.prefix + q], normalize_embeddings=True,
                                            show_progress_bar=False)[0], dtype=np.float32)


@lru_cache(maxsize=4)
def get_embedder(kind: str, model_name: str, query_prefix: str):
    if kind == "hash":
        return HashEmbedder()
    try:
        return STEmbedder(model_name, query_prefix, local_only=(kind == "auto"))
    except Exception as exc:                       # model not cached / torch problem
        if kind == "sentence-transformers":
            raise
        log.warning("embedding model %s unavailable offline (%s); using the hash embedder", model_name,
                    type(exc).__name__)
        return HashEmbedder()
