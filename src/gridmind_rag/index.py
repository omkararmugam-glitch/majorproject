"""Build and load the knowledge index (deterministic, incremental).

``build_index`` writes to ``Settings.index_dir`` (``data/index_rag``; ``data/index_rag_poisoned`` when the red-team
documents are included):

* ``manifest.json``  per source file: sha256, doc id, chunk ids; chunk settings; embedder; counts; duplicates
* ``chunks.jsonl``   one chunk per line with its document metadata (provenance)
* ``vectors.npy``    float32, one row per chunk, same order as chunks.jsonl
* ``embed_cache.npz`` embeddings keyed by sha256(embedder name + chunk text)

Incremental: a file whose sha256 and chunk settings are unchanged keeps its chunks from the previous build without
being re-chunked, and every chunk whose text is unchanged takes its vector from the embedding cache. Files are
processed in sorted path order, so the same inputs always give byte-identical chunks.jsonl and vectors.npy.

Dedup: a chunk whose normalised body equals an earlier chunk's (in id order) is dropped and recorded under
``duplicates`` in the manifest.

BM25 statistics are rebuilt at load time from chunks.jsonl (cheap at this size), so they always match the chunks.
"""
from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.gridmind_rag.chunking import chunk_document
from src.gridmind_rag.config import Settings, load_settings
from src.gridmind_rag.corpus import load_corpus
from src.gridmind_rag.embeddings import get_embedder
from src.gridmind_rag.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    read_json,
    read_jsonl,
    sha256_text,
    write_jsonl,
)

log = logging.getLogger("gridmind_rag.index")
_BM25_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOPWORDS = ("a an the of to in on for and or is are be by with at as it this that from what which when how "
              "does do must should can may i we you me my our")
STOP = frozenset(_STOPWORDS.split())


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _BM25_TOKEN.findall(text.lower()) if t not in STOP]


def index_dir_for(settings: Settings, include_poisoned: bool) -> Path:
    return settings.index_dir.with_name(settings.index_dir.name + "_poisoned") if include_poisoned \
        else settings.index_dir


def _chunk_settings(s: Settings) -> dict:
    return {"min": s.chunk_min_tokens, "max": s.chunk_max_tokens, "overlap": s.chunk_overlap_tokens, "algo": 5}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def build_index(settings: Settings | None = None, include_poisoned: bool = False, force: bool = False) -> dict:
    s = settings or load_settings()
    out_dir = index_dir_for(s, include_poisoned)
    docs = load_corpus(s.knowledge_dir, s.poisoned_dir if include_poisoned else None)
    old_manifest = {} if force else (read_json(out_dir / "manifest.json", {}) or {})
    old_chunks = {c["chunk_id"]: c for c in read_jsonl(out_dir / "chunks.jsonl")} if old_manifest else {}
    same_settings = old_manifest.get("chunk_settings") == _chunk_settings(s)
    old_files = old_manifest.get("files", {}) if same_settings else {}

    chunks: list[dict] = []
    files: dict = {}
    reused = rebuilt = 0
    for d in sorted(docs, key=lambda x: x.source_path):
        prev = old_files.get(d.source_path)
        meta = d.meta()
        if (prev and prev["sha256"] == d.sha256 and prev.get("superseded_by") == d.superseded_by
                and all(cid in old_chunks for cid in prev["chunk_ids"])):
            doc_chunks = [old_chunks[cid] for cid in prev["chunk_ids"]]
            for c in doc_chunks:
                c["meta"] = meta
            reused += 1
        else:
            doc_chunks = []
            for c in chunk_document(d, s.chunk_min_tokens, s.chunk_max_tokens, s.chunk_overlap_tokens):
                c.meta = meta
                doc_chunks.append(c.to_dict())
            rebuilt += 1
        files[d.source_path] = {"sha256": d.sha256, "doc_id": d.id, "superseded_by": d.superseded_by,
                                "chunk_ids": [c["chunk_id"] for c in doc_chunks]}
        chunks.extend(doc_chunks)

    # dedup on normalised body, first occurrence (path order) wins
    seen: dict[str, str] = {}
    kept, duplicates = [], {}
    for c in chunks:
        h = sha256_text(_norm(c["body"]))
        if h in seen:
            duplicates[c["chunk_id"]] = seen[h]
            continue
        seen[h] = c["chunk_id"]
        kept.append(c)

    emb = get_embedder(s.embedder, s.embed_model, s.embed_query_prefix)
    cache_path = out_dir / "embed_cache.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as z:
            cache = dict(zip(z["keys"].tolist(), z["vecs"], strict=False))
    keys = [sha256_text(emb.name + "\n" + c["text"]) for c in kept]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        vecs = emb.passages([kept[i]["text"] for i in missing])
        for i, v in zip(missing, vecs, strict=False):
            cache[keys[i]] = v
    vectors = np.stack([cache[k] for k in keys]).astype(np.float32) if kept else np.zeros((0, emb.dim), np.float32)

    write_jsonl(out_dir / "chunks.jsonl", kept)
    buf = io.BytesIO()
    np.save(buf, vectors)
    atomic_write_bytes(out_dir / "vectors.npy", buf.getvalue())
    live = {k: cache[k] for k in keys}                                    # drop vectors of deleted chunks
    buf = io.BytesIO()
    np.savez(buf, keys=np.array(list(live.keys()), dtype=str),
             vecs=np.stack(list(live.values())) if live else np.zeros((0, emb.dim), np.float32))
    atomic_write_bytes(cache_path, buf.getvalue())
    removed = sorted(set(old_files) - set(files))
    manifest = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "include_poisoned": include_poisoned, "chunk_settings": _chunk_settings(s),
        "embedder": emb.name, "embedding_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "n_documents": len(docs), "n_chunks": len(kept), "files": files, "duplicates": duplicates,
        "build": {"files_reused": reused, "files_rechunked": rebuilt, "files_removed": removed,
                  "vectors_embedded": len(missing), "vectors_from_cache": len(kept) - len(missing)},
        "content_hash": sha256_text(json.dumps([c["chunk_id"] + c["text"] for c in kept])),
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    log.info("index built: %s docs, %s chunks (%s files reused, %s re-chunked, %s embedded)", len(docs), len(kept),
             reused, rebuilt, len(missing))
    return manifest


@dataclass
class KnowledgeIndex:
    chunks: list[dict]
    vectors: np.ndarray
    manifest: dict
    settings: Settings
    include_poisoned: bool = False

    def __post_init__(self):
        from rank_bm25 import BM25Okapi

        from src.gridmind_rag.vector_store import make_store
        self.by_id = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25Okapi([bm25_tokens(c["text"]) for c in self.chunks]) if self.chunks else None
        self.store = make_store(self.settings.vector_backend, self.vectors, [c["chunk_id"] for c in self.chunks],
                                self.settings.pgvector_dsn_env)
        self.embedder = get_embedder(self.settings.embedder, self.settings.embed_model,
                                     self.settings.embed_query_prefix)
        if self.embedder.name != self.manifest.get("embedder"):
            raise RuntimeError(f"index was built with {self.manifest.get('embedder')!r} but the configured embedder "
                               f"loads {self.embedder.name!r}; rebuild the index")

    def chunk(self, chunk_id: str) -> dict | None:
        i = self.by_id.get(chunk_id)
        return self.chunks[i] if i is not None else None


_LOADED: dict = {}


def load_index(settings: Settings | None = None, include_poisoned: bool = False,
               build_if_missing: bool = True) -> KnowledgeIndex:
    s = settings or load_settings()
    d = index_dir_for(s, include_poisoned)
    if not (d / "manifest.json").exists():
        if not build_if_missing:
            raise FileNotFoundError(f"no index at {d}; run: python -m src.gridmind_rag.cli build-index")
        build_index(s, include_poisoned)
    manifest = read_json(d / "manifest.json")
    key = (str(d), manifest.get("content_hash"), manifest.get("built_at"), s.vector_backend, s.embedder)
    if key not in _LOADED:
        _LOADED.clear()
        _LOADED[key] = KnowledgeIndex(read_jsonl(d / "chunks.jsonl"), np.load(d / "vectors.npy"), manifest, s,
                                      include_poisoned)
    return _LOADED[key]
