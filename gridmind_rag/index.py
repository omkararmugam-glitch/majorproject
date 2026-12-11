"""Build and load the knowledge index (deterministic, incremental).

``build_index`` writes to ``Settings.index_dir`` (``data/index_rag``; ``data/index_rag_poisoned`` when the red-team
documents are included):

* ``manifest.json``  per source file: sha256, doc id, chunk ids; chunk settings; embedder; counts; duplicates
* ``chunks.jsonl``   one chunk per line with its document metadata (provenance)
* ``duplicates.jsonl`` chunks dropped by dedup (kept so an unchanged file is reused, not re-chunked)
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
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from gridmind_rag.chunking import chunk_document
from gridmind_rag.config import Settings, load_settings
from gridmind_rag.corpus import load_corpus
from gridmind_rag.embeddings import get_embedder
from gridmind_rag.io_utils import (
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
EMBED_BATCH = 64


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _BM25_TOKEN.findall(text.lower()) if t not in STOP]


COLLECTIONS = ("procedures", "reference")


def index_dir_for(settings: Settings, include_poisoned: bool = False, collection: str = "procedures") -> Path:
    if collection not in COLLECTIONS:
        raise ValueError(f"collection must be one of {COLLECTIONS}")
    if collection == "reference":                      # the red-team documents belong to procedures only
        if settings.reference_source == "kb":
            from gridmind_rag.kb import index_dir as kb_index_dir
            return kb_index_dir()
        return settings.index_dir.with_name(settings.index_dir.name + "_reference")
    return settings.index_dir.with_name(settings.index_dir.name + "_poisoned") if include_poisoned \
        else settings.index_dir


def _chunk_settings(s: Settings, collection: str = "procedures") -> dict:
    if collection == "reference":
        from gridmind_rag.reference import CHUNK_ALGO, MIN_CHUNK_TOKENS
        from src.rag.extract import EXTRACTOR_VERSION
        return {"max": s.chunk_max_tokens, "min_chunk": MIN_CHUNK_TOKENS, "algo": CHUNK_ALGO,
                "extractor": EXTRACTOR_VERSION}
    return {"min": s.chunk_min_tokens, "max": s.chunk_max_tokens, "overlap": s.chunk_overlap_tokens, "algo": 5}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _fmt_s(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 60}m{sec % 60:02d}s" if sec >= 60 else f"{sec}s"


class Progress:
    """Progress with elapsed time and ETA, reported through ``report(line)`` (default: the module logger)."""

    def __init__(self, report=None):
        self.report = report or log.info
        self.t0 = time.perf_counter()

    def step(self, stage: str, done: int, total: int, note: str = "", t_stage: float | None = None) -> None:
        el = time.perf_counter() - (t_stage if t_stage is not None else self.t0)
        eta = (el / done * (total - done)) if done else 0.0
        pct = 100 * done / total if total else 100.0
        self.report(f"{stage} {done}/{total} ({pct:.0f}%) elapsed {_fmt_s(el)} ETA {_fmt_s(eta)}"
                    + (f" - {note}" if note else ""))


@dataclass
class _Source:
    source_path: str
    sha256: str
    doc_id: str
    superseded_by: str | None
    meta: dict
    make_chunks: object                                   # () -> list[dict]; called only when the file changed


def _procedure_sources(s: Settings, include_poisoned: bool) -> tuple[list[_Source], dict]:
    docs = load_corpus(s.knowledge_dir, s.poisoned_dir if include_poisoned else None)
    out = []
    for d in docs:
        meta = {**d.meta(), "collection": "procedures"}

        def make(d=d, meta=meta):
            chunks = []
            for c in chunk_document(d, s.chunk_min_tokens, s.chunk_max_tokens, s.chunk_overlap_tokens):
                c.meta = meta
                chunks.append(c.to_dict())
            return chunks
        out.append(_Source(d.source_path, d.sha256, d.id, d.superseded_by, meta, make))
    return out, {"n_documents": len(docs)}


def _reference_sources(s: Settings, out_dir: Path) -> tuple[list[_Source], dict]:
    if s.reference_source == "kb":
        from gridmind_rag.kb.sources import kb_sources
        return kb_sources(s, out_dir)
    from gridmind_rag.reference import PageCache, chunk_pages, discover
    from src.rag.extract import ScannedDocumentError
    refs, problems = discover(s)
    cache = PageCache(out_dir / "pages.parquet")
    extra = {"n_documents": len(refs), "problems": problems, "rejected": [], "page_origin": {}, "_cache": cache}
    cache.prune({r.stem for r in refs})
    out = []
    for r in refs:
        def make(r=r):
            try:
                pages, origin = cache.pages(r)
            except ScannedDocumentError as exc:
                extra["rejected"].append({"doc_id": r.doc_id, "file": r.path.name, "reason": str(exc)})
                log.error("REJECTED %s", exc)
                return []
            extra["page_origin"][r.doc_id] = origin
            return chunk_pages(r, pages, s.chunk_max_tokens)
        out.append(_Source(r.source_path, r.sha256, r.doc_id, None, r.meta, make))
    return out, extra


def build_index(settings: Settings | None = None, include_poisoned: bool = False, force: bool = False,
                collection: str = "procedures", progress: Progress | None = None) -> dict:
    """Build or incrementally update one collection's index (see the module docstring)."""
    s = settings or load_settings()
    prog = progress or Progress()
    out_dir = index_dir_for(s, include_poisoned, collection)
    if collection == "reference":
        sources, extra = _reference_sources(s, out_dir)
    else:
        sources, extra = _procedure_sources(s, include_poisoned)
    cache_pages = extra.pop("_cache", None)
    old_manifest = {} if force else (read_json(out_dir / "manifest.json", {}) or {})
    old_chunks = {c["chunk_id"]: c for c in read_jsonl(out_dir / "chunks.jsonl")} if old_manifest else {}
    if old_manifest:                                    # chunks dropped as duplicates last time are kept aside
        old_chunks.update({c["chunk_id"]: c for c in read_jsonl(out_dir / "duplicates.jsonl")})
    same_settings = old_manifest.get("chunk_settings") == _chunk_settings(s, collection)
    old_files = old_manifest.get("files", {}) if same_settings else {}

    chunks: list[dict] = []
    files: dict = {}
    reused = rebuilt = 0
    t_files = time.perf_counter()
    ordered = sorted(sources, key=lambda x: x.source_path)
    for n, src in enumerate(ordered, start=1):
        prev = old_files.get(src.source_path)
        if (prev and prev["sha256"] == src.sha256 and prev.get("superseded_by") == src.superseded_by
                and all(cid in old_chunks for cid in prev["chunk_ids"])):
            doc_chunks = [old_chunks[cid] for cid in prev["chunk_ids"]]
            for c in doc_chunks:
                c["meta"] = src.meta
            reused += 1
            note = f"{src.doc_id}: unchanged, skipped"
        else:
            doc_chunks = src.make_chunks()
            rebuilt += 1
            origin = extra.get("page_origin", {}).get(src.doc_id)
            note = f"{src.doc_id}: {len(doc_chunks)} chunks" + (f" (pages from {origin})" if origin else "")
        if collection == "reference" or n == len(ordered) or rebuilt:
            prog.step("files", n, len(ordered), note, t_files)
        files[src.source_path] = {"sha256": src.sha256, "doc_id": src.doc_id, "superseded_by": src.superseded_by,
                                  "chunk_ids": [c["chunk_id"] for c in doc_chunks]}
        chunks.extend(doc_chunks)
    if cache_pages is not None:
        cache_pages.save()

    # dedup on normalised body, first occurrence (path order) wins
    seen: dict[str, str] = {}
    kept, duplicates, dropped = [], {}, []
    for c in chunks:
        h = sha256_text(_norm(c["body"]))
        if h in seen:
            duplicates[c["chunk_id"]] = seen[h]
            dropped.append(c)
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
        t_emb = time.perf_counter()
        batch = EMBED_BATCH
        for b0 in range(0, len(missing), batch):
            part = missing[b0:b0 + batch]
            vecs = emb.passages([kept[i]["text"] for i in part])
            for i, v in zip(part, vecs, strict=False):
                cache[keys[i]] = v
            prog.step("embedding", min(b0 + batch, len(missing)), len(missing), emb.name, t_emb)
    vectors = np.stack([cache[k] for k in keys]).astype(np.float32) if kept else np.zeros((0, emb.dim), np.float32)

    write_jsonl(out_dir / "chunks.jsonl", kept)
    write_jsonl(out_dir / "duplicates.jsonl", dropped)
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
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"), "collection": collection,
        "synthetic": collection == "procedures",
        "include_poisoned": include_poisoned and collection == "procedures",
        "chunk_settings": _chunk_settings(s, collection),
        "embedder": emb.name, "embedding_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "n_documents": extra["n_documents"], "n_chunks": len(kept), "files": files, "duplicates": duplicates,
        "build": {"files_reused": reused, "files_rechunked": rebuilt, "files_removed": removed,
                  "vectors_embedded": len(missing), "vectors_from_cache": len(kept) - len(missing),
                  "seconds": round(time.perf_counter() - prog.t0, 1)},
        "content_hash": sha256_text(json.dumps([c["chunk_id"] + c["text"] for c in kept])),
    }
    if collection == "reference":
        manifest["problems"] = extra["problems"]
        manifest["rejected"] = extra["rejected"]
        manifest["page_origin"] = extra["page_origin"]
    atomic_write_json(out_dir / "manifest.json", manifest)
    log.info("%s index built: %s docs, %s chunks (%s files reused, %s re-chunked, %s embedded)", collection,
             extra["n_documents"], len(kept), reused, rebuilt, len(missing))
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

        from gridmind_rag.vector_store import make_store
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
               build_if_missing: bool = True, collection: str = "procedures") -> KnowledgeIndex:
    s = settings or load_settings()
    d = index_dir_for(s, include_poisoned, collection)
    if not (d / "manifest.json").exists():
        if not build_if_missing:
            hint = " --collection reference" if collection == "reference" else ""
            raise FileNotFoundError(f"no index at {d}; run: python -m gridmind_rag.cli build-index{hint}")
        build_index(s, include_poisoned, collection=collection)
    manifest = read_json(d / "manifest.json")
    key = (manifest.get("content_hash"), manifest.get("built_at"), s.vector_backend, s.embedder)
    slot = _LOADED.get(str(d))                          # one loaded index per folder (both collections can be live)
    if slot is None or slot[0] != key:
        _LOADED[str(d)] = (key, KnowledgeIndex(read_jsonl(d / "chunks.jsonl"), np.load(d / "vectors.npy"), manifest,
                                               s, include_poisoned))
    return _LOADED[str(d)][1]


def index_exists(settings: Settings, collection: str = "procedures") -> bool:
    return (index_dir_for(settings, False, collection) / "manifest.json").exists()
