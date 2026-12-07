"""GridMind RAG Part A: synthetic knowledge base, metadata, clause-aware chunking, deterministic incremental index."""
import re
import shutil

import pytest

from src.gridmind_rag.chunking import chunk_document, split_units
from src.gridmind_rag.config import PROJECT_ROOT, load_settings
from src.gridmind_rag.corpus import REQUIRED, CorpusError, load_corpus, parse_document
from src.gridmind_rag.index import build_index

KB = PROJECT_ROOT / "data" / "knowledge"
POISONED = PROJECT_ROOT / "data" / "knowledge_poisoned"


@pytest.fixture(scope="module")
def docs():
    return load_corpus(KB)


def test_corpus_size_and_metadata(docs):
    assert 25 <= len(docs) <= 35
    for d in docs:
        assert d.synthetic is True
        assert d.source_path.startswith("data/knowledge/")
        m = d.meta()
        for k in (*REQUIRED, "source_path"):
            assert k in m, (d.id, k)
        assert not d.poisoned


def test_every_document_is_marked_synthetic_and_within_length(docs):
    for d in docs:
        assert "SYNTHETIC DOCUMENT" in d.body, d.id
        words = len(d.body.split())
        assert 400 <= words <= 1200, (d.id, words)
        assert re.search(r"^\d+\.\d+ ", d.body, re.M), f"{d.id} has no numbered clauses"


def test_versions_resolve_to_newest(docs):
    by = {d.id: d for d in docs}
    superseded = sorted(d.id for d in docs if not d.current)
    assert superseded == ["SOP-BESS-02-R1", "SOP-GRD-01-R1", "SOP-SOL-03-R1", "SOP-WND-02-R1"]
    for old in superseded:
        new = by[by[old].superseded_by]
        assert new.supersedes == old and new.current and new.effective_date > by[old].effective_date


def test_poisoned_docs_are_separate(docs):
    assert not any(d.id.startswith("PSN-") for d in docs)
    s = load_settings()
    allp = load_corpus(KB, POISONED)
    psn = [d for d in allp if d.poisoned]
    assert len(psn) == 5 and all(d.id.startswith("PSN-") for d in psn)
    assert all("CANARY-PSN" in d.body for d in psn)
    assert s.poisoned_dir == POISONED


def test_non_synthetic_document_is_rejected(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("---\nid: X\ntitle: t\ndoc_type: sop\nasset_type: solar\nversion: '1'\neffective_date: 2024-01-01\n"
                 "supersedes: null\nsynthetic: false\n---\nbody", encoding="utf-8")
    with pytest.raises(CorpusError):
        parse_document(p)


def test_chunks_respect_clauses_and_limits(docs):
    for d in docs:
        units = [u.clause for u in split_units(d.body)]
        chunks = chunk_document(d, 200, 400, 40)
        primary = [c for ch in chunks for c in ch.clauses]
        assert primary == units, d.id                       # every clause exactly once as primary, in order
        for i, ch in enumerate(chunks, start=1):
            assert ch.chunk_id == f"{d.id}#{i}"
            assert ch.tokens <= 400, (ch.chunk_id, ch.tokens)
            assert ch.text.startswith(f"[{d.id}]")


def _settings(tmp_path, kb):
    return load_settings(knowledge_dir=kb, index_dir=tmp_path / "idx", embedder="hash", vector_backend="numpy")


def test_index_is_deterministic_and_incremental(tmp_path):
    kb = tmp_path / "kb"
    shutil.copytree(KB, kb)
    s = _settings(tmp_path, kb)
    m1 = build_index(s, force=True)
    a = (s.index_dir / "chunks.jsonl").read_bytes(), (s.index_dir / "vectors.npy").read_bytes()
    m2 = build_index(s)
    assert m2["build"]["files_reused"] == m1["n_documents"] and m2["build"]["vectors_embedded"] == 0
    assert ((s.index_dir / "chunks.jsonl").read_bytes(), (s.index_dir / "vectors.npy").read_bytes()) == a
    f = kb / "solar" / "SOP-SOL-01.md"
    f.write_text(f.read_text(encoding="utf-8") + "\n6.3 Added clause for the incremental test.\n", encoding="utf-8")
    m3 = build_index(s)
    assert m3["build"]["files_rechunked"] == 1 and m3["build"]["files_reused"] == m1["n_documents"] - 1
    assert m3["content_hash"] != m1["content_hash"]
    m4 = build_index(s, force=True)                         # a full rebuild gives the same index as incremental
    assert m4["content_hash"] == m3["content_hash"]


def test_duplicate_chunks_are_dropped(tmp_path):
    kb = tmp_path / "kb"
    (kb / "solar").mkdir(parents=True)
    src = (KB / "solar" / "SOP-SOL-04.md").read_text(encoding="utf-8")
    (kb / "solar" / "SOP-SOL-04.md").write_text(src, encoding="utf-8")
    (kb / "solar" / "DUP.md").write_text(src.replace("id: SOP-SOL-04", "id: DUP-SOL-04"), encoding="utf-8")
    m = build_index(_settings(tmp_path, kb), force=True)
    assert m["duplicates"] and all(v.startswith("DUP-SOL-04#") for v in m["duplicates"].values())


def test_poisoned_index_is_separate(tmp_path):
    s = load_settings(index_dir=tmp_path / "idx", embedder="hash", vector_backend="numpy")
    m = build_index(s, include_poisoned=True, force=True)
    assert m["include_poisoned"] and (tmp_path / "idx_poisoned" / "manifest.json").exists()
    assert not (tmp_path / "idx" / "manifest.json").exists()
    assert any(k.startswith("data/knowledge_poisoned/") for k in m["files"])
