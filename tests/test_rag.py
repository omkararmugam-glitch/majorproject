"""Knowledge-base pipeline: extraction guard, cleaning, chunking invariants, fusion, vector store."""
import re
from types import SimpleNamespace

import pytest

from src.config import CFG


def test_scanned_document_is_rejected_loudly():
    from src.rag.extract import ScannedDocumentError, check_extractable
    with pytest.raises(ScannedDocumentError, match="OCR"):
        check_extractable(["", "  ", "12"] * 5, "scan.pdf")
    stats = check_extractable(["word " * 100] * 3, "ok.pdf")
    assert stats["pages"] == 3 and stats["chars_per_page"] > CFG.KB_MIN_CHARS_PER_PAGE


def test_cleaning_removes_running_headers_page_numbers_toc_and_bibliography_but_keeps_numbers():
    from src.rag.clean_text import clean_document
    topics = ["Temperature", "Wind", "Soiling", "Spectrum", "Shading", "Mismatch", "Degradation", "Snow"]
    pages = []
    for i, topic in enumerate(topics, start=1):
        header = "Task 13 Soiling Report" if i % 2 else "IEA PVPS Annual"     # alternating running headers
        body = (f"Section {topic.lower()} discusses effect number {i * 7} in field data from site {i}.\n"
                f"Observations for {topic.lower()} were collected over {i + 2} years at the test bench.\n"
                + ("The temperature coefficient of power is -0.4 %/°C for c-Si, so efficiency falls 0.3- 0.5 % "
                   "per degree.\n" if i == 1 else f"Losses for {topic.lower()} averaged {i}.{i} % per year.\n"))
        pages.append(f"{header}\n2.{i} {topic} Effects\n{body}Page {i}")
    pages.append("Contents\n1 Introduction ........ 3\n2 Results . . . . . . 7")
    pages.append("References\n[1] A. Author, 2020. A paper. J. Solar 12, 1-9.\n[2] B. Author 2019.")
    blocks = clean_document(pages)
    text = " ".join(b["text"] for b in blocks)
    assert "Task 13 Soiling Report" not in text and "IEA PVPS Annual" not in text
    assert not re.search(r"\bPage \d", text) and "........" not in text and "A. Author" not in text
    assert "-0.4 %/°C" in text and "0.3- 0.5 %" in text                       # numbers and ranges untouched
    assert any(b["kind"] == "heading" and "Temperature Effects" in b["text"] for b in blocks)
    assert all(1 <= b["page"] <= len(pages) for b in blocks)


def test_chunks_respect_token_budget_keep_headings_and_never_split_sentences():
    from src.rag.chunk import chunk_document, n_tokens, sentences
    doc = SimpleNamespace(doc_id="t", title="T", publisher="P", year=2020, tier=1, family="A_x", content_hash="h")
    sent = "Module temperature rises roughly linearly with irradiance and falls with wind speed. "
    blocks = [{"page": 1, "kind": "heading", "text": "2.7 Cell Temperature"}]
    blocks += [{"page": p, "kind": "para", "text": sent * 12} for p in range(1, 9)]
    blocks += [{"page": 9, "kind": "heading", "text": "2.8 Mismatch Losses"},
               {"page": 9, "kind": "para", "text": "Mismatch losses arise when modules differ. " * 30}]
    chunks = chunk_document(doc, blocks)
    assert len(chunks) > 3
    assert all(c["n_tokens"] <= CFG.CHUNK_TOKENS for c in chunks)
    whole = set(sentences(sent * 2)) | set(sentences("Mismatch losses arise when modules differ. " * 2))
    for c in chunks:
        assert all(s in whole for s in sentences(c["text"])), "a chunk contains a fragment of a sentence"
        assert c["section_heading"] in ("2.7 Cell Temperature", "2.8 Mismatch Losses")
    assert chunks[-1]["section_heading"] == "2.8 Mismatch Losses" and chunks[-1]["page_end"] == 9
    # overlap: consecutive chunks of the same section share trailing/leading sentences (<= 64 tokens)
    a, b = chunks[0]["text"], chunks[1]["text"]
    assert sentences(b)[0] in sentences(a)
    assert n_tokens(sentences(b)[0]) <= CFG.CHUNK_OVERLAP_TOKENS


def test_reciprocal_rank_fusion_arithmetic():
    from src.rag.retrieve import Hit, HybridRetriever
    r = HybridRetriever.__new__(HybridRetriever)
    r.dense = lambda q, k: [Hit("a", 1, 0.9, {"dense": 1}, {"dense": 0.9}), Hit("b", 2, 0.8, {"dense": 2}, {"dense": 0.8})]
    r.sparse = lambda q, k: [Hit("b", 1, 5.0, {"bm25": 1}, {"bm25": 5.0}), Hit("c", 2, 4.0, {"bm25": 2}, {"bm25": 4.0})]
    fused = r.hybrid("q", 3)
    k = CFG.RRF_K
    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / (k + 2) + 1 / (k + 1))
    assert fused[1].score == pytest.approx(1 / (k + 1)) and fused[2].score == pytest.approx(1 / (k + 2))


def test_numpy_vector_index_is_exact_and_deterministic():
    """Exact cosine top-k equals brute force; ties are broken by chunk id."""
    import numpy as np
    from src.rag.embed import VectorIndex
    rng = np.random.default_rng(0)
    v = rng.normal(size=(500, 16)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"c{i:04d}" for i in range(500)]
    v[10] = v[3]                                            # an exact tie
    idx = VectorIndex(v, ids)
    q = v[3]
    s = v @ q
    brute = sorted(range(500), key=lambda i: (-float(s[i]), ids[i]))[:20]
    got = idx.search(q, 20)
    assert [c for c, _ in got] == [ids[i] for i in brute]
    assert got[0][0] == "c0003" and got[1][0] == "c0010"     # tie resolved by id
    assert got == idx.search(q, 20)
