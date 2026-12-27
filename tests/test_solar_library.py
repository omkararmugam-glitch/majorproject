"""Offline solar literature tests with a tiny disposable full-text collection."""
import json
import sqlite3
from xml.etree import ElementTree as ET

from gridmind_rag import solar_library as lib
from gridmind_rag.config import load_settings
from gridmind_rag.service import RagService
from gridmind_rag.text_utils import citations_in
from scripts.kb_collect.solar_pmc import license_url


def test_open_licence_forms():
    for kind in ("by", "by-sa", "by-nc", "by-nd"):
        xml = f"""<article><front><article-meta><permissions><license>
        <license_ref>https://creativecommons.org/licenses/{kind}/4.0/</license_ref>
        </license></permissions></article-meta></front></article>"""
        assert bool(license_url(ET.fromstring(xml))) == (kind in ("by", "by-sa"))


def test_solar_search_and_citations(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIDMIND_KB_CACHE", str(tmp_path))
    db = sqlite3.connect(lib.library_path())
    db.executescript("""
    CREATE TABLE docs(id TEXT PRIMARY KEY,meta TEXT,topic TEXT,blocks INTEGER);
    CREATE TABLE locations(rowid INTEGER PRIMARY KEY,id TEXT,page INTEGER,seq INTEGER);
    CREATE VIRTUAL TABLE passages USING fts5(title,body,tokenize='porter unicode61');
    """)
    for i, (title, topic, page) in enumerate([("Solar irradiance forecasting", "Forecasting", None),
                                               ("Solar panel fire risk", "Panel safety", 8)], 1):
        meta = dict(id=f"PMC{i}", title=title, topic=topic, publisher="test", year="2025",
                    source_url="https://example.org", doc_type="report")
        db.execute("INSERT INTO docs VALUES(?,?,?,1)", (meta["id"], json.dumps(meta), topic))
        db.execute("INSERT INTO passages VALUES(?,?)", (title, title + " is the subject of this study."))
        db.execute("INSERT INTO locations VALUES(?,?,?,1)", (i, meta["id"], page))
    db.commit()
    db.close()
    assert sum(lib.counts().values()) == 2
    assert lib.search("fire", topic="Forecasting") == []
    assert lib.search("solar", topic="Panel safety")[0]["page"] == 8
    assert lib.search('" OR ** #') == []
    settings = load_settings(mock=True, nli=False, embedder="hash", vector_backend="numpy",
                             index_dir=tmp_path / "idx", trace_dir=tmp_path / "trace",
                             cache_dir=tmp_path / "cache", include_reference_corpus=True,
                             reference_source="solar_library")
    svc = RagService(settings)
    ix = svc.extra_indexes["reference"]
    for result in lib.search("solar"):
        cid = result["chunk_id"]
        assert cid in citations_in("[" + cid + "]")
        assert ix.chunk(cid)["text"] == result["text"]
        assert not ix.chunk(cid)["meta"]["synthetic"]
    assert ix.chunk("PMC2 p.9#1") is None
    reply = svc.ask("What does published research say about solar irradiance forecasting?",
                    asset_context="solar", include_trace=True, save_trace=False)
    assert "PMC1#1" in json.dumps(reply["trace"])
    assert any(c["chunk_id"] == "PMC1#1" for c in reply["citations"])
    assert svc.source("PMC1#1")["metadata"]["title"] == "Solar irradiance forecasting"


def test_reference_lists_are_not_technical_evidence():
    assert lib.bibliography_only("References\nSolar generation")
    assert lib.bibliography_only("2011. PV systems https://a.org 2012. Solar https://b.org 2014. PVWatts.")
    assert not lib.bibliography_only("Measured soiling losses increased during the dry season.")
