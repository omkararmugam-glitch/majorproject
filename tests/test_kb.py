"""Scaled knowledge base: licence filtering, quality checks and dedupe, synthetic documents never counting, metadata on
every chunk, manifest count equal to index count, collectors against a mocked HTTP transport, and the polite client
(robots.txt, blocks and challenge pages are skipped, never circumvented). Offline: no network, hash embedder."""
import gzip
import json
import random

import httpx
import pytest

from gridmind_rag.kb import build as B
from gridmind_rag.kb import licence as L
from gridmind_rag.kb import manifest as M
from gridmind_rag.kb import quality as Q
from gridmind_rag.kb import report as R


@pytest.fixture
def kb(tmp_path, monkeypatch):
    """Every kb path (manifest, skipped, state, cache) in a temp folder."""
    import gridmind_rag.kb as K
    monkeypatch.setenv("GRIDMIND_KB_CACHE", str(tmp_path / "cache"))
    for mod in (K, M, R):
        for name, val in (("MANIFEST", tmp_path / "kb" / "manifest.csv"), ("SKIPPED", tmp_path / "kb" / "skipped.csv"),
                          ("STATE_DIR", tmp_path / "kb" / "state"), ("KB_DIR", tmp_path / "kb")):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, val)
    monkeypatch.setattr(M.read, "__defaults__", (tmp_path / "kb" / "manifest.csv",))
    monkeypatch.setattr(M.write, "__defaults__", (tmp_path / "kb" / "manifest.csv",))
    return tmp_path


def row(i, **kw):
    base = {"id": f"t-{i}", "title": f"Report {i}", "publisher": "NREL", "source_url": f"https://x.test/{i}.pdf",
            "doc_type": "technical_report", "domain": "solar_pv", "region": "United States", "year": "2020",
            "edition": None, "licence": "us-government-report", "licence_source": "test", "language": None,
            "tier": "supporting", "synthetic": False, "sha256": f"sha{i}", "pages": None, "status": "downloaded",
            "collector": "osti", "external_id": f"osti:{i}"}
    return {**base, **kw}


VOCAB = [f"word{k}" for k in range(4000)] + ["the", "of", "and", "to", "in", "is", "for", "with"] * 300


def doc_text(seed, n=3000):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(VOCAB) for _ in range(n))


# --------------------------------------------------------------------------- licence
@pytest.mark.parametrize("raw,norm", [("cc-by", "cc-by"), ("https://creativecommons.org/licenses/by-sa/4.0/", "cc-by-sa"),
                                      ("http://creativecommons.org/publicdomain/zero/1.0/", "cc0"),
                                      ("cc-by-nc", "cc-by-nc"), ("CC BY-NC-ND 4.0", "cc-by-nc-nd"), (None, None)])
def test_licence_normalise(raw, norm):
    assert L.normalise(raw) == norm


@pytest.mark.parametrize("lic,title,ok", [
    ("cc-by", "Solar forecasting with transformers", True), ("cc0", "x", True), ("cc-by-sa", "x", True),
    ("us-government-report", "PV reliability", True), ("in-government-document", "CERC draft", True),
    ("cc-by-nc", "x", False), ("cc-by-nd", "x", False), ("other:publisher-specific-oa", "x", False), (None, "x", False),
    ("cc-by", "IEC 61215-2: Terrestrial PV modules - Design qualification - Standard", False),
    ("us-government-report", "IEEE Std 1547-2018 Standard for Interconnection", False),
])
def test_licence_decide(lic, title, ok):
    assert L.decide(lic, title, "Someone")[0] is ok


def test_standards_body_publisher_refused():
    assert L.decide("cc-by", "Anything", "International Electrotechnical Commission")[0] is False


# --------------------------------------------------------------------------- quality and dedupe
def _quality(kb, monkeypatch, rows, texts, errors=None):
    M.write(rows)
    errors = errors or {}

    def fake_extract(pool, workers):
        out = {}
        for r in pool:
            sha = r["sha256"]
            out[sha] = {"error": errors[sha]} if sha in errors else {"pages": [texts[sha]]}
        return out
    monkeypatch.setattr(B, "extract_all", fake_extract)
    return B.quality(workers=1)


def test_quality_dedupes_and_skips_with_reasons(kb, monkeypatch):
    a = doc_text(1)
    near = a.split()
    for k in range(0, len(near), 400):                     # ~0.25 % of words changed: same content
        near[k] = "changed"
    texts = {"sha1": a, "sha2": a, "sha3": a + " ", "sha4": " ".join(near), "sha5": doc_text(5), "sha6": "the results of the test are in the table and the figure",
             "sha7": " ".join(["यह", "एक", "परीक्षण", "है"] * 1000), "sha8": doc_text(8)}
    rows = [row(1, tier="core"), row(2, sha256="sha1"), row(3), row(4, year="2015"), row(5), row(6), row(7), row(8)]
    res = _quality(kb, monkeypatch, rows, texts, errors={"sha8": "low_text (40 extractable characters per page)"})
    got = {r["id"]: r["status"] for r in M.read()}
    assert got["t-1"] == "accepted" and got["t-5"] == "accepted"
    assert got["t-2"] == "skipped:duplicate"                 # same file bytes
    assert got["t-3"] == "skipped:duplicate"                 # same normalised text, other file
    assert got["t-4"] == "skipped:near_duplicate"
    assert got["t-6"].startswith("skipped:too_short") and got["t-7"].startswith("skipped:language")
    assert got["t-8"] == "skipped:low_text"
    assert res["accepted"] == 2 and res["near_dup_threshold"] == Q.NEAR_DUP_THRESHOLD
    reasons = {s["id"]: s["reason"] for s in M.read_skipped()}
    assert reasons["t-4"].startswith("near_duplicate_of:t-1")


def test_near_duplicate_keeps_the_better_tier(kb, monkeypatch):
    a = doc_text(2)
    rows = [row(1, tier="background", year="2024"), row(2, tier="core", year="2010")]
    _quality(kb, monkeypatch, rows, {"sha1": a, "sha2": a + " extra words here"})
    got = {r["id"]: r["status"] for r in M.read()}
    assert got == {"t-1": "skipped:near_duplicate", "t-2": "accepted"}


def test_minhash_estimates_similarity():
    a = doc_text(3).split()
    b = list(a)
    for k in range(0, len(b), 50):
        b[k] = "zz"
    assert abs(Q.jaccard(Q.minhash(a), Q.minhash(b)) - 0.8) < 0.15
    assert Q.jaccard(Q.minhash(a), Q.minhash(doc_text(4).split())) < 0.1


# --------------------------------------------------------------------------- counting
def test_synthetic_documents_never_count(kb):
    rows = [row(1, status="accepted"), row(2, status="accepted", synthetic=True),
            row(3, status="synthetic", synthetic=True), row(4, status="skipped:duplicate")]
    M.write(rows)
    st = R.status()
    assert st["documents_accepted_real_unique"] == 1 and st["synthetic_rows"] == 2
    assert [r["id"] for r in M.accepted(M.read())] == ["t-1"]


def test_report_does_not_claim_the_target(kb):
    M.write([row(i, status="accepted", sha256=f"s{i}") for i in range(3)])
    st = R.status()
    assert st["target_met"] is False and st["documents_accepted_real_unique"] == 3


# --------------------------------------------------------------------------- index: metadata and counts
def test_every_chunk_has_metadata_and_counts_match(kb, monkeypatch):
    from gridmind_rag.config import load_settings
    from gridmind_rag.index import build_index, load_index
    from gridmind_rag.kb import index_dir
    rows = [row(i, status="accepted", sha256=f"s{i}", domain=d, region=reg, tier=t)
            for i, (d, reg, t) in enumerate([("solar_pv", "United States", "core"), ("regulation", "India",
                                                                                     "supporting"),
                                             ("ai_safety", None, "background")])]
    rows.append(row(9, status="synthetic", synthetic=True, sha256="s9"))
    M.write(rows)
    (index_dir().parent / "pages").mkdir(parents=True)
    for r in rows:
        with gzip.open(B.pages_path(r["sha256"]), "wt", encoding="utf-8") as fh:
            json.dump({"pages": [f"Page one of {r['title']}. " + doc_text(int(r['id'][2:]), 400),
                                 "Second page. " + doc_text(100 + int(r['id'][2:]), 400)]}, fh)
    s = load_settings(reference_source="kb", embedder="hash", vector_backend="numpy")
    man = build_index(s, collection="reference", force=True)
    ix = load_index(s, collection="reference", build_if_missing=False)
    assert man["n_documents"] == len(M.accepted(M.read())) == 3          # synthetic row not indexed or counted
    assert {c["doc_id"] for c in ix.chunks} == {"T-0", "T-1", "T-2"}
    need = {"domain", "region", "year", "publisher", "doc_type", "tier", "licence", "source_url", "synthetic"}
    for c in ix.chunks:
        assert need <= set(c["meta"]) and c["meta"]["synthetic"] is False and c["meta"]["licence"]
    assert R.status()["chunks"] == len(ix.chunks)


# --------------------------------------------------------------------------- retrieval preferences
def test_preferences_prefer_region_tier_and_latest():
    from gridmind_rag.collection import preferences, site_region
    from gridmind_rag.retrieval import Preferences, apply_preferences, edition_key
    assert preferences("What does the CERC DSM regulation say?")["region"] == "India"
    assert preferences("What is the latest edition of the handbook?")["latest"] is True
    assert site_region(26.91, 75.79) == "India" and site_region(39.7, -105.2) is None

    class Ix:
        chunks = [{"chunk_id": "a", "doc_id": "A", "meta": {"title": "Handbook, 3rd edition", "year": 2021,
                                                            "tier": "supporting", "region": "United States"}},
                  {"chunk_id": "b", "doc_id": "B", "meta": {"title": "Handbook, 4th edition", "year": 2024,
                                                            "tier": "supporting", "region": "United States"}},
                  {"chunk_id": "c", "doc_id": "C", "meta": {"title": "Grid code", "year": 2023, "tier": "supporting",
                                                            "region": "India"}}]
    assert edition_key("Handbook, 3rd edition") == edition_key("Handbook, 4th edition")
    fused = {0: 0.050, 1: 0.049, 2: 0.045}
    info = {}
    out = apply_preferences(Ix, [0, 1, 2], fused, Preferences(latest=True, tier=False), info)
    assert 0 not in out and info["edition_used"]["year"] == 2024 and info["older_editions_dropped"] == 1
    out = apply_preferences(Ix, [0, 1, 2], fused, Preferences(region="India", tier=False), {})
    assert out[0] == 2


# --------------------------------------------------------------------------- collectors and client (mocked HTTP)
@pytest.fixture
def client(tmp_path):
    from scripts.kb_collect.http import Client

    def make(handler):
        c = Client(root=tmp_path / "http")
        c.http = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True, headers=c.http.headers)
        return c
    return make


def test_client_honours_robots_and_skips_blocks(client, monkeypatch):
    import scripts.kb_collect.http as H
    monkeypatch.setattr(H, "DEFAULT_DELAY", 0.0)
    monkeypatch.setattr(H, "HOST_DELAY", {})
    seen, agents = [], set()

    def handler(req):
        seen.append(req.url.path)
        agents.add(req.headers["user-agent"])
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        if req.url.path == "/blocked.pdf":
            return httpx.Response(403)
        if req.url.path == "/challenge.pdf":
            return httpx.Response(200, html="<html>Checking your browser</html>")
        return httpx.Response(200, content=b"%PDF-1.7 test", headers={"content-type": "application/pdf"})
    c = client(handler)
    assert c.get("https://a.test/private/x.pdf", expect="pdf").reason == "robots_disallowed"
    assert "/private/x.pdf" not in seen                            # never requested
    assert c.get("https://a.test/blocked.pdf", expect="pdf").reason == "blocked"
    assert c.get("https://a.test/challenge.pdf", expect="pdf").reason.startswith("not_pdf")
    ok = c.get("https://a.test/ok.pdf", expect="pdf")
    assert ok.ok and ok.path.read_bytes().startswith(b"%PDF")
    n = len(seen)
    assert c.get("https://a.test/ok.pdf", expect="pdf").cached and len(seen) == n   # cached: not refetched
    assert len(agents) == 1 and agents.pop().startswith("GridMind-KB-Builder")   # one descriptive UA, never swapped


def test_unreachable_robots_means_disallowed(client):
    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(503)
        return httpx.Response(200, content=b"%PDF")
    assert client(handler).get("https://b.test/doc.pdf", expect="pdf").reason == "robots_unreachable"


def test_osti_collector_with_mocked_api(kb, client, monkeypatch):
    import scripts.kb_collect.collectors as C
    import scripts.kb_collect.http as H
    from scripts.kb_collect.collectors.osti import Osti
    monkeypatch.setattr(H, "DEFAULT_DELAY", 0.0)
    monkeypatch.setattr(H, "HOST_DELAY", {})
    monkeypatch.setattr(C, "STATE_DIR", kb / "kb" / "state")
    monkeypatch.setattr("scripts.kb_collect.collectors.osti.QUERIES", [("solar_pv", "pv")])
    recs = [{"osti_id": "1", "title": "PV soiling report", "product_type": "Technical Report", "language": "English",
             "country_publication": "United States", "publication_date": "2021-05-01T00:00:00Z",
             "research_orgs": ["Sandia National Laboratories (SNL-NM), Albuquerque, NM"], "report_number": "SAND-1",
             "links": [{"rel": "citation", "href": "https://www.osti.gov/biblio/1"},
                       {"rel": "fulltext", "href": "https://www.osti.gov/servlets/purl/1"}]},
            {"osti_id": "2", "title": "No full text", "language": "English", "links": []},
            {"osti_id": "3", "title": "Rapport", "language": "French", "links": [
                {"rel": "fulltext", "href": "https://www.osti.gov/servlets/purl/3"}]}]

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        assert req.headers["accept"] == "application/json"
        return httpx.Response(200, json=recs)
    out = Osti(client=client(handler)).run()
    rows = M.read()
    assert out["added"] == 1 and len(rows) == 1
    r = rows[0]
    assert r["licence"] == "us-government-report" and "osti.gov/biblio/1" in r["licence_source"]
    assert r["year"] == "2021" and r["publisher"] == "Sandia National Laboratories (SNL-NM)" and r["region"]
    assert r["edition"] == "SAND-1" and r["status"] == "candidate"
    skipped = [json.loads(x) for x in (kb / "kb" / "state" / "osti.skipped.jsonl").read_text().splitlines()]
    assert {s["reason"].split(" ")[0] for s in skipped} == {"no_fulltext_link", "language"}


def test_openalex_collector_refuses_non_open_licences(kb, client, monkeypatch):
    import scripts.kb_collect.collectors as C
    import scripts.kb_collect.http as H
    from scripts.kb_collect.collectors.openalex import OpenAlex
    monkeypatch.setattr(H, "DEFAULT_DELAY", 0.0)
    monkeypatch.setattr(H, "HOST_DELAY", {})
    monkeypatch.setattr(C, "STATE_DIR", kb / "kb" / "state")
    monkeypatch.setattr("scripts.kb_collect.collectors.openalex.QUERIES", [("pv_faults", "pv faults")])

    def work(i, lic, pdf=True):
        return {"id": f"https://openalex.org/W{i}", "title": f"Paper {i}", "publication_year": 2023, "language": "en",
                "type": "article", "best_oa_location": {"license": lic, "version": "publishedVersion",
                                                        "pdf_url": f"https://arxiv.org/pdf/{i}" if pdf else None,
                                                        "landing_page_url": f"https://arxiv.org/abs/{i}",
                                                        "source": {"display_name": "arXiv (Cornell University)"}}}

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, json={"meta": {"next_cursor": None}, "results": [
            work(1, "cc-by"), work(2, "cc-by-nc"), work(3, None), work(4, "cc0", pdf=False)]})
    OpenAlex(client=client(handler)).run()
    rows = M.read()
    assert [r["id"] for r in rows] == ["oa-w1"] and rows[0]["licence"] == "cc-by" and rows[0]["doc_type"] == "preprint"
    reasons = [json.loads(x)["reason"] for x in (kb / "kb" / "state" / "openalex.skipped.jsonl").read_text().splitlines()]
    assert any(r.startswith("licence_not_open (cc-by-nc") for r in reasons)
    assert "licence_unknown" in reasons and any(r.startswith("no_pdf_url") for r in reasons)
