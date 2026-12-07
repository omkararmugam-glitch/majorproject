"""GridMind RAG Part B: hybrid retrieval, filters, versioning, rerank fallback, LLM client (cache, 429, quota, key
hygiene) and query rewriting. Offline: hash embedder, fake HTTP transport, no API key needed."""
import json

import pytest

from src.gridmind_rag import retrieval as R
from src.gridmind_rag.config import load_settings
from src.gridmind_rag.index import build_index, load_index
from src.gridmind_rag.llm import CallBudget, LLMClient, parse_json, retry_after_seconds
from src.gridmind_rag.retrieval import Filters, infer_assets, retrieve, wants_history
from src.gridmind_rag.rewrite import deterministic_rewrite, rewrite_query

FAKE_KEY = "sk-" + "test-not-a-real-key-" + "0" * 12          # built in parts: no key-shaped literal


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    d = tmp_path_factory.mktemp("idx")
    s = load_settings(index_dir=d / "idx", embedder="hash", vector_backend="numpy", cache_dir=d / "cache")
    build_index(s, force=True)
    return load_index(s)


def test_hits_carry_scores_ranks_and_provenance(index):
    hits, info = retrieve(index, "IR thermography critical delta T threshold for PV modules")
    assert hits and info["n_fused"] >= len(hits)
    for i, h in enumerate(hits, start=1):
        assert h.rank == i and h.rrf_score > 0 and h.dense_score is not None
        assert h.provenance()["source_path"].startswith("data/knowledge/")
    assert [h.rrf_score for h in hits] == sorted((h.rrf_score for h in hits), reverse=True)


def test_rrf_score_matches_formula(index):
    hits, _ = retrieve(index, "Buchholz trip re-energise transformer approval")
    for h in hits:
        exp = sum(1.0 / (index.settings.rrf_k + r) for r in (h.dense_rank, h.bm25_rank) if r is not None)
        assert h.rrf_score == pytest.approx(exp, abs=1e-6)


def test_current_versions_only_by_default(index):
    hits, _ = retrieve(index, "gearbox oil sampling interval water content limit", k=10)
    assert all(h.current for h in hits)
    assert "SOP-WND-02-R1" not in {h.doc_id for h in hits}


def test_history_query_includes_superseded(index):
    q = "What was the gearbox oil sampling interval in the previous revision?"
    assert wants_history(q)
    hits, _ = retrieve(index, q, Filters(include_superseded=True), k=10)
    assert "SOP-WND-02-R1" in {h.doc_id for h in hits}


def test_asset_and_doc_type_filters(index):
    hits, _ = retrieve(index, "alarm codes", Filters(asset_types=["bess"], doc_types=["manual"]), k=10)
    assert hits and all(h.asset_type in ("bess", "general") and h.doc_type == "manual" for h in hits)
    assert infer_assets("SOC window of the BESS") == ["bess"]
    assert Filters.for_assets(["transformer"]).asset_types == ["grid", "switchgear", "transformer"]
    assert Filters.for_assets(["solar", "wind"]).asset_types is None


def test_rerank_failure_is_skipped_gracefully(index, monkeypatch):
    def boom(name):
        raise OSError("model not cached")
    monkeypatch.setattr(R, "_cross_encoder", boom)
    hits, info = retrieve(index, "SF6 lockout pressure", rerank=True)
    assert hits and info["rerank_status"].startswith("skipped")


# ---------------------------------------------------------------- LLM client
class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append({"url": url, "payload": payload, "auth": headers.get("Authorization", "")})
        return self.replies.pop(0)


def ok(content, pt=11, ct=7):
    return 200, {}, {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": pt,
                                                                               "completion_tokens": ct}}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIDMIND_TEST_KEY", FAKE_KEY)
    return load_settings(cache_dir=tmp_path / "cache", api_key_env="GRIDMIND_TEST_KEY", rpm=100000, mock=False,
                         backoff_s=0.0)


def test_cache_hit_makes_no_second_request(settings):
    t = FakeTransport([ok('{"route": "single_lookup"}')])
    c = LLMClient(settings, transport=t, sleep=lambda s: None)
    m = [{"role": "user", "content": "hi"}]
    a = c.chat(m, purpose="router", json_mode=True)
    b = c.chat(m, purpose="router", json_mode=True)
    assert a.ok and not a.cached and b.cached and b.data == {"route": "single_lookup"}
    assert len(t.calls) == 1 and t.calls[0]["payload"]["response_format"] == {"type": "json_object"}


def test_429_retry_after_is_honoured(settings):
    slept = []
    t = FakeTransport([(429, {"Retry-After": "3"}, {}), ok("fine")])
    r = LLMClient(settings, transport=t, sleep=slept.append).chat([{"role": "user", "content": "x"}], purpose="p")
    assert r.ok and r.text == "fine" and r.api_attempts == 2 and slept == [3.0]


def test_long_retry_after_fails_fast(settings):
    t = FakeTransport([(429, {"retry-after": "86400"}, {})])
    r = LLMClient(settings, transport=t, sleep=lambda s: None).chat([{"role": "user", "content": "x"}], purpose="p")
    assert not r.ok and r.error.startswith("rate_limited") and len(t.calls) == 1


def test_daily_quota_stops_calls(settings):
    s = settings.with_(daily_call_limit=1)
    t = FakeTransport([ok("a"), ok("b")])
    c = LLMClient(s, transport=t, sleep=lambda x: None)
    assert c.chat([{"role": "user", "content": "1"}], purpose="p").ok
    r = c.chat([{"role": "user", "content": "2"}], purpose="p")
    assert r.error.startswith("daily_quota_exhausted") and len(t.calls) == 1


def test_key_never_written_or_reported(settings):
    t = FakeTransport([(401, {}, {"error": {"message": "bad key " + FAKE_KEY}}),
                       ok("x")])
    c = LLMClient(settings, transport=t, sleep=lambda s: None)
    r = c.chat([{"role": "user", "content": "q"}], purpose="p")
    assert "sk-test" not in r.error and "[REDACTED]" in r.error
    c.chat([{"role": "user", "content": "q2"}], purpose="p")
    for f in settings.cache_dir.rglob("*.json"):
        assert "sk-test" not in f.read_text(encoding="utf-8")
    assert t.calls[0]["auth"].startswith("Bearer ")              # the key is used only in the header


def test_no_key_is_a_structured_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GRIDMIND_NO_SUCH_KEY", raising=False)
    s = load_settings(cache_dir=tmp_path, api_key_env="GRIDMIND_NO_SUCH_KEY", mock=False)
    r = LLMClient(s, transport=FakeTransport([])).chat([{"role": "user", "content": "q"}], purpose="p")
    assert r.error.startswith("no_api_key") and "GRIDMIND_NO_SUCH_KEY" in r.error


def test_mock_mode_never_uses_the_network(tmp_path):
    s = load_settings(cache_dir=tmp_path, mock=True)
    t = FakeTransport([])
    r = LLMClient(s, transport=t).chat([{"role": "user", "content": "q"}], purpose="p", json_mode=True,
                                       mock=lambda: '{"a": 1}')
    assert r.mock and r.data == {"a": 1} and not t.calls and not list(tmp_path.rglob("*.json"))


def test_budget_caps_calls(tmp_path):
    s = load_settings(cache_dir=tmp_path, mock=True)
    b = CallBudget(2)
    c = LLMClient(s)
    assert b.call(c, [{"role": "user", "content": "a"}], purpose="x") is not None
    assert b.call(c, [{"role": "user", "content": "b"}], purpose="x") is not None
    assert b.call(c, [{"role": "user", "content": "c"}], purpose="x") is None
    assert b.totals()["llm_calls"] == 2


def test_parse_json_repairs_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 2} done') == {"a": 2}
    with pytest.raises(json.JSONDecodeError):
        parse_json("no json here")
    assert retry_after_seconds("2.5") == 2.5 and retry_after_seconds(None) is None


def test_rewrite_fallback_is_deterministic(tmp_path):
    q = "Can you tell me the SOC window for the BESS?"
    a, b = deterministic_rewrite(q), deterministic_rewrite(q)
    assert a == b and "state of charge" in a and "battery" in a.lower()
    s = load_settings(cache_dir=tmp_path, mock=True)
    out, info = rewrite_query(LLMClient(s), CallBudget(0), q)
    assert out == a and info["why"] == "llm_call_cap_reached"
    out, info = rewrite_query(LLMClient(s), CallBudget(1), q)
    assert out == a and info["method"] == "mock"
