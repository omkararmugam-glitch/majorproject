"""Daily call budget and per-question accounting (no real API calls: the client is faked)."""
import dataclasses
import json

import pytest


@pytest.fixture()
def L(monkeypatch, tmp_path):
    import src.llm as llm
    import src.llm_budget as B
    cfg = dataclasses.replace(llm.CFG, LLM_CACHE_DIR=tmp_path / "cache", LLM_CALL_LOG=tmp_path / "calls.jsonl",
                              LLM_BUDGET_FILE=tmp_path / "budget.json", LLM_DAILY_CALL_LIMIT=3, LLM_RETRIES=1,
                              LLM_RETRY_BACKOFF_S=0.0, LLM_MIN_INTERVAL_S=0.0)
    monkeypatch.setattr(llm, "CFG", cfg)
    monkeypatch.setattr(B, "CFG", cfg)
    return llm, B, tmp_path


class _Resp:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = type("U", (), {"prompt_token_count": 10, "candidates_token_count": 2,
                                             "thoughts_token_count": 0})()


def _client(behaviour):
    calls = {"n": 0}

    class M:
        def generate_content(self, model, contents, config):
            calls["n"] += 1
            return behaviour(calls["n"])
    return type("C", (), {"models": M()})(), calls


def test_preflight_refuses_a_run_that_would_exceed_the_daily_budget(L):
    llm, B, _ = L
    assert B.preflight(3)["remaining"] == 3
    B.record_attempt()
    with pytest.raises(B.BudgetExceeded, match="only 2 of 3 remain"):
        B.preflight(3, what="walkthrough")


def test_generate_refuses_once_budget_is_used_and_logs_question_tags(L, monkeypatch):
    llm, B, tmp = L
    client, calls = _client(lambda n: _Resp(f"answer {n}"))
    monkeypatch.setattr(llm, "_client", lambda: client)
    with B.run_context("run1", "T1-01"):
        r = [llm.generate(f"prompt {i}", purpose="t") for i in range(4)]
    assert [x.ok for x in r] == [True, True, True, False]
    assert r[3].error.startswith("daily_budget_exhausted") and calls["n"] == 3        # 4th never hit the API
    assert llm.generate("prompt 0", purpose="t").cached                                 # cache hits are free
    recs = [json.loads(l) for l in (tmp / "calls.jsonl").read_text().splitlines()]
    assert all(r["run_id"] == "run1" and r["question_id"] == "T1-01" for r in recs[:4])
    assert [r["api_attempts"] for r in recs[:4]] == [1, 1, 1, 0]


def test_per_day_quota_error_is_not_retried_but_transient_error_is(L, monkeypatch):
    llm, B, _ = L

    def per_day(n):
        raise RuntimeError("429 RESOURCE_EXHAUSTED Quota exceeded: requests per day limit")
    client, calls = _client(per_day)
    monkeypatch.setattr(llm, "_client", lambda: client)
    r = llm.generate("a", purpose="t")
    assert not r.ok and calls["n"] == 1 and r.meta["api_attempts"] == 1

    def flaky(n):
        if n == 1:
            raise RuntimeError("503 UNAVAILABLE high demand")
        return _Resp("ok")
    client2, calls2 = _client(flaky)
    monkeypatch.setattr(llm, "_client", lambda: client2)
    r2 = llm.generate("b", purpose="t")
    assert r2.ok and calls2["n"] == 2 and B.calls_today() == 3                         # 1 + 2 attempts counted


def test_minimum_interval_spaces_attempts(L, monkeypatch):
    import dataclasses
    import time
    llm, B, _ = L
    monkeypatch.setattr(B, "CFG", dataclasses.replace(B.CFG, LLM_MIN_INTERVAL_S=0.3))
    t0 = time.perf_counter()
    B.record_attempt()
    B.record_attempt()
    B.record_attempt()
    assert time.perf_counter() - t0 >= 0.6 - 0.02          # two enforced gaps of 0.3 s
