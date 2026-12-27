import json
from types import SimpleNamespace

from gridmind_rag.llm import stream_local


def response(items):
    class Stream:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def raise_for_status(self): pass
        def iter_lines(self): return iter(json.dumps(item) for item in items)
    return Stream()


def test_stream_continues_truncated_answer_and_reuses_only_complete_cache(monkeypatch, tmp_path):
    import httpx
    from gridmind_rag import config
    monkeypatch.setattr(config, "load_settings", lambda: SimpleNamespace(cache_dir=tmp_path))
    replies = [[{"message": {"content": "Panels need sunlight; "}}, {"done": True, "done_reason": "length"}],
               [{"message": {"content": "nighttime generation is zero."}}, {"done": True, "done_reason": "stop"}]]
    calls = []
    def stream(*args, **kwargs):
        calls.append(kwargs["json"])
        return response(replies.pop(0))
    monkeypatch.setattr(httpx, "stream", stream)
    messages = [{"role": "user", "content": "Explain daytime and nighttime."}]
    updates = []
    first = stream_local("local-model", messages, updates.append, max_tokens=512)
    assert first.ok and first.meta == {"finish_reason": "stop", "continued": True}
    assert first.text == "Panels need sunlight; nighttime generation is zero."
    assert [c["options"]["num_predict"] for c in calls] == [512, 192]
    assert calls[1]["messages"][-2]["role"] == "assistant"
    second = stream_local("local-model", messages, updates.append, max_tokens=512)
    assert second.cached and second.text == first.text and len(calls) == 2


def test_interrupted_stream_is_not_reported_as_complete(monkeypatch, tmp_path):
    import httpx
    from gridmind_rag import config
    monkeypatch.setattr(config, "load_settings", lambda: SimpleNamespace(cache_dir=tmp_path))
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: response([{"message": {"content": "Partial answer"}}]))
    result = stream_local("local-model", [{"role": "user", "content": "Explain"}], lambda text: None)
    assert not result.ok and "before the answer finished" in result.error
    assert not list(tmp_path.rglob("*.json"))


def test_repeated_length_limit_is_bounded_and_not_cached(monkeypatch, tmp_path):
    import httpx
    from gridmind_rag import config
    monkeypatch.setattr(config, "load_settings", lambda: SimpleNamespace(cache_dir=tmp_path))
    calls = []
    def stream(*args, **kwargs):
        calls.append(1)
        return response([{"message": {"content": "Unfinished "}}, {"done": True, "done_reason": "length"}])
    monkeypatch.setattr(httpx, "stream", stream)
    result = stream_local("local-model", [{"role": "user", "content": "Explain"}], lambda text: None)
    assert result.meta["finish_reason"] == "length" and len(calls) == 2
    assert not list(tmp_path.rglob("*.json"))
