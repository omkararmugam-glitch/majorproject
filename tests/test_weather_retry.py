import pytest

from app.components import weather_retry as retry
from src import privacy
from src.weather import WeatherUnavailable


def test_transient_failures_wait_then_allow_retry(monkeypatch, tmp_path):
    state = {}
    clock = [100.]
    monkeypatch.setattr(retry.st, "session_state", state)
    monkeypatch.setattr(privacy, "FILE", tmp_path/"privacy.json")
    monkeypatch.setattr(privacy, "mode", lambda: "always")
    monkeypatch.setattr(retry.time, "monotonic", lambda: clock[0])
    calls = []
    def offline():
        calls.append(1)
        raise WeatherUnavailable("Timeout")
    for _ in range(3):
        with pytest.raises(WeatherUnavailable):
            retry.call(("site","revision1"), offline)
    assert len(calls) == 1
    # A different model/data revision must not inherit the old failure.
    with pytest.raises(WeatherUnavailable):
        retry.call(("site","revision2"), offline)
    assert len(calls) == 2
    retry.clear(("site","revision1"))
    with pytest.raises(WeatherUnavailable):
        retry.call(("site","revision1"), offline)
    assert len(calls) == 3
    clock[0] = 131.
    assert retry.call(("site","revision1"), lambda: "ok") == "ok"


def test_consent_changes_are_never_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(retry.st, "session_state", {})
    monkeypatch.setattr(privacy, "FILE", tmp_path/"privacy.json")
    monkeypatch.setattr(privacy, "mode", lambda: "ask")
    calls = []
    def needs_consent():
        calls.append(1)
        raise privacy.CoordinatesNeedConsent("Consent needed")
    for _ in range(2):
        with pytest.raises(privacy.CoordinatesNeedConsent):
            retry.call("site", needs_consent)
    assert len(calls) == 2
    assert retry.call("site", lambda: "allowed") == "allowed"


def test_changed_privacy_file_invalidates_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(retry.st, "session_state", {})
    path = tmp_path/"privacy.json"
    monkeypatch.setattr(privacy, "FILE", path)
    monkeypatch.setattr(privacy, "mode", lambda: "ask")
    def failed():
        raise WeatherUnavailable("Offline")
    with pytest.raises(WeatherUnavailable):
        retry.call("site", failed)
    path.write_text('{"mode":"always"}')
    assert retry.call("site", lambda: "ok") == "ok"

