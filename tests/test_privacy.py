"""Coordinates sent to an external weather service: a notice first, an off switch, default ASK (src.privacy)."""
from __future__ import annotations

import pytest

URL = "https://api.open-meteo.com/v1/forecast"
PARAMS = {"latitude": 39.7214, "longitude": -105.0972, "hourly": "shortwave_radiation", "start_date": "2026-12-10"}


@pytest.fixture
def P(monkeypatch):
    import src.privacy as P
    monkeypatch.delenv("SOLAR_COORDINATE_SHARING", raising=False)          # the machine's default, not the tests'
    return P


@pytest.fixture
def no_network(monkeypatch):
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("a request was sent")
    monkeypatch.setattr(urllib.request, "urlopen", boom)


def test_default_is_ask_and_nothing_is_sent_without_consent(P, no_network, tmp_path):
    from src.weather import WeatherUnavailable
    from src.weather.client import get_json
    assert P.mode() == "ask" and P.mode_source() == "the default"
    with pytest.raises(P.CoordinatesNeedConsent) as e:
        get_json(URL, PARAMS, cache_path=tmp_path / "none.json")
    assert isinstance(e.value, WeatherUnavailable)                 # every page already handles it as 'unavailable'
    n = e.value.notice
    assert n["host"] == "open-meteo.com" and n["latitude"] == PARAMS["latitude"] and "Open-Meteo" in n["service"]
    assert "latitude" in n["sent"] and "no measured data" in n["not_sent"] and n["purpose"]


def test_consent_is_per_site_and_recorded(P, tmp_path):
    P.grant("open-meteo.com", PARAMS["latitude"], PARAMS["longitude"], who="test")
    P.check(URL, PARAMS)                                           # allowed for this site
    with pytest.raises(P.CoordinatesNeedConsent):
        P.check(URL, {**PARAMS, "latitude": 28.5})                 # another site is still asked about
    g = P._load()["granted"][0]
    assert g["by"] == "test" and g["at"]
    P.revoke_all(who="test")
    with pytest.raises(P.CoordinatesNeedConsent):
        P.check(URL, PARAMS)


def test_the_off_switch_and_always(P, no_network, tmp_path):
    from src.weather import fetch_open_meteo
    P.set_mode("never", who="test")
    with pytest.raises(P.CoordinatesSharingOff) as e:
        fetch_open_meteo(URL, "forecast", {**PARAMS, "end_date": "2026-12-10"})
    assert "switched off" in str(e.value) and e.value.notice["mode"] == "never"
    P.set_mode("always", who="test")
    P.check(URL, PARAMS)                                           # no exception: asking switched off


def test_the_environment_wins_over_the_file(P, monkeypatch):
    P.set_mode("never", who="test")
    monkeypatch.setenv("SOLAR_COORDINATE_SHARING", "always")
    assert P.mode() == "always" and P.mode_source().startswith("environment")


def test_a_cached_answer_sends_nothing_and_needs_no_consent(P, no_network, tmp_path):
    from src.weather.client import get_json
    c = tmp_path / "hit.json"
    import json
    payload = {"hourly": {"time": ["2026-12-10T10:00"], "shortwave_radiation": [325.0]}}
    c.write_text(json.dumps(payload), encoding="utf-8")
    assert get_json(URL, PARAMS, cache_path=c) == payload


def test_invalid_cached_answer_requires_consent_before_refresh(P, no_network, tmp_path):
    from src.weather.client import get_json
    c = tmp_path / "invalid.json"
    c.write_text('{"hourly": {}}', encoding="utf-8")
    with pytest.raises(P.CoordinatesNeedConsent):
        get_json(URL, PARAMS, cache_path=c)


def test_the_t3_probe_returns_the_notice_instead_of_sending(P, no_network):
    from src.ingestion.pipeline import forecast_probe
    r = forecast_probe({"latitude": 12.3457, "longitude": 45.6781,              # never fetched: no cache to answer
                        "field_provenance": {"latitude": {"source": "read"}, "longitude": {"source": "read"}}})
    assert r["ok"] is False and r["needs_consent"]["host"] == "open-meteo.com" and "not asked" in r["detail"]
