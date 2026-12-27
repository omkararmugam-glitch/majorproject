"""The weather client's conventions: azimuth, averaging, UTC, cache and the request ceiling. No network."""
import json

import pandas as pd
import pytest

from src.weather import client as W


@pytest.mark.parametrize("name,pvlib_az,om_az", [("east", 90, -90), ("south", 180, 0), ("west", 270, 90),
                                                 ("north", 0, 180)])
def test_azimuth_conversion_in_both_conventions(name, pvlib_az, om_az):
    assert W.pvlib_to_openmeteo(pvlib_az) == pytest.approx(om_az), name
    assert W.openmeteo_to_pvlib(om_az) == pytest.approx(pvlib_az % 360), name
    assert W.openmeteo_to_pvlib(W.pvlib_to_openmeteo(pvlib_az)) == pytest.approx(pvlib_az % 360)


def test_averaging_must_be_chosen_explicitly():
    with pytest.raises(ValueError, match="explicitly"):
        W._api_names(("shortwave_radiation",), None)
    with pytest.raises(TypeError):
        W.fetch("reanalysis", 28.5, 77.25, pd.Timestamp("2010-06-01").date(), pd.Timestamp("2010-06-02").date())
    assert W._api_names(("shortwave_radiation", "temperature_2m"), "instant") == ["shortwave_radiation_instant",
                                                                                   "temperature_2m"]
    assert W._api_names(("shortwave_radiation",), "preceding_hour") == ["shortwave_radiation"]


def test_ist_local_noon_round_trips_through_utc():
    noon = pd.Timestamp("2010-06-15 12:00")
    u = W.to_utc(noon, 5.5)
    assert str(u.tz) == "UTC" and u == pd.Timestamp("2010-06-15 06:30", tz="UTC")
    assert W.to_local(u, 5.5) == noon


def test_ceiling_refuses_rather_than_queues(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "COUNTER_FILE", tmp_path / "counter.json")
    monkeypatch.setattr(W, "DAILY_CEILING", 2)
    sent = []
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **k: sent.append(a) or (_ for _ in ()).throw(OSError("x")))
    for _ in range(2):
        with pytest.raises(W.WeatherUnavailable):
            W.get_json("http://example.invalid", {})
    with pytest.raises(W.WeatherQuotaExceeded):
        W.get_json("http://example.invalid", {})
    assert len(sent) == 2                                      # the third was refused before sending


def test_cached_key_is_never_requested_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "COUNTER_FILE", tmp_path / "counter.json")
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"hourly": {"time": []}}), encoding="utf-8")
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **k: pytest.fail("a cached key was requested"))
    assert W.get_json("http://example.invalid", {}, p) == {"hourly": {"time": []}}
    assert W.requests_today() == 0


def test_cache_key_includes_the_specified_fields():
    k = W.RequestKey("forecast", 18.5, 73.9, 19.0, 0.0, ("shortwave_radiation_instant",), "2026-11-26T09", "hourly",
                     "instant", "2026-11-26", "2026-11-27")
    assert k.digest() != W.RequestKey("forecast", 18.5, 73.9, 19.0, 0.0, ("shortwave_radiation_instant",),
                                      "2026-11-26T10", "hourly", "instant", "2026-11-26", "2026-11-27").digest()


def test_canonical_frame_is_utc_and_tier_is_the_only_tell():
    payload = {"latitude": 18.5, "longitude": 73.875, "elevation": 560.0,
               "hourly": {"time": ["2026-11-26T06:00", "2026-11-26T07:00"], "shortwave_radiation_instant": [500, 600]}}
    f = W._frame(payload, "hourly", ("shortwave_radiation",), "instant", "forecast", "hourly", "native hourly",
                 18.52, 73.86, 580.0)
    assert list(f.columns) == list(W.CANONICAL_COLUMNS) and str(f["time_utc"].dt.tz) == "UTC"
    assert f["tier"].iloc[0] == "3" and f["ghi"].tolist() == [500, 600] and f["grid_elevation_m"].iloc[0] == 560.0
    assert 0 < f["grid_distance_km"].iloc[0] < 5


def test_india_forecast_subhourly_is_marked_interpolated():
    assert not W.subhourly_is_native(18.5, 73.9) and W.subhourly_is_native(48.1, 11.6)


def test_access_denied_has_a_distinct_weather_error(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "COUNTER_FILE", tmp_path / "counter.json")

    def blocked(*args, **kwargs):
        raise W.urllib.error.URLError(PermissionError(13, "blocked"))

    monkeypatch.setattr(W.urllib.request, "urlopen", blocked)
    with pytest.raises(W.WeatherAccessDenied, match="blocked"):
        W.get_json("https://example.invalid", {})


def test_connection_probe_sends_no_site_data(monkeypatch, tmp_path):
    import io
    monkeypatch.setattr(W, "COUNTER_FILE", tmp_path / "counter.json")

    def probe(url, timeout):
        assert url == W.ENDPOINTS["forecast"] + "?forecast_days=1&hourly=temperature_2m"
        assert timeout <= 8
        raise W.urllib.error.HTTPError(url, 400, "Bad request", {}, io.BytesIO(
            b'{"error":true,"reason":"Provide latitude and longitude, or a bounding_box."}'))

    monkeypatch.setattr(W.urllib.request, "urlopen", probe)
    assert W.check_connection() >= 0
    assert W.requests_today() == 1


def test_probe_does_not_mask_timeout_or_quota(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "COUNTER_FILE", tmp_path / "counter.json")
    monkeypatch.setattr(W, "DAILY_CEILING", 1)

    def timeout(*args, **kwargs):
        raise W.urllib.error.URLError(TimeoutError())

    monkeypatch.setattr(W.urllib.request, "urlopen", timeout)
    with pytest.raises(W.WeatherUnavailable, match="timed out"):
        W.check_connection()
    with pytest.raises(W.WeatherQuotaExceeded):
        W.check_connection()


def test_interrupted_cache_rechecks_consent(monkeypatch, tmp_path):
    from src import privacy
    path = tmp_path / "incomplete.json"
    path.write_text("{", encoding="utf8")
    monkeypatch.setattr(privacy, "mode", lambda: "never")
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("sent coordinates"))
    with pytest.raises(privacy.CoordinatesSharingOff):
        W.get_json(W.ENDPOINTS["forecast"], {"latitude": 0., "longitude": 0.}, path)


@pytest.mark.parametrize("block", [None, {"time": ["invalid"], "temperature_2m": [12]},
                                   {"time": ["2026-12-15T00:00"]},
                                   {"time": ["2026-12-15T00:00"], "temperature_2m": [None]}, {"time": ["2026-12-15T00:00"] * 2, "temperature_2m": [1, 2]},
                                   {"time": ["2026-12-15T00:00"], "temperature_2m": []}])
def test_incomplete_weather_does_not_poison_cache(block, tmp_path, monkeypatch):
    import io
    from src import privacy

    path = tmp_path / "weather.json"
    monkeypatch.setattr(privacy, "check", lambda *args: None)
    monkeypatch.setattr(W, "_count_request", lambda: None)
    bad = json.dumps({"hourly": block}).encode()
    valid = {"hourly": {"time": ["2026-12-15T00:00"], "temperature_2m": [12]}}
    responses = iter([bad, json.dumps(valid).encode()])
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(next(responses)))
    args = (W.ENDPOINTS["forecast"], {"hourly": "temperature_2m"}, path)
    with pytest.raises(W.WeatherUnavailable):
        W.get_json(*args)
    assert not path.exists()
    path.write_bytes(bad)
    assert W.get_json(*args) == valid
    assert W.get_json(*args) == valid


def test_horizon_recovers_from_corrupt_cache_and_empty_response(tmp_path, monkeypatch):
    from src import targets
    cache = tmp_path / "horizon.json"
    cache.write_text("{")
    monkeypatch.setattr(targets, "HORIZON_FILE", cache)
    calls = []
    values = iter([None, 100, 200])

    def response(url, params, path):
        calls.append(path)
        return {"hourly": {"time": ["2026-12-15T12:00"], "shortwave_radiation_instant": [next(values)]}}

    monkeypatch.setattr(W, "get_json", response)
    meta = {"latitude": 10, "longitude": 20}
    with pytest.raises(W.WeatherUnavailable):
        targets.source_horizon(meta)
    assert targets.source_horizon(meta)["hours_served"] == 1
    assert targets.source_horizon(meta)["hours_served"] == 1
    assert len(calls) == 2
    targets.source_horizon(meta, refresh=True)
    assert len(calls) == 3 and calls[-1] is None
