"""Generated inputs only. No saved site, trained model, archive or network required."""
from datetime import date
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src import tomorrow as T


@pytest.mark.parametrize("day,n", [(date(2026, 3, 8), 23), (date(2026, 11, 1), 25)])
def test_grid_covers_one_local_calendar_day(day, n):
    times, _, _ = T.grid(day, ZoneInfo("America/New_York"), 60)
    assert len(times) == n and times.is_unique and set(times.date) == {day}


@pytest.fixture
def remote(monkeypatch):
    from app.components import scheduler
    from src import predict, registry, site_state

    meta = {"latitude": 10, "longitude": 20, "tilt": 15, "azimuth": 180, "rated_capacity_w": 5000, "timezone": "Asia/Kolkata",
                "field_provenance": {k: {"source": "read"} for k in ("latitude", "longitude")}}
    monkeypatch.setattr(registry, "site_metadata", lambda sid: meta)
    monkeypatch.setattr(registry, "replays_measured_record", lambda sid: False)
    monkeypatch.setattr(site_state, "site_state", lambda sid: "VALIDATED")
    monkeypatch.setattr(site_state, "model_for_site", lambda sid: "own:conditional_env_time")
    monkeypatch.setattr(predict, "_irradiance_kind", lambda m: "poa")
    now = pd.Timestamp("2026-01-01T00:00Z")
    times = pd.date_range(now, periods=25, freq="h")
    wx = pd.DataFrame({"time_utc": times, "gti": 500., "temp_air": 25., "wind_speed": 2., "grid_lat": 10., "grid_lon": 20.,
                           "grid_elevation_m": 22., "grid_distance_km": 0., "resolution_kind": "test", "in_metrics": True,
                           "night": False, "provenance": "test"})
    wx.loc[1, "gti"] = np.nan
    wx.loc[2, ["night", "in_metrics"]] = [True, False]
    wx.loc[3, "gti"] = 900.
    calls = []
    stage = SimpleNamespace(reject=lambda times: None, record={})
    def fetch(*args, issue_hour=None, include_ghi=False):
        assert not include_ghi
        if args:
            assert issue_hour == now.floor("h")
        return wx, stage

    monkeypatch.setattr(scheduler, "remote_weather", fetch)

    def model(gt, cell, air, wind, timestamp, site_id):
        calls.append((site_id, timestamp))
        return SimpleNamespace(model_name="conditional_env_time@" + site_id, model_version="test",
                               predicted_pmax=100., in_domain=gt < 800)
    monkeypatch.setattr(predict, "predict_conditional", model)
    return scheduler, now, meta, calls


def test_live_site_uses_local_time_and_its_own_model(remote):
    scheduler, now, _, calls = remote
    rows, skips = scheduler.issue_remote(now, "generated")
    assert len(rows) == 22 and len(skips) == 2
    assert rows[0]["predicted_w"] == 0 and rows[0]["in_metrics"] == 0
    assert calls[0] == ("generated", pd.Timestamp("2026-01-01 08:30"))
    assert all(r["predicted_w"] == 100 and r["model_version"] == "test" for r in rows[1:])
    assert all(r.get("interval_low") is None for r in rows)


def test_live_physics_omits_missing_weather(remote, monkeypatch):
    from src import site_state
    scheduler, now, _, calls = remote
    monkeypatch.setattr(site_state, "site_state", lambda sid: "ACCUMULATING")
    monkeypatch.setattr(site_state, "model_for_site", lambda sid: "pvwatts")
    rows, skips = scheduler.issue_remote(now, "generated")
    assert not calls and len(rows) == 23 and len(skips) == 1
    assert rows[0]["predicted_w"] == 0 and rows[1]["predicted_w"] > 0


@pytest.mark.parametrize("field", ["tilt", "azimuth", "latitude", "rated_capacity_w"])
def test_incomplete_live_site_stops_before_weather(remote, monkeypatch, field):
    scheduler, now, meta, _ = remote
    meta.pop(field)
    monkeypatch.setattr(scheduler, "remote_weather", lambda *a: pytest.fail("weather requested"))
    with pytest.raises(T.ForecastRefused):
        scheduler.issue_remote(now, "generated")


def test_site_sheet_is_used_during_cleaning():
    from src.ingestion import pipeline
    from tests.test_tomorrow import ROWS, _workbook

    up = pipeline.read(_workbook(ROWS), "synthetic.xlsx")
    from src.ingestion.ladders import location
    frame = up.choice.frame
    loc, kind = location(frame, frame, "poa_irradiance_w_m2", 60, "poa", None,
                         site_sheet=up.choice.site_sheet)
    assert loc.level == 1 and loc.value["utc_offset_hours"] == 5.5
    assert loc.value["tilt"] == 26 and loc.value["azimuth"] == 180 and kind.value == "poa"


def test_site_replay_completes_without_calling_a_summary(monkeypatch):
    from app.components import analysis
    import time
    monkeypatch.setattr(analysis, "_llm_safe_summarize", lambda *a: pytest.fail("blocking summary"))
    p = {"days": pd.DataFrame({"day": pd.date_range("2026-01-01", periods=120)}),
         "findings": {"windows": [{"end": "2026-01-03"}]}}
    state = {"status": "running", "cursor": 0, "t0": time.monotonic(), "sums": {}}
    p["version"] = "test"
    analysis._complete(state, p)
    assert state["status"] == "done" and state["version"] == "test" and not state["sums"]


def test_weather_impact_uses_one_day_lead_and_reports_insufficient_history(monkeypatch):
    from app.components.forecast_view import weather_impact
    from src import month_ahead as month

    monkeypatch.setattr(month, "energy_model", lambda *a: None)
    result = {"window": ("2026-01-01", "2026-02-01"), 2: {"sigma_wh": 9999, "n_days": 30}}
    monkeypatch.setattr(month, "skill", lambda *a: result)
    assert "Too few" in weather_impact("s", {}, date.today())
    result[1] = {"sigma_wh": 2100, "n_days": 29}
    assert "2.10 kWh RMS difference over 29" in weather_impact("s", {}, date.today())


def test_legacy_report_distinguishes_cleaning_from_current_geometry():
    from reports.context import caveats
    meta = {"latitude": 22, "longitude": 80, "degradations": ["location: none: skipped"], "utc_offset_hours": 5.5}
    state = dict(state="ACCUMULATING", state_reason="too few rows", tier="T2", tier_label="weather", tier_why="")
    assert any("During original cleaning" in row for row in caveats("s", meta, state))


def test_existing_replay_opens_without_optional_explanations(monkeypatch):
    from app.components import analysis, findings
    state = {"status": "idle"}
    monkeypatch.setattr(analysis, "state", lambda sid: state)
    monkeypatch.setattr(findings, "cached", lambda sid: {"model_version": "2", "summaries": [None]})
    analysis.opened_on_results("generated")
    assert state["status"] == "done" and state["earlier"] and state["sums"] == {0: None}


@pytest.mark.parametrize("key,value", [("tilt", -1), ("azimuth", 361), ("latitude", np.nan),
                                       ("longitude", 181), ("rated_capacity_w", -2)])
def test_invalid_live_inputs_stop_before_fetch(remote, monkeypatch, key, value):
    scheduler, now, meta, _ = remote
    meta[key] = value
    monkeypatch.setattr(scheduler, "remote_weather", lambda *a, **k: pytest.fail("sent invalid site"))
    with pytest.raises(T.ForecastRefused):
        scheduler.issue_remote(now, "generated")


def test_live_ghi_model_receives_horizontal_and_obeys_missing_hours(remote, monkeypatch):
    from src import predict
    scheduler, now, meta, _ = remote
    wx, stage = scheduler.remote_weather()
    wx["ghi"] = 300.
    wx = pd.concat([wx.iloc[:-1], wx.iloc[[4]]])
    monkeypatch.setattr(predict, "_irradiance_kind", lambda meta: "ghi")

    def weather(*a, **kw):
        assert kw["include_ghi"]
        return wx, stage

    monkeypatch.setattr(scheduler, "remote_weather", weather)
    rows, skips = scheduler.issue_remote(now, "generated")
    assert len(rows) == 21 and len(skips) == 3
    assert all("GHI" in r["weather_source"] for r in rows)
    assert any(r["reason"] == "duplicate weather" for r in skips)
    # The test model refuses 900 W/m2 tilted, but accepts the horizontal value of 300.
    assert any(r["horizon_min"] == 180 and r["predicted_w"] == 100 for r in rows)
